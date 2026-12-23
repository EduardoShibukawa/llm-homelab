use anyhow::{Context, Result, bail};
use serde_json::{Map, Value};
use std::collections::HashSet;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

const PAGE_SIZE: usize = 16 * 1024;

/// Map a raw HF tensor name to the packed (language_model.*) naming scheme.
fn map_hf_name(name: &str) -> String {
    // HF VL (conditional generation): model.language_model.* -> language_model.model.*
    if let Some(rest) = name.strip_prefix("model.language_model.") {
        let mapped = format!("language_model.model.{}", rest);
        // PLE conv naming: HF uses .ple.conv1d.weight, MTPLX/engine expects .ple.conv_weight
        if mapped.ends_with(".ple.conv1d.weight") {
            return mapped.replace(".ple.conv1d.weight", ".ple.conv_weight");
        }
        return mapped;
    }
    // HF visual tower: model.visual.* -> language_model.model.visual.* (kept for future S2/S3)
    if let Some(rest) = name.strip_prefix("model.visual.") {
        return format!("language_model.model.visual.{}", rest);
    }
    // HF classic decoder: model.* -> language_model.model.*
    if let Some(rest) = name.strip_prefix("model.") {
        let mapped = format!("language_model.model.{}", rest);
        if mapped.ends_with(".ple.conv1d.weight") {
            return mapped.replace(".ple.conv1d.weight", ".ple.conv_weight");
        }
        return mapped;
    }
    if let Some(rest) = name.strip_prefix("lm_head.") {
        return format!("language_model.lm_head.{}", rest);
    }
    // HF mtp at top-level (qwen4): keep mtp.* (matches MTPLX/spec expectation)
    if name.starts_with("mtp.") {
        return name.to_string();
    }
    name.to_string()
}

/// True if the tensor is a candidate for future quantization: a 2D
/// `.weight` tensor that is not a norm, conv1d, embedding, lm_head or rotary
/// tensor. `dtype` is not used yet (kept for the future quantization step).
fn bf16_from_f32(x: f32) -> u16 {
    let bits = x.to_bits();
    // round-to-nearest-even
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7fff + lsb;
    ((bits + rounding_bias) >> 16) as u16
}

fn f32_from_bf16(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Quantize one row (len = K) into affine q4: weight u32[K/8], scales/biases bf16 [groups].
fn quantize_row_q4(row: &[f32], group_size: usize) -> (Vec<u32>, Vec<u16>, Vec<u16>) {
    let k = row.len();
    assert!(k % group_size == 0);
    let groups = k / group_size;
    let mut scales = vec![0u16; groups];
    let mut biases = vec![0u16; groups];
    let mut qvals = vec![0u8; k];
    for g in 0..groups {
        let seg = &row[g * group_size..(g + 1) * group_size];
        let mut minv = f32::INFINITY;
        let mut maxv = f32::NEG_INFINITY;
        for &v in seg {
            if v < minv {
                minv = v;
            }
            if v > maxv {
                maxv = v;
            }
        }
        let mut scale = (maxv - minv) / 15.0;
        if scale == 0.0 {
            scale = 1.0;
        }
        let bias = minv;
        scales[g] = bf16_from_f32(scale);
        biases[g] = bf16_from_f32(bias);
        let s = f32_from_bf16(scales[g]);
        let b = f32_from_bf16(biases[g]);
        let inv = if s == 0.0 { 0.0 } else { 1.0 / s };
        for i in 0..group_size {
            let q = ((seg[i] - b) * inv).round().clamp(0.0, 15.0) as u8;
            qvals[g * group_size + i] = q;
        }
    }
    // pack 8 nibbles per u32 (values_per_word=8 for 4-bit)
    let mut words = vec![0u32; k / 8];
    for col in 0..k {
        let word_index = col / 8;
        let shift = (col % 8) * 4;
        words[word_index] |= (qvals[col] as u32) << shift;
    }
    (words, scales, biases)
}

fn should_include(name: &str) -> bool {
    // skip vision tower and ngram sidecar for GPU pack
    if name.contains("visual.") {
        return false;
    }
    if name.contains("ngram_embedding") {
        return false;
    }
    true
}

fn is_quantized_weight(name: &str, _dtype: &str, shape: &[usize]) -> bool {
    if !(shape.len() == 2 || shape.len() == 3) {
        return false;
    }
    // accept ".weight" or expert proj names without suffix
    let is_w = name.ends_with(".weight")
        || name.ends_with("down_proj")
        || name.ends_with("gate_up_proj")
        || name.ends_with("gate_proj")
        || name.ends_with("up_proj");
    if !is_w {
        return false;
    }
    if name.contains("patch_embed") {
        return false;
    }
    if name.contains("hyper_connection") {
        return false;
    }
    if name.contains("input_mix_weight") {
        return false;
    }
    if name.contains("block_inject_weight") {
        return false;
    }
    if name.contains(".ple.") {
        return false;
    }
    // MTP fc_hidden and fc_embedding must stay dense BF16 (FastMtp requirement).
    if name == "mtp.fc_hidden.weight" || name == "mtp.fc_embedding.weight" {
        return false;
    }
    // norms/conv/rotary stay as-is. embed/lm_head are quantized (q8) per MTPLX recipe.
    !name.contains("norm") && !name.contains("conv1d") && !name.contains("rotary")
}

/// A tensor entry parsed from a shard header, with its byte range in the
/// shard's data section.
struct ShardTensor {
    /// Mapped (packed) name.
    name: String,
    /// dtype and shape, copied verbatim into the merged header.
    dtype: Value,
    shape: Value,
    /// Byte range of the raw tensor data within the shard data section.
    start: u64,
    end: u64,
}

/// A parsed shard: where the data section starts in the file, plus its
/// tensors sorted by data offset.
struct Shard {
    /// Absolute file offset of the data section (after 8-byte len + header + pad).
    data_start: u64,
    tensors: Vec<ShardTensor>,
}

/// Parse a safetensors file header (without loading the data) and return the
/// data-section start plus the tensor entries sorted by offset.
fn parse_shard(path: &Path) -> Result<Shard> {
    let mut f = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)
        .context("read safetensors header length")?;
    let header_len = u64::from_le_bytes(len_buf) as usize;
    let mut header_buf = vec![0u8; header_len];
    f.read_exact(&mut header_buf)
        .context("read safetensors header")?;
    let header: Value = serde_json::from_slice(&header_buf).context("parse safetensors header")?;
    let obj = header
        .as_object()
        .context("safetensors header is not an object")?;

    let mut tensors = Vec::new();
    for (k, v) in obj {
        if k == "__metadata__" {
            continue;
        }
        let entry = v
            .as_object()
            .with_context(|| format!("tensor {} entry is not an object", k))?;
        let dtype = entry
            .get("dtype")
            .cloned()
            .context("tensor missing dtype")?;
        let shape = entry
            .get("shape")
            .cloned()
            .context("tensor missing shape")?;
        let offs = entry
            .get("data_offsets")
            .and_then(|v| v.as_array())
            .with_context(|| format!("tensor {} missing data_offsets", k))?;
        if offs.len() != 2 {
            bail!("tensor {}: data_offsets must have 2 elements", k);
        }
        let start = offs[0].as_u64().context("data_offsets[0] not a u64")?;
        let end = offs[1].as_u64().context("data_offsets[1] not a u64")?;
        if end < start {
            bail!("tensor {}: data_offsets end < start", k);
        }
        tensors.push(ShardTensor {
            name: map_hf_name(k),
            dtype,
            shape,
            start,
            end,
        });
    }
    tensors.sort_by_key(|t| t.start);
    let mut prev_end = 0u64;
    for t in &tensors {
        if t.start < prev_end {
            bail!(
                "tensor {} overlaps previous tensor data in {}",
                t.name,
                path.display()
            );
        }
        prev_end = t.end;
    }
    let pad = (8 - (header_len % 8)) % 8;
    let data_start = 8u64 + header_len as u64 + pad as u64;
    Ok(Shard {
        data_start,
        tensors,
    })
}

/// Extract a shape Value as a Vec<usize>, returning an empty vec if the shape
/// is not an array of integers.
fn tensor_shape(shape: &Value) -> Vec<usize> {
    shape
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_u64().map(|x| x as usize))
                .collect()
        })
        .unwrap_or_default()
}

fn read_tensor_bytes(path: &Path, shard: &Shard, t: &ShardTensor) -> Result<Vec<u8>> {
    let mut src = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    src.seek(SeekFrom::Start(shard.data_start + t.start))?;
    let mut buf = vec![0u8; (t.end - t.start) as usize];
    src.read_exact(&mut buf)?;
    Ok(buf)
}

fn read_f32_row(data: &[u8], dtype: &str, row: usize, cols: usize) -> Result<Vec<f32>> {
    let mut out = vec![0f32; cols];
    match dtype {
        "F32" => {
            for c in 0..cols {
                let off = (row * cols + c) * 4;
                out[c] = f32::from_le_bytes(data[off..off + 4].try_into().unwrap());
            }
        }
        "BF16" => {
            for c in 0..cols {
                let off = (row * cols + c) * 2;
                let bits = u16::from_le_bytes(data[off..off + 2].try_into().unwrap());
                out[c] = bf16_to_f32(bits);
            }
        }
        "F16" => {
            for c in 0..cols {
                let off = (row * cols + c) * 2;
                let bits = u16::from_le_bytes(data[off..off + 2].try_into().unwrap()); // f16 to f32
                let sign = ((bits >> 15) & 1) as u32;
                let exp = ((bits >> 10) & 0x1f) as u32;
                let frac = (bits & 0x3ff) as u32;
                out[c] = if exp == 0 {
                    if frac == 0 {
                        f32::from_bits(sign << 31)
                    } else {
                        let mut e = 127 - 14;
                        let mut f = frac;
                        while (f & 0x400) == 0 {
                            f <<= 1;
                            e -= 1;
                        }
                        f &= 0x3ff;
                        f32::from_bits((sign << 31) | ((e) << 23) | (f << 13))
                    }
                } else if exp == 31 {
                    f32::from_bits((sign << 31) | (0xff << 23) | (frac << 13))
                } else {
                    f32::from_bits((sign << 31) | ((exp + (127 - 15)) << 23) | (frac << 13))
                };
            }
        }
        _ => bail!("unsupported dtype for quant import: {dtype}"),
    }
    Ok(out)
}

fn quantize_tensor_q4(
    data: &[u8],
    dtype: &str,
    rows: usize,
    cols: usize,
    group_size: usize,
) -> Result<(
    Vec<u8>,
    Vec<u8>,
    Vec<u8>,
    Vec<usize>,
    Vec<usize>,
    Vec<usize>,
)> {
    let mut w: Vec<u8> = Vec::with_capacity(rows * cols / 2);
    let groups = cols / group_size;
    let mut scales: Vec<u8> = Vec::with_capacity(rows * groups * 2);
    let mut biases: Vec<u8> = Vec::with_capacity(rows * groups * 2);
    for r in 0..rows {
        let row = read_f32_row(data, dtype, r, cols)?;
        let (words, sc, bi) = quantize_row_q4(&row, group_size);
        for v in words {
            w.extend_from_slice(&v.to_le_bytes());
        }
        for v in sc {
            scales.extend_from_slice(&v.to_le_bytes());
        }
        for v in bi {
            biases.extend_from_slice(&v.to_le_bytes());
        }
    }
    Ok((
        w,
        scales,
        biases,
        vec![rows, cols / 8],
        vec![rows, groups],
        vec![rows, groups],
    ))
}

fn quantize_row_q8(row: &[f32], group_size: usize) -> (Vec<u32>, Vec<u16>, Vec<u16>) {
    let k = row.len();
    assert!(k % group_size == 0);
    let groups = k / group_size;
    let mut scales = vec![0u16; groups];
    let mut biases = vec![0u16; groups];
    let mut qvals = vec![0u8; k];
    for g in 0..groups {
        let seg = &row[g * group_size..(g + 1) * group_size];
        let mut minv = f32::INFINITY;
        let mut maxv = f32::NEG_INFINITY;
        for &v in seg {
            if v < minv {
                minv = v;
            }
            if v > maxv {
                maxv = v;
            }
        }
        let mut scale = (maxv - minv) / 255.0;
        if scale == 0.0 {
            scale = 1.0;
        }
        let bias = minv;
        scales[g] = bf16_from_f32(scale);
        biases[g] = bf16_from_f32(bias);
        let s = f32_from_bf16(scales[g]);
        let b = f32_from_bf16(biases[g]);
        let inv = if s == 0.0 { 0.0 } else { 1.0 / s };
        for i in 0..group_size {
            let q = ((seg[i] - b) * inv).round().clamp(0.0, 255.0) as u8;
            qvals[g * group_size + i] = q;
        }
    }
    // pack 4 bytes per u32
    let mut words = vec![0u32; k / 4];
    for col in 0..k {
        let word_index = col / 4;
        let shift = (col % 4) * 8;
        words[word_index] |= (qvals[col] as u32) << shift;
    }
    (words, scales, biases)
}

fn quantize_tensor_q8(
    data: &[u8],
    dtype: &str,
    rows: usize,
    cols: usize,
    group_size: usize,
) -> Result<(
    Vec<u8>,
    Vec<u8>,
    Vec<u8>,
    Vec<usize>,
    Vec<usize>,
    Vec<usize>,
)> {
    let mut w: Vec<u8> = Vec::with_capacity(rows * cols);
    let groups = cols / group_size;
    let mut scales: Vec<u8> = Vec::with_capacity(rows * groups * 2);
    let mut biases: Vec<u8> = Vec::with_capacity(rows * groups * 2);
    for r in 0..rows {
        let row = read_f32_row(data, dtype, r, cols)?;
        let (words, sc, bi) = quantize_row_q8(&row, group_size);
        for v in words {
            w.extend_from_slice(&v.to_le_bytes());
        }
        for v in sc {
            scales.extend_from_slice(&v.to_le_bytes());
        }
        for v in bi {
            biases.extend_from_slice(&v.to_le_bytes());
        }
    }
    Ok((
        w,
        scales,
        biases,
        vec![rows, cols / 4],
        vec![rows, groups],
        vec![rows, groups],
    ))
}

fn quant_group_size(name: &str) -> usize {
    // MTPLX MTP contract: MTP QSA projections and routed experts use group_size=32;
    // trunk and MTP dense layers (gate/shared_expert/indexer) use group_size=64.
    if name.starts_with("mtp.")
        && (name.contains(".self_attn.q_proj")
            || name.contains(".self_attn.k_proj")
            || name.contains(".self_attn.v_proj")
            || name.contains(".self_attn.o_proj")
            || name.contains(".mlp.experts.")
            || name.contains(".mlp.switch_mlp."))
    {
        32
    } else {
        64
    }
}

fn want_q8(name: &str) -> bool {
    // MTP QSA projections (not indexer.index_qk_proj) stay q4/g32 to match MTPLX MTP contract.
    if name.starts_with("mtp.")
        && (name.ends_with(".self_attn.q_proj.weight")
            || name.ends_with(".self_attn.k_proj.weight")
            || name.ends_with(".self_attn.v_proj.weight")
            || name.ends_with(".self_attn.o_proj.weight"))
    {
        return false;
    }
    name.ends_with("q_proj.weight")
        || name.ends_with("k_proj.weight")
        || name.ends_with("v_proj.weight")
        || name.ends_with("o_proj.weight")
        || name.ends_with("index_qk_proj.weight")
        || name.ends_with("mlp.gate.weight")
        || name.contains("shared_expert")
        || name.ends_with("linear_attn.out_proj.weight")
        || name.ends_with("embed_tokens.weight")
        || name.ends_with("lm_head.weight")
}

fn quantize_outputs(
    name: &str,
    dtype: &str,
    shape: &[usize],
    data: &[u8],
    group_size: usize,
) -> Result<Vec<(String, String, Vec<usize>, Vec<u8>)>> {
    let base = name.strip_suffix(".weight").unwrap_or(name).to_string();
    let q8 = want_q8(name);
    let (wbytes, scales, biases, ws, ss, bs, wdtype, kpacked_div) = if shape.len() == 2 {
        let (rows, cols) = (shape[0], shape[1]);
        let (w, sc, bi, ws, ss, bs) = if q8 {
            quantize_tensor_q8(data, dtype, rows, cols, group_size)?
        } else {
            quantize_tensor_q4(data, dtype, rows, cols, group_size)?
        };
        (
            w,
            sc,
            bi,
            ws,
            ss,
            bs,
            "U32".to_string(),
            if q8 { 4 } else { 8 },
        )
    } else if shape.len() == 3 {
        let (e, rows, cols) = (shape[0], shape[1], shape[2]);
        let mut w_all: Vec<u8> = Vec::new();
        let mut s_all: Vec<u8> = Vec::new();
        let mut b_all: Vec<u8> = Vec::new();
        let mut ws = vec![];
        let mut ss = vec![];
        let mut bs = vec![];
        let slice_elems = rows * cols;
        let elem_size = match dtype {
            "F32" => 4,
            "BF16" => 2,
            "F16" => 2,
            _ => bail!("unsupported dtype {dtype}"),
        };
        for i in 0..e {
            let start = i * slice_elems * elem_size;
            let end = start + slice_elems * elem_size;
            let (w, sc, bi, wshape, sshape, bshape) = if q8 {
                quantize_tensor_q8(&data[start..end], dtype, rows, cols, group_size)?
            } else {
                quantize_tensor_q4(&data[start..end], dtype, rows, cols, group_size)?
            };
            for v in w {
                w_all.extend_from_slice(&v.to_le_bytes());
            }
            for v in sc {
                s_all.extend_from_slice(&v.to_le_bytes());
            }
            for v in bi {
                b_all.extend_from_slice(&v.to_le_bytes());
            }
            if i == 0 {
                ws = wshape;
                ss = sshape;
                bs = bshape;
            }
        }
        let mut ws3 = vec![e];
        ws3.extend(ws);
        let mut ss3 = vec![e];
        ss3.extend(ss);
        let mut bs3 = vec![e];
        bs3.extend(bs);
        (
            w_all,
            s_all,
            b_all,
            ws3,
            ss3,
            bs3,
            "U32".to_string(),
            if q8 { 4 } else { 8 },
        )
    } else {
        bail!("expects 2D or 3D {name} got {:?}", shape)
    };
    let _ = kpacked_div;
    Ok(vec![
        (format!("{base}.weight"), wdtype, ws, wbytes),
        (format!("{base}.scales"), "BF16".to_string(), ss, scales),
        (format!("{base}.biases"), "BF16".to_string(), bs, biases),
    ])
}

#[derive(Clone)]
struct Meta {
    name: String,
    dtype: String,
    shape: Vec<usize>,
    len: u64,
    shard_i: usize,
    tensor_i: usize,
    quantize: bool,
}

fn align_up(value: usize, align: usize) -> usize {
    if align == 0 {
        return value;
    }
    ((value + align - 1) / align) * align
}

fn parse_size(s: &str) -> Result<usize> {
    let t = s.trim();
    let (num, mul) = if let Some(v) = t.strip_suffix("GB").or_else(|| t.strip_suffix("gb")) {
        (v.trim(), 1024usize * 1024 * 1024)
    } else if let Some(v) = t.strip_suffix("MB").or_else(|| t.strip_suffix("mb")) {
        (v.trim(), 1024usize * 1024)
    } else if let Some(v) = t.strip_suffix("KB").or_else(|| t.strip_suffix("kb")) {
        (v.trim(), 1024usize)
    } else if let Some(v) = t.strip_suffix('B').or_else(|| t.strip_suffix('b')) {
        (v.trim(), 1usize)
    } else {
        (t, 1usize)
    };
    let n: usize = num.parse().with_context(|| format!("invalid size: {s}"))?;
    n.checked_mul(mul).context("size overflow")
}

fn plan_tensors(shards: &[Shard], quant: Option<&str>) -> Vec<Meta> {
    let mut planned: Vec<Meta> = Vec::new();
    for (si, shard) in shards.iter().enumerate() {
        for (ti, t) in shard.tensors.iter().enumerate() {
            if !should_include(&t.name) {
                continue;
            }
            let shape = tensor_shape(&t.shape);
            let dtype = t.dtype.as_str().unwrap_or("").to_string();
            let do_quant = quant == Some("q4")
                && is_quantized_weight(&t.name, &dtype, &shape)
                && (shape.len() == 2 || shape.len() == 3)
                && shape.last().copied().unwrap_or(0) % 32 == 0;
            if do_quant {
                let base = t
                    .name
                    .strip_suffix(".weight")
                    .unwrap_or(&t.name)
                    .to_string();
                let q8 = want_q8(&t.name);
                let gs = quant_group_size(&t.name);
                let kdiv = if q8 { 4usize } else { 8usize };
                let _wbytes_per = if q8 { 1u64 } else { 1u64 }; // bytes per value: q8=1, q4=0.5 but stored packed
                if shape.len() == 2 {
                    let (rows, cols) = (shape[0], shape[1]);
                    let groups = cols / gs;
                    let wlen = if q8 {
                        (rows * cols) as u64
                    } else {
                        (rows * cols / 2) as u64
                    };
                    planned.push(Meta {
                        name: format!("{base}.weight"),
                        dtype: "U32".into(),
                        shape: vec![rows, cols / kdiv],
                        len: wlen,
                        shard_i: si,
                        tensor_i: ti,
                        quantize: true,
                    });
                    planned.push(Meta {
                        name: format!("{base}.scales"),
                        dtype: "BF16".into(),
                        shape: vec![rows, groups],
                        len: (rows * groups * 2) as u64,
                        shard_i: si,
                        tensor_i: ti,
                        quantize: true,
                    });
                    planned.push(Meta {
                        name: format!("{base}.biases"),
                        dtype: "BF16".into(),
                        shape: vec![rows, groups],
                        len: (rows * groups * 2) as u64,
                        shard_i: si,
                        tensor_i: ti,
                        quantize: true,
                    });
                } else if base.ends_with(".mlp.experts.gate_up_proj") && shape[1] % 2 == 0 {
                    let (e, rows2, cols) = (shape[0], shape[1], shape[2]);
                    let half = rows2 / 2;
                    let groups = cols / gs;
                    let wlen = if q8 {
                        (e * half * cols) as u64
                    } else {
                        (e * half * cols / 2) as u64
                    };
                    let slen = (e * half * groups * 2) as u64;
                    let prefix = base.strip_suffix(".mlp.experts.gate_up_proj").unwrap();
                    for sub in ["gate_proj", "up_proj"] {
                        let b = format!("{prefix}.mlp.switch_mlp.{sub}");
                        planned.push(Meta {
                            name: format!("{b}.weight"),
                            dtype: "U32".into(),
                            shape: vec![e, half, cols / kdiv],
                            len: wlen,
                            shard_i: si,
                            tensor_i: ti,
                            quantize: true,
                        });
                        planned.push(Meta {
                            name: format!("{b}.scales"),
                            dtype: "BF16".into(),
                            shape: vec![e, half, groups],
                            len: slen,
                            shard_i: si,
                            tensor_i: ti,
                            quantize: true,
                        });
                        planned.push(Meta {
                            name: format!("{b}.biases"),
                            dtype: "BF16".into(),
                            shape: vec![e, half, groups],
                            len: slen,
                            shard_i: si,
                            tensor_i: ti,
                            quantize: true,
                        });
                    }
                } else {
                    let (e, rows, cols) = (shape[0], shape[1], shape[2]);
                    let groups = cols / gs;
                    let out_base = if let Some(prefix) = base.strip_suffix(".mlp.experts.down_proj")
                    {
                        format!("{prefix}.mlp.switch_mlp.down_proj")
                    } else {
                        base
                    };
                    let wlen = if q8 {
                        (e * rows * cols) as u64
                    } else {
                        (e * rows * cols / 2) as u64
                    };
                    planned.push(Meta {
                        name: format!("{out_base}.weight"),
                        dtype: "U32".into(),
                        shape: vec![e, rows, cols / kdiv],
                        len: wlen,
                        shard_i: si,
                        tensor_i: ti,
                        quantize: true,
                    });
                    planned.push(Meta {
                        name: format!("{out_base}.scales"),
                        dtype: "BF16".into(),
                        shape: vec![e, rows, groups],
                        len: (e * rows * groups * 2) as u64,
                        shard_i: si,
                        tensor_i: ti,
                        quantize: true,
                    });
                    planned.push(Meta {
                        name: format!("{out_base}.biases"),
                        dtype: "BF16".into(),
                        shape: vec![e, rows, groups],
                        len: (e * rows * groups * 2) as u64,
                        shard_i: si,
                        tensor_i: ti,
                        quantize: true,
                    });
                }
            } else {
                planned.push(Meta {
                    name: t.name.clone(),
                    dtype,
                    shape,
                    len: t.end - t.start,
                    shard_i: si,
                    tensor_i: ti,
                    quantize: false,
                });
            }
        }
    }
    planned
}

fn is_delta_norm(name: &str) -> bool {
    name.ends_with("hc_norm.weight")
        || name.ends_with("q_norm.weight")
        || name.ends_with("k_norm.weight")
        || name.ends_with("q_layernorm.weight")
        || name.ends_with("k_layernorm.weight")
        || name.ends_with(".ple.norm_key.weight")
        || name.ends_with(".ple.norm_query.weight")
        || name.ends_with(".ple.norm_conv.weight")
}

/// Add 1.0 to each element (BF16 or F32). Used for HF delta norms which
/// HF stores as delta (init 0) but the engine expects effective weight (1+delta).
fn add_one_to_norm_tensor(data: &[u8], dtype: &str) -> Result<Vec<u8>> {
    match dtype {
        "BF16" => {
            if data.len() % 2 != 0 {
                bail!("BF16 tensor byte len not even");
            }
            let mut out = Vec::with_capacity(data.len());
            for chunk in data.chunks_exact(2) {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                let v = bf16_to_f32(bits) + 1.0;
                out.extend_from_slice(&bf16_from_f32(v).to_le_bytes());
            }
            Ok(out)
        }
        "F32" => {
            if data.len() % 4 != 0 {
                bail!("F32 tensor byte len not multiple of 4");
            }
            let mut out = Vec::with_capacity(data.len());
            for chunk in data.chunks_exact(4) {
                let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) + 1.0;
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(out)
        }
        "F16" => bail!("hc_norm+1 unsupported dtype F16 (unexpected for qwen4)"),
        other => bail!("hc_norm+1 unsupported dtype {other}"),
    }
}

/// Write one safetensors shard. Returns (tensor_count, bytes_written).
fn write_shard(
    dst: &Path,
    planned: &[Meta],
    shards: &[Shard],
    src_paths: &[PathBuf],
    data_align: usize,
) -> Result<(usize, u64)> {
    // Build header with offsets relative to data start.
    let mut merged = Map::new();
    let mut dst_offset = 0u64;
    let mut tensor_count = 0usize;
    let mut seen = HashSet::new();
    for m in planned {
        if !seen.insert(m.name.clone()) {
            continue;
        }
        let mut entry = Map::new();
        entry.insert("dtype".to_string(), Value::String(m.dtype.clone()));
        entry.insert(
            "shape".to_string(),
            Value::Array(m.shape.iter().map(|v| Value::from(*v as u64)).collect()),
        );
        entry.insert(
            "data_offsets".to_string(),
            Value::Array(vec![
                Value::from(dst_offset),
                Value::from(dst_offset + m.len),
            ]),
        );
        dst_offset += m.len;
        merged.insert(m.name.clone(), Value::Object(entry));
        tensor_count += 1;
    }

    let header_json = serde_json::to_string(&Value::Object(merged))?;
    let header_bytes = header_json.as_bytes();
    let header_len = header_bytes.len();
    // Align data start (8 + padded_header_len) to data_align (>=8). safetensors allows space padding.
    let align = data_align.max(8);
    let unpadded = 8usize + header_len;
    let padded_total = align_up(unpadded, align);
    let padded_header_len = padded_total - 8;
    let pad = padded_header_len.saturating_sub(header_len);

    let dst_f = std::fs::File::create(dst).with_context(|| format!("create {}", dst.display()))?;
    let mut dst_w = BufWriter::with_capacity(4 * 1024 * 1024, dst_f);
    dst_w.write_all(&(padded_header_len as u64).to_le_bytes())?;
    dst_w.write_all(header_bytes)?;
    if pad > 0 {
        dst_w.write_all(&vec![b' '; pad])?;
    }

    let mut wrote = HashSet::new();
    for m in planned {
        if !wrote.insert(m.name.clone()) {
            continue;
        }
        let shard = &shards[m.shard_i];
        let t = &shard.tensors[m.tensor_i];
        let path = &src_paths[m.shard_i];
        let shape = tensor_shape(&t.shape);
        let dtype = t.dtype.as_str().unwrap_or("").to_string();
        let do_quant = m.quantize;
        let is_delta = is_delta_norm(&t.name);
        if do_quant {
            // only write once per source tensor (on the .weight entry)
            if !m.name.ends_with(".weight") {
                continue;
            }
            let data = read_tensor_bytes(path, shard, t)?;
            let gs = quant_group_size(&t.name);
            let outs = quantize_outputs(&t.name, &dtype, &shape, &data, gs)?;
            let src_base = t.name.strip_suffix(".weight").unwrap_or(&t.name);
            if src_base.ends_with(".mlp.experts.gate_up_proj")
                && shape.len() == 3
                && shape[1] % 2 == 0
            {
                let prefix = src_base.strip_suffix(".mlp.experts.gate_up_proj").unwrap();
                let e = shape[0];
                for (suffix, bytes) in [
                    ("weight", &outs[0].3),
                    ("scales", &outs[1].3),
                    ("biases", &outs[2].3),
                ] {
                    let ex_stride = bytes.len() / e;
                    let half_bytes = ex_stride / 2;
                    let gn = format!("{prefix}.mlp.switch_mlp.gate_proj.{suffix}");
                    let un = format!("{prefix}.mlp.switch_mlp.up_proj.{suffix}");
                    wrote.insert(gn);
                    for ex in 0..e {
                        let start = ex * ex_stride;
                        dst_w.write_all(&bytes[start..start + half_bytes])?;
                    }
                    wrote.insert(un);
                    for ex in 0..e {
                        let start = ex * ex_stride + half_bytes;
                        dst_w.write_all(&bytes[start..start + half_bytes])?;
                    }
                }
                println!(
                    "quant {} (split switch_mlp): {} (g={gs})",
                    if want_q8(&t.name) { "q8" } else { "q4" },
                    t.name
                );
            } else {
                for (n, _d, _s, bytes) in &outs {
                    let out_n =
                        if let Some(prefix) = src_base.strip_suffix(".mlp.experts.down_proj") {
                            let sfx = n.rsplit('.').next().unwrap_or("weight");
                            format!("{prefix}.mlp.switch_mlp.down_proj.{sfx}")
                        } else {
                            n.clone()
                        };
                    if out_n != m.name {
                        wrote.insert(out_n);
                    }
                    dst_w.write_all(bytes)?;
                }
                println!(
                    "quant {}: {} (g={gs})",
                    if want_q8(&t.name) { "q8" } else { "q4" },
                    t.name
                );
            }
        } else if is_delta {
            let data = read_tensor_bytes(path, shard, t)?;
            let patched = add_one_to_norm_tensor(&data, &dtype)?;
            dst_w.write_all(&patched)?;
            println!("norm+1: {}", t.name);
        } else {
            let mut src =
                std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
            src.seek(SeekFrom::Start(shard.data_start + t.start))?;
            let mut remaining = (t.end - t.start) as usize;
            let mut chunk = vec![0u8; 4 * 1024 * 1024];
            while remaining > 0 {
                let want = remaining.min(chunk.len());
                let n = src.read(&mut chunk[..want])?;
                if n == 0 {
                    bail!("truncated {}", t.name);
                }
                dst_w.write_all(&chunk[..n])?;
                remaining -= n;
            }
        }
    }

    // Pad end of file so total size is a multiple of data_align (page size) for no-copy mmap.
    let data_end = padded_total as u64 + dst_offset;
    let aligned_end = align_up(data_end as usize, align) as u64;
    if aligned_end > data_end {
        let zeros = vec![0u8; (aligned_end - data_end) as usize];
        dst_w.write_all(&zeros)?;
    }
    dst_w.flush()?;
    Ok((tensor_count, aligned_end))
}

fn merge_shards(
    shards: &[Shard],
    src_paths: &[PathBuf],
    dst: &Path,
    quant: Option<&str>,
    data_align: usize,
) -> Result<usize> {
    let planned = plan_tensors(shards, quant);
    let (count, bytes) = write_shard(dst, &planned, shards, src_paths, data_align)?;
    println!("aligned output: {} bytes (align={}B)", bytes, data_align);
    Ok(count)
}

fn shard_name(i: usize, total: usize) -> String {
    // safetensors convention: model-00001-of-00003.safetensors
    let width = std::cmp::max(5, format!("{}", total).len());
    format!(
        "model-{:0width$}-of-{:0width$}.safetensors",
        i + 1,
        total,
        width = width
    )
}

fn merge_shards_sharded(
    shards: &[Shard],
    src_paths: &[PathBuf],
    out_dir: &Path,
    quant: Option<&str>,
    data_align: usize,
    max_shard_size: usize,
) -> Result<(usize, usize)> {
    let planned = plan_tensors(shards, quant);
    if planned.is_empty() {
        bail!("no tensors to write");
    }

    // Group planned metas into shard buckets by cumulative data size.
    let mut buckets: Vec<Vec<Meta>> = Vec::new();
    let limit = max_shard_size as u64;

    // Bucket by source-tensor groups so quantized triplets stay together.
    // Build groups: consecutive metas that share (shard_i,tensor_i,quantize) for quantized, else single.
    let mut groups: Vec<Vec<Meta>> = Vec::new();
    let mut i = 0usize;
    while i < planned.len() {
        let m = &planned[i];
        if m.quantize {
            // collect contiguous metas with same source tensor
            let mut g = vec![m.clone()];
            let si = m.shard_i;
            let ti = m.tensor_i;
            i += 1;
            while i < planned.len()
                && planned[i].quantize
                && planned[i].shard_i == si
                && planned[i].tensor_i == ti
            {
                g.push(planned[i].clone());
                i += 1;
            }
            groups.push(g);
        } else {
            groups.push(vec![m.clone()]);
            i += 1;
        }
    }

    let mut cur_groups: Vec<Vec<Meta>> = Vec::new();
    let mut cur_data: u64 = 0;
    for g in groups {
        let g_bytes: u64 = g.iter().map(|m| m.len).sum();
        if !cur_groups.is_empty() && cur_data + g_bytes > limit {
            buckets.push(cur_groups.iter().flatten().cloned().collect());
            cur_groups = Vec::new();
            cur_data = 0;
        }
        cur_data += g_bytes;
        cur_groups.push(g);
    }
    if !cur_groups.is_empty() {
        buckets.push(cur_groups.iter().flatten().cloned().collect());
    }

    let total_shards = buckets.len();
    let mut weight_map: Map<String, Value> = Map::new();
    let mut total_tensors = 0usize;

    for (bi, bucket) in buckets.iter().enumerate() {
        let fname = if total_shards == 1 {
            "model.safetensors".to_string()
        } else {
            shard_name(bi, total_shards)
        };
        let dst = out_dir.join(&fname);
        let (count, bytes) = write_shard(&dst, bucket, shards, src_paths, data_align)?;
        println!(
            "wrote {}: {} tensors, {} bytes",
            dst.display(),
            count,
            bytes
        );
        total_tensors += count;
        // record weight map entries for this bucket
        let mut seen = HashSet::new();
        for m in bucket {
            if seen.insert(m.name.clone()) {
                weight_map.insert(m.name.clone(), Value::String(fname.clone()));
            }
        }
    }

    if total_shards > 1 {
        let index = serde_json::json!({
            "metadata": { "total_size": planned.iter().map(|m| m.len).sum::<u64>() },
            "weight_map": Value::Object(weight_map),
        });
        let index_path = out_dir.join("model.safetensors.index.json");
        std::fs::write(&index_path, serde_json::to_string_pretty(&index)? + "\n")?;
        println!("wrote index {}", index_path.display());
    }

    Ok((total_tensors, total_shards))
}

fn pad_existing_safetensors(src: &Path, dst: &Path, align: usize) -> Result<()> {
    let data = std::fs::read(src).with_context(|| format!("read {}", src.display()))?;
    if data.len() < 8 {
        bail!("{} too small to be a safetensors file", src.display());
    }
    let header_len = u64::from_le_bytes(data[0..8].try_into().unwrap()) as usize;
    let header_end = 8usize
        .checked_add(header_len)
        .context("header length overflow")?;
    if header_end > data.len() {
        bail!(
            "{} header length {} exceeds file size {}",
            src.display(),
            header_len,
            data.len()
        );
    }
    // Validate header JSON
    let _header: Value = serde_json::from_slice(&data[8..header_end])
        .with_context(|| format!("parse safetensors header {}", src.display()))?;

    let align = align.max(8);
    // We want: (8 + padded_header_len) % align == 0 and total file size % align == 0.
    // Re-pad header so data_start is aligned.
    let padded_header_len = align_up(header_end, align) - 8;
    let data_start = 8 + padded_header_len;
    let data_bytes = &data[header_end..];
    let total = align_up(data_start + data_bytes.len(), align);

    let mut out: Vec<u8> = Vec::with_capacity(total);
    out.extend_from_slice(&(padded_header_len as u64).to_le_bytes());
    out.extend_from_slice(&data[8..header_end]);
    // header padding as spaces (safetensors spec allows)
    out.extend(std::iter::repeat(b' ').take(padded_header_len - header_len));
    out.extend_from_slice(data_bytes);
    // trailing zero pad to page multiple
    if out.len() < total {
        out.resize(total, 0u8);
    }

    // Sanity: validate the output header/offsets are parseable
    let out_header_len = u64::from_le_bytes(out[0..8].try_into().unwrap()) as usize;
    let out_header: Value = serde_json::from_slice(&out[8..8 + out_header_len])
        .context("internal error: produced invalid header")?;
    let _ = out_header; // parsed ok

    std::fs::write(dst, &out).with_context(|| format!("write {}", dst.display()))?;
    println!(
        "padded {} -> {} ({} bytes, align={}B, data_start={})",
        src.display(),
        dst.display(),
        out.len(),
        align,
        data_start
    );
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut hf: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
    let mut quant: Option<String> = None;
    let mut max_shard_size: Option<usize> = None;
    let mut align: usize = PAGE_SIZE;
    let mut pad_in: Option<PathBuf> = None;
    let mut pad_mode = false;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--hf" => hf = args.next().map(PathBuf::from),
            "--out" => out = args.next().map(PathBuf::from),
            "--quant" => quant = args.next(),
            "--max-shard-size" => {
                let v = args
                    .next()
                    .context("--max-shard-size requires a value (e.g. 4GB)")?;
                max_shard_size = Some(parse_size(&v)?);
            }
            "--align" => {
                let v = args
                    .next()
                    .context("--align requires a value (bytes, default 16384)")?;
                align = parse_size(&v)?;
            }
            "--pad" => {
                pad_mode = true;
            }
            "--in" => pad_in = args.next().map(PathBuf::from),
            _ if a.starts_with("--max-shard-size=") => {
                max_shard_size = Some(parse_size(&a["--max-shard-size=".len()..])?);
            }
            _ if a.starts_with("--align=") => {
                align = parse_size(&a["--align=".len()..])?;
            }
            _ if hf.is_none() && !a.starts_with('-') => hf = Some(PathBuf::from(a)),
            _ if out.is_none() && !a.starts_with('-') => out = Some(PathBuf::from(a)),
            _ => {}
        }
    }

    // Standalone pad/align mode: hf2pack --pad --in <file.safetensors> [--out <padded.safetensors>]
    // Also triggered by --in without --hf (utility mode).
    if pad_mode || (pad_in.is_some() && hf.is_none()) {
        let src = pad_in.context("pad mode requires --in <file.safetensors>")?;
        let dst = out.clone().unwrap_or_else(|| src.clone());
        pad_existing_safetensors(&src, &dst, align)?;
        return Ok(());
    }

    let hf = hf.context("usage: hf2pack --hf <hf_dir> --out <pack_dir> [--quant q4] [--max-shard-size 4GB] [--align 16384]\n       hf2pack --in <file.safetensors> --out <padded.safetensors>  (pad/align existing)")?;
    let out = out.context("usage: hf2pack --hf <hf_dir> --out <pack_dir> [--quant q4] [--max-shard-size 4GB] [--align 16384]")?;
    let cfg: Value = serde_json::from_str(
        &std::fs::read_to_string(hf.join("config.json")).context("read config.json")?,
    )?;
    std::fs::create_dir_all(&out)?;
    let model_id = cfg
        .get("model_type")
        .and_then(|v| v.as_str())
        .unwrap_or("qwen4");
    let profile = serde_json::json!({
        "schema_version": 1,
        "model_id": model_id,
        "pack_format": "hf-import",
        "mtp_depth_default": cfg.get("num_nextn_predict_layers").and_then(|v| v.as_u64()),
        "source": "hf",
    });

    // Enumerate safetensors shards in the HF dir.
    let mut shards_paths: Vec<PathBuf> = std::fs::read_dir(&hf)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().map(|x| x == "safetensors").unwrap_or(false))
        .collect();
    shards_paths.sort();
    if shards_paths.is_empty() {
        anyhow::bail!("no .safetensors files found in {}", hf.display());
    }

    let mut shards = Vec::new();
    for p in &shards_paths {
        let s = parse_shard(p)?;
        println!("parsed {}: {} tensors", p.display(), s.tensors.len());
        shards.push(s);
    }

    if let Some(limit) = max_shard_size {
        let (total, n_shards) =
            merge_shards_sharded(&shards, &shards_paths, &out, quant.as_deref(), align, limit)?;
        println!(
            "wrote {} tensor(s) across {} shard(s) to {} (max_shard_size={}B, align={}B)",
            total,
            n_shards,
            out.display(),
            limit,
            align
        );
    } else {
        // Write a single merged safetensors with remapped names and raw bytes.
        let dst = out.join("model.safetensors");
        let total = merge_shards(&shards, &shards_paths, &dst, quant.as_deref(), align)?;
        println!(
            "wrote single safetensors {}: {} tensors merged from {} shard(s)",
            dst.display(),
            total,
            shards_paths.len()
        );
    }

    std::fs::write(
        out.join("model_profile.json"),
        serde_json::to_string_pretty(&profile)? + "\n",
    )?;
    println!("ok: wrote {}", out.join("model_profile.json").display());
    if let Some(q) = &quant {
        println!(
            "note: quantization applied ({q}) for eligible 2D/3D tensors; others preserved raw"
        );
    } else {
        println!("note: no quantization performed; raw dtype bytes preserved");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mtp_and_ple_quantization_contract() {
        // MTP projection matrices stay dense BF16.
        assert!(!is_quantized_weight(
            "mtp.fc_hidden.weight",
            "BF16",
            &[2048, 2048]
        ));
        assert!(!is_quantized_weight(
            "mtp.fc_embedding.weight",
            "BF16",
            &[2048, 2048]
        ));
        // MTP QSA and experts use q4/g32.
        assert!(!want_q8("mtp.layers.0.self_attn.q_proj.weight"));
        assert!(!want_q8("mtp.layers.0.self_attn.o_proj.weight"));
        assert_eq!(quant_group_size("mtp.layers.0.self_attn.q_proj.weight"), 32);
        assert_eq!(
            quant_group_size("mtp.layers.0.mlp.experts.gate_up_proj"),
            32
        );
        assert_eq!(quant_group_size("mtp.layers.0.mlp.experts.down_proj"), 32);
        // Trunk QSA uses q8/g64; MTP dense gate/shared/indexer use q8/g64.
        assert!(want_q8(
            "language_model.model.layers.3.self_attn.q_proj.weight"
        ));
        assert_eq!(
            quant_group_size("language_model.model.layers.3.self_attn.q_proj.weight"),
            64
        );
        assert!(want_q8(
            "mtp.layers.0.self_attn.indexer.index_qk_proj.weight"
        ));
        assert_eq!(
            quant_group_size("mtp.layers.0.self_attn.indexer.index_qk_proj.weight"),
            64
        );
        // PLE conv mapping matches engine expectation.
        assert_eq!(
            map_hf_name("model.language_model.layers.1.ple.conv1d.weight"),
            "language_model.model.layers.1.ple.conv_weight"
        );
        // Delta norms that require +1.0 offset.
        for name in [
            "language_model.model.layers.0.attn_hyper_connection.hc_norm.weight",
            "language_model.model.layers.3.self_attn.q_norm.weight",
            "language_model.model.layers.3.self_attn.k_norm.weight",
            "language_model.model.layers.3.self_attn.indexer.q_layernorm.weight",
            "language_model.model.layers.3.self_attn.indexer.k_layernorm.weight",
            "mtp.layers.0.self_attn.indexer.q_layernorm.weight",
            "mtp.layers.0.self_attn.indexer.k_layernorm.weight",
            "language_model.model.layers.1.ple.norm_key.weight",
            "language_model.model.layers.1.ple.norm_query.weight",
            "language_model.model.layers.1.ple.norm_conv.weight",
        ] {
            assert!(is_delta_norm(name), "expected delta norm: {name}");
        }
        // Zero-centered MTP norms must stay unshifted (GPU kernel adds +1.0).
        assert!(!is_delta_norm("mtp.pre_fc_norm_hidden.weight"));
        assert!(!is_delta_norm("mtp.pre_fc_norm_embedding.weight"));
        assert!(!is_delta_norm(
            "language_model.model.layers.0.linear_attn.norm.weight"
        ));
    }
}
