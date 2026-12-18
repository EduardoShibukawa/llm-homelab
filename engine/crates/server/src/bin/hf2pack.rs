use std::collections::HashSet;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use anyhow::{bail, Context, Result};
use serde_json::{Map, Value};

/// Map a raw HF tensor name to the packed (language_model.*) naming scheme.
fn map_hf_name(name: &str) -> String {
    if let Some(rest) = name.strip_prefix("model.") {
        format!("language_model.model.{}", rest)
    } else if let Some(rest) = name.strip_prefix("lm_head.") {
        format!("language_model.lm_head.{}", rest)
    } else {
        name.to_string()
    }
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
        for &v in seg { if v < minv { minv = v; } if v > maxv { maxv = v; } }
        let mut scale = (maxv - minv) / 15.0;
        if scale == 0.0 { scale = 1.0; }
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

fn is_quantized_weight(name: &str, _dtype: &str, shape: &[usize]) -> bool {
    if !name.ends_with(".weight") || shape.len() != 2 {
        return false;
    }
    !name.contains("norm")
        && !name.contains("conv1d")
        && !name.contains("embed_tokens")
        && !name.contains("lm_head")
        && !name.contains("rotary")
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
    f.read_exact(&mut len_buf).context("read safetensors header length")?;
    let header_len = u64::from_le_bytes(len_buf) as usize;
    let mut header_buf = vec![0u8; header_len];
    f.read_exact(&mut header_buf).context("read safetensors header")?;
    let header: Value =
        serde_json::from_slice(&header_buf).context("parse safetensors header")?;
    let obj = header.as_object().context("safetensors header is not an object")?;

    let mut tensors = Vec::new();
    for (k, v) in obj {
        if k == "__metadata__" {
            continue;
        }
        let entry = v.as_object().with_context(|| format!("tensor {} entry is not an object", k))?;
        let dtype = entry.get("dtype").cloned().context("tensor missing dtype")?;
        let shape = entry.get("shape").cloned().context("tensor missing shape")?;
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
            bail!("tensor {} overlaps previous tensor data in {}", t.name, path.display());
        }
        prev_end = t.end;
    }
    let pad = (8 - (header_len % 8)) % 8;
    let data_start = 8u64 + header_len as u64 + pad as u64;
    Ok(Shard { data_start, tensors })
}

/// Extract a shape Value as a Vec<usize>, returning an empty vec if the shape
/// is not an array of integers.
fn tensor_shape(shape: &Value) -> Vec<usize> {
    shape
        .as_array()
        .map(|a| a.iter().filter_map(|v| v.as_u64().map(|x| x as usize)).collect())
        .unwrap_or_default()
}

/// Merge all shards into a single output safetensors file: one JSON header
/// with mapped names and renumbered data_offsets, 8-byte-aligned padding,
/// then the raw tensor bytes copied verbatim (no quantization).
fn merge_shards(shards: &[Shard], src_paths: &[PathBuf], dst: &Path) -> Result<usize> {
    let mut used = HashSet::new();
    let mut merged = Map::new();
    let mut cursor = 0u64;
    let mut tensor_count = 0usize;

    for shard in shards {
        for t in &shard.tensors {
            if !used.insert(t.name.clone()) {
                bail!("mapped tensor name collision: {}", t.name);
            }
            let new_start = cursor;
            let new_end = cursor + (t.end - t.start);
            cursor = new_end;
            let mut entry = Map::new();
            entry.insert("dtype".to_string(), t.dtype.clone());
            entry.insert("shape".to_string(), t.shape.clone());
            entry.insert(
                "data_offsets".to_string(),
                Value::Array(vec![Value::from(new_start), Value::from(new_end)]),
            );
            merged.insert(t.name.clone(), Value::Object(entry));
            tensor_count += 1;
        }
    }

    let header_json = serde_json::to_string(&Value::Object(merged))?;
    let header_bytes = header_json.as_bytes();
    let header_len = header_bytes.len();
    // Safetensors requires the header (after the 8-byte length prefix) to be
    // padded with spaces to a multiple of 8.
    let pad = (8 - (header_len % 8)) % 8;

    let dst_f = std::fs::File::create(dst).with_context(|| format!("create {}", dst.display()))?;
    let mut dst_w = BufWriter::with_capacity(4 * 1024 * 1024, dst_f);
    dst_w.write_all(&(header_len as u64).to_le_bytes())?;
    dst_w.write_all(header_bytes)?;
    if pad > 0 {
        dst_w.write_all(&vec![b' '; pad])?;
    }

    for (path, shard) in src_paths.iter().zip(shards) {
        let mut src = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
        let mut chunk = vec![0u8; 4 * 1024 * 1024];
        for t in &shard.tensors {
            let mut len = t.end - t.start;
            if is_quantized_weight(&t.name, t.dtype.as_str().unwrap_or(""), &tensor_shape(&t.shape)) {
                println!("TODO quant: {} (dtype {}, shape {:?}) — copying raw for now", t.name, t.dtype.as_str().unwrap_or("?"), tensor_shape(&t.shape));
            }
            src.seek(SeekFrom::Start(shard.data_start + t.start))?;
            while len > 0 {
                let n = src.read(&mut chunk)?;
                if n == 0 {
                    bail!("{}: truncated tensor {}", path.display(), t.name);
                }
                dst_w.write_all(&chunk[..n])?;
                len -= n as u64;
            }
        }
    }
    dst_w.flush()?;
    Ok(tensor_count)
}


fn bf16_to_f32(bits: u16) -> f32 { f32::from_bits((bits as u32) << 16) }


fn quantize_tensor_q4(data: &[u8], dtype: &str, rows: usize, cols: usize, group_size: usize) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>, Vec<usize>, Vec<usize>, Vec<usize>)> {
    let mut w: Vec<u8> = Vec::with_capacity(rows * cols / 2);
    let groups = cols / group_size;
    let mut scales: Vec<u8> = Vec::with_capacity(rows * groups * 2);
    let mut biases: Vec<u8> = Vec::with_capacity(rows * groups * 2);
    for r in 0..rows {
        let row = read_f32_row(data, dtype, r, cols)?;
        let (words, sc, bi) = quantize_row_q4(&row, group_size);
        for v in words { w.extend_from_slice(&v.to_le_bytes()); }
        for v in sc { scales.extend_from_slice(&v.to_le_bytes()); }
        for v in bi { biases.extend_from_slice(&v.to_le_bytes()); }
    }
    Ok((w, scales, biases, vec![rows, cols/8], vec![rows, groups], vec![rows, groups]))
}

fn read_f32_row(data: &[u8], dtype: &str, row: usize, cols: usize) -> Result<Vec<f32>> {
    let mut out = vec![0f32; cols];
    match dtype {
        "F32" => {
            for c in 0..cols { let off=(row*cols+c)*4; out[c]=f32::from_le_bytes(data[off..off+4].try_into().unwrap()); }
        }
        "BF16" => {
            for c in 0..cols { let off=(row*cols+c)*2; let bits=u16::from_le_bytes(data[off..off+2].try_into().unwrap()); out[c]=bf16_to_f32(bits); }
        }
        "F16" => {
            for c in 0..cols { let off=(row*cols+c)*2; let bits=u16::from_le_bytes(data[off..off+2].try_into().unwrap()); // f16 to f32
                let sign = ((bits >> 15) & 1) as u32;
                let exp = ((bits >> 10) & 0x1f) as u32;
                let frac = (bits & 0x3ff) as u32;
                out[c] = if exp == 0 {
                    if frac == 0 { f32::from_bits(sign<<31) } else { let mut e=127-14; let mut f=frac; while (f&0x400)==0 { f<<=1; e-=1; } f&=0x3ff; f32::from_bits((sign<<31)|((e)<<23)|(f<<13)) }
                } else if exp == 31 {
                    f32::from_bits((sign<<31)|(0xff<<23)|(frac<<13))
                } else {
                    f32::from_bits((sign<<31)|((exp + (127-15))<<23)|(frac<<13))
                }; }
        }
        _ => bail!("unsupported dtype for quant import: {dtype}"),
    }
    Ok(out)
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut hf = None;
    let mut out = None;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--hf" => hf = args.next().map(PathBuf::from),
            "--out" => out = args.next().map(PathBuf::from),
            _ if hf.is_none() => hf = Some(PathBuf::from(a)),
            _ if out.is_none() => out = Some(PathBuf::from(a)),
            _ => {}
        }
    }
    let hf = hf.context("usage: hf2pack --hf <hf_dir> --out <pack_dir>")?;
    let out = out.context("usage: hf2pack --hf <hf_dir> --out <pack_dir>")?;
    let cfg: Value = serde_json::from_str(&std::fs::read_to_string(hf.join("config.json")).context("read config.json")?)?;
    std::fs::create_dir_all(&out)?;
    let model_id = cfg.get("model_type").and_then(|v| v.as_str()).unwrap_or("qwen4");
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

    // Write a single merged safetensors with remapped names and raw bytes.
    let dst = out.join("model.safetensors");
    let total = merge_shards(&shards, &shards_paths, &dst)?;
    println!(
        "wrote single safetensors {}: {} tensors merged from {} shard(s)",
        dst.display(),
        total,
        shards_paths.len()
    );

    std::fs::write(out.join("model_profile.json"), serde_json::to_string_pretty(&profile)? + "\n")?;
    println!("ok: wrote {}", out.join("model_profile.json").display());
    println!("note: no quantization performed; raw dtype bytes preserved");
    Ok(())
}