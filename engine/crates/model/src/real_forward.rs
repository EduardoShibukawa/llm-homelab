use crate::dequant::dequant_affine_u32;
use crate::ops::{argmax, matvec_f32, rmsnorm};
use anyhow::{Context, Result, bail};
use loader::Pack;
use std::path::Path;

pub struct RealEmbedLmHead {
    pub hidden: usize,
    pub vocab: usize,
    pub eps: f32,
    pub embed: Vec<f32>,   // [vocab, hidden]
    pub norm_w: Vec<f32>,  // [hidden]
    pub lm_head: Vec<f32>, // [vocab, hidden]
}

pub fn read_f32_tensor(pack: &Pack, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
    let (file, meta) = pack
        .tensor(name)
        .with_context(|| format!("missing tensor {name}"))?;
    let bytes = file.view_bytes(name)?;
    let n: usize = meta.shape.iter().product();
    let out: Vec<f32> = match meta.dtype {
        loader::DType::BF16 => bytes
            .chunks_exact(2)
            .map(|b| half::bf16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
            .collect(),
        loader::DType::F16 => bytes
            .chunks_exact(2)
            .map(|b| half::f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
            .collect(),
        loader::DType::F32 => bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
        _ => bail!("unsupported float dtype {:?} for {name}", meta.dtype),
    };
    if out.len() != n {
        bail!("size mismatch {name}");
    }
    Ok((out, meta.shape.clone()))
}

fn read_quantized_matrix(
    pack: &Pack,
    base: &str,
    bits_hint: u8,
    group_size_hint: usize,
) -> Result<(Vec<f32>, usize, usize)> {
    let wname = format!("{base}.weight");
    let sname = format!("{base}.scales");
    let bname = format!("{base}.biases");
    let (wf, wmeta) = pack
        .tensor(&wname)
        .with_context(|| format!("missing {wname}"))?;
    let wbytes = wf.view_bytes(&wname)?;
    let (sf, smeta) = pack
        .tensor(&sname)
        .with_context(|| format!("missing {sname}"))?;
    let sbytes = sf.view_bytes(&sname)?;
    let bbytes = if pack.tensor(&bname).is_some() {
        let (bf, _) = pack.tensor(&bname).unwrap();
        Some(bf.view_bytes(&bname)?.to_vec())
    } else {
        None
    };
    if wmeta.shape.len() != 2 {
        bail!("expected 2d weight {wname}");
    }
    let nrows = wmeta.shape[0];
    let kpacked = wmeta.shape[1];
    let scales_dtype = match smeta.dtype {
        loader::DType::BF16 => "BF16",
        loader::DType::F16 => "F16",
        loader::DType::F32 => "F32",
        _ => bail!("bad scale dtype"),
    };
    let groups = smeta.shape[1];
    let total_bits = kpacked * 32;
    // infer bits/group_size from shapes (pack truth)
    let mut bits = bits_hint;
    let mut group_size = group_size_hint;
    let mut k = groups * group_size;
    if k == 0 || (k * bits as usize) != total_bits {
        // try infer
        let mut found = false;
        for b in [8u8, 4u8, 2u8] {
            if total_bits % b as usize != 0 {
                continue;
            }
            let kk = total_bits / b as usize;
            if groups > 0 && kk % groups == 0 {
                bits = b;
                k = kk;
                group_size = kk / groups;
                found = true;
                break;
            }
        }
        if !found {
            bail!("cannot infer bits/group for {wname}: kpacked={kpacked} groups={groups}");
        }
    }
    let out = dequant_affine_u32(
        wbytes,
        sbytes,
        bbytes.as_deref(),
        nrows,
        k,
        bits,
        group_size,
        scales_dtype,
    )?;
    Ok((out, nrows, k))
}

impl RealEmbedLmHead {
    pub fn load(pack_dir: &Path) -> Result<Self> {
        let pack = Pack::open(pack_dir)?;
        let cfg: serde_json::Value =
            serde_json::from_slice(&std::fs::read(pack_dir.join("config.json"))?)?;
        let text = cfg.get("text_config").unwrap_or(&cfg);
        let hidden = text
            .get("hidden_size")
            .and_then(|v| v.as_u64())
            .context("hidden_size")? as usize;
        let vocab = text
            .get("vocab_size")
            .and_then(|v| v.as_u64())
            .context("vocab_size")? as usize;
        let eps = text
            .get("rms_norm_eps")
            .and_then(|v| v.as_f64())
            .unwrap_or(1e-6) as f32;

        // norm weight
        let (norm_w, _) = read_f32_tensor(&pack, "language_model.model.norm.weight")
            .or_else(|_| read_f32_tensor(&pack, "model.norm.weight"))?;

        // embed_tokens quantized
        let (embed, en, ek) =
            read_quantized_matrix(&pack, "language_model.model.embed_tokens", 8, 64)?;
        if en != vocab || ek != hidden {
            bail!("embed shape mismatch {en}x{ek} expected {vocab}x{hidden}");
        }
        // lm_head quantized
        let (lm_head, ln, lk) = read_quantized_matrix(&pack, "language_model.lm_head", 8, 64)?;
        if ln != vocab || lk != hidden {
            bail!("lm_head shape mismatch {ln}x{lk}");
        }

        Ok(Self {
            hidden,
            vocab,
            eps,
            embed,
            norm_w,
            lm_head,
        })
    }

    pub fn forward_one(&self, token_id: usize) -> Result<Vec<f32>> {
        if token_id >= self.vocab {
            bail!("token id out of range");
        }
        let h = self.embed[token_id * self.hidden..(token_id + 1) * self.hidden].to_vec();
        let n = rmsnorm(&h, &self.norm_w, self.eps);
        Ok(matvec_f32(&self.lm_head, &n, self.vocab, self.hidden))
    }

    pub fn greedy_next(&self, token_id: usize) -> Result<(usize, f32)> {
        let logits = self.forward_one(token_id)?;
        let idx = argmax(&logits);
        Ok((idx, logits[idx]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_safetensors(path: &std::path::Path, tensors: serde_json::Value, payload: &[u8]) {
        let header = serde_json::to_vec(&tensors).unwrap();
        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&header).unwrap();
        f.write_all(payload).unwrap();
    }

    fn f32_bytes(v: f32) -> [u8; 4] {
        v.to_le_bytes()
    }
    fn bf16_bytes(v: f32) -> [u8; 2] {
        half::bf16::from_f32(v).to_le_bytes()
    }

    #[test]
    fn real_forward_synthetic_pack() {
        let dir = std::env::temp_dir().join(format!("real-forward-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // config
        let cfg = serde_json::json!({
            "text_config": {"hidden_size": 4, "vocab_size": 3, "rms_norm_eps": 1e-6}
        });
        std::fs::write(dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();

        // norm weight: [4] f32 ones
        let mut norm_payload = Vec::new();
        for _ in 0..4 {
            norm_payload.extend_from_slice(&f32_bytes(1.0));
        }
        // embed weight: 3 rows x 4 cols, 8-bit, group=4 => 1 group, 4 bytes per row = 1 u32
        // scales/biases: 3 rows x 1 group, bf16
        // We'll encode value q such that dequant = q*scale + bias
        // row0 = [1,0,0,0], row1=[0,1,0,0], row2=[0,0,1,0] with scale=1 bias=0
        let mut embed_w = Vec::new();
        for row in [[1u8, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]] {
            let word: u32 = (row[0] as u32)
                | ((row[1] as u32) << 8)
                | ((row[2] as u32) << 16)
                | ((row[3] as u32) << 24);
            embed_w.extend_from_slice(&word.to_le_bytes());
        }
        let mut embed_scales = Vec::new();
        let mut embed_biases = Vec::new();
        for _ in 0..3 {
            embed_scales.extend_from_slice(&bf16_bytes(1.0));
            embed_biases.extend_from_slice(&bf16_bytes(0.0));
        }

        // lm_head same as embed
        let lm_w = embed_w.clone();
        let lm_scales = embed_scales.clone();
        let lm_biases = embed_biases.clone();

        // build one safetensors containing all tensors (simple)
        let mut payload = Vec::new();
        let mut offsets = std::collections::BTreeMap::new();
        let mut add = |name: &str, bytes: &[u8]| {
            let start = payload.len();
            payload.extend_from_slice(bytes);
            let end = payload.len();
            offsets.insert(name.to_string(), (start, end));
        };
        add("language_model.model.norm.weight", &norm_payload);
        add("language_model.model.embed_tokens.weight", &embed_w);
        add("language_model.model.embed_tokens.scales", &embed_scales);
        add("language_model.model.embed_tokens.biases", &embed_biases);
        add("language_model.lm_head.weight", &lm_w);
        add("language_model.lm_head.scales", &lm_scales);
        add("language_model.lm_head.biases", &lm_biases);

        let header = serde_json::json!({
            "language_model.model.norm.weight": {"dtype":"F32","shape":[4],"data_offsets":offsets["language_model.model.norm.weight"]},
            "language_model.model.embed_tokens.weight": {"dtype":"U32","shape":[3,1],"data_offsets":offsets["language_model.model.embed_tokens.weight"]},
            "language_model.model.embed_tokens.scales": {"dtype":"BF16","shape":[3,1],"data_offsets":offsets["language_model.model.embed_tokens.scales"]},
            "language_model.model.embed_tokens.biases": {"dtype":"BF16","shape":[3,1],"data_offsets":offsets["language_model.model.embed_tokens.biases"]},
            "language_model.lm_head.weight": {"dtype":"U32","shape":[3,1],"data_offsets":offsets["language_model.lm_head.weight"]},
            "language_model.lm_head.scales": {"dtype":"BF16","shape":[3,1],"data_offsets":offsets["language_model.lm_head.scales"]},
            "language_model.lm_head.biases": {"dtype":"BF16","shape":[3,1],"data_offsets":offsets["language_model.lm_head.biases"]},
        });
        write_safetensors(&dir.join("model.safetensors"), header, &payload);
        // index
        let index = serde_json::json!({"weight_map": {
            "language_model.model.norm.weight": "model.safetensors",
            "language_model.model.embed_tokens.weight": "model.safetensors",
            "language_model.model.embed_tokens.scales": "model.safetensors",
            "language_model.model.embed_tokens.biases": "model.safetensors",
            "language_model.lm_head.weight": "model.safetensors",
            "language_model.lm_head.scales": "model.safetensors",
            "language_model.lm_head.biases": "model.safetensors"
        }});
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::to_vec(&index).unwrap(),
        )
        .unwrap();

        let m = RealEmbedLmHead::load(&dir).unwrap();
        let logits = m.forward_one(0).unwrap();
        assert_eq!(logits.len(), 3);
        // token 0 embedding [1,0,0,0] after norm stays directional; lm_head row0 matches
        let (next, _) = m.greedy_next(0).unwrap();
        assert_eq!(next, 0);
        let (next2, _) = m.greedy_next(2).unwrap();
        assert_eq!(next2, 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[ignore = "requires the real model pack"]
    fn real_pack_read_hc_norm_tensor() {
        let home = std::env::var("HOME").unwrap();
        let pack_dir = std::path::PathBuf::from(format!(
            "{home}/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed"
        ));
        if !pack_dir.exists() {
            eprintln!("skip pack missing");
            return;
        }
        let pack = loader::Pack::open(&pack_dir).unwrap();
        let (norm, shape) = super::read_f32_tensor(
            &pack,
            "language_model.model.hyper_connection_mixer.hc_norm.weight",
        )
        .unwrap();
        eprintln!(
            "hc_norm shape={:?} len={} first5={:?}",
            shape,
            norm.len(),
            &norm[..5.min(norm.len())]
        );
        assert_eq!(shape, vec![8192]);
        assert_eq!(norm.len(), 8192);
        // sanity: values finite
        assert!(norm.iter().all(|v| v.is_finite()));
    }

    #[test]
    #[ignore = "requires the real model pack"]
    fn real_pack_hc_mixer_top_smoke() {
        let home = std::env::var("HOME").unwrap();
        let pack_dir = std::path::PathBuf::from(format!(
            "{home}/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed"
        ));
        if !pack_dir.exists() {
            eprintln!("skip pack missing");
            return;
        }
        let pack = loader::Pack::open(&pack_dir).unwrap();
        let (norm_w, _) = super::read_f32_tensor(
            &pack,
            "language_model.model.hyper_connection_mixer.hc_norm.weight",
        )
        .unwrap();
        let (down_w, down_s) = super::read_f32_tensor(
            &pack,
            "language_model.model.hyper_connection_mixer.input_mix_weight_down.weight",
        )
        .unwrap();
        let (up_w, up_s) = super::read_f32_tensor(
            &pack,
            "language_model.model.hyper_connection_mixer.input_mix_weight_up.weight",
        )
        .unwrap();
        eprintln!("down={:?} up={:?}", down_s, up_s);
        assert_eq!(norm_w.len(), 8192);
        assert_eq!(down_s, vec![256, 8192]);
        assert_eq!(up_s, vec![8192, 256]);
        // synthetic hyper_input: 4 streams of 2048 ones
        let hyper = vec![0.01f32; 8192];
        let mixed = crate::hc::gated_residual_mix_no_combine(
            &hyper, &norm_w, &down_w, &up_w, 4, 2048, 256, 1e-6,
        )
        .unwrap();
        eprintln!("mixed len={} first5={:?}", mixed.len(), &mixed[..5]);
        assert_eq!(mixed.len(), 2048);
        assert!(mixed.iter().all(|v| v.is_finite()));
    }

    #[test]
    #[ignore = "requires the real model pack"]
    fn real_pack_plumbing_top_mixer() {
        let home = std::env::var("HOME").unwrap();
        let pack_dir = std::path::PathBuf::from(format!(
            "{home}/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed"
        ));
        if !pack_dir.exists() {
            eprintln!("skip pack missing");
            return;
        }
        let (logits, best) = super::forward_plumbing_with_top_mixer(&pack_dir, 9419).unwrap();
        eprintln!(
            "vocab={} best={} logit={}",
            logits.len(),
            best,
            logits[best]
        );
        // show top5
        let mut idx: Vec<usize> = (0..logits.len()).collect();
        idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());
        eprintln!("top5={:?}", &idx[..5]);
        assert_eq!(logits.len(), 248320);
    }

    #[test]
    #[ignore = "requires the real model pack"]
    fn real_pack_embed_norm_lmhead_lowmem() {
        let home = std::env::var("HOME").unwrap();
        let pack = std::path::PathBuf::from(format!(
            "{home}/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed"
        ));
        if !pack.exists() {
            eprintln!("skip pack missing");
            return;
        }
        // token 0 as a smoke input
        let (logits, best) = super::forward_one_lowmem(&pack, 0).unwrap();
        eprintln!(
            "vocab={} best={} logit={}",
            logits.len(),
            best,
            logits[best]
        );
        assert_eq!(logits.len(), 248320);
    }
}

pub struct RealEmbedLmHeadStreaming<'a> {
    pub hidden: usize,
    pub vocab: usize,
    pub eps: f32,
    pub norm_w: Vec<f32>,
    pub embed_wbytes: &'a [u8],
    pub embed_sbytes: &'a [u8],
    pub embed_bbytes: Option<&'a [u8]>,
    pub embed_groups: usize,
    pub embed_bits: u8,
    pub lm_wbytes: &'a [u8],
    pub lm_sbytes: &'a [u8],
    pub lm_bbytes: Option<&'a [u8]>,
    pub lm_groups: usize,
    pub lm_bits: u8,
    pub scales_dtype: &'static str,
}

impl<'a> RealEmbedLmHeadStreaming<'a> {
    pub fn embed_row(&self, token_id: usize) -> anyhow::Result<Vec<f32>> {
        let k = self.hidden;
        let vals_per_u32 = (32 / self.embed_bits as usize);
        let row_packed = k / vals_per_u32;
        let base = token_id * row_packed * 4;
        let mut out = vec![0.0f32; k];
        let mask: u32 = (1u32 << self.embed_bits) - 1;
        for col_pack in 0..row_packed {
            let p_off = base + col_pack * 4;
            let word = u32::from_le_bytes([
                self.embed_wbytes[p_off],
                self.embed_wbytes[p_off + 1],
                self.embed_wbytes[p_off + 2],
                self.embed_wbytes[p_off + 3],
            ]);
            for j in 0..vals_per_u32 {
                let col = col_pack * vals_per_u32 + j;
                let q = ((word >> (j * self.embed_bits as usize)) & mask) as f32;
                let g = col / (k / self.embed_groups);
                let si = token_id * self.embed_groups + g;
                let off = si * 2;
                let scale = half::bf16::from_bits(u16::from_le_bytes([
                    self.embed_sbytes[off],
                    self.embed_sbytes[off + 1],
                ]))
                .to_f32();
                let bias = if let Some(b) = self.embed_bbytes {
                    half::bf16::from_bits(u16::from_le_bytes([b[off], b[off + 1]])).to_f32()
                } else {
                    0.0
                };
                out[col] = q * scale + bias;
            }
        }
        Ok(out)
    }
}

pub fn forward_one_lowmem(pack_dir: &Path, token_id: usize) -> Result<(Vec<f32>, usize)> {
    let pack = Pack::open(pack_dir)?;
    let cfg: serde_json::Value =
        serde_json::from_slice(&std::fs::read(pack_dir.join("config.json"))?)?;
    let text = cfg.get("text_config").unwrap_or(&cfg);
    let hidden = text
        .get("hidden_size")
        .and_then(|v| v.as_u64())
        .context("hidden_size")? as usize;
    let vocab = text
        .get("vocab_size")
        .and_then(|v| v.as_u64())
        .context("vocab_size")? as usize;
    let eps = text
        .get("rms_norm_eps")
        .and_then(|v| v.as_f64())
        .unwrap_or(1e-6) as f32;

    let (norm_w, _) = read_f32_tensor(&pack, "language_model.model.norm.weight")
        .or_else(|_| read_f32_tensor(&pack, "model.norm.weight"))
        .unwrap_or_else(|_| (vec![1.0f32; hidden], vec![hidden]));

    // embed row
    let (wf, wmeta) = pack
        .tensor("language_model.model.embed_tokens.weight")
        .context("embed weight")?;
    let wbytes = wf.view_bytes("language_model.model.embed_tokens.weight")?;
    let (sf, smeta) = pack
        .tensor("language_model.model.embed_tokens.scales")
        .context("embed scales")?;
    let sbytes = sf.view_bytes("language_model.model.embed_tokens.scales")?;
    let bbytes = pack
        .tensor("language_model.model.embed_tokens.biases")
        .map(|(bf, _)| {
            bf.view_bytes("language_model.model.embed_tokens.biases")
                .unwrap()
                .to_vec()
        });
    let groups = smeta.shape[1];
    let total_bits = wmeta.shape[1] * 32;
    let k = hidden;
    let bits = (total_bits / k) as u8;
    let group_size = k / groups;
    // dequant one row
    let vals_per_u32 = (32 / bits as usize);
    let row_packed = k / vals_per_u32;
    let base = token_id * row_packed * 4;
    let mask: u32 = (1u32 << bits) - 1;
    let mut h = vec![0.0f32; k];
    for col_pack in 0..row_packed {
        let p_off = base + col_pack * 4;
        let word = u32::from_le_bytes([
            wbytes[p_off],
            wbytes[p_off + 1],
            wbytes[p_off + 2],
            wbytes[p_off + 3],
        ]);
        for j in 0..vals_per_u32 {
            let col = col_pack * vals_per_u32 + j;
            let q = ((word >> (j * bits as usize)) & mask) as f32;
            let g = col / group_size;
            let si = token_id * groups + g;
            let off = si * 2;
            let scale =
                half::bf16::from_bits(u16::from_le_bytes([sbytes[off], sbytes[off + 1]])).to_f32();
            let bias = bbytes
                .as_ref()
                .map(|b| half::bf16::from_bits(u16::from_le_bytes([b[off], b[off + 1]])).to_f32())
                .unwrap_or(0.0);
            h[col] = q * scale + bias;
        }
    }
    let n = rmsnorm(&h, &norm_w, eps);

    // lm_head on-the-fly matvec
    let (lwf, lwmeta) = pack
        .tensor("language_model.lm_head.weight")
        .context("lm_head weight")?;
    let lwbytes = lwf.view_bytes("language_model.lm_head.weight")?;
    let (lsf, lsmeta) = pack
        .tensor("language_model.lm_head.scales")
        .context("lm_head scales")?;
    let lsbytes = lsf.view_bytes("language_model.lm_head.scales")?;
    let lbbytes = pack.tensor("language_model.lm_head.biases").map(|(bf, _)| {
        bf.view_bytes("language_model.lm_head.biases")
            .unwrap()
            .to_vec()
    });
    let lgroups = lsmeta.shape[1];
    let ltotal_bits = lwmeta.shape[1] * 32;
    let lbits = (ltotal_bits / k) as u8;
    let lgroup_size = k / lgroups;
    let mut logits = vec![0.0f32; vocab];
    for row in 0..vocab {
        logits[row] = crate::dequant::dot_row_quantized_u32(
            lwbytes,
            lsbytes,
            lbbytes.as_deref(),
            vocab,
            k,
            lbits,
            lgroup_size,
            "BF16",
            row,
            &n,
        )?;
    }
    let best = argmax(&logits);
    Ok((logits, best))
}

pub fn read_bf16_f32_matrix(pack: &loader::Pack, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
    read_f32_tensor(pack, name)
}

/// Plumbing forward: embed -> 4-stream identity (no transformer blocks) -> real top HC mixer -> lm_head.
/// NOT parity-correct (missing all 40 layers). Useful to validate end-to-end tensor plumbing.
pub fn forward_plumbing_with_top_mixer(
    pack_dir: &Path,
    token_id: usize,
) -> Result<(Vec<f32>, usize)> {
    let pack = Pack::open(pack_dir)?;
    let cfg: serde_json::Value =
        serde_json::from_slice(&std::fs::read(pack_dir.join("config.json"))?)?;
    let text = cfg.get("text_config").unwrap_or(&cfg);
    let hidden = text
        .get("hidden_size")
        .and_then(|v| v.as_u64())
        .context("hidden_size")? as usize;
    let vocab = text
        .get("vocab_size")
        .and_then(|v| v.as_u64())
        .context("vocab_size")? as usize;
    let eps = text
        .get("rms_norm_eps")
        .and_then(|v| v.as_f64())
        .unwrap_or(1e-6) as f32;
    let hc_count = text.get("hc_count").and_then(|v| v.as_u64()).unwrap_or(4) as usize;
    let hc_lowrank = text
        .get("hc_lowrank")
        .and_then(|v| v.as_u64())
        .unwrap_or(256) as usize;

    // embed row (lowmem)
    let (wf, wmeta) = pack
        .tensor("language_model.model.embed_tokens.weight")
        .context("embed weight")?;
    let wbytes = wf.view_bytes("language_model.model.embed_tokens.weight")?;
    let (sf, smeta) = pack
        .tensor("language_model.model.embed_tokens.scales")
        .context("embed scales")?;
    let sbytes = sf.view_bytes("language_model.model.embed_tokens.scales")?;
    let bbytes = pack
        .tensor("language_model.model.embed_tokens.biases")
        .map(|(bf, _)| {
            bf.view_bytes("language_model.model.embed_tokens.biases")
                .unwrap()
                .to_vec()
        });
    let groups = smeta.shape[1];
    let total_bits = wmeta.shape[1] * 32;
    let k = hidden;
    let bits = (total_bits / k) as u8;
    let group_size = k / groups;
    let vals_per_u32 = 32 / bits as usize;
    let row_packed = k / vals_per_u32;
    let base = token_id * row_packed * 4;
    let mask: u32 = (1u32 << bits) - 1;
    let mut h = vec![0.0f32; k];
    for col_pack in 0..row_packed {
        let p_off = base + col_pack * 4;
        let word = u32::from_le_bytes([
            wbytes[p_off],
            wbytes[p_off + 1],
            wbytes[p_off + 2],
            wbytes[p_off + 3],
        ]);
        for j in 0..vals_per_u32 {
            let col = col_pack * vals_per_u32 + j;
            let q = ((word >> (j * bits as usize)) & mask) as f32;
            let g = col / group_size;
            let si = token_id * groups + g;
            let off = si * 2;
            let scale =
                half::bf16::from_bits(u16::from_le_bytes([sbytes[off], sbytes[off + 1]])).to_f32();
            let bias = bbytes
                .as_ref()
                .map(|b| half::bf16::from_bits(u16::from_le_bytes([b[off], b[off + 1]])).to_f32())
                .unwrap_or(0.0);
            h[col] = q * scale + bias;
        }
    }

    // init HC streams as 4 copies? or zeros + first stream = h. Reference does tile.
    let mut hyper = vec![0.0f32; hidden * hc_count];
    for s in 0..hc_count {
        hyper[s * hidden..(s + 1) * hidden].copy_from_slice(&h);
    }

    // 40 layers identity (placeholder) - no-op

    // top mixer
    let (norm_w, _) = read_f32_tensor(
        &pack,
        "language_model.model.hyper_connection_mixer.hc_norm.weight",
    )?;
    let (down_w, _) = read_f32_tensor(
        &pack,
        "language_model.model.hyper_connection_mixer.input_mix_weight_down.weight",
    )?;
    let (up_w, _) = read_f32_tensor(
        &pack,
        "language_model.model.hyper_connection_mixer.input_mix_weight_up.weight",
    )?;
    let mixed = crate::hc::gated_residual_mix_no_combine(
        &hyper, &norm_w, &down_w, &up_w, hc_count, hidden, hc_lowrank, eps,
    )?;

    // lm_head
    let (lwf, lwmeta) = pack
        .tensor("language_model.lm_head.weight")
        .context("lm_head weight")?;
    let lwbytes = lwf.view_bytes("language_model.lm_head.weight")?;
    let (lsf, lsmeta) = pack
        .tensor("language_model.lm_head.scales")
        .context("lm_head scales")?;
    let lsbytes = lsf.view_bytes("language_model.lm_head.scales")?;
    let lbbytes = pack.tensor("language_model.lm_head.biases").map(|(bf, _)| {
        bf.view_bytes("language_model.lm_head.biases")
            .unwrap()
            .to_vec()
    });
    let lgroups = lsmeta.shape[1];
    let ltotal_bits = lwmeta.shape[1] * 32;
    let lbits = (ltotal_bits / k) as u8;
    let lgroup_size = k / lgroups;
    let mut logits = vec![0.0f32; vocab];
    for row in 0..vocab {
        logits[row] = crate::dequant::dot_row_quantized_u32(
            lwbytes,
            lsbytes,
            lbbytes.as_deref(),
            vocab,
            k,
            lbits,
            lgroup_size,
            "BF16",
            row,
            &mixed,
        )?;
    }
    let best = argmax(&logits);
    Ok((logits, best))
}

/// Quantized linear: y = x @ W^T using on-the-fly dequant (u32 affine).
pub fn linear_quantized(
    pack: &Pack,
    base: &str,
    x: &[f32],
    out_dim: usize,
    in_dim: usize,
    bits: u8,
    group_size: usize,
) -> Result<Vec<f32>> {
    let wname = format!("{base}.weight");
    let sname = format!("{base}.scales");
    let bname = format!("{base}.biases");
    let (wf, _) = pack
        .tensor(&wname)
        .with_context(|| format!("missing {wname}"))?;
    let wbytes = wf.view_bytes(&wname)?;
    let (sf, smeta) = pack
        .tensor(&sname)
        .with_context(|| format!("missing {sname}"))?;
    let sbytes = sf.view_bytes(&sname)?;
    let bbytes = if pack.tensor(&bname).is_some() {
        let (bf, _) = pack.tensor(&bname).unwrap();
        Some(bf.view_bytes(&bname)?.to_vec())
    } else {
        None
    };
    let groups = smeta.shape[1];
    let scales_dtype = match smeta.dtype {
        loader::DType::BF16 => "BF16",
        loader::DType::F16 => "F16",
        loader::DType::F32 => "F32",
        _ => bail!("bad scale dtype"),
    };
    let mut y = vec![0.0f32; out_dim];
    for row in 0..out_dim {
        y[row] = crate::dequant::dot_row_quantized_u32(
            wbytes,
            sbytes,
            bbytes.as_deref(),
            out_dim,
            in_dim,
            bits,
            group_size,
            scales_dtype,
            row,
            x,
        )?;
    }
    Ok(y)
}
