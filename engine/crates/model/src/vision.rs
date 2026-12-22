//! Qwen4-VL / Qwen3.5-MoE-VL vision encoder and image preprocessor.
//!
//! Matches `transformers.models.qwen3_5_moe.Qwen3_5MoeVisionModel`:
//! - Conv3d patch embed (`temporal_patch_size=2`, duplicated for still images).
//! - Bilinear `pos_embed` interpolation (`align_corners=true`).
//! - 2D axial RoPE over full `head_dim` (`rope_theta=10000.0`, H/W split).
//! - Full self-attention per image + GELU-tanh MLP blocks.
//! - Spatial `merge_size x merge_size` patch merger with exact GELU.
//!
//! Performance:
//! - Caches mmap'd safetensors shards via `loader::SafeTensorsFile` (avoids
//!   re-parsing shard headers for every tensor).
//! - Uses Apple `Accelerate` `cblas_sgemm` on macOS (zero extra deps) and
//!   `rayon`-parallelized matmul/attention fallback elsewhere.
//! - Decodes PNG/JPEG/WebP/GIF/BMP/TIFF/HEIC via macOS `ImageIO`/`CoreGraphics`.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use loader::SafeTensorsFile;
use rayon::prelude::*;

pub const DEFAULT_VISION_ROPE_THETA: f32 = 10_000.0;
pub const DEFAULT_SHORTEST_EDGE: usize = 65_536;
pub const DEFAULT_LONGEST_EDGE: usize = 16_777_216;
pub const DEFAULT_IMAGE_MEAN: [f32; 3] = [0.5, 0.5, 0.5];
pub const DEFAULT_IMAGE_STD: [f32; 3] = [0.5, 0.5, 0.5];

#[derive(Debug, Clone)]
pub struct VisionConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub depth: usize,
    pub num_heads: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub in_channels: usize,
    pub spatial_merge_size: usize,
    pub out_hidden_size: usize,
    pub num_position_embeddings: usize,
    pub rope_theta: f32,
}

impl VisionConfig {
    pub fn from_json(v: &serde_json::Value) -> Result<Self> {
        let g = |k: &str| {
            v.get(k)
                .and_then(|x| x.as_u64())
                .with_context(|| format!("missing vision_config.{k}"))
        };
        let rope_theta = v
            .get("rope_parameters")
            .and_then(|rp| rp.get("rope_theta"))
            .and_then(|x| x.as_f64())
            .map(|x| x as f32)
            .unwrap_or(DEFAULT_VISION_ROPE_THETA);
        Ok(Self {
            hidden_size: g("hidden_size")? as usize,
            intermediate_size: g("intermediate_size")? as usize,
            depth: g("depth")? as usize,
            num_heads: g("num_heads")? as usize,
            patch_size: g("patch_size")? as usize,
            temporal_patch_size: g("temporal_patch_size")? as usize,
            in_channels: g("in_channels")? as usize,
            spatial_merge_size: g("spatial_merge_size")? as usize,
            out_hidden_size: g("out_hidden_size")? as usize,
            num_position_embeddings: g("num_position_embeddings")? as usize,
            rope_theta,
        })
    }

    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_heads
    }

    pub fn factor(&self) -> usize {
        self.patch_size * self.spatial_merge_size
    }
}

#[derive(Debug, Clone)]
pub struct PreprocessedImage {
    /// Normalized RGB float32 pixels in `[H, W, 3]` order (`(p/255 - mean)/std`).
    pub rgb: Vec<f32>,
    pub height: usize,
    pub width: usize,
    /// Patch grid height (`height / patch_size`).
    pub grid_h: usize,
    /// Patch grid width (`width / patch_size`).
    pub grid_w: usize,
    /// Number of merged visual tokens emitted to the LLM.
    pub merged_tokens: usize,
}

#[derive(Debug, Clone)]
pub struct VisionEncoded {
    /// Flattened `[merged_tokens, out_hidden_size]` embeddings.
    pub embeds: Vec<f32>,
    pub grid_h: usize,
    pub grid_w: usize,
    pub merged_tokens: usize,
}

pub struct VisionEncoder {
    pub cfg: VisionConfig,
    pub patch_embed_weight: Vec<f32>, // [hidden, in_c*t*p*p]
    pub patch_embed_bias: Vec<f32>,
    pub pos_embed: Vec<f32>, // [num_pos, hidden]
    pub blocks: Vec<VisionBlock>,
    pub merger_norm_w: Vec<f32>,
    pub merger_norm_b: Vec<f32>,
    pub merger_fc1_w: Vec<f32>,
    pub merger_fc1_b: Vec<f32>,
    pub merger_fc2_w: Vec<f32>,
    pub merger_fc2_b: Vec<f32>,
}

pub struct VisionBlock {
    pub norm1_w: Vec<f32>,
    pub norm1_b: Vec<f32>,
    pub norm2_w: Vec<f32>,
    pub norm2_b: Vec<f32>,
    pub qkv_w: Vec<f32>,
    pub qkv_b: Vec<f32>,
    pub proj_w: Vec<f32>,
    pub proj_b: Vec<f32>,
    pub fc1_w: Vec<f32>,
    pub fc1_b: Vec<f32>,
    pub fc2_w: Vec<f32>,
    pub fc2_b: Vec<f32>,
}

/// Cached mmap-based loader for HF vision shards.
struct HfShardCache {
    dir: std::path::PathBuf,
    weight_map: Option<HashMap<String, String>>,
    shards: HashMap<String, SafeTensorsFile>,
}

impl HfShardCache {
    fn open(hf_dir: &Path) -> Result<Self> {
        let idx_path = hf_dir.join("model.safetensors.index.json");
        let weight_map = if idx_path.exists() {
            let idx: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(&idx_path)?)?;
            let wm = idx
                .get("weight_map")
                .and_then(|v| v.as_object())
                .context("weight_map missing in model.safetensors.index.json")?;
            let mut map = HashMap::with_capacity(wm.len());
            for (k, v) in wm {
                if let Some(s) = v.as_str() {
                    map.insert(k.clone(), s.to_string());
                }
            }
            Some(map)
        } else {
            None
        };
        Ok(Self {
            dir: hf_dir.to_path_buf(),
            weight_map,
            shards: HashMap::new(),
        })
    }

    fn load_f32(&mut self, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        let shard_name = match &self.weight_map {
            Some(wm) => wm
                .get(name)
                .with_context(|| format!("tensor {name} not in index"))?
                .clone(),
            None => "model.safetensors".to_string(),
        };
        if !self.shards.contains_key(&shard_name) {
            let path = self.dir.join(&shard_name);
            let file = SafeTensorsFile::open(&path)
                .with_context(|| format!("mmap HF shard {}", path.display()))?;
            self.shards.insert(shard_name.clone(), file);
        }
        let file = self
            .shards
            .get(&shard_name)
            .expect("shard inserted just above");
        let meta = file
            .tensor(name)
            .with_context(|| format!("tensor {name} not found in {shard_name}"))?;
        let bytes = file.view_bytes(name)?;
        let vals = f32_from_bytes(bytes, meta.dtype)?;
        Ok((vals, meta.shape.clone()))
    }
}

fn f32_from_bytes(bytes: &[u8], dtype: loader::DType) -> Result<Vec<f32>> {
    match dtype {
        loader::DType::BF16 => Ok(bytes
            .chunks_exact(2)
            .map(|c| {
                let bits = u16::from_le_bytes([c[0], c[1]]) as u32;
                f32::from_bits(bits << 16)
            })
            .collect()),
        loader::DType::F32 => Ok(bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        loader::DType::F16 => Ok(bytes
            .chunks_exact(2)
            .map(|c| half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect()),
        other => bail!("unsupported vision tensor dtype {other:?}"),
    }
}

#[cfg(target_os = "macos")]
#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn cblas_sgemm(
        order: i32,
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
}

/// CBLAS enum values shared by `linear` and `attn` (Apple Accelerate).
#[cfg(target_os = "macos")]
const CBLAS_ROW_MAJOR: i32 = 101;
#[cfg(target_os = "macos")]
const CBLAS_NO_TRANS: i32 = 111;
#[cfg(target_os = "macos")]
const CBLAS_TRANS: i32 = 112;

/// Dense matmul `out = x @ w^T + b` where `x` is `[m, k]` and `w` is `[n, k]`.
fn linear(x: &[f32], w: &[f32], b: Option<&[f32]>, in_dim: usize, out_dim: usize) -> Vec<f32> {
    let m = x.len() / in_dim;
    let mut out = vec![0.0f32; m * out_dim];

    #[cfg(target_os = "macos")]
    {
        if m > 0 && out_dim > 0 && in_dim > 0 {
            // SAFETY: slices have exact lengths m*in_dim, out_dim*in_dim, m*out_dim.
            unsafe {
                cblas_sgemm(
                    CBLAS_ROW_MAJOR,
                    CBLAS_NO_TRANS,
                    CBLAS_TRANS,
                    m as i32,
                    out_dim as i32,
                    in_dim as i32,
                    1.0,
                    x.as_ptr(),
                    in_dim as i32,
                    w.as_ptr(),
                    in_dim as i32,
                    0.0,
                    out.as_mut_ptr(),
                    out_dim as i32,
                );
            }
            if let Some(bias) = b {
                out.par_chunks_mut(out_dim).for_each(|row| {
                    for (dst, &bv) in row.iter_mut().zip(bias.iter()) {
                        *dst += bv;
                    }
                });
            }
            return out;
        }
    }

    #[cfg(not(target_os = "macos"))]
    {
        out.par_chunks_mut(out_dim)
            .enumerate()
            .for_each(|(i, row)| {
                let xrow = &x[i * in_dim..(i + 1) * in_dim];
                for (o, dst) in row.iter_mut().enumerate() {
                    let wrow = &w[o * in_dim..(o + 1) * in_dim];
                    let mut acc = b.map_or(0.0, |bb| bb[o]);
                    for k in 0..in_dim {
                        acc += wrow[k] * xrow[k];
                    }
                    *dst = acc;
                }
            });
        out
    }

    #[cfg(target_os = "macos")]
    out
}

fn layernorm(x: &[f32], w: &[f32], b: &[f32], dim: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    out.par_chunks_mut(dim)
        .zip(x.par_chunks(dim))
        .for_each(|(dst, row)| {
            let mean = row.iter().sum::<f32>() / dim as f32;
            let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / dim as f32;
            let inv = 1.0 / (var + eps).sqrt();
            for j in 0..dim {
                dst[j] = (row[j] - mean) * inv * w[j] + b[j];
            }
        });
    out
}

/// `gelu_pytorch_tanh` used by `Qwen3_5MoeVisionMLP`.
fn gelu_tanh(x: &mut [f32]) {
    let c = (2.0f32 / std::f32::consts::PI).sqrt();
    x.par_iter_mut().for_each(|v| {
        let z = *v;
        *v = 0.5 * z * (1.0 + (c * (z + 0.044_715 * z * z * z)).tanh());
    });
}

/// Exact erf-based GELU used by `Qwen3_5MoeVisionPatchMerger`.
fn gelu_exact(x: &mut [f32]) {
    let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
    x.par_iter_mut().for_each(|v| {
        let z = *v;
        *v = 0.5 * z * (1.0 + erff_approx(z * inv_sqrt2));
    });
}

/// Abramowitz & Stegun 7.1.26 approximation (max error ~1.5e-7).
#[inline]
fn erff_approx(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let poly = (((((1.061_405_4 * t - 1.453_152) * t) + 1.421_413_7) * t - 0.284_496_74) * t
        + 0.254_829_6)
        * t;
    sign * (1.0 - poly * (-ax * ax).exp())
}

/// Precompute 2D axial RoPE `(cos, sin)` tables of shape `[gh*gw, head_dim]`.
///
/// Matches `Qwen3_5MoeVisionRotaryEmbedding`:
/// `spatial_dim = head_dim / 2`, `inv_freq[k] = 1 / theta^(2k / spatial_dim)`,
/// recomposed as `[freq_h, freq_w, freq_h, freq_w]`.
fn compute_axial_rope_2d(
    gh: usize,
    gw: usize,
    head_dim: usize,
    rope_theta: f32,
) -> (Vec<f32>, Vec<f32>) {
    let spatial_dim = head_dim / 2;
    let half_s = spatial_dim / 2;
    let inv_freq: Vec<f32> = (0..half_s)
        .map(|k| 1.0 / rope_theta.powf((2 * k) as f32 / spatial_dim as f32))
        .collect();
    let n = gh * gw;
    let mut cos = vec![0.0f32; n * head_dim];
    let mut sin = vec![0.0f32; n * head_dim];
    for r in 0..gh {
        for c in 0..gw {
            let base = (r * gw + c) * head_dim;
            let rf = r as f32;
            let cf = c as f32;
            for k in 0..half_s {
                let ah = rf * inv_freq[k];
                let aw = cf * inv_freq[k];
                let (sh, ch) = ah.sin_cos();
                let (sw, cw) = aw.sin_cos();
                // First half: [freq_h, freq_w]; second half duplicates it.
                cos[base + k] = ch;
                cos[base + half_s + k] = cw;
                cos[base + spatial_dim + k] = ch;
                cos[base + spatial_dim + half_s + k] = cw;
                sin[base + k] = sh;
                sin[base + half_s + k] = sw;
                sin[base + spatial_dim + k] = sh;
                sin[base + spatial_dim + half_s + k] = sw;
            }
        }
    }
    (cos, sin)
}

/// Apply `x * cos + rotate_half(x) * sin` in place to a single head vector.
#[inline]
fn apply_rope_vec(x: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = x.len() / 2;
    for d in 0..half {
        let x1 = x[d];
        let x2 = x[d + half];
        let c1 = cos[d];
        let s1 = sin[d];
        let c2 = cos[d + half];
        let s2 = sin[d + half];
        x[d] = x1 * c1 - x2 * s1;
        x[d + half] = x2 * c2 + x1 * s2;
    }
}

impl VisionEncoder {
    pub fn load(hf_dir: &Path, cfg: &VisionConfig) -> Result<Self> {
        let mut cache = HfShardCache::open(hf_dir)?;
        let (patch_embed_weight, _) = cache.load_f32("model.visual.patch_embed.proj.weight")?;
        let (patch_embed_bias, _) = cache.load_f32("model.visual.patch_embed.proj.bias")?;
        let (pos_embed, _) = cache.load_f32("model.visual.pos_embed.weight")?;
        let mut blocks = Vec::with_capacity(cfg.depth);
        for i in 0..cfg.depth {
            let p = format!("model.visual.blocks.{i}");
            let (norm1_w, _) = cache.load_f32(&format!("{p}.norm1.weight"))?;
            let (norm1_b, _) = cache.load_f32(&format!("{p}.norm1.bias"))?;
            let (norm2_w, _) = cache.load_f32(&format!("{p}.norm2.weight"))?;
            let (norm2_b, _) = cache.load_f32(&format!("{p}.norm2.bias"))?;
            let (qkv_w, _) = cache.load_f32(&format!("{p}.attn.qkv.weight"))?;
            let (qkv_b, _) = cache.load_f32(&format!("{p}.attn.qkv.bias"))?;
            let (proj_w, _) = cache.load_f32(&format!("{p}.attn.proj.weight"))?;
            let (proj_b, _) = cache.load_f32(&format!("{p}.attn.proj.bias"))?;
            let (fc1_w, _) = cache.load_f32(&format!("{p}.mlp.linear_fc1.weight"))?;
            let (fc1_b, _) = cache.load_f32(&format!("{p}.mlp.linear_fc1.bias"))?;
            let (fc2_w, _) = cache.load_f32(&format!("{p}.mlp.linear_fc2.weight"))?;
            let (fc2_b, _) = cache.load_f32(&format!("{p}.mlp.linear_fc2.bias"))?;
            blocks.push(VisionBlock {
                norm1_w,
                norm1_b,
                norm2_w,
                norm2_b,
                qkv_w,
                qkv_b,
                proj_w,
                proj_b,
                fc1_w,
                fc1_b,
                fc2_w,
                fc2_b,
            });
        }
        let (merger_norm_w, _) = cache.load_f32("model.visual.merger.norm.weight")?;
        let (merger_norm_b, _) = cache.load_f32("model.visual.merger.norm.bias")?;
        let (merger_fc1_w, _) = cache.load_f32("model.visual.merger.linear_fc1.weight")?;
        let (merger_fc1_b, _) = cache.load_f32("model.visual.merger.linear_fc1.bias")?;
        let (merger_fc2_w, _) = cache.load_f32("model.visual.merger.linear_fc2.weight")?;
        let (merger_fc2_b, _) = cache.load_f32("model.visual.merger.linear_fc2.bias")?;
        Ok(Self {
            cfg: cfg.clone(),
            patch_embed_weight,
            patch_embed_bias,
            pos_embed,
            blocks,
            merger_norm_w,
            merger_norm_b,
            merger_fc1_w,
            merger_fc1_b,
            merger_fc2_w,
            merger_fc2_b,
        })
    }

    /// Encode a preprocessed image, returning embeddings and grid metadata.
    pub fn encode_preprocessed(&self, img: &PreprocessedImage) -> Result<VisionEncoded> {
        let embeds = self.encode_image_rgb(&img.rgb, img.height, img.width)?;
        let merged_tokens = embeds.len() / self.cfg.out_hidden_size;
        ensure!(
            merged_tokens == img.merged_tokens,
            "encoded vision token count {merged_tokens} != expected {}",
            img.merged_tokens
        );
        Ok(VisionEncoded {
            embeds,
            grid_h: img.grid_h,
            grid_w: img.grid_w,
            merged_tokens,
        })
    }

    /// Forward a single image given as normalized RGB float32 `[H, W, 3]`.
    /// Returns flattened embeddings `[n_merged_tokens, out_hidden_size]`.
    pub fn encode_image_rgb(&self, rgb: &[f32], h: usize, w: usize) -> Result<Vec<f32>> {
        let head_dim = self.cfg.head_dim();
        ensure!(
            head_dim.is_multiple_of(4),
            "vision head_dim ({head_dim}) must be divisible by 4 for 2D axial RoPE"
        );
        let (patches, gh, gw) = self.patchify(rgb, h, w)?;
        let n = gh * gw;
        let pos = self.interpolate_pos_embed(gh, gw)?;
        let (rope_cos, rope_sin) = compute_axial_rope_2d(gh, gw, head_dim, self.cfg.rope_theta);
        let mut x: Vec<f32> = patches.iter().zip(pos.iter()).map(|(a, b)| a + b).collect();

        for blk in &self.blocks {
            let xn = layernorm(&x, &blk.norm1_w, &blk.norm1_b, self.cfg.hidden_size, 1e-6);
            let attn = self.attn(&xn, blk, n, &rope_cos, &rope_sin);
            for (dst, &a) in x.iter_mut().zip(attn.iter()) {
                *dst += a;
            }
            let xn = layernorm(&x, &blk.norm2_w, &blk.norm2_b, self.cfg.hidden_size, 1e-6);
            let mut mlp = linear(
                &xn,
                &blk.fc1_w,
                Some(&blk.fc1_b),
                self.cfg.hidden_size,
                self.cfg.intermediate_size,
            );
            gelu_tanh(&mut mlp);
            let mlp = linear(
                &mlp,
                &blk.fc2_w,
                Some(&blk.fc2_b),
                self.cfg.intermediate_size,
                self.cfg.hidden_size,
            );
            for (dst, &m) in x.iter_mut().zip(mlp.iter()) {
                *dst += m;
            }
        }

        // Merger: pre-shuffle LayerNorm, spatial merge m x m, MLP with exact GELU.
        let normed = layernorm(
            &x,
            &self.merger_norm_w,
            &self.merger_norm_b,
            self.cfg.hidden_size,
            1e-6,
        );
        let m = self.cfg.spatial_merge_size;
        if !gh.is_multiple_of(m) || !gw.is_multiple_of(m) {
            bail!("grid {gh}x{gw} not divisible by merge {m}");
        }
        let merged_h = gh / m;
        let merged_w = gw / m;
        let merged_n = merged_h * merged_w;
        let hidden = self.cfg.hidden_size;
        let mut merged = Vec::with_capacity(merged_n * hidden * m * m);
        for i in 0..merged_h {
            for j in 0..merged_w {
                for di in 0..m {
                    for dj in 0..m {
                        let src = (i * m + di) * gw + (j * m + dj);
                        merged.extend_from_slice(&normed[src * hidden..(src + 1) * hidden]);
                    }
                }
            }
        }
        let merged_dim = hidden * m * m;
        let mut h1 = linear(
            &merged,
            &self.merger_fc1_w,
            Some(&self.merger_fc1_b),
            merged_dim,
            merged_dim,
        );
        gelu_exact(&mut h1);
        let out = linear(
            &h1,
            &self.merger_fc2_w,
            Some(&self.merger_fc2_b),
            merged_dim,
            self.cfg.out_hidden_size,
        );
        debug_assert_eq!(out.len(), merged_n * self.cfg.out_hidden_size);
        Ok(out)
    }

    fn patchify(&self, rgb: &[f32], h: usize, w: usize) -> Result<(Vec<f32>, usize, usize)> {
        let p = self.cfg.patch_size;
        if !h.is_multiple_of(p) || !w.is_multiple_of(p) {
            bail!("image {h}x{w} not divisible by patch {p}");
        }
        ensure!(
            rgb.len() == h * w * 3,
            "rgb buffer len {} != {} ({h}x{w}x3)",
            rgb.len(),
            h * w * 3
        );
        let gh = h / p;
        let gw = w / p;
        let n = gh * gw;
        let c = self.cfg.in_channels;
        let t = self.cfg.temporal_patch_size;
        let patch_dim = c * t * p * p;

        // Flatten patches [n, c*t*p*p] and project via BLAS `linear()`.
        let mut patch_mat = vec![0.0f32; n * patch_dim];
        patch_mat
            .par_chunks_mut(patch_dim)
            .enumerate()
            .for_each(|(idx, dst)| {
                let i = idx / gw;
                let j = idx % gw;
                for cc in 0..c {
                    for tt in 0..t {
                        // Still images duplicate the frame along the temporal axis.
                        for py in 0..p {
                            let y = i * p + py;
                            for px in 0..p {
                                let x = j * p + px;
                                dst[cc * t * p * p + tt * p * p + py * p + px] =
                                    rgb[y * w * 3 + x * 3 + cc];
                            }
                        }
                    }
                }
            });
        let out = linear(
            &patch_mat,
            &self.patch_embed_weight,
            Some(&self.patch_embed_bias),
            patch_dim,
            self.cfg.hidden_size,
        );
        Ok((out, gh, gw))
    }

    fn interpolate_pos_embed(&self, gh: usize, gw: usize) -> Result<Vec<f32>> {
        let n = gh * gw;
        let hidden = self.cfg.hidden_size;
        let old_n = self.cfg.num_position_embeddings;
        let old_side = (old_n as f64).sqrt() as usize;
        if old_side * old_side != old_n {
            bail!("pos_embed not square: {old_n}");
        }
        let mut out = vec![0.0f32; n * hidden];
        out.par_chunks_mut(hidden)
            .enumerate()
            .for_each(|(idx, dst)| {
                let i = idx / gw;
                let j = idx % gw;
                let oy = if gh == 1 {
                    0.0
                } else {
                    (i as f32) * ((old_side - 1) as f32) / ((gh - 1) as f32)
                };
                let ox = if gw == 1 {
                    0.0
                } else {
                    (j as f32) * ((old_side - 1) as f32) / ((gw - 1) as f32)
                };
                let y0 = oy.floor() as usize;
                let x0 = ox.floor() as usize;
                let y1 = (y0 + 1).min(old_side - 1);
                let x1 = (x0 + 1).min(old_side - 1);
                let dy = oy - y0 as f32;
                let dx = ox - x0 as f32;
                let w00 = (1.0 - dy) * (1.0 - dx);
                let w01 = (1.0 - dy) * dx;
                let w10 = dy * (1.0 - dx);
                let w11 = dy * dx;
                let p00 = (y0 * old_side + x0) * hidden;
                let p01 = (y0 * old_side + x1) * hidden;
                let p10 = (y1 * old_side + x0) * hidden;
                let p11 = (y1 * old_side + x1) * hidden;
                for d in 0..hidden {
                    dst[d] = self.pos_embed[p00 + d] * w00
                        + self.pos_embed[p01 + d] * w01
                        + self.pos_embed[p10 + d] * w10
                        + self.pos_embed[p11 + d] * w11;
                }
            });
        Ok(out)
    }

    fn attn(
        &self,
        x: &[f32],
        blk: &VisionBlock,
        n: usize,
        rope_cos: &[f32],
        rope_sin: &[f32],
    ) -> Vec<f32> {
        let h = self.cfg.num_heads;
        let hd = self.cfg.head_dim();
        let dim = self.cfg.hidden_size;
        let qkv = linear(x, &blk.qkv_w, Some(&blk.qkv_b), dim, dim * 3);

        // Head-major layout `[h, n, hd]` with 2D axial RoPE applied to Q and K.
        let mut q = vec![0.0f32; h * n * hd];
        let mut k = vec![0.0f32; h * n * hd];
        let mut v = vec![0.0f32; h * n * hd];
        for i in 0..n {
            let src_base = i * dim * 3;
            let rope_base = i * hd;
            let rc = &rope_cos[rope_base..rope_base + hd];
            let rs = &rope_sin[rope_base..rope_base + hd];
            for hh in 0..h {
                let dst = (hh * n + i) * hd;
                q[dst..dst + hd]
                    .copy_from_slice(&qkv[src_base + hh * hd..src_base + (hh + 1) * hd]);
                k[dst..dst + hd].copy_from_slice(
                    &qkv[src_base + dim + hh * hd..src_base + dim + (hh + 1) * hd],
                );
                v[dst..dst + hd].copy_from_slice(
                    &qkv[src_base + dim * 2 + hh * hd..src_base + dim * 2 + (hh + 1) * hd],
                );
                apply_rope_vec(&mut q[dst..dst + hd], rc, rs);
                apply_rope_vec(&mut k[dst..dst + hd], rc, rs);
            }
        }

        let scale = 1.0 / (hd as f32).sqrt();
        let mut out_h = vec![0.0f32; h * n * hd];

        #[cfg(target_os = "macos")]
        {
            // `scores` is allocated once and reused across heads (sequential):
            // peak is n*n*4 B (64 MB at n=4000) instead of h copies in parallel.
            let mut scores = vec![0.0f32; n * n];
            for hh in 0..h {
                let qh = &q[hh * n * hd..(hh + 1) * n * hd];
                let kh = &k[hh * n * hd..(hh + 1) * n * hd];
                let vh = &v[hh * n * hd..(hh + 1) * n * hd];
                if n == 0 || hd == 0 {
                    continue;
                }
                // scores[n, n] = (qh[n, hd] @ kh[n, hd]^T) * scale
                // SAFETY: qh/kh/scores have exact lengths n*hd, n*hd, n*n; row-major
                // leading dimensions hd, hd, n match the slice layouts.
                unsafe {
                    cblas_sgemm(
                        CBLAS_ROW_MAJOR,
                        CBLAS_NO_TRANS,
                        CBLAS_TRANS,
                        n as i32,
                        n as i32,
                        hd as i32,
                        scale,
                        qh.as_ptr(),
                        hd as i32,
                        kh.as_ptr(),
                        hd as i32,
                        0.0,
                        scores.as_mut_ptr(),
                        n as i32,
                    );
                }
                // Stable softmax per row of scores.
                scores.par_chunks_mut(n).for_each(|row| {
                    let maxs = row
                        .iter()
                        .fold(f32::NEG_INFINITY, |acc, &v| if v > acc { v } else { acc });
                    let mut sum = 0.0f32;
                    for s in row.iter_mut() {
                        *s = (*s - maxs).exp();
                        sum += *s;
                    }
                    let inv = 1.0 / sum;
                    for s in row.iter_mut() {
                        *s *= inv;
                    }
                });
                // out_head[n, hd] = scores[n, n] @ vh[n, hd]
                let out_head = &mut out_h[hh * n * hd..(hh + 1) * n * hd];
                // SAFETY: scores/vh/out_head have exact lengths n*n, n*hd, n*hd;
                // row-major leading dimensions n, hd, hd match the slice layouts.
                unsafe {
                    cblas_sgemm(
                        CBLAS_ROW_MAJOR,
                        CBLAS_NO_TRANS,
                        CBLAS_NO_TRANS,
                        n as i32,
                        hd as i32,
                        n as i32,
                        1.0,
                        scores.as_ptr(),
                        n as i32,
                        vh.as_ptr(),
                        hd as i32,
                        0.0,
                        out_head.as_mut_ptr(),
                        hd as i32,
                    );
                }
            }
        }

        #[cfg(not(target_os = "macos"))]
        {
            out_h
                .par_chunks_mut(n * hd)
                .enumerate()
                .for_each(|(hh, out_head)| {
                    let qh = &q[hh * n * hd..(hh + 1) * n * hd];
                    let kh = &k[hh * n * hd..(hh + 1) * n * hd];
                    let vh = &v[hh * n * hd..(hh + 1) * n * hd];
                    let mut scores = vec![0.0f32; n];
                    for i in 0..n {
                        let qi = &qh[i * hd..(i + 1) * hd];
                        let mut maxs = f32::NEG_INFINITY;
                        for j in 0..n {
                            let kj = &kh[j * hd..(j + 1) * hd];
                            let mut dot = 0.0f32;
                            for d in 0..hd {
                                dot += qi[d] * kj[d];
                            }
                            let s = dot * scale;
                            scores[j] = s;
                            if s > maxs {
                                maxs = s;
                            }
                        }
                        let mut sum = 0.0f32;
                        for s in &mut scores {
                            *s = (*s - maxs).exp();
                            sum += *s;
                        }
                        let inv = 1.0 / sum;
                        let oi = &mut out_head[i * hd..(i + 1) * hd];
                        oi.fill(0.0);
                        for j in 0..n {
                            let p = scores[j] * inv;
                            let vj = &vh[j * hd..(j + 1) * hd];
                            for d in 0..hd {
                                oi[d] += p * vj[d];
                            }
                        }
                    }
                });
        }

        // Transpose back to `[n, dim]`.
        let mut merged = vec![0.0f32; n * dim];
        for i in 0..n {
            for hh in 0..h {
                let src = (hh * n + i) * hd;
                let dst = i * dim + hh * hd;
                merged[dst..dst + hd].copy_from_slice(&out_h[src..src + hd]);
            }
        }
        linear(&merged, &blk.proj_w, Some(&blk.proj_b), dim, dim)
    }
}

/// Qwen2-VL / Qwen4-VL `smart_resize`: round `(h, w)` to multiples of `factor`
/// while preserving aspect ratio inside `[min_pixels, max_pixels]`.
pub fn smart_resize(
    height: usize,
    width: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(usize, usize)> {
    ensure!(height > 0 && width > 0, "image dimensions must be positive");
    ensure!(factor > 0, "resize factor must be positive");
    let aspect = (height.max(width) as f64) / (height.min(width) as f64);
    if aspect > 200.0 {
        bail!("image aspect ratio {aspect:.1} exceeds maximum 200");
    }
    let f = factor as f64;
    let mut h_bar = ((height as f64 / f).round() as usize).max(1) * factor;
    let mut w_bar = ((width as f64 / f).round() as usize).max(1) * factor;
    let pixels = h_bar * w_bar;
    if pixels > max_pixels {
        let beta = ((height * width) as f64 / max_pixels as f64).sqrt();
        h_bar = ((height as f64 / beta / f).floor() as usize).max(1) * factor;
        w_bar = ((width as f64 / beta / f).floor() as usize).max(1) * factor;
    } else if pixels < min_pixels {
        let beta = (min_pixels as f64 / (height * width) as f64).sqrt();
        h_bar = ((height as f64 * beta / f).ceil() as usize).max(1) * factor;
        w_bar = ((width as f64 * beta / f).ceil() as usize).max(1) * factor;
    }
    Ok((h_bar, w_bar))
}

/// Bilinear resize of interleaved RGB u8 `[src_h, src_w, 3]` to normalized f32 `[dst_h, dst_w, 3]`.
pub fn resize_and_normalize_rgb8(
    src: &[u8],
    src_h: usize,
    src_w: usize,
    dst_h: usize,
    dst_w: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> Vec<f32> {
    let mut out = vec![0.0f32; dst_h * dst_w * 3];
    let inv_std = [1.0 / std[0], 1.0 / std[1], 1.0 / std[2]];
    let y_scale = src_h as f32 / dst_h as f32;
    let x_scale = src_w as f32 / dst_w as f32;
    out.par_chunks_mut(dst_w * 3)
        .enumerate()
        .for_each(|(y, row)| {
            let sy = ((y as f32 + 0.5) * y_scale - 0.5).clamp(0.0, (src_h - 1) as f32);
            let y0 = sy.floor() as usize;
            let y1 = (y0 + 1).min(src_h - 1);
            let dy = sy - y0 as f32;
            for x in 0..dst_w {
                let sx = ((x as f32 + 0.5) * x_scale - 0.5).clamp(0.0, (src_w - 1) as f32);
                let x0 = sx.floor() as usize;
                let x1 = (x0 + 1).min(src_w - 1);
                let dx = sx - x0 as f32;
                let w00 = (1.0 - dy) * (1.0 - dx);
                let w01 = (1.0 - dy) * dx;
                let w10 = dy * (1.0 - dx);
                let w11 = dy * dx;
                for c in 0..3 {
                    let p00 = src[(y0 * src_w + x0) * 3 + c] as f32;
                    let p01 = src[(y0 * src_w + x1) * 3 + c] as f32;
                    let p10 = src[(y1 * src_w + x0) * 3 + c] as f32;
                    let p11 = src[(y1 * src_w + x1) * 3 + c] as f32;
                    let v = (p00 * w00 + p01 * w01 + p10 * w10 + p11 * w11) / 255.0;
                    row[x * 3 + c] = (v - mean[c]) * inv_std[c];
                }
            }
        });
    out
}

/// Preprocess decoded RGB8 image into normalized patches matching `VisionConfig`.
pub fn preprocess_rgb8(
    rgb: &[u8],
    height: usize,
    width: usize,
    cfg: &VisionConfig,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<PreprocessedImage> {
    ensure!(
        rgb.len() == height * width * 3,
        "rgb8 len {} != {} ({height}x{width}x3)",
        rgb.len(),
        height * width * 3
    );
    let factor = cfg.factor();
    let (dst_h, dst_w) = smart_resize(height, width, factor, min_pixels, max_pixels)?;
    let norm = resize_and_normalize_rgb8(
        rgb,
        height,
        width,
        dst_h,
        dst_w,
        DEFAULT_IMAGE_MEAN,
        DEFAULT_IMAGE_STD,
    );
    let grid_h = dst_h / cfg.patch_size;
    let grid_w = dst_w / cfg.patch_size;
    let m = cfg.spatial_merge_size;
    let merged_tokens = (grid_h / m) * (grid_w / m);
    Ok(PreprocessedImage {
        rgb: norm,
        height: dst_h,
        width: dst_w,
        grid_h,
        grid_w,
        merged_tokens,
    })
}

/// Decode raw image bytes (PNG/JPEG/WebP/GIF/BMP/TIFF/HEIC) to interleaved RGB u8 `(rgb, h, w)`.
#[cfg(target_os = "macos")]
pub fn decode_image_bytes(bytes: &[u8]) -> Result<(Vec<u8>, usize, usize)> {
    use std::ffi::c_void;
    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        fn CFDataCreate(allocator: *const c_void, bytes: *const u8, length: isize)
        -> *const c_void;
        fn CFRelease(cf: *const c_void);
    }
    #[link(name = "ImageIO", kind = "framework")]
    unsafe extern "C" {
        fn CGImageSourceCreateWithData(
            data: *const c_void,
            options: *const c_void,
        ) -> *const c_void;
        fn CGImageSourceCreateImageAtIndex(
            isrc: *const c_void,
            index: usize,
            options: *const c_void,
        ) -> *const c_void;
    }
    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {
        fn CGImageGetWidth(image: *const c_void) -> usize;
        fn CGImageGetHeight(image: *const c_void) -> usize;
        fn CGColorSpaceCreateDeviceRGB() -> *const c_void;
        fn CGBitmapContextCreate(
            data: *mut c_void,
            width: usize,
            height: usize,
            bits_per_component: usize,
            bytes_per_row: usize,
            space: *const c_void,
            bitmap_info: u32,
        ) -> *const c_void;
        fn CGContextDrawImage(ctx: *const c_void, rect: CGRect, image: *const c_void);
    }
    #[repr(C)]
    struct CGPoint {
        x: f64,
        y: f64,
    }
    #[repr(C)]
    struct CGSize {
        width: f64,
        height: f64,
    }
    #[repr(C)]
    struct CGRect {
        origin: CGPoint,
        size: CGSize,
    }
    // kCGImageAlphaPremultipliedLast (1) | kCGBitmapByteOrder32Big (4 << 12) = RGBA8
    const RGBA8_INFO: u32 = 1 | (4 << 12);

    ensure!(!bytes.is_empty(), "empty image payload");
    // SAFETY: CoreFoundation/ImageIO/CoreGraphics handles are checked for null and released on every path.
    unsafe {
        let cf_data = CFDataCreate(std::ptr::null(), bytes.as_ptr(), bytes.len() as isize);
        ensure!(!cf_data.is_null(), "CFDataCreate failed");
        let src = CGImageSourceCreateWithData(cf_data, std::ptr::null());
        CFRelease(cf_data);
        ensure!(!src.is_null(), "CGImageSourceCreateWithData failed");
        let img = CGImageSourceCreateImageAtIndex(src, 0, std::ptr::null());
        CFRelease(src);
        ensure!(!img.is_null(), "unsupported or corrupt image bytes");

        let w = CGImageGetWidth(img);
        let h = CGImageGetHeight(img);
        if w == 0 || h == 0 {
            CFRelease(img);
            bail!("decoded image has zero dimension ({w}x{h})");
        }
        let mut rgba = vec![0u8; w * h * 4];
        let cs = CGColorSpaceCreateDeviceRGB();
        let ctx = CGBitmapContextCreate(
            rgba.as_mut_ptr() as *mut c_void,
            w,
            h,
            8,
            w * 4,
            cs,
            RGBA8_INFO,
        );
        CFRelease(cs);
        if ctx.is_null() {
            CFRelease(img);
            bail!("CGBitmapContextCreate failed");
        }
        let rect = CGRect {
            origin: CGPoint { x: 0.0, y: 0.0 },
            size: CGSize {
                width: w as f64,
                height: h as f64,
            },
        };
        CGContextDrawImage(ctx, rect, img);
        CFRelease(ctx);
        CFRelease(img);

        let mut rgb = Vec::with_capacity(w * h * 3);
        for px in rgba.chunks_exact(4) {
            rgb.push(px[0]);
            rgb.push(px[1]);
            rgb.push(px[2]);
        }
        Ok((rgb, h, w))
    }
}

#[cfg(not(target_os = "macos"))]
pub fn decode_image_bytes(_bytes: &[u8]) -> Result<(Vec<u8>, usize, usize)> {
    bail!("image decoding is currently implemented for macOS (ImageIO)")
}

/// Decode an OpenAI `image_url.url` (`data:image/...;base64,...` or `file://` path).
pub fn decode_image_url(url: &str) -> Result<(Vec<u8>, usize, usize)> {
    if let Some(rest) = url.strip_prefix("data:") {
        let (_, payload) = rest
            .split_once(";base64,")
            .context("data URI must contain ';base64,'")?;
        let bytes = decode_base64(payload)?;
        return decode_image_bytes(&bytes);
    }
    if let Some(path) = url.strip_prefix("file://") {
        let bytes = std::fs::read(path).with_context(|| format!("read image {path}"))?;
        return decode_image_bytes(&bytes);
    }
    bail!("unsupported image_url scheme (expected data:...;base64,... or file://...)")
}

/// Minimal RFC-4648 base64 decoder (ignores ASCII whitespace).
pub fn decode_base64(input: &str) -> Result<Vec<u8>> {
    fn val(b: u8) -> Result<u8> {
        match b {
            b'A'..=b'Z' => Ok(b - b'A'),
            b'a'..=b'z' => Ok(b - b'a' + 26),
            b'0'..=b'9' => Ok(b - b'0' + 52),
            b'+' | b'-' => Ok(62),
            b'/' | b'_' => Ok(63),
            _ => bail!("invalid base64 byte 0x{b:02x}"),
        }
    }
    let clean: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    ensure!(
        clean.len().is_multiple_of(4),
        "base64 length must be multiple of 4"
    );
    let mut out = Vec::with_capacity((clean.len() / 4) * 3);
    for chunk in clean.chunks_exact(4) {
        let a = val(chunk[0])?;
        let b = val(chunk[1])?;
        out.push((a << 2) | (b >> 4));
        if chunk[2] != b'=' {
            let c = val(chunk[2])?;
            out.push((b << 4) | (c >> 2));
            if chunk[3] != b'=' {
                let d = val(chunk[3])?;
                out.push((c << 6) | d);
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smart_resize_respects_factor_and_bounds() {
        let (h, w) =
            smart_resize(224, 224, 32, DEFAULT_SHORTEST_EDGE, DEFAULT_LONGEST_EDGE).unwrap();
        assert_eq!(h % 32, 0);
        assert_eq!(w % 32, 0);
        assert!(h * w >= DEFAULT_SHORTEST_EDGE);
        assert!(h * w <= DEFAULT_LONGEST_EDGE);

        let (h2, w2) = smart_resize(1000, 500, 32, 65_536, 262_144).unwrap();
        assert_eq!(h2 % 32, 0);
        assert_eq!(w2 % 32, 0);
        assert!(h2 * w2 <= 262_144);
        assert!(h2 > w2);
    }

    #[test]
    fn axial_rope_2d_preserves_norm_and_is_identity_at_origin() {
        let (cos, sin) = compute_axial_rope_2d(4, 4, 72, 10_000.0);
        assert_eq!(cos.len(), 16 * 72);
        // Position (0, 0) must be exact identity.
        for d in 0..72 {
            assert!((cos[d] - 1.0).abs() < 1e-6);
            assert!(sin[d].abs() < 1e-6);
        }
        // Arbitrary position (2, 3) preserves vector L2 norm.
        let base = (2 * 4 + 3) * 72;
        let mut x: Vec<f32> = (0..72).map(|i| (i as f32 * 0.13).sin()).collect();
        let before: f32 = x.iter().map(|v| v * v).sum();
        apply_rope_vec(&mut x, &cos[base..base + 72], &sin[base..base + 72]);
        let after: f32 = x.iter().map(|v| v * v).sum();
        assert!((before - after).abs() < 1e-4, "{before} vs {after}");
    }

    #[test]
    fn base64_round_trip() {
        assert_eq!(decode_base64("aGVsbG8=").unwrap(), b"hello");
        assert_eq!(decode_base64("YWJj\nZGVm").unwrap(), b"abcdef");
        assert_eq!(decode_base64("").unwrap(), b"");
    }

    #[test]
    fn linear_matches_reference() {
        let x = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // [2, 3]
        let w = vec![1.0, 0.0, -1.0, 2.0, 1.0, 0.5]; // [2, 3]
        let b = vec![0.5, -1.0];
        let y = linear(&x, &w, Some(&b), 3, 2);
        assert!((y[0] - (1.0 - 3.0 + 0.5)).abs() < 1e-5);
        assert!((y[1] - (2.0 + 2.0 + 1.5 - 1.0)).abs() < 1e-5);
        assert!((y[2] - (4.0 - 6.0 + 0.5)).abs() < 1e-5);
        assert!((y[3] - (8.0 + 5.0 + 3.0 - 1.0)).abs() < 1e-5);
    }

    #[test]
    fn tiny_vision_encoder_forward_finite_and_exact_shape() {
        let cfg = VisionConfig {
            hidden_size: 16,
            intermediate_size: 32,
            depth: 1,
            num_heads: 2,
            patch_size: 2,
            temporal_patch_size: 2,
            in_channels: 3,
            spatial_merge_size: 2,
            out_hidden_size: 8,
            num_position_embeddings: 4,
            rope_theta: 10_000.0,
        };
        let patch_dim = 3 * 2 * 2 * 2;
        let merged_dim = cfg.hidden_size * 4;
        let enc = VisionEncoder {
            patch_embed_weight: vec![0.01; cfg.hidden_size * patch_dim],
            patch_embed_bias: vec![0.0; cfg.hidden_size],
            pos_embed: vec![0.02; 4 * cfg.hidden_size],
            blocks: vec![VisionBlock {
                norm1_w: vec![1.0; cfg.hidden_size],
                norm1_b: vec![0.0; cfg.hidden_size],
                norm2_w: vec![1.0; cfg.hidden_size],
                norm2_b: vec![0.0; cfg.hidden_size],
                qkv_w: vec![0.01; cfg.hidden_size * 3 * cfg.hidden_size],
                qkv_b: vec![0.0; cfg.hidden_size * 3],
                proj_w: vec![0.01; cfg.hidden_size * cfg.hidden_size],
                proj_b: vec![0.0; cfg.hidden_size],
                fc1_w: vec![0.01; cfg.intermediate_size * cfg.hidden_size],
                fc1_b: vec![0.0; cfg.intermediate_size],
                fc2_w: vec![0.01; cfg.hidden_size * cfg.intermediate_size],
                fc2_b: vec![0.0; cfg.hidden_size],
            }],
            merger_norm_w: vec![1.0; cfg.hidden_size],
            merger_norm_b: vec![0.0; cfg.hidden_size],
            merger_fc1_w: vec![0.01; merged_dim * merged_dim],
            merger_fc1_b: vec![0.0; merged_dim],
            merger_fc2_w: vec![0.01; cfg.out_hidden_size * merged_dim],
            merger_fc2_b: vec![0.0; cfg.out_hidden_size],
            cfg: cfg.clone(),
        };
        let rgb8 = vec![128u8; 4 * 4 * 3];
        let prep = preprocess_rgb8(&rgb8, 4, 4, &cfg, 16, 64).unwrap();
        let out = enc.encode_preprocessed(&prep).unwrap();
        assert_eq!(out.grid_h, 2);
        assert_eq!(out.grid_w, 2);
        assert_eq!(out.merged_tokens, 1);
        assert_eq!(out.embeds.len(), 8);
        assert!(out.embeds.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn exact_gelu_matches_reference_points() {
        let mut x = vec![-3.0, 0.0, 1.0, 3.0];
        gelu_exact(&mut x);
        assert!((x[0] - (-0.004_049_5)).abs() < 1e-4);
        assert!(x[1].abs() < 1e-6);
        assert!((x[2] - 0.841_344_7).abs() < 1e-4);
        assert!((x[3] - 2.995_950_5).abs() < 1e-4);
    }

    /// Scalar reference for `VisionEncoder::attn` (no BLAS): scalar qkv matmul,
    /// head-major RoPE, scalar dot-product attention, scalar output projection.
    fn attn_scalar_oracle(
        enc: &VisionEncoder,
        blk: &VisionBlock,
        x: &[f32],
        n: usize,
        rope_cos: &[f32],
        rope_sin: &[f32],
    ) -> Vec<f32> {
        let h = enc.cfg.num_heads;
        let hd = enc.cfg.head_dim();
        let dim = enc.cfg.hidden_size;
        let scale = 1.0 / (hd as f32).sqrt();

        // Scalar qkv: qkv[i, o] = dot(qkv_w[o, :], x[i, :]) + qkv_b[o].
        let mut qkv = vec![0.0f32; n * dim * 3];
        for i in 0..n {
            for o in 0..dim * 3 {
                let mut acc = blk.qkv_b[o];
                for k in 0..dim {
                    acc += blk.qkv_w[o * dim + k] * x[i * dim + k];
                }
                qkv[i * dim * 3 + o] = acc;
            }
        }

        // Head-major layout `[h, n, hd]` with 2D axial RoPE on Q and K.
        let mut q = vec![0.0f32; h * n * hd];
        let mut k = vec![0.0f32; h * n * hd];
        let mut v = vec![0.0f32; h * n * hd];
        for i in 0..n {
            let src_base = i * dim * 3;
            let rope_base = i * hd;
            let rc = &rope_cos[rope_base..rope_base + hd];
            let rs = &rope_sin[rope_base..rope_base + hd];
            for hh in 0..h {
                let dst = (hh * n + i) * hd;
                q[dst..dst + hd]
                    .copy_from_slice(&qkv[src_base + hh * hd..src_base + (hh + 1) * hd]);
                k[dst..dst + hd].copy_from_slice(
                    &qkv[src_base + dim + hh * hd..src_base + dim + (hh + 1) * hd],
                );
                v[dst..dst + hd].copy_from_slice(
                    &qkv[src_base + dim * 2 + hh * hd..src_base + dim * 2 + (hh + 1) * hd],
                );
                apply_rope_vec(&mut q[dst..dst + hd], rc, rs);
                apply_rope_vec(&mut k[dst..dst + hd], rc, rs);
            }
        }

        // Scalar attention per head.
        let mut out_h = vec![0.0f32; h * n * hd];
        for hh in 0..h {
            let qh = &q[hh * n * hd..(hh + 1) * n * hd];
            let kh = &k[hh * n * hd..(hh + 1) * n * hd];
            let vh = &v[hh * n * hd..(hh + 1) * n * hd];
            let out_head = &mut out_h[hh * n * hd..(hh + 1) * n * hd];
            for i in 0..n {
                let qi = &qh[i * hd..(i + 1) * hd];
                let mut scores = vec![0.0f32; n];
                let mut maxs = f32::NEG_INFINITY;
                for j in 0..n {
                    let kj = &kh[j * hd..(j + 1) * hd];
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += qi[d] * kj[d];
                    }
                    let s = dot * scale;
                    scores[j] = s;
                    if s > maxs {
                        maxs = s;
                    }
                }
                let mut sum = 0.0f32;
                for s in scores.iter_mut() {
                    *s = (*s - maxs).exp();
                    sum += *s;
                }
                let inv = 1.0 / sum;
                let oi = &mut out_head[i * hd..(i + 1) * hd];
                oi.fill(0.0);
                for j in 0..n {
                    let p = scores[j] * inv;
                    let vj = &vh[j * hd..(j + 1) * hd];
                    for d in 0..hd {
                        oi[d] += p * vj[d];
                    }
                }
            }
        }

        // Transpose back to `[n, dim]`.
        let mut merged = vec![0.0f32; n * dim];
        for i in 0..n {
            for hh in 0..h {
                let src = (hh * n + i) * hd;
                let dst = i * dim + hh * hd;
                merged[dst..dst + hd].copy_from_slice(&out_h[src..src + hd]);
            }
        }

        // Scalar output projection: out[i, o] = dot(proj_w[o, :], merged[i, :]) + proj_b[o].
        let mut out = vec![0.0f32; n * dim];
        for i in 0..n {
            for o in 0..dim {
                let mut acc = blk.proj_b[o];
                for k in 0..dim {
                    acc += blk.proj_w[o * dim + k] * merged[i * dim + k];
                }
                out[i * dim + o] = acc;
            }
        }
        out
    }

    #[test]
    fn attn_matches_scalar_oracle() {
        let h = 2usize;
        let hd = 8usize;
        let n = 17usize;
        let dim = h * hd; // 16
        let det = |i: usize| (i as f32 * 0.37).sin() * 0.5;
        let cfg = VisionConfig {
            hidden_size: dim,
            intermediate_size: 32,
            depth: 1,
            num_heads: h,
            patch_size: 2,
            temporal_patch_size: 2,
            in_channels: 3,
            spatial_merge_size: 2,
            out_hidden_size: 8,
            num_position_embeddings: 4,
            rope_theta: 10_000.0,
        };
        let make_blk = || VisionBlock {
            norm1_w: vec![1.0; dim],
            norm1_b: vec![0.0; dim],
            norm2_w: vec![1.0; dim],
            norm2_b: vec![0.0; dim],
            qkv_w: (0..dim * 3 * dim).map(|i| det(i + 1)).collect(),
            qkv_b: (0..dim * 3).map(|i| det(i + 7919)).collect(),
            proj_w: (0..dim * dim).map(|i| det(i + 104_729)).collect(),
            proj_b: (0..dim).map(|i| det(i + 154_853)).collect(),
            fc1_w: vec![0.0; 32 * dim],
            fc1_b: vec![0.0; 32],
            fc2_w: vec![0.0; dim * 32],
            fc2_b: vec![0.0; dim],
        };
        let blk = make_blk();
        let enc = VisionEncoder {
            cfg: cfg.clone(),
            patch_embed_weight: vec![0.0; dim * 24],
            patch_embed_bias: vec![0.0; dim],
            pos_embed: vec![0.0; 4 * dim],
            blocks: vec![make_blk()],
            merger_norm_w: vec![1.0; dim],
            merger_norm_b: vec![0.0; dim],
            merger_fc1_w: vec![0.0; 1],
            merger_fc1_b: vec![0.0; 1],
            merger_fc2_w: vec![0.0; 1],
            merger_fc2_b: vec![0.0; 1],
        };
        let x: Vec<f32> = (0..n * dim).map(|i| det(i + 31_337)).collect();
        // Deterministic RoPE tables of length n*hd (any values; both paths share
        // the scalar `apply_rope_vec`, so parity isolates the matmul path).
        let rope_cos: Vec<f32> = (0..n * hd).map(|i| det(i + 65_537)).collect();
        let rope_sin: Vec<f32> = (0..n * hd).map(|i| det(i + 983_171)).collect();

        let got = enc.attn(&x, &blk, n, &rope_cos, &rope_sin);
        let want = attn_scalar_oracle(&enc, &blk, &x, n, &rope_cos, &rope_sin);
        assert_eq!(got.len(), want.len());
        let max_abs = got
            .iter()
            .zip(want.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_abs <= 1e-5, "attn vs scalar oracle max_abs = {max_abs}");
    }
}
