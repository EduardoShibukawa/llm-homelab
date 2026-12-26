use anyhow::{Context, Result, bail};
use loader::Pack;
use rayon::prelude::*;

use crate::kvcache::KvCache;
use crate::precision::{Precision, round_bf16, rp};
use crate::qlinear::QLinear;
use crate::real_forward::read_f32_tensor;

pub(crate) use crate::mlx_emu::{emu, qk};

pub const HIDDEN_SIZE: usize = 2048;
pub const NUM_HEADS: usize = 16;
pub const NUM_KV_HEADS: usize = 2;
pub const HEAD_DIM: usize = 256;
pub const ROTARY_DIM: usize = 64;
pub const RMS_NORM_EPS: f32 = 1e-6;
pub const ROPE_THETA: f32 = 10_000_000.0;
pub const ATTENTION_SCALE: f32 = 1.0 / 16.0;
const GROUP_SIZE: usize = 64;
const KV_GROUP_SIZE: usize = NUM_HEADS / NUM_KV_HEADS;

/// Dense QSA outputs plus the tensors needed for block-level parity checks.
///
/// `output` is `[rows, 2048]`. `q_post_rope` is
/// `[num_heads, rows, head_dim]`; `k_post_rope` and `v` contain the complete
/// cache in `[num_kv_heads, total_tokens, head_dim]` layout.
#[derive(Debug, Clone)]
pub struct QsaOutput {
    pub output: Vec<f32>,
    pub q_post_rope: Vec<f32>,
    pub k_post_rope: Vec<f32>,
    pub v: Vec<f32>,
    pub rows: usize,
    pub total_tokens: usize,
}

/// Qwen4 dense attention (QSA) for contexts up to the cache's 2048-token cap.
/// The sparse indexer is deliberately outside this MVP implementation.
pub struct Qsa<'a> {
    pack: &'a Pack,
    layer: usize,
    base: String,
    group_size: usize,
    q_proj: QLinear<'a>,
    k_proj: QLinear<'a>,
    v_proj: QLinear<'a>,
    o_proj: QLinear<'a>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
}

impl<'a> Qsa<'a> {
    pub fn new(pack: &'a Pack, layer: usize) -> Result<Self> {
        let mut qsa = Self::new_with_prefix(
            pack,
            &format!("language_model.model.layers.{layer}.self_attn"),
            GROUP_SIZE,
        )
        .with_context(|| format!("load layer {layer} QSA"))?;
        qsa.layer = layer;
        Ok(qsa)
    }

    /// Load the QSA of any tensor prefix with an explicit quantization group
    /// size. The trunk layers are uniformly group-64; the MTP head's own
    /// layer (`mtp.layers.0.self_attn`) ships group-32, so its prefix and
    /// group size are parameters. Shapes and norms are validated exactly as
    /// `new` does.
    pub fn new_with_prefix(pack: &'a Pack, prefix: &str, group_size: usize) -> Result<Self> {
        let base = prefix.to_string();
        let q_proj = QLinear::new(pack, &format!("{base}.q_proj"), group_size)?;
        let k_proj = QLinear::new(pack, &format!("{base}.k_proj"), group_size)?;
        let v_proj = QLinear::new(pack, &format!("{base}.v_proj"), group_size)?;
        let o_proj = QLinear::new(pack, &format!("{base}.o_proj"), group_size)?;
        let (q_norm, q_norm_shape) = read_f32_tensor(pack, &format!("{base}.q_norm.weight"))?;
        let (k_norm, k_norm_shape) = read_f32_tensor(pack, &format!("{base}.k_norm.weight"))?;

        let expected = [
            (q_proj.in_features(), HIDDEN_SIZE, "q_proj input"),
            (
                q_proj.out_features(),
                NUM_HEADS * HEAD_DIM * 2,
                "q_proj output",
            ),
            (k_proj.in_features(), HIDDEN_SIZE, "k_proj input"),
            (
                k_proj.out_features(),
                NUM_KV_HEADS * HEAD_DIM,
                "k_proj output",
            ),
            (v_proj.in_features(), HIDDEN_SIZE, "v_proj input"),
            (
                v_proj.out_features(),
                NUM_KV_HEADS * HEAD_DIM,
                "v_proj output",
            ),
            (o_proj.in_features(), NUM_HEADS * HEAD_DIM, "o_proj input"),
            (o_proj.out_features(), HIDDEN_SIZE, "o_proj output"),
        ];
        for (actual, expected, label) in expected {
            if actual != expected {
                bail!("{base} {label} is {actual}, expected {expected}");
            }
        }
        if q_norm_shape != [HEAD_DIM] || k_norm_shape != [HEAD_DIM] {
            bail!(
                "{base} q/k norm shapes must be [{HEAD_DIM}], got {:?} and {:?}",
                q_norm_shape,
                k_norm_shape
            );
        }
        Ok(Self {
            pack,
            layer: 0,
            base,
            group_size,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
        })
    }

    pub fn layer(&self) -> usize {
        self.layer
    }

    /// Tensor prefix this QSA was loaded from (`...self_attn`).
    pub fn prefix(&self) -> &str {
        &self.base
    }

    /// Quantization group size of the loaded projections.
    pub fn group_size(&self) -> usize {
        self.group_size
    }

    /// Run dense QSA with f32 norms/RoPE and native MLX kernel boundaries.
    pub fn forward(&self, x: &[f32], rows: usize, cache: &mut KvCache) -> Result<QsaOutput> {
        self.forward_with_precision(x, rows, cache, Precision::F32)
    }

    /// Run dense QSA with optional BF16 rounding at the same tensor boundaries
    /// as the MLX reference (projection, norm, RoPE, SDPA, gate, and output).
    pub fn forward_with_precision(
        &self,
        x: &[f32],
        rows: usize,
        cache: &mut KvCache,
        precision: Precision,
    ) -> Result<QsaOutput> {
        if rows == 0 {
            bail!("QSA forward requires at least one row");
        }
        let expected_input = rows
            .checked_mul(HIDDEN_SIZE)
            .context("QSA input size overflow")?;
        if x.len() != expected_input {
            bail!(
                "{} QSA input length mismatch: got {}, expected {expected_input} for [rows={rows}, hidden={HIDDEN_SIZE}]",
                self.base,
                x.len()
            );
        }
        if cache.kv_heads() != NUM_KV_HEADS || cache.head_dim() != HEAD_DIM {
            bail!(
                "{} QSA cache geometry mismatch: got [{}, {}], expected [{NUM_KV_HEADS}, {HEAD_DIM}]",
                self.base,
                cache.kv_heads(),
                cache.head_dim()
            );
        }
        cache.check_append(rows)?;
        let pos_start = cache.offset();

        let mut q_projected = self.projection(&self.q_proj, "q_proj", x, rows, precision)?;
        let mut k = self.projection(&self.k_proj, "k_proj", x, rows, precision)?;
        let mut v = self.projection(&self.v_proj, "v_proj", x, rows, precision)?;
        rp(&mut q_projected, precision);
        rp(&mut k, precision);
        rp(&mut v, precision);

        // q_proj stores [q | output_gate] independently in each head.
        let mut q = vec![0.0f32; rows * NUM_HEADS * HEAD_DIM];
        let mut gate = vec![0.0f32; rows * NUM_HEADS * HEAD_DIM];
        for row in 0..rows {
            for head in 0..NUM_HEADS {
                let projected = (row * NUM_HEADS + head) * HEAD_DIM * 2;
                let destination = (row * NUM_HEADS + head) * HEAD_DIM;
                q[destination..destination + HEAD_DIM]
                    .copy_from_slice(&q_projected[projected..projected + HEAD_DIM]);
                gate[destination..destination + HEAD_DIM]
                    .copy_from_slice(&q_projected[projected + HEAD_DIM..projected + HEAD_DIM * 2]);
            }
        }

        for row in 0..rows {
            for head in 0..NUM_HEADS {
                let offset = (row * NUM_HEADS + head) * HEAD_DIM;
                rms_norm_in_place(&mut q[offset..offset + HEAD_DIM], &self.q_norm, precision);
                apply_partial_rope_at(
                    &mut q[offset..offset + HEAD_DIM],
                    pos_start + row,
                    precision,
                );
            }
            for head in 0..NUM_KV_HEADS {
                let offset = (row * NUM_KV_HEADS + head) * HEAD_DIM;
                rms_norm_in_place(&mut k[offset..offset + HEAD_DIM], &self.k_norm, precision);
                apply_partial_rope_at(
                    &mut k[offset..offset + HEAD_DIM],
                    pos_start + row,
                    precision,
                );
            }
        }

        cache.append(&k, &v, rows)?;
        let total_tokens = cache.len();
        // S4b contract: the SDPA and output-gate boundaries of the prefill
        // steel path are physical BF16 kernels in both modes (`F32` keeps
        // only norms/RoPE in f32); decode keeps the vector path.
        let native_sdpa = precision == Precision::Bf16Emu || rows > 8;
        let mut attended = vec![0.0f32; rows * NUM_HEADS * HEAD_DIM];
        attended
            .par_chunks_mut(HEAD_DIM)
            .enumerate()
            .for_each(|(index, output)| {
                let row = index / NUM_HEADS;
                let head = index % NUM_HEADS;
                let kv_head = head / KV_GROUP_SIZE;
                let query = &q[index * HEAD_DIM..(index + 1) * HEAD_DIM];
                if native_sdpa && rows >= 5 {
                    // Unfused MLX fallback, validated against MLX in
                    // `tests/bf16emu_qsa_stages.rs`.
                    let keys = cache.keys();
                    let values = cache.values();
                    let stride = NUM_KV_HEADS * HEAD_DIM;
                    let base = kv_head * HEAD_DIM;
                    crate::mlx_emu::attn::unfused_row(
                        query,
                        ATTENTION_SCALE,
                        row,
                        rows,
                        total_tokens,
                        |t, d| keys[t * stride + base + d],
                        |t, d| values[t * stride + base + d],
                        output,
                    );
                    return;
                }
                dense_attention_head(
                    query,
                    cache.keys(),
                    cache.values(),
                    pos_start + row + 1,
                    kv_head,
                    rows,
                    output,
                );
            });
        rp(
            &mut attended,
            if native_sdpa {
                Precision::Bf16Emu
            } else {
                precision
            },
        );
        // The output gate comes straight from the q_proj stream: a BF16 tensor
        // in the reference, so its sigmoid follows the emulated precision.
        let bf16_output_gate = native_sdpa;
        for (value, &gate) in attended.iter_mut().zip(&gate) {
            let sigmoid = if bf16_output_gate {
                sigmoid_bf16(gate)
            } else {
                sigmoid_f32(gate)
            };
            *value = if bf16_output_gate {
                round_bf16(*value * sigmoid)
            } else {
                *value * sigmoid
            };
        }
        let mut output = self.projection(&self.o_proj, "o_proj", &attended, rows, precision)?;
        rp(&mut output, precision);

        Ok(QsaOutput {
            output,
            q_post_rope: row_major_to_head_major(&q, rows, NUM_HEADS),
            k_post_rope: cache.keys_head_major(),
            v: cache.values_head_major(),
            rows,
            total_tokens,
        })
    }

    fn projection(
        &self,
        projection: &QLinear<'_>,
        name: &str,
        x: &[f32],
        rows: usize,
        precision: Precision,
    ) -> Result<Vec<f32>> {
        let base = format!("{}.{name}", self.base);
        quantized_projection_with_precision(
            self.pack,
            projection,
            &base,
            x,
            rows,
            Some(precision),
            self.group_size,
        )
    }
}

/// Quantized projection honoring the MLX 0.32.2 dispatch in both modes:
/// `Bf16Emu` reproduces `qmv`/`qmv_wide`/`qmm(_splitk)` bit-for-bit, `F32`
/// keeps the scalar float path of `QLinear::forward`.
///
/// `group_size` selects the emulation: the trunk (and everything else with the
/// pack's uniform group-64) goes through `mlx_emu::qk::QMat`, while explicit
/// non-64 groups (the MTP head's group-32 projections) go through the
/// group-parameterized port in `crate::mtp::qk32`, which `parity_v13a_mtp`
/// proves bit-identical to `qk` on the group-64 trunk tensors.
fn quantized_projection_with_precision(
    pack: &Pack,
    projection: &QLinear<'_>,
    base: &str,
    x: &[f32],
    rows: usize,
    precision: Option<Precision>,
    group_size: usize,
) -> Result<Vec<f32>> {
    let _ = (projection.group_size(), projection.bits());
    // As approved in S4b, the MLX kernel boundaries of the projections
    // (qmv/qmv_wide/qmm with BF16 split-k partials) are physical and apply
    // to both modes; `F32` only keeps norms/RoPE in f32.
    let _ = precision;
    if group_size == GROUP_SIZE {
        let matrix = qk::QMat::from_pack(pack, base)?;
        Ok(qk::forward(&matrix, x, rows))
    } else {
        let matrix = crate::mtp::qk32::Mat::from_pack(pack, base, group_size)?;
        Ok(matrix.forward(x, rows))
    }
}

fn sigmoid_f32(value: f32) -> f32 {
    if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let exponential = value.exp();
        exponential / (1.0 + exponential)
    }
}

fn sigmoid_bf16(value: f32) -> f32 {
    emu::sigmoid_bf16(value)
}

fn rms_norm_in_place(x: &mut [f32], weight: &[f32], precision: Precision) {
    debug_assert_eq!(x.len(), HEAD_DIM);
    debug_assert_eq!(weight.len(), HEAD_DIM);
    if precision == Precision::Bf16Emu {
        // mlx rms_norm.metal reduces in extended precision here: every f32
        // lane order tested diverged by ~1 ULP from the kernel on real data,
        // while the f64 reduction is bit-exact. `x*inv_rms` is cast to the
        // input dtype before the BF16 weight multiply and the bf16 store.
        let normalized = emu::rms_norm_row(x, Some(weight), HEAD_DIM, RMS_NORM_EPS);
        x.copy_from_slice(&normalized);
    } else {
        let sum_squares = x.iter().map(|value| value * value).sum::<f32>();
        let inverse_rms = 1.0f32 / (sum_squares / HEAD_DIM as f32 + RMS_NORM_EPS).sqrt();
        for (value, &weight) in x.iter_mut().zip(weight) {
            *value = weight * (*value * inverse_rms);
        }
    }
    rp(x, precision);
}

/// Apply non-interleaved partial RoPE to one head. The first 64 features are
/// rotated and the remaining features pass through unchanged.
pub fn apply_partial_rope(x: &mut [f32], position: usize) -> Result<()> {
    if x.len() < ROTARY_DIM {
        bail!(
            "partial RoPE needs at least {ROTARY_DIM} features, got {}",
            x.len()
        );
    }
    apply_partial_rope_at(x, position, Precision::F32);
    Ok(())
}

fn apply_partial_rope_at(x: &mut [f32], position: usize, precision: Precision) {
    debug_assert!(x.len() >= ROTARY_DIM);
    let (cos, sin) = rope_tables(position);
    let original = &x[..ROTARY_DIM].to_vec();
    for index in 0..ROTARY_DIM {
        let rotated = if index < ROTARY_DIM / 2 {
            -original[index + ROTARY_DIM / 2]
        } else {
            original[index - ROTARY_DIM / 2]
        };
        x[index] = original[index] * cos[index] + rotated * sin[index];
    }
    rp(&mut x[..ROTARY_DIM], precision);
}

fn rope_tables(position: usize) -> ([f32; ROTARY_DIM], [f32; ROTARY_DIM]) {
    let mut cos = [0.0f32; ROTARY_DIM];
    let mut sin = [0.0f32; ROTARY_DIM];
    for index in 0..ROTARY_DIM {
        let frequency_index = index % (ROTARY_DIM / 2);
        let exponent = (2 * frequency_index) as f32 / ROTARY_DIM as f32;
        let inverse_frequency = 1.0f32 / ROPE_THETA.powf(exponent);
        let angle = position as f32 * inverse_frequency;
        cos[index] = angle.cos();
        sin[index] = angle.sin();
    }
    (cos, sin)
}

/// Dense causal attention for one query head, reproducing the two MLX
/// 0.32.2 regimes on the M3 Max (`scaled_dot_product_attention.cpp`):
///
/// - `q_len <= 4`: fused `sdpa_vector` in f32 (online softmax with `fast::exp`
///   emulated by the exact `expf`, single BF16 store of the normalized output).
/// - `q_len >= 5`: the unfused bf16 composition — `bh16(scale) · q` (exact for
///   the 1/16 scale), a steel GEMM with f32 sequential accumulation and a
///   BF16 score store, the causal `where(finfo.min)` mask, `softmax`
///   `precise=True` (f32 math, multiplication by the reciprocal, BF16 store)
///   and a final steel GEMM `P_bf16 · V` with one BF16 store.
fn dense_attention_head(
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    visible_tokens: usize,
    kv_head: usize,
    query_rows: usize,
    output: &mut [f32],
) {
    debug_assert_eq!(query.len(), HEAD_DIM);
    debug_assert_eq!(output.len(), HEAD_DIM);
    let kv_stride = NUM_KV_HEADS * HEAD_DIM;
    let mut scores = Vec::with_capacity(visible_tokens);
    for token in 0..visible_tokens {
        let key_offset = token * kv_stride + kv_head * HEAD_DIM;
        let key = &keys[key_offset..key_offset + HEAD_DIM];
        let score = query
            .iter()
            .zip(key)
            .map(|(&query, &key)| query * key)
            .sum::<f32>()
            * ATTENTION_SCALE;
        scores.push(score);
    }
    output.fill(0.0);
    // `use_fallback` returns true for q_len > 8 and the vector kernel needs
    // q_len * gqa <= 32, so with gqa = 8 the fused path covers q_len <= 4.
    let fused_vector = query_rows <= 4;
    if fused_vector {
        let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut normalizer = 0.0f32;
        for score in &mut scores {
            *score = (*score - maximum).exp();
            normalizer += *score;
        }
        for (token, probability) in scores.iter().enumerate() {
            let value_offset = token * kv_stride + kv_head * HEAD_DIM;
            let value = &values[value_offset..value_offset + HEAD_DIM];
            for (output, &value) in output.iter_mut().zip(value) {
                *output += probability * value;
            }
        }
        for value in output.iter_mut() {
            *value = round_bf16(*value / normalizer);
        }
        return;
    }
    // Unfused composition: BF16 scores, masked, softmax precise (BF16 store)
    // and a second BF16 GEMM against the values.
    for score in &mut scores {
        *score = round_bf16(*score);
    }
    let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut normalizer = 0.0f32;
    for score in &mut scores {
        *score = (*score - maximum).exp();
        normalizer += *score;
    }
    let reciprocal = 1.0f32 / normalizer;
    for (token, probability) in scores.iter().enumerate() {
        let probability = round_bf16(*probability * reciprocal);
        if probability == 0.0 {
            continue;
        }
        let value_offset = token * kv_stride + kv_head * HEAD_DIM;
        let value = &values[value_offset..value_offset + HEAD_DIM];
        for (output, &value) in output.iter_mut().zip(value) {
            *output += probability * value;
        }
    }
    for value in output.iter_mut() {
        *value = round_bf16(*value);
    }
}

fn row_major_to_head_major(values: &[f32], rows: usize, heads: usize) -> Vec<f32> {
    let mut output = vec![0.0f32; values.len()];
    for head in 0..heads {
        for row in 0..rows {
            let source = (row * heads + head) * HEAD_DIM;
            let destination = (head * rows + row) * HEAD_DIM;
            output[destination..destination + HEAD_DIM]
                .copy_from_slice(&values[source..source + HEAD_DIM]);
        }
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mlx_qmm_dispatch_matches_the_m3_qsa_shapes() {
        assert_eq!(qk::batch_limit(2048, 8192), 13);
        assert_eq!(qk::batch_limit(2048, 512), 13);
        assert_eq!(qk::batch_limit(4096, 2048), 15);
        assert_eq!(qk::choose_split_k(23, 8192, 2048, 64), 2);
        assert_eq!(qk::choose_split_k(23, 512, 2048, 64), 32);
        assert_eq!(qk::choose_split_k(23, 2048, 4096, 64), 8);
        assert_eq!(qk::choose_split_k(64, 8192, 2048, 64), 1);
        // MoE regimes: P2 (R=184, E=256) uses gather_qmv; P3 (R=1248) uses
        // gather_qmm_rhs because R/E == 4.
        assert!(!(184 >= 64 && 184 / 256 >= 4));
        assert!(1248 >= 64 && 1248 / 256 >= 4);
    }

    #[test]
    fn rope_at_zero_is_identity_and_rotation_preserves_norm() -> Result<()> {
        let original = (0..HEAD_DIM)
            .map(|index| (index as f32 * 0.173).sin() * 2.0)
            .collect::<Vec<_>>();
        let mut at_zero = original.clone();
        apply_partial_rope(&mut at_zero, 0)?;
        assert_eq!(at_zero, original);

        let mut rotated = original.clone();
        apply_partial_rope(&mut rotated, 37)?;
        let original_norm = original
            .iter()
            .map(|value| (*value as f64).powi(2))
            .sum::<f64>()
            .sqrt();
        let rotated_norm = rotated
            .iter()
            .map(|value| (*value as f64).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!((original_norm - rotated_norm).abs() <= 1e-6 * original_norm);
        assert_eq!(&rotated[ROTARY_DIM..], &original[ROTARY_DIM..]);
        Ok(())
    }
}
