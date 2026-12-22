use anyhow::{Context, Result, bail, ensure};
use loader::{DType, Pack};

use crate::mlx_emu::emu;
use crate::mlx_emu::qk;
use crate::mlx_emu::qk::QMat;
use crate::precision::{Precision, round_bf16};
use crate::qlinear::QLinear;

pub const GDN_HIDDEN: usize = 2048;
pub const GDN_KEY_HEADS: usize = 16;
pub const GDN_VALUE_HEADS: usize = 32;
pub const GDN_HEAD_DIM: usize = 128;
pub const GDN_KEY_DIM: usize = GDN_KEY_HEADS * GDN_HEAD_DIM;
pub const GDN_VALUE_DIM: usize = GDN_VALUE_HEADS * GDN_HEAD_DIM;
pub const GDN_CONV_DIM: usize = 2 * GDN_KEY_DIM + GDN_VALUE_DIM;
pub const GDN_CONV_KERNEL: usize = 4;
pub const GDN_CONV_STATE_LEN: usize = (GDN_CONV_KERNEL - 1) * GDN_CONV_DIM;
pub const GDN_REC_STATE_LEN: usize = GDN_VALUE_HEADS * GDN_HEAD_DIM * GDN_HEAD_DIM;

/// Stateful GDN cache. The convolution tail stores pre-convolution q/k/v rows;
/// the recurrent state has row-major shape `[32, 128, 128]` (`[Hv, Dv, Dk]`).
#[derive(Debug, Clone)]
pub struct GdnState {
    pub conv: Vec<f32>,
    pub rec: Vec<f32>,
}

impl GdnState {
    pub fn new() -> Self {
        Self::default()
    }

    fn validate(&self) -> Result<()> {
        ensure!(
            self.conv.len() == GDN_CONV_STATE_LEN,
            "GDN conv state has {} values, expected {GDN_CONV_STATE_LEN}",
            self.conv.len()
        );
        ensure!(
            self.rec.len() == GDN_REC_STATE_LEN,
            "GDN recurrent state has {} values, expected {GDN_REC_STATE_LEN}",
            self.rec.len()
        );
        Ok(())
    }
}

impl Default for GdnState {
    fn default() -> Self {
        Self {
            conv: vec![0.0; GDN_CONV_STATE_LEN],
            rec: vec![0.0; GDN_REC_STATE_LEN],
        }
    }
}

/// Borrowed quantized projections and small BF16 parameters for one GDN layer.
///
/// The five projections keep both accessors: `QLinear` serves `F32` mode and
/// `QMat` serves the exact MLX 0.32.2 kernel emulation of `Bf16Emu`.
pub struct GdnWeights<'a> {
    in_proj_qkv: QLinear<'a>,
    mat_qkv: QMat<'a>,
    in_proj_z: QLinear<'a>,
    mat_z: QMat<'a>,
    in_proj_b: QLinear<'a>,
    mat_b: QMat<'a>,
    in_proj_a: QLinear<'a>,
    mat_a: QMat<'a>,
    out_proj: QLinear<'a>,
    mat_out: QMat<'a>,
    precision: Precision,
    conv_weight: Vec<f32>,
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
    norm_weight: Vec<f32>,
}

impl<'a> GdnWeights<'a> {
    /// Load one GDN layer with the S3c float path (`Precision::F32`).
    ///
    /// The exact MLX 0.32.2 emulation is `load_with_precision(.., Bf16Emu)`,
    /// which `DecoderLayer` uses with its own precision. Note that the
    /// emulated path is, like MLX itself, not chunk-invariant: a 16-row
    /// forward runs `qmm` while 15+1 rows run `qmm` + `qmv`.
    pub fn load(pack: &'a Pack, layer: usize) -> Result<Self> {
        Self::load_with_precision(pack, layer, Precision::F32)
    }

    /// Load one GDN layer with an explicit arithmetic precision mode.
    pub fn load_with_precision(pack: &'a Pack, layer: usize, precision: Precision) -> Result<Self> {
        let prefix = format!("language_model.model.layers.{layer}.linear_attn");
        let in_proj_qkv = QLinear::new(pack, &format!("{prefix}.in_proj_qkv"), 64)?;
        let mat_qkv = QMat::from_pack(pack, &format!("{prefix}.in_proj_qkv"))?;
        let in_proj_z = QLinear::new(pack, &format!("{prefix}.in_proj_z"), 64)?;
        let mat_z = QMat::from_pack(pack, &format!("{prefix}.in_proj_z"))?;
        let in_proj_b = QLinear::new(pack, &format!("{prefix}.in_proj_b"), 64)?;
        let mat_b = QMat::from_pack(pack, &format!("{prefix}.in_proj_b"))?;
        let in_proj_a = QLinear::new(pack, &format!("{prefix}.in_proj_a"), 64)?;
        let mat_a = QMat::from_pack(pack, &format!("{prefix}.in_proj_a"))?;
        let out_proj = QLinear::new(pack, &format!("{prefix}.out_proj"), 64)?;
        let mat_out = QMat::from_pack(pack, &format!("{prefix}.out_proj"))?;

        validate_projection(&in_proj_qkv, GDN_HIDDEN, GDN_CONV_DIM, 4, "in_proj_qkv")?;
        validate_projection(&in_proj_z, GDN_HIDDEN, GDN_VALUE_DIM, 4, "in_proj_z")?;
        validate_projection(&in_proj_b, GDN_HIDDEN, GDN_VALUE_HEADS, 4, "in_proj_b")?;
        validate_projection(&in_proj_a, GDN_HIDDEN, GDN_VALUE_HEADS, 4, "in_proj_a")?;
        validate_projection(&out_proj, GDN_VALUE_DIM, GDN_HIDDEN, 8, "out_proj")?;

        let conv_weight = read_bf16_tensor(
            pack,
            &format!("{prefix}.conv1d.weight"),
            &[GDN_CONV_DIM, GDN_CONV_KERNEL, 1],
        )?;
        let a_log = read_bf16_tensor(pack, &format!("{prefix}.A_log"), &[GDN_VALUE_HEADS])?;
        let dt_bias = read_bf16_tensor(pack, &format!("{prefix}.dt_bias"), &[GDN_VALUE_HEADS])?;
        let norm_weight =
            read_bf16_tensor(pack, &format!("{prefix}.norm.weight"), &[GDN_HEAD_DIM])?;

        Ok(Self {
            in_proj_qkv,
            mat_qkv,
            in_proj_z,
            mat_z,
            in_proj_b,
            mat_b,
            in_proj_a,
            mat_a,
            out_proj,
            mat_out,
            precision,
            conv_weight,
            a_log,
            dt_bias,
            norm_weight,
        })
    }

    /// One quantized projection with the precision selected at load time.
    fn projection(
        &self,
        linear: &QLinear<'a>,
        matrix: &QMat<'a>,
        x: &[f32],
        rows: usize,
    ) -> Vec<f32> {
        match self.precision {
            // M = 1 (decode) runs qmv with float dequantization; M >= 13/15
            // runs qmm with BF16 weights. Both live in `qk`.
            Precision::Bf16Emu => qk::forward(matrix, x, rows),
            Precision::F32 => linear.forward(x, rows),
        }
    }

    /// Run the isolated recurrence on already normalized q/k and projected
    /// v/a/b rows. Inputs use the same row-major layouts as the v2 dumps.
    pub fn recurrence(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        a: &[f32],
        b: &[f32],
        rec: &mut [f32],
    ) -> Result<Vec<f32>> {
        gdn_recurrence(q, k, v, a, b, &self.a_log, &self.dt_bias, rec)
    }

    /// Forward `[S, 2048]` activations, advancing both convolution and
    /// recurrent states. Arithmetic and recurrent state are kept in f32.
    pub fn forward(&self, x: &[f32], state: &mut GdnState) -> Result<Vec<f32>> {
        let rows = row_count(x, GDN_HIDDEN, "GDN input")?;
        state.validate()?;

        let qkv = self.projection(&self.in_proj_qkv, &self.mat_qkv, x, rows);
        let z = self.projection(&self.in_proj_z, &self.mat_z, x, rows);
        let b = self.projection(&self.in_proj_b, &self.mat_b, x, rows);
        let a = self.projection(&self.in_proj_a, &self.mat_a, x, rows);

        if self.precision == Precision::Bf16Emu {
            // MLX 0.32.2 eager chain (validated stage by stage against MLX
            // in `tests/bf16emu_gdn_stages.rs`). The prefill-width fused
            // kernels of the reference (prework, gated norm) are
            // bit-identical to this chain by their own self-check.
            let conv = emu_stages::conv1d(&qkv, rows, &self.conv_weight, &mut state.conv);
            let activated: Vec<f32> = conv.iter().map(|&v| emu::silu_bf16(v)).collect();
            let (_, q, k, v) = emu_stages::split_l2norm(&activated, rows);
            let (g, beta, _, _) = emu_stages::gates(&a, &b, &self.a_log, &self.dt_bias);
            let y = emu_stages::recurrence(&q, &k, &v, &g, &beta, &mut state.rec);
            let normed = emu_stages::rms_norm_heads(&y, &self.norm_weight);
            let gated = emu_stages::sigmoid_gate(&normed, &z);
            return Ok(self.projection(&self.out_proj, &self.mat_out, &gated, rows));
        }
        let conv_out = causal_convolution(&qkv, rows, &self.conv_weight, &mut state.conv)?;
        let (q, k, v) = split_and_normalize(&conv_out, rows)?;
        let y = self.recurrence(&q, &k, &v, &a, &b, &mut state.rec)?;
        let gated = gated_rms_norm(&y, &z, &self.norm_weight, rows)?;
        Ok(self.projection(&self.out_proj, &self.mat_out, &gated, rows))
    }
}

/// Load one layer and forward its GDN block with an explicit state.
pub fn gdn_forward(pack: &Pack, layer: usize, x: &[f32], state: &mut GdnState) -> Result<Vec<f32>> {
    GdnWeights::load(pack, layer)?.forward(x, state)
}

/// Pure-f32 gated delta recurrence. q/k have `[S,16,128]`, v/y have
/// `[S,32,128]`, a/b have `[S,32]`, and rec has `[32,128,128]`.
pub fn gdn_recurrence(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    a: &[f32],
    b: &[f32],
    a_log: &[f32],
    dt_bias: &[f32],
    rec: &mut [f32],
) -> Result<Vec<f32>> {
    let rows = row_count(a, GDN_VALUE_HEADS, "GDN a")?;
    expect_len("GDN b", b, expected_len(rows, GDN_VALUE_HEADS, "GDN b")?)?;
    expect_len("GDN q", q, expected_len(rows, GDN_KEY_DIM, "GDN q")?)?;
    expect_len("GDN k", k, expected_len(rows, GDN_KEY_DIM, "GDN k")?)?;
    expect_len("GDN v", v, expected_len(rows, GDN_VALUE_DIM, "GDN v")?)?;
    expect_len("GDN A_log", a_log, GDN_VALUE_HEADS)?;
    expect_len("GDN dt_bias", dt_bias, GDN_VALUE_HEADS)?;
    expect_len("GDN recurrent state", rec, GDN_REC_STATE_LEN)?;

    let mut y = vec![0.0f32; rows * GDN_VALUE_DIM];
    for t in 0..rows {
        for head in 0..GDN_VALUE_HEADS {
            let qk_head = head / (GDN_VALUE_HEADS / GDN_KEY_HEADS);
            let q_base = t * GDN_KEY_DIM + qk_head * GDN_HEAD_DIM;
            let v_base = t * GDN_VALUE_DIM + head * GDN_HEAD_DIM;
            let rec_base = head * GDN_HEAD_DIM * GDN_HEAD_DIM;

            // MLX evaluates scalar gates in BF16, including intermediate
            // exp/log1p and reciprocal steps, before the f32 recurrence.
            let gate_input = round_bf16(a[t * GDN_VALUE_HEADS + head] + dt_bias[head]);
            let softplus = softplus_bf16(gate_input);
            let decay = (-a_log[head].exp() * softplus).exp();
            let beta = sigmoid_bf16(b[t * GDN_VALUE_HEADS + head]);

            for value_dim in 0..GDN_HEAD_DIM {
                let state_base = rec_base + value_dim * GDN_HEAD_DIM;
                let mut kv = 0.0f32;
                for key_dim in 0..GDN_HEAD_DIM {
                    let state_index = state_base + key_dim;
                    rec[state_index] *= decay;
                    kv += rec[state_index] * k[q_base + key_dim];
                }
                let delta = (v[v_base + value_dim] - kv) * beta;
                let mut output = 0.0f32;
                for key_dim in 0..GDN_HEAD_DIM {
                    let state_index = state_base + key_dim;
                    rec[state_index] += delta * k[q_base + key_dim];
                    output += rec[state_index] * q[q_base + key_dim];
                }
                y[v_base + value_dim] = output;
            }
        }
    }
    Ok(y)
}

fn validate_projection(
    projection: &QLinear<'_>,
    input: usize,
    output: usize,
    bits: u8,
    name: &str,
) -> Result<()> {
    ensure!(
        projection.in_features() == input
            && projection.out_features() == output
            && projection.bits() == bits
            && projection.group_size() == 64,
        "GDN {name} projection mismatch: got [{} -> {}, {}-bit g{}], expected [{input} -> {output}, {bits}-bit g64]",
        projection.in_features(),
        projection.out_features(),
        projection.bits(),
        projection.group_size()
    );
    Ok(())
}

fn read_bf16_tensor(pack: &Pack, name: &str, expected_shape: &[usize]) -> Result<Vec<f32>> {
    let (file, meta) = pack
        .tensor(name)
        .with_context(|| format!("missing GDN tensor {name}"))?;
    ensure!(
        meta.dtype == DType::BF16,
        "GDN tensor {name} must be BF16, got {:?}",
        meta.dtype
    );
    let shape_ok = meta.shape == expected_shape
        || (meta.shape.len() == expected_shape.len()
            && meta.shape.iter().product::<usize>() == expected_shape.iter().product::<usize>());
    ensure!(
        shape_ok,
        "GDN tensor {name} has shape {:?}, expected {expected_shape:?}",
        meta.shape
    );
    let bytes = file.view_bytes(name)?;
    Ok(bytes
        .chunks_exact(2)
        .map(|chunk| half::bf16::from_bits(u16::from_le_bytes([chunk[0], chunk[1]])).to_f32())
        .collect())
}

fn row_count(values: &[f32], width: usize, name: &str) -> Result<usize> {
    if values.is_empty() || values.len() % width != 0 {
        bail!(
            "{name} length {} is not a non-zero multiple of width {width}",
            values.len()
        );
    }
    Ok(values.len() / width)
}

fn expected_len(rows: usize, width: usize, name: &str) -> Result<usize> {
    rows.checked_mul(width)
        .with_context(|| format!("{name} length overflow"))
}

fn expect_len(name: &str, values: &[f32], expected: usize) -> Result<()> {
    ensure!(
        values.len() == expected,
        "{name} has {} values, expected {expected}",
        values.len()
    );
    Ok(())
}

fn causal_convolution(
    qkv: &[f32],
    rows: usize,
    weight: &[f32],
    state: &mut [f32],
) -> Result<Vec<f32>> {
    expect_len("GDN qkv", qkv, expected_len(rows, GDN_CONV_DIM, "GDN qkv")?)?;
    expect_len("GDN conv weight", weight, GDN_CONV_DIM * GDN_CONV_KERNEL)?;
    expect_len("GDN conv state", state, GDN_CONV_STATE_LEN)?;

    let mut output = vec![0.0f32; rows * GDN_CONV_DIM];
    for t in 0..rows {
        for channel in 0..GDN_CONV_DIM {
            let mut sum = 0.0f32;
            for tap in 0..GDN_CONV_KERNEL {
                let source = t + tap;
                let input = if source < GDN_CONV_KERNEL - 1 {
                    state[source * GDN_CONV_DIM + channel]
                } else {
                    qkv[(source - (GDN_CONV_KERNEL - 1)) * GDN_CONV_DIM + channel]
                };
                sum += weight[channel * GDN_CONV_KERNEL + tap] * input;
            }
            output[t * GDN_CONV_DIM + channel] = silu(sum);
        }
    }

    // The cache is the final three rows of concat(old_state, qkv), before SiLU.
    for target in 0..GDN_CONV_KERNEL - 1 {
        let source = rows + target;
        for channel in 0..GDN_CONV_DIM {
            state[target * GDN_CONV_DIM + channel] = if source < GDN_CONV_KERNEL - 1 {
                state[source * GDN_CONV_DIM + channel]
            } else {
                qkv[(source - (GDN_CONV_KERNEL - 1)) * GDN_CONV_DIM + channel]
            };
        }
    }
    Ok(output)
}

fn split_and_normalize(conv: &[f32], rows: usize) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    expect_len(
        "GDN conv output",
        conv,
        expected_len(rows, GDN_CONV_DIM, "GDN conv output")?,
    )?;
    let mut q = vec![0.0f32; rows * GDN_KEY_DIM];
    let mut k = vec![0.0f32; rows * GDN_KEY_DIM];
    let mut v = vec![0.0f32; rows * GDN_VALUE_DIM];
    // `head_k_dim ** -0.5` is a Python f64 scalar in the reference.
    let inverse_q_scale = (GDN_HEAD_DIM as f64).powf(-0.5) as f32;

    for t in 0..rows {
        let conv_row = &conv[t * GDN_CONV_DIM..(t + 1) * GDN_CONV_DIM];
        v[t * GDN_VALUE_DIM..(t + 1) * GDN_VALUE_DIM].copy_from_slice(&conv_row[2 * GDN_KEY_DIM..]);
        for head in 0..GDN_KEY_HEADS {
            let head_base = head * GDN_HEAD_DIM;
            let q_row_base = t * GDN_KEY_DIM + head_base;
            let mut q_squared = 0.0f32;
            let mut k_squared = 0.0f32;
            for dim in 0..GDN_HEAD_DIM {
                let q_value = conv_row[head_base + dim];
                let k_value = conv_row[GDN_KEY_DIM + head_base + dim];
                q[q_row_base + dim] = q_value;
                k[q_row_base + dim] = k_value;
                q_squared += q_value * q_value;
                k_squared += k_value * k_value;
            }
            let q_norm = (q_squared + 1e-6).sqrt().recip();
            let k_norm = (k_squared + 1e-6).sqrt().recip();
            for dim in 0..GDN_HEAD_DIM {
                // The reference l2norm (`qwen4_exp.py:925-931`) computes in f32
                // and rounds to x.dtype (bf16) before the 128^-0.5 scale, and
                // that product rounds again.
                let l2_q = round_bf16(q[q_row_base + dim] * q_norm);
                q[q_row_base + dim] = round_bf16(l2_q * inverse_q_scale);
                k[q_row_base + dim] = round_bf16(k[q_row_base + dim] * k_norm);
            }
        }
    }
    Ok((q, k, v))
}

fn gated_rms_norm(y: &[f32], z: &[f32], weight: &[f32], rows: usize) -> Result<Vec<f32>> {
    let expected = expected_len(rows, GDN_VALUE_DIM, "GDN gated norm")?;
    expect_len("GDN recurrence output", y, expected)?;
    expect_len("GDN z", z, expected)?;
    expect_len("GDN norm weight", weight, GDN_HEAD_DIM)?;
    let mut output = vec![0.0f32; expected];
    for t in 0..rows {
        for head in 0..GDN_VALUE_HEADS {
            let base = t * GDN_VALUE_DIM + head * GDN_HEAD_DIM;
            // SigmoidRMSNormGated (`qwen4_exp.py:708-732`): the recurrence
            // output is bf16 in the reference, `mx.fast.rms_norm` returns bf16
            // and the sigmoid gate is evaluated in f32 before the product,
            // which rounds to bf16 once.
            let rounded: Vec<f32> = y[base..base + GDN_HEAD_DIM]
                .iter()
                .map(|value| round_bf16(*value))
                .collect();
            let normalized = emu::rms_norm_row(&rounded, Some(weight), GDN_HEAD_DIM, 1e-6);
            for dim in 0..GDN_HEAD_DIM {
                output[base + dim] = round_bf16(sigmoid(z[base + dim]) * normalized[dim]);
            }
        }
    }
    Ok(output)
}

fn sigmoid(value: f32) -> f32 {
    if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let exponential = value.exp();
        exponential / (1.0 + exponential)
    }
}

fn silu(value: f32) -> f32 {
    value * sigmoid(value)
}

fn softplus_bf16(value: f32) -> f32 {
    // MLX LogAddExp on a BF16 input rounds each intermediate back to BF16.
    let exponential = round_bf16((-value.abs()).exp());
    let logarithm = round_bf16(exponential.ln_1p());
    round_bf16(value.max(0.0) + logarithm)
}

fn sigmoid_bf16(value: f32) -> f32 {
    // MLX Sigmoid computes y = 1 / (1 + exp(abs(x))) in the input dtype,
    // then selects y for x < 0 and 1-y otherwise.
    let exponential = round_bf16(value.abs().exp());
    let denominator = round_bf16(1.0 + exponential);
    let reciprocal = round_bf16(1.0 / denominator);
    if value < 0.0 {
        reciprocal
    } else {
        round_bf16(1.0 - reciprocal)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_has_reference_shapes_and_zero_initialization() {
        let state = GdnState::new();
        assert_eq!(state.conv.len(), 3 * 8192);
        assert_eq!(state.rec.len(), 32 * 128 * 128);
        assert!(state.conv.iter().all(|&value| value == 0.0));
        assert!(state.rec.iter().all(|&value| value == 0.0));
    }

    #[test]
    fn recurrence_decays_updates_and_is_chunk_consistent() {
        let rows = 2;
        let mut q = vec![0.0; rows * GDN_KEY_DIM];
        let mut k = vec![0.0; rows * GDN_KEY_DIM];
        let mut v = vec![0.0; rows * GDN_VALUE_DIM];
        for t in 0..rows {
            q[t * GDN_KEY_DIM] = 1.0;
            k[t * GDN_KEY_DIM] = 1.0;
            v[t * GDN_VALUE_DIM] = 2.0;
        }
        let a = vec![0.0; rows * GDN_VALUE_HEADS];
        let b = vec![0.0; rows * GDN_VALUE_HEADS];
        let a_log = vec![0.0; GDN_VALUE_HEADS];
        let dt_bias = vec![0.0; GDN_VALUE_HEADS];

        let mut full_rec = vec![0.0; GDN_REC_STATE_LEN];
        let full_y = gdn_recurrence(&q, &k, &v, &a, &b, &a_log, &dt_bias, &mut full_rec).unwrap();
        let decay = (-round_bf16(std::f32::consts::LN_2)).exp();
        let expected_second = 1.0 + decay / 2.0;
        assert!((full_y[0] - 1.0).abs() < 1e-6);
        assert!((full_y[GDN_VALUE_DIM] - expected_second).abs() < 1e-6);
        assert!((full_rec[0] - expected_second).abs() < 1e-6);

        let mut split_rec = vec![0.0; GDN_REC_STATE_LEN];
        let first = gdn_recurrence(
            &q[..GDN_KEY_DIM],
            &k[..GDN_KEY_DIM],
            &v[..GDN_VALUE_DIM],
            &a[..GDN_VALUE_HEADS],
            &b[..GDN_VALUE_HEADS],
            &a_log,
            &dt_bias,
            &mut split_rec,
        )
        .unwrap();
        let second = gdn_recurrence(
            &q[GDN_KEY_DIM..],
            &k[GDN_KEY_DIM..],
            &v[GDN_VALUE_DIM..],
            &a[GDN_VALUE_HEADS..],
            &b[GDN_VALUE_HEADS..],
            &a_log,
            &dt_bias,
            &mut split_rec,
        )
        .unwrap();
        assert_eq!(first, full_y[..GDN_VALUE_DIM]);
        assert_eq!(second, full_y[GDN_VALUE_DIM..]);
        assert_eq!(split_rec, full_rec);
    }
}

/// `Bf16Emu` stages of the reference GDN chain (MLX 0.32.2 eager prefill and
/// the `gated_delta_step` Metal kernel), each validated against MLX
/// intermediates in `tests/bf16emu_gdn_stages.rs`.
pub mod emu_stages {
    use super::*;
    use crate::mlx_emu::emu;

    /// `nn.Conv1d` depthwise (`depthwise_conv_1d`): f32 accumulation over the
    /// four taps in order, one BF16 store. Updates the conv tail like `forward`.
    pub fn conv1d(qkv: &[f32], rows: usize, weight: &[f32], state: &mut [f32]) -> Vec<f32> {
        let mut output = vec![0.0f32; rows * GDN_CONV_DIM];
        for t in 0..rows {
            for channel in 0..GDN_CONV_DIM {
                let mut acc = 0.0f32;
                for tap in 0..GDN_CONV_KERNEL {
                    let source = t + tap;
                    let input = if source < GDN_CONV_KERNEL - 1 {
                        state[source * GDN_CONV_DIM + channel]
                    } else {
                        qkv[(source - (GDN_CONV_KERNEL - 1)) * GDN_CONV_DIM + channel]
                    };
                    acc += input * weight[channel * GDN_CONV_KERNEL + tap];
                }
                output[t * GDN_CONV_DIM + channel] = round_bf16(acc);
            }
        }
        for target in 0..GDN_CONV_KERNEL - 1 {
            let source = rows + target;
            for channel in 0..GDN_CONV_DIM {
                state[target * GDN_CONV_DIM + channel] = if source < GDN_CONV_KERNEL - 1 {
                    state[source * GDN_CONV_DIM + channel]
                } else {
                    qkv[(source - (GDN_CONV_KERNEL - 1)) * GDN_CONV_DIM + channel]
                };
            }
        }
        output
    }

    /// `(x*x).sum(-1)` over a 128-wide f32 row (`row_reduce_simple`, one
    /// simdgroup: four contiguous values per lane, then `simd_sum`).
    fn row_sum_squares(row: &[f32]) -> f32 {
        let mut lanes = [0.0f32; 32];
        for (lane, value) in lanes.iter_mut().enumerate() {
            let mut total = 0.0f32;
            for i in 0..4 {
                let x = row[lane * 4 + i];
                total += x * x;
            }
            *value = total;
        }
        emu::simd_sum_xor_f32(lanes)
    }

    /// `rsqrt` correctly rounded in f32.
    fn rsqrt(value: f32) -> f32 {
        (1.0 / (value as f64).sqrt()) as f32
    }

    /// Split the SiLU conv output into q/k/v and apply the reference l2norm
    /// (`x * rsqrt(sum(x*x) + 1e-6)` in f32, cast to BF16); q is then scaled
    /// by `128**-0.5`, which MLX casts to a BF16 scalar first.
    /// Returns `(q_l2norm, q_scaled, k, v)`.
    pub fn split_l2norm(conv: &[f32], rows: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let scale = round_bf16((GDN_HEAD_DIM as f64).powf(-0.5) as f32);
        let mut q_l2 = vec![0.0f32; rows * GDN_KEY_DIM];
        let mut q = vec![0.0f32; rows * GDN_KEY_DIM];
        let mut k = vec![0.0f32; rows * GDN_KEY_DIM];
        let mut v = vec![0.0f32; rows * GDN_VALUE_DIM];
        for t in 0..rows {
            let row = &conv[t * GDN_CONV_DIM..(t + 1) * GDN_CONV_DIM];
            v[t * GDN_VALUE_DIM..(t + 1) * GDN_VALUE_DIM].copy_from_slice(&row[2 * GDN_KEY_DIM..]);
            for head in 0..GDN_KEY_HEADS {
                let base = head * GDN_HEAD_DIM;
                let out = t * GDN_KEY_DIM + base;
                let qh = &row[base..base + GDN_HEAD_DIM];
                let kh = &row[GDN_KEY_DIM + base..GDN_KEY_DIM + base + GDN_HEAD_DIM];
                let rq = rsqrt(row_sum_squares(qh) + 1e-6);
                let rk = rsqrt(row_sum_squares(kh) + 1e-6);
                for d in 0..GDN_HEAD_DIM {
                    let l2 = round_bf16(qh[d] * rq);
                    q_l2[out + d] = l2;
                    q[out + d] = round_bf16(scale * l2);
                    k[out + d] = round_bf16(kh[d] * rk);
                }
            }
        }
        (q_l2, q, k, v)
    }

    /// `softplus` (`logaddexp(x, 0)`) on BF16: every step rounds to BF16.
    pub fn softplus_bf16(value: f32) -> f32 {
        let maxval = value.max(0.0);
        let minval = value.min(0.0);
        let exponential = round_bf16((minval - maxval).exp());
        let logarithm = round_bf16(exponential.ln_1p());
        round_bf16(maxval + logarithm)
    }

    /// Gates of `gated_delta_update`: `beta = sigmoid(b)` (BF16) and
    /// `g = exp(-exp(A_log) * softplus(a + dt_bias))` (`compute_g`, f32).
    /// Returns `(g, beta, a + dt_bias, softplus)`.
    pub fn gates(
        a: &[f32],
        b: &[f32],
        a_log: &[f32],
        dt_bias: &[f32],
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut g = Vec::with_capacity(a.len());
        let mut beta = Vec::with_capacity(b.len());
        let mut a_plus = Vec::with_capacity(a.len());
        let mut softplus = Vec::with_capacity(a.len());
        for (index, (&a_value, &b_value)) in a.iter().zip(b).enumerate() {
            let head = index % GDN_VALUE_HEADS;
            let sum = round_bf16(a_value + dt_bias[head]);
            let sp = softplus_bf16(sum);
            let decay = (-a_log[head].exp() * sp).exp();
            a_plus.push(sum);
            softplus.push(sp);
            g.push(decay);
            beta.push(emu::sigmoid_bf16(b_value));
        }
        (g, beta, a_plus, softplus)
    }

    /// `gated_delta_step` Metal kernel (mlx_lm `gated_delta.py`): 32 lanes
    /// per (head, dv) row, four contiguous `dk` per lane, `simd_sum` for the
    /// two dot products; f32 state, BF16 `y`.
    pub fn recurrence(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        g: &[f32],
        beta: &[f32],
        rec: &mut [f32],
    ) -> Vec<f32> {
        let rows = g.len() / GDN_VALUE_HEADS;
        let mut y = vec![0.0f32; rows * GDN_VALUE_DIM];
        for t in 0..rows {
            for head in 0..GDN_VALUE_HEADS {
                let k_head = head / (GDN_VALUE_HEADS / GDN_KEY_HEADS);
                let qk_base = t * GDN_KEY_DIM + k_head * GDN_HEAD_DIM;
                let v_base = t * GDN_VALUE_DIM + head * GDN_HEAD_DIM;
                let decay = g[t * GDN_VALUE_HEADS + head];
                let b = beta[t * GDN_VALUE_HEADS + head];
                for dv in 0..GDN_HEAD_DIM {
                    let state =
                        &mut rec[(head * GDN_HEAD_DIM + dv) * GDN_HEAD_DIM..][..GDN_HEAD_DIM];
                    let mut lanes = [0.0f32; 32];
                    for (lane, slot) in lanes.iter_mut().enumerate() {
                        let mut kv = 0.0f32;
                        for i in 0..4 {
                            let s = lane * 4 + i;
                            state[s] *= decay;
                            kv = state[s].mul_add(k[qk_base + s], kv);
                        }
                        *slot = kv;
                    }
                    let kv_mem = emu::simd_sum_xor_f32(lanes);
                    let delta = (v[v_base + dv] - kv_mem) * b;
                    for (lane, slot) in lanes.iter_mut().enumerate() {
                        let mut out = 0.0f32;
                        for i in 0..4 {
                            let s = lane * 4 + i;
                            state[s] = k[qk_base + s].mul_add(delta, state[s]);
                            out = state[s].mul_add(q[qk_base + s], out);
                        }
                        *slot = out;
                    }
                    y[v_base + dv] = round_bf16(emu::simd_sum_xor_f32(lanes));
                }
            }
        }
        y
    }

    /// `mx.fast.rms_norm(y, weight, eps)` per 128-wide value head.
    pub fn rms_norm_heads(y: &[f32], weight: &[f32]) -> Vec<f32> {
        let mut output = Vec::with_capacity(y.len());
        for head in y.chunks_exact(GDN_HEAD_DIM) {
            output.extend(emu::rms_norm_row(head, Some(weight), GDN_HEAD_DIM, 1e-6));
        }
        output
    }

    /// `mx.sigmoid` on f32 (eager kernel): `1/(1+exp(|x|))`, select.
    pub fn sigmoid_f32(value: f32) -> f32 {
        let y = 1.0 / (1.0 + value.abs().exp());
        if value < 0.0 { y } else { 1.0 - y }
    }

    /// `(sigmoid(z.astype(f32)) * x.astype(f32)).astype(bf16)`.
    pub fn sigmoid_gate(normed: &[f32], z: &[f32]) -> Vec<f32> {
        normed
            .iter()
            .zip(z)
            .map(|(&x, &gate)| round_bf16(sigmoid_f32(gate) * x))
            .collect()
    }
}
