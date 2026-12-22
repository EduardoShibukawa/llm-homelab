use anyhow::{Context, Result, bail};
use loader::{DType, Pack};

use crate::mlx_emu::dense::{self, DenseMat};
use crate::mlx_emu::emu;
use crate::mlx_emu::qk::QMat;
use crate::precision::{Precision, round_bf16};
use crate::qlinear::{DenseBf16, QLinear};

const HIDDEN: usize = 2048;
const STREAMS: usize = 4;
const FLAT: usize = HIDDEN * STREAMS;
const LOWRANK: usize = 256;
const RMS_NORM_EPS: f32 = 1e-6;
const MIXER_BASE: &str = "language_model.model.hyper_connection_mixer";
const LM_HEAD_BASE: &str = "language_model.lm_head";

/// Apply the final hyper-connection mixer (without combine) to `[rows, 8192]`.
///
/// The reference holds a BF16 tensor at every step (`qwen4_exp.py:1349-1365`,
/// the same `GatedResidual.read` chain as the layer hyper-connections, minus
/// the block-inject branch): grouped norm, both dense matmuls, silu,
/// sigmoid, the stream product and the `mx.mean` over the four streams. No
/// final `model.norm` is applied by this model.
pub fn top_mixer(pack: &Pack, hyper: &[f32], rows: usize) -> Result<Vec<f32>> {
    top_mixer_with_precision(pack, hyper, rows, Precision::Bf16Emu)
}

/// `top_mixer` with an explicit arithmetic precision mode.
pub fn top_mixer_with_precision(
    pack: &Pack,
    hyper: &[f32],
    rows: usize,
    precision: Precision,
) -> Result<Vec<f32>> {
    validate_input(hyper, rows, FLAT, "top_mixer")?;

    let norm_name = format!("{MIXER_BASE}.hc_norm.weight");
    let norm_weight = read_bf16_vector(pack, &norm_name, FLAT)?;
    let down = DenseBf16::new(pack, &format!("{MIXER_BASE}.input_mix_weight_down"))?;
    let up = DenseBf16::new(pack, &format!("{MIXER_BASE}.input_mix_weight_up"))?;
    if down.in_features() != FLAT
        || down.out_features() != LOWRANK
        || up.in_features() != LOWRANK
        || up.out_features() != FLAT
    {
        bail!(
            "unexpected top mixer shapes: down {}x{}, up {}x{}; expected {}x{} and {}x{}",
            down.out_features(),
            down.in_features(),
            up.out_features(),
            up.in_features(),
            LOWRANK,
            FLAT,
            FLAT,
            LOWRANK
        );
    }

    let mut normed = vec![0.0f32; hyper.len()];
    for (input, output) in hyper.chunks_exact(FLAT).zip(normed.chunks_exact_mut(FLAT)) {
        if precision == Precision::Bf16Emu {
            output.copy_from_slice(&emu::grouped_rms_norm(
                input,
                &norm_weight,
                HIDDEN,
                RMS_NORM_EPS,
            ));
        } else {
            for stream in 0..STREAMS {
                let start = stream * HIDDEN;
                let end = start + HIDDEN;
                let sum_squares = input[start..end]
                    .iter()
                    .map(|&value| value * value)
                    .sum::<f32>();
                let inverse_rms = 1.0 / (sum_squares / HIDDEN as f32 + RMS_NORM_EPS).sqrt();
                for index in start..end {
                    output[index] = input[index] * inverse_rms * norm_weight[index];
                }
            }
        }
    }

    // `mix = nn.silu(down(normed) / hc_count)`: three BF16 kernels.
    let mut mix = match precision {
        Precision::F32 => down.forward(&normed, rows),
        Precision::Bf16Emu => dense::matmul(
            &DenseMat::from_pack(pack, &format!("{MIXER_BASE}.input_mix_weight_down"))?,
            &normed,
            rows,
        ),
    };
    for value in &mut mix {
        *value = round_scalar(*value / STREAMS as f32, precision);
    }
    for value in &mut mix {
        *value = if precision == Precision::Bf16Emu {
            emu::silu_bf16(*value)
        } else {
            *value / (1.0 + (-*value).exp())
        };
    }
    let mut up = match precision {
        Precision::F32 => up.forward(&mix, rows),
        Precision::Bf16Emu => dense::matmul(
            &DenseMat::from_pack(pack, &format!("{MIXER_BASE}.input_mix_weight_up"))?,
            &mix,
            rows,
        ),
    };
    for value in &mut up {
        *value = if precision == Precision::Bf16Emu {
            emu::sigmoid_bf16(*value)
        } else {
            1.0 / (1.0 + (-*value).exp())
        };
    }

    // `mx.mean(mix * grouped, axis=-2)` with the per-element product rounded.
    let mut output = vec![0.0f32; rows * HIDDEN];
    for row in 0..rows {
        let mut product = vec![0.0f32; FLAT];
        for (value, (&gate, &normed)) in product.iter_mut().zip(
            up[row * FLAT..(row + 1) * FLAT]
                .iter()
                .zip(&normed[row * FLAT..(row + 1) * FLAT]),
        ) {
            *value = round_scalar(gate * normed, precision);
        }
        let averaged = if precision == Precision::Bf16Emu {
            emu::mean_streams(&product, STREAMS, HIDDEN)
        } else {
            let mut averaged = vec![0.0f32; HIDDEN];
            for stream in 0..STREAMS {
                for (out, value) in averaged
                    .iter_mut()
                    .zip(&product[stream * HIDDEN..(stream + 1) * HIDDEN])
                {
                    *out += *value;
                }
            }
            for value in &mut averaged {
                *value /= STREAMS as f32;
            }
            averaged
        };
        output[row * HIDDEN..(row + 1) * HIDDEN].copy_from_slice(&averaged);
    }
    Ok(output)
}

/// Round at a tensor boundary (no-op in `F32`).
fn round_scalar(value: f32, precision: Precision) -> f32 {
    match precision {
        Precision::F32 => value,
        Precision::Bf16Emu => round_bf16(value),
    }
}

/// Apply the untied 8-bit, group-size-64 language-model head to `[rows, 2048]`.
/// The input is the direct output of [`top_mixer`], without an extra norm.
///
/// With `rows == 1` the MLX dispatch is `qmv_fast`; at prefill widths it is
/// `qmm` (split-k only when the tile count is small, which never happens for
/// the 248,320-row head). `Bf16Emu` reproduces both exactly via `qk`.
pub fn lm_head(pack: &Pack, x: &[f32], rows: usize) -> Result<Vec<f32>> {
    lm_head_with_precision(pack, x, rows, Precision::Bf16Emu)
}

/// `lm_head` with an explicit arithmetic precision mode.
pub fn lm_head_with_precision(
    pack: &Pack,
    x: &[f32],
    rows: usize,
    precision: Precision,
) -> Result<Vec<f32>> {
    validate_input(x, rows, HIDDEN, "lm_head")?;
    let head = QLinear::new(pack, LM_HEAD_BASE, 64)?;
    if head.bits() != 8 || head.group_size() != 64 || head.in_features() != HIDDEN {
        bail!(
            "unexpected lm_head quantization: bits={}, group_size={}, input={}; expected 8, 64, {HIDDEN}",
            head.bits(),
            head.group_size(),
            head.in_features()
        );
    }
    if precision == Precision::Bf16Emu {
        let matrix = QMat::from_pack(pack, LM_HEAD_BASE)?;
        Ok(crate::mlx_emu::qk::forward(&matrix, x, rows))
    } else {
        Ok(head.forward(x, rows))
    }
}

fn validate_input(x: &[f32], rows: usize, width: usize, operation: &str) -> Result<()> {
    if rows == 0 {
        bail!("{operation} requires at least one row");
    }
    let expected = rows
        .checked_mul(width)
        .with_context(|| format!("{operation} input length overflow"))?;
    if x.len() != expected {
        bail!(
            "{operation} input length mismatch: got {}, expected {expected} for [rows={rows}, width={width}]",
            x.len()
        );
    }
    Ok(())
}

fn read_bf16_vector(pack: &Pack, name: &str, expected_len: usize) -> Result<Vec<f32>> {
    let (file, meta) = pack
        .tensor(name)
        .with_context(|| format!("missing tensor {name}"))?;
    if meta.dtype != DType::BF16 {
        bail!("{name} must have dtype BF16, got {:?}", meta.dtype);
    }
    if meta.shape != [expected_len] {
        bail!(
            "{name} must have shape [{expected_len}], got {:?}",
            meta.shape
        );
    }
    let bytes = file.view_bytes(name)?;
    if bytes.len() != expected_len * 2 {
        bail!(
            "{name} byte length mismatch: got {}, expected {}",
            bytes.len(),
            expected_len * 2
        );
    }
    Ok(bytes
        .chunks_exact(2)
        .map(|bytes| half::bf16::from_bits(u16::from_le_bytes([bytes[0], bytes[1]])).to_f32())
        .collect())
}
