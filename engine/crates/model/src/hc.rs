use anyhow::{Context, Result, bail};
use loader::{DType, Pack};

use crate::precision::{round_bf16, Precision};
use crate::qlinear::DenseBf16;
use crate::mlx_emu::dense::{self, DenseMat};
use crate::mlx_emu::emu;

/// Hyper-connection stream layout: [n_streams * hidden].
/// This module provides shape-checked primitives; exact mHC mixing semantics
/// must be validated against MTPLX reference dumps before parity claims.

#[derive(Debug, Clone)]
pub struct HcConfig {
    pub hidden: usize,
    pub n_streams: usize,
    pub lowrank: usize,
}

impl HcConfig {
    pub fn flat(&self) -> usize {
        self.hidden * self.n_streams
    }
}

pub fn split_streams<'a>(x: &'a [f32], cfg: &HcConfig) -> Result<Vec<&'a [f32]>> {
    if x.len() != cfg.flat() {
        bail!("hc split: got {} expected {}", x.len(), cfg.flat());
    }
    Ok((0..cfg.n_streams)
        .map(|i| &x[i * cfg.hidden..(i + 1) * cfg.hidden])
        .collect())
}

pub fn merge_streams(streams: &[Vec<f32>], cfg: &HcConfig) -> Result<Vec<f32>> {
    if streams.len() != cfg.n_streams {
        bail!("hc merge streams count");
    }
    let mut out = Vec::with_capacity(cfg.flat());
    for s in streams {
        if s.len() != cfg.hidden {
            bail!("hc merge stream len");
        }
        out.extend_from_slice(s);
    }
    Ok(out)
}

/// Sum streams into one hidden vector (simple reduction, used as placeholder).
pub fn sum_streams(x: &[f32], cfg: &HcConfig) -> Result<Vec<f32>> {
    if x.len() != cfg.flat() {
        bail!("hc sum len");
    }
    let mut out = vec![0.0f32; cfg.hidden];
    for s in 0..cfg.n_streams {
        let base = s * cfg.hidden;
        for i in 0..cfg.hidden {
            out[i] += x[base + i];
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn split_merge_roundtrip() {
        let cfg = HcConfig {
            hidden: 2,
            n_streams: 3,
            lowrank: 1,
        };
        let x = vec![1., 2., 3., 4., 5., 6.];
        let parts = split_streams(&x, &cfg).unwrap();
        assert_eq!(parts[0], &[1., 2.]);
        assert_eq!(parts[2], &[5., 6.]);
        let merged =
            merge_streams(&parts.iter().map(|p| p.to_vec()).collect::<Vec<_>>(), &cfg).unwrap();
        assert_eq!(merged, x);
    }
    #[test]
    fn sum_streams_ok() {
        let cfg = HcConfig {
            hidden: 2,
            n_streams: 2,
            lowrank: 1,
        };
        let x = vec![1., 2., 10., 20.];
        let s = sum_streams(&x, &cfg).unwrap();
        assert_eq!(s, vec![11., 22.]);
    }
}

use crate::ops::{grouped_rmsnorm, matvec_f32};

/// GatedResidual (use_combine=False) final mixer.
/// hyper_input: [n_streams*hidden]
/// returns mixed: [hidden]
pub fn gated_residual_mix_no_combine(
    hyper_input: &[f32],
    hc_norm_weight: &[f32],
    down_w: &[f32], // [lowrank, n_streams*hidden]
    up_w: &[f32],   // [n_streams*hidden, lowrank]
    n_streams: usize,
    hidden: usize,
    lowrank: usize,
    eps: f32,
) -> Result<Vec<f32>> {
    let flat = n_streams * hidden;
    if hyper_input.len() != flat || hc_norm_weight.len() != flat {
        bail!("hc mix bad input");
    }
    let normed = grouped_rmsnorm(hyper_input, hc_norm_weight, hidden, eps);
    // down: [lowrank, flat] * [flat] -> [lowrank]
    let mut mix = matvec_f32(down_w, &normed, lowrank, flat);
    // reference: silu(down(normed) / hc_count)
    for v in &mut mix {
        let z = *v / n_streams as f32;
        *v = z / (1.0 + (-z).exp()); // silu(z)
    }
    // up: [flat, lowrank] * [lowrank] -> [flat]
    let mut up = matvec_f32(up_w, &mix, flat, lowrank);
    // sigmoid
    for v in &mut up {
        *v = 1.0 / (1.0 + (-*v).exp());
    }
    // reshape [n_streams, hidden] and weighted mean
    let mut out = vec![0.0f32; hidden];
    for s in 0..n_streams {
        let base = s * hidden;
        for i in 0..hidden {
            out[i] += up[base + i] * normed[base + i];
        }
    }
    for v in &mut out {
        *v /= n_streams as f32;
    }
    Ok(out)
}

/// Borrowed BF16 weights for one layer's attention or MLP hyper-connection.
pub struct HcWeights<'a> {
    config: HcConfig,
    eps: f32,
    norm_weight: Vec<f32>,
    down: DenseBf16<'a>,
    up: DenseBf16<'a>,
    block_inject: DenseBf16<'a>,
    down_emu: DenseMat<'a>,
    up_emu: DenseMat<'a>,
    block_inject_emu: DenseMat<'a>,
}

impl<'a> HcWeights<'a> {
    /// Load `attn` or `mlp` hyper-connection weights directly from the pack.
    pub fn load(pack: &'a Pack, layer: usize, which: &str) -> Result<Self> {
        Self::load_with_prefix(
            pack,
            &format!("language_model.model.layers.{layer}"),
            which,
        )
    }

    /// Load the `attn`/`mlp` hyper-connection of any layer prefix with an
    /// explicit tensor prefix. The trunk layers live under
    /// `language_model.model.layers.{layer}`; the MTP head's own layer lives
    /// under `mtp.layers.0`, so the prefix is a parameter. Everything else
    /// (geometry validation, weight reading) is unchanged.
    pub fn load_with_prefix(pack: &'a Pack, prefix: &str, which: &str) -> Result<Self> {
        if !matches!(which, "attn" | "mlp") {
            bail!("hc weights: which must be 'attn' or 'mlp', got {which:?}");
        }
        let base = format!("{prefix}.{which}_hyper_connection");
        let down = DenseBf16::new(pack, &format!("{base}.input_mix_weight_down"))?;
        let up = DenseBf16::new(pack, &format!("{base}.input_mix_weight_up"))?;
        let block_inject = DenseBf16::new(pack, &format!("{base}.block_inject_weight"))?;
        let down_emu = DenseMat::from_pack(pack, &format!("{base}.input_mix_weight_down"))?;
        let up_emu = DenseMat::from_pack(pack, &format!("{base}.input_mix_weight_up"))?;
        let block_inject_emu = DenseMat::from_pack(pack, &format!("{base}.block_inject_weight"))?;

        let flat = down.in_features();
        let lowrank = down.out_features();
        let n_streams = block_inject.out_features();
        if flat % n_streams != 0 {
            bail!(
                "hc weights {base}: flat width {flat} is not divisible by stream count {n_streams}"
            );
        }
        let hidden = flat / n_streams;
        if up.out_features() != flat || up.in_features() != lowrank {
            bail!(
                "hc weights {base}: up shape [{}, {}] does not match [{flat}, {lowrank}]",
                up.out_features(),
                up.in_features()
            );
        }
        if block_inject.in_features() != flat {
            bail!(
                "hc weights {base}: inject input {} does not match {flat}",
                block_inject.in_features()
            );
        }
        let norm_name = format!("{base}.hc_norm.weight");
        let norm_weight = load_bf16_vector(pack, &norm_name, flat)?;
        Ok(Self {
            config: HcConfig {
                hidden,
                n_streams,
                lowrank,
            },
            eps: 1e-6,
            norm_weight,
            down,
            up,
            block_inject,
            down_emu,
            up_emu,
            block_inject_emu,
        })
    }

    pub fn config(&self) -> &HcConfig {
        &self.config
    }
}

fn load_bf16_vector(pack: &Pack, name: &str, expected: usize) -> Result<Vec<f32>> {
    let (file, meta) = pack
        .tensor(name)
        .with_context(|| format!("missing tensor {name}"))?;
    if meta.dtype != DType::BF16 {
        bail!("{name} must have dtype BF16, got {:?}", meta.dtype);
    }
    if meta.shape.as_slice() != [expected] {
        bail!("{name} must have shape [{expected}], got {:?}", meta.shape);
    }
    let bytes = file.view_bytes(name)?;
    Ok(bytes
        .chunks_exact(2)
        .map(|chunk| half::bf16::from_bits(u16::from_le_bytes([chunk[0], chunk[1]])).to_f32())
        .collect())
}

/// Read a hyper-connection stream for `rows` tokens.
///
/// Input has shape `[rows, n_streams * hidden]`. The returned tuple contains
/// `mixed` with shape `[rows, hidden]` and `inject` with shape
/// `[rows, n_streams]`.
///
/// Every step materializes the BF16 tensor the reference holds at that point
/// (`qwen4_exp.py:1349-1365`): the grouped norm, both dense matmuls, the
/// silu/sigmoid activations, the stream product and the `mx.mean` over the
/// streams, plus the block-inject projection and its `2·sigmoid(logits/4)`.
/// The dense matmuls themselves are sequential f32 dots with one BF16 store,
/// which is what `DenseBf16::forward` accumulates.
pub fn hc_read(
    weights: &HcWeights<'_>,
    hyper: &[f32],
    rows: usize,
) -> Result<(Vec<f32>, Vec<f32>)> {
    hc_read_with_precision(weights, hyper, rows, Precision::Bf16Emu)
}

/// `hc_read` with an explicit arithmetic precision mode.
pub fn hc_read_with_precision(
    weights: &HcWeights<'_>,
    hyper: &[f32],
    rows: usize,
    precision: Precision,
) -> Result<(Vec<f32>, Vec<f32>)> {
    if rows == 0 {
        bail!("hc read: rows must be non-zero");
    }
    let cfg = &weights.config;
    let flat = cfg.flat();
    let expected = rows
        .checked_mul(flat)
        .context("hc read: input length overflow")?;
    if hyper.len() != expected {
        bail!(
            "hc read: got {} values, expected {expected} for [rows={rows}, flat={flat}]",
            hyper.len()
        );
    }

    let mut normed = Vec::with_capacity(hyper.len());
    for row in hyper.chunks_exact(flat) {
        if precision == Precision::Bf16Emu {
            normed.extend(emu::grouped_rms_norm(
                row,
                &weights.norm_weight,
                cfg.hidden,
                weights.eps,
            ));
        } else {
            normed.extend(crate::ops::grouped_rmsnorm(
                row,
                &weights.norm_weight,
                cfg.hidden,
                weights.eps,
            ));
        }
    }

    // `mix = nn.silu(down(normed) / hc_count)`: matmul store, division and
    // silu are separate BF16 kernels in the reference.
    let mut lowrank = match precision {
        Precision::F32 => weights.down.forward(&normed, rows),
        Precision::Bf16Emu => dense::matmul(&weights.down_emu, &normed, rows),
    };
    for value in &mut lowrank {
        *value = round_scalar(*value / cfg.n_streams as f32, precision);
    }
    for value in &mut lowrank {
        *value = if precision == Precision::Bf16Emu {
            emu::silu_bf16(*value)
        } else {
            *value / (1.0 + (-*value).exp())
        };
    }
    let mut mix = match precision {
        Precision::F32 => weights.up.forward(&lowrank, rows),
        Precision::Bf16Emu => dense::matmul(&weights.up_emu, &lowrank, rows),
    };
    for value in &mut mix {
        *value = if precision == Precision::Bf16Emu {
            emu::sigmoid_bf16(*value)
        } else {
            1.0 / (1.0 + (-*value).exp())
        };
    }

    let mixed_len = rows
        .checked_mul(cfg.hidden)
        .context("hc read: mixed length overflow")?;
    let mut mixed = vec![0.0f32; mixed_len];
    for row in 0..rows {
        // `mx.mean(mix * grouped, axis=-2)`: the product rounds per element
        // and the mean adds the four streams sequentially in BF16.
        let mut product = vec![0.0f32; flat];
        for (value, (&gate, &normed)) in product
            .iter_mut()
            .zip(mix[row * flat..(row + 1) * flat].iter().zip(&normed[row * flat..(row + 1) * flat]))
        {
            *value = round_scalar(gate * normed, precision);
        }
        let averaged = if precision == Precision::Bf16Emu {
            emu::mean_streams(&product, cfg.n_streams, cfg.hidden)
        } else {
            let mut out = vec![0.0f32; cfg.hidden];
            for stream in 0..cfg.n_streams {
                for (out, value) in out
                    .iter_mut()
                    .zip(&product[stream * cfg.hidden..(stream + 1) * cfg.hidden])
                {
                    *out += *value;
                }
            }
            for value in &mut out {
                *value /= cfg.n_streams as f32;
            }
            out
        };
        mixed[row * cfg.hidden..(row + 1) * cfg.hidden].copy_from_slice(&averaged);
    }

    // `inject = 2.0 * sigmoid(block_inject(normed) / hc_count)`.
    let mut inject = match precision {
        Precision::F32 => weights.block_inject.forward(&normed, rows),
        Precision::Bf16Emu => dense::matmul(&weights.block_inject_emu, &normed, rows),
    };
    for value in &mut inject {
        *value = round_scalar(*value / cfg.n_streams as f32, precision);
    }
    for value in &mut inject {
        *value = if precision == Precision::Bf16Emu {
            round_scalar(2.0 * emu::sigmoid_bf16(*value), precision)
        } else {
            2.0 / (1.0 + (-*value).exp())
        };
    }
    Ok((mixed, inject))
}

/// Round at a tensor boundary (no-op in `F32`).
fn round_scalar(value: f32, precision: Precision) -> f32 {
    match precision {
        Precision::F32 => value,
        Precision::Bf16Emu => round_bf16(value),
    }
}

/// Write a block output back into the unnormalized hyper-connection streams.
///
/// Shapes are `[rows, n_streams * hidden]`, `[rows, hidden]`, and
/// `[rows, n_streams]`; `rows` is inferred from `inject`.
pub fn hc_write(
    hyper: &[f32],
    block_out: &[f32],
    inject: &[f32],
    n_streams: usize,
    hidden: usize,
) -> Result<Vec<f32>> {
    if n_streams == 0 || hidden == 0 {
        bail!("hc write: n_streams and hidden must be non-zero");
    }
    if inject.is_empty() || inject.len() % n_streams != 0 {
        bail!(
            "hc write: inject length {} is not a non-zero multiple of {n_streams}",
            inject.len()
        );
    }
    let rows = inject.len() / n_streams;
    let expected_block = rows
        .checked_mul(hidden)
        .context("hc write: block length overflow")?;
    let expected_hyper = expected_block
        .checked_mul(n_streams)
        .context("hc write: hyper length overflow")?;
    if block_out.len() != expected_block || hyper.len() != expected_hyper {
        bail!(
            "hc write: shapes do not match rows={rows}, n_streams={n_streams}, hidden={hidden}: hyper={}, block_out={}, inject={}",
            hyper.len(),
            block_out.len(),
            inject.len()
        );
    }

    let mut output = hyper.to_vec();
    for row in 0..rows {
        for stream in 0..n_streams {
            let gate = inject[row * n_streams + stream];
            let hyper_base = (row * n_streams + stream) * hidden;
            let block_base = row * hidden;
            for column in 0..hidden {
                // The reference materializes the broadcast product in BF16
                // before adding it to the unnormalized stream.
                let product = round_bf16(gate * block_out[block_base + column]);
                output[hyper_base + column] =
                    round_bf16(output[hyper_base + column] + product);
            }
        }
    }
    Ok(output)
}

#[cfg(test)]
mod read_write_tests {
    use super::*;

    fn bf16_bytes(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|&value| half::bf16::from_f32(value).to_le_bytes())
            .collect()
    }

    #[test]
    fn read_matches_independent_scalar_formula_for_multiple_rows() {
        let n_streams = 2;
        let hidden = 2;
        let lowrank = 2;
        let flat = n_streams * hidden;
        let rows = 2;
        let norm = vec![1.0; flat];
        let down_values = [0.5, -0.25, 0.125, 0.75, -0.5, 0.25, 1.0, 0.125];
        let up_values = [1.0, -1.0, 0.5, 2.0, -0.25, 0.75, 1.5, 0.125];
        let inject_values = [0.5, 0.25, -0.5, 1.0, -0.25, 0.75, 0.125, -1.0];
        let down_bytes = bf16_bytes(&down_values);
        let up_bytes = bf16_bytes(&up_values);
        let inject_bytes = bf16_bytes(&inject_values);
        let weights = HcWeights {
            config: HcConfig {
                hidden,
                n_streams,
                lowrank,
            },
            eps: 1e-6,
            norm_weight: norm.clone(),
            down: DenseBf16::from_bytes(&down_bytes, lowrank, flat).unwrap(),
            up: DenseBf16::from_bytes(&up_bytes, flat, lowrank).unwrap(),
            block_inject: DenseBf16::from_bytes(&inject_bytes, n_streams, flat).unwrap(),
            down_emu: DenseMat::from_bytes(&down_bytes, lowrank, flat).unwrap(),
            up_emu: DenseMat::from_bytes(&up_bytes, flat, lowrank).unwrap(),
            block_inject_emu: DenseMat::from_bytes(&inject_bytes, n_streams, flat).unwrap(),
        };
        let hyper = [1.0, 2.0, 3.0, 4.0, -2.0, 0.5, 1.5, -1.0];
        let (mixed, inject) = hc_read(&weights, &hyper, rows).unwrap();

        let mut expected_mixed = vec![0.0f32; rows * hidden];
        let mut expected_inject = vec![0.0f32; rows * n_streams];
        for row in 0..rows {
            let input = &hyper[row * flat..(row + 1) * flat];
            let mut normed = vec![0.0f32; flat];
            for stream in 0..n_streams {
                let base = stream * hidden;
                let sum_squares: f64 = input[base..base + hidden]
                    .iter()
                    .map(|value| (*value as f64) * (*value as f64))
                    .sum();
                let scale = 1.0 / (sum_squares / hidden as f64 + weights.eps as f64).sqrt();
                for column in 0..hidden {
                    let scaled = round_bf16((input[base + column] as f64 * scale) as f32);
                    normed[base + column] = round_bf16(scaled * norm[base + column]);
                }
            }
            let mut projected = vec![0.0f32; lowrank];
            for output in 0..lowrank {
                let dot = down_values[output * flat..(output + 1) * flat]
                    .iter()
                    .zip(&normed)
                    .map(|(weight, value)| weight * value)
                    .sum::<f32>();
                let z = round_bf16(dot / n_streams as f32);
                let exponential = round_bf16(z.abs().exp());
                let denominator = round_bf16(1.0 + exponential);
                let reciprocal = round_bf16(1.0 / denominator);
                let sigmoid = if z < 0.0 {
                    reciprocal
                } else {
                    round_bf16(1.0 - reciprocal)
                };
                projected[output] = round_bf16(z * sigmoid);
            }
            let mut gates = vec![0.0f32; flat];
            for output in 0..flat {
                let logit = up_values[output * lowrank..(output + 1) * lowrank]
                    .iter()
                    .zip(&projected)
                    .map(|(weight, value)| weight * value)
                    .sum::<f32>();
                let exponential = round_bf16(logit.abs().exp());
                let denominator = round_bf16(1.0 + exponential);
                let reciprocal = round_bf16(1.0 / denominator);
                gates[output] = if logit < 0.0 {
                    reciprocal
                } else {
                    round_bf16(1.0 - reciprocal)
                };
            }
            for column in 0..hidden {
                // mx.mean over the streams: sequential BF16 adds, exact /4.
                let mut total = round_bf16(gates[column] * normed[column]);
                for stream in 1..n_streams {
                    let index = stream * hidden + column;
                    total = round_bf16(total + round_bf16(gates[index] * normed[index]));
                }
                expected_mixed[row * hidden + column] =
                    round_bf16(total / n_streams as f32);
            }
            for stream in 0..n_streams {
                let logit = inject_values[stream * flat..(stream + 1) * flat]
                    .iter()
                    .zip(&normed)
                    .map(|(weight, value)| weight * value)
                    .sum::<f32>();
                let scaled = round_bf16(logit / n_streams as f32);
                let exponential = round_bf16(scaled.abs().exp());
                let denominator = round_bf16(1.0 + exponential);
                let reciprocal = round_bf16(1.0 / denominator);
                let sigmoid = if scaled < 0.0 {
                    reciprocal
                } else {
                    round_bf16(1.0 - reciprocal)
                };
                expected_inject[row * n_streams + stream] = round_bf16(2.0 * sigmoid);
            }
        }
        for (actual, expected) in mixed.iter().zip(&expected_mixed) {
            assert!((actual - expected).abs() <= 1e-6);
        }
        for (actual, expected) in inject.iter().zip(&expected_inject) {
            assert!((actual - expected).abs() <= 1e-6);
        }
        assert!(hc_read(&weights, &hyper[..hyper.len() - 1], rows).is_err());
        assert!(hc_read(&weights, &hyper, 0).is_err());
    }

    #[test]
    fn write_uses_unnormalized_streams_and_validates_shapes() {
        let hyper = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let block = [10.0, 20.0, 30.0, 40.0];
        let inject = [0.5, -1.0, 2.0, 0.25];
        let actual = hc_write(&hyper, &block, &inject, 2, 2).unwrap();
        assert_eq!(
            actual,
            vec![6.0, 12.0, -7.0, -16.0, 65.0, 86.0, 14.5, 18.0,]
        );
        assert!(hc_write(&hyper[..7], &block, &inject, 2, 2).is_err());
        assert!(hc_write(&hyper, &block, &inject[..3], 2, 2).is_err());
        assert!(hc_write(&hyper, &block, &inject, 0, 2).is_err());
    }
}
