use super::dequant::{float_tensor, Linear64};
use super::ops::{l2_normalize, rms_norm, sigmoid, silu, softplus};
use anyhow::{ensure, Result};
use loader::Pack;

const HIDDEN: usize = 2048;
const KEY_HEADS: usize = 16;
const VALUE_HEADS: usize = 32;
const DIM: usize = 128;
const KEY_WIDTH: usize = KEY_HEADS * DIM;
const VALUE_WIDTH: usize = VALUE_HEADS * DIM;
const CONV_WIDTH: usize = 2 * KEY_WIDTH + VALUE_WIDTH;

#[derive(Clone)]
pub struct GdnState64 {
    conv: Vec<f64>,
    rec: Vec<f64>,
}
impl Default for GdnState64 {
    fn default() -> Self {
        Self {
            conv: vec![0.0; 3 * CONV_WIDTH],
            rec: vec![0.0; VALUE_HEADS * DIM * DIM],
        }
    }
}
impl GdnState64 {
    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

pub struct Gdn64<'a> {
    qkv: Linear64<'a>,
    z: Linear64<'a>,
    b: Linear64<'a>,
    a: Linear64<'a>,
    out: Linear64<'a>,
    conv_weight: Vec<f64>,
    a_log: Vec<f64>,
    dt_bias: Vec<f64>,
    norm: Vec<f64>,
}

impl<'a> Gdn64<'a> {
    pub fn load(pack: &'a Pack, layer: usize) -> Result<Self> {
        let base = format!("language_model.model.layers.{layer}.linear_attn");
        let qkv = Linear64::new(pack, &format!("{base}.in_proj_qkv"), 64)?;
        let z = Linear64::new(pack, &format!("{base}.in_proj_z"), 64)?;
        let b = Linear64::new(pack, &format!("{base}.in_proj_b"), 64)?;
        let a = Linear64::new(pack, &format!("{base}.in_proj_a"), 64)?;
        let out = Linear64::new(pack, &format!("{base}.out_proj"), 64)?;
        ensure!(
            qkv.dims() == (CONV_WIDTH, HIDDEN, 4)
                && z.dims() == (VALUE_WIDTH, HIDDEN, 4)
                && b.dims() == (VALUE_HEADS, HIDDEN, 4)
                && a.dims() == (VALUE_HEADS, HIDDEN, 4)
                && out.dims() == (HIDDEN, VALUE_WIDTH, 8),
            "invalid GDN projection shapes"
        );
        let conv_weight =
            float_tensor(pack, &format!("{base}.conv1d.weight"), &[CONV_WIDTH, 4, 1])?;
        let a_log = float_tensor(pack, &format!("{base}.A_log"), &[VALUE_HEADS])?;
        let dt_bias = float_tensor(pack, &format!("{base}.dt_bias"), &[VALUE_HEADS])?;
        let norm = float_tensor(pack, &format!("{base}.norm.weight"), &[DIM])?;
        Ok(Self {
            qkv,
            z,
            b,
            a,
            out,
            conv_weight,
            a_log,
            dt_bias,
            norm,
        })
    }

    pub fn forward(&self, x: &[f64], state: &mut GdnState64) -> Result<Vec<f64>> {
        ensure!(x.len() == HIDDEN, "GDN input must have {HIDDEN} values");
        let qkv = self.qkv.forward(x)?;
        let z = self.z.forward(x)?;
        let a = self.a.forward(x)?;
        let b = self.b.forward(x)?;
        let mut activated = vec![0.0; CONV_WIDTH];
        for channel in 0..CONV_WIDTH {
            let mut sum = 0.0;
            for tap in 0..3 {
                sum += state.conv[tap * CONV_WIDTH + channel] * self.conv_weight[channel * 4 + tap];
            }
            sum += qkv[channel] * self.conv_weight[channel * 4 + 3];
            activated[channel] = silu(sum);
        }
        state.conv.copy_within(CONV_WIDTH.., 0);
        state.conv[2 * CONV_WIDTH..].copy_from_slice(&qkv);

        let mut q = activated[..KEY_WIDTH].to_vec();
        let mut k = activated[KEY_WIDTH..2 * KEY_WIDTH].to_vec();
        let v = &activated[2 * KEY_WIDTH..];
        for head in 0..KEY_HEADS {
            l2_normalize(
                &mut q[head * DIM..(head + 1) * DIM],
                (DIM as f64).powf(-0.5),
            );
            l2_normalize(&mut k[head * DIM..(head + 1) * DIM], 1.0);
        }
        let mut y = vec![0.0; VALUE_WIDTH];
        for head in 0..VALUE_HEADS {
            let decay = (-self.a_log[head].exp() * softplus(a[head] + self.dt_bias[head])).exp();
            let beta = sigmoid(b[head]);
            let qk_head = head / 2;
            for value_dim in 0..DIM {
                let state_start = (head * DIM + value_dim) * DIM;
                let row = &mut state.rec[state_start..state_start + DIM];
                let key = &k[qk_head * DIM..(qk_head + 1) * DIM];
                for value in row.iter_mut() {
                    *value *= decay;
                }
                let kv = row.iter().zip(key).map(|(s, k)| s * k).sum::<f64>();
                let delta = (v[head * DIM + value_dim] - kv) * beta;
                let query = &q[qk_head * DIM..(qk_head + 1) * DIM];
                let mut output = 0.0;
                for column in 0..DIM {
                    row[column] += delta * key[column];
                    output += row[column] * query[column];
                }
                y[head * DIM + value_dim] = output;
            }
        }
        let mut gated = vec![0.0; VALUE_WIDTH];
        for head in 0..VALUE_HEADS {
            let range = head * DIM..(head + 1) * DIM;
            let normalized = rms_norm(&y[range.clone()], &self.norm, 1e-6)?;
            for column in 0..DIM {
                gated[head * DIM + column] = normalized[column] * sigmoid(z[head * DIM + column]);
            }
        }
        self.out.forward(&gated)
    }
}
