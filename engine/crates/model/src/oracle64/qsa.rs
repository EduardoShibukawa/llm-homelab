use super::dequant::{float_tensor, Linear64};
use super::ops::{dot, rms_norm, sigmoid, softmax};
use anyhow::{ensure, Result};
use loader::Pack;

const HIDDEN: usize = 2048;
const HEADS: usize = 16;
const KV_HEADS: usize = 2;
const DIM: usize = 256;
const ROTARY: usize = 64;

#[derive(Default)]
pub struct QsaState64 {
    keys: Vec<f64>,
    values: Vec<f64>,
}
impl QsaState64 {
    pub fn reset(&mut self) {
        self.keys.clear();
        self.values.clear();
    }
    pub fn len(&self) -> usize {
        self.keys.len() / (KV_HEADS * DIM)
    }
}

pub struct Qsa64<'a> {
    q: Linear64<'a>,
    k: Linear64<'a>,
    v: Linear64<'a>,
    out: Linear64<'a>,
    q_norm: Vec<f64>,
    k_norm: Vec<f64>,
}

impl<'a> Qsa64<'a> {
    pub fn load(pack: &'a Pack, layer: usize) -> Result<Self> {
        let base = format!("language_model.model.layers.{layer}.self_attn");
        let q = Linear64::new(pack, &format!("{base}.q_proj"), 64)?;
        let k = Linear64::new(pack, &format!("{base}.k_proj"), 64)?;
        let v = Linear64::new(pack, &format!("{base}.v_proj"), 64)?;
        let out = Linear64::new(pack, &format!("{base}.o_proj"), 64)?;
        ensure!(
            q.dims() == (HEADS * DIM * 2, HIDDEN, 8)
                && k.dims() == (KV_HEADS * DIM, HIDDEN, 8)
                && v.dims() == (KV_HEADS * DIM, HIDDEN, 8)
                && out.dims() == (HIDDEN, HEADS * DIM, 8),
            "invalid QSA projection shapes"
        );
        let q_norm = float_tensor(pack, &format!("{base}.q_norm.weight"), &[DIM])?;
        let k_norm = float_tensor(pack, &format!("{base}.k_norm.weight"), &[DIM])?;
        Ok(Self {
            q,
            k,
            v,
            out,
            q_norm,
            k_norm,
        })
    }

    pub fn forward(&self, x: &[f64], state: &mut QsaState64) -> Result<Vec<f64>> {
        ensure!(x.len() == HIDDEN, "QSA input must have {HIDDEN} values");
        ensure!(state.len() < 2048, "QSA oracle context exceeds 2048 tokens");
        let position = state.len();
        let projected = self.q.forward(x)?;
        let mut keys = self.k.forward(x)?;
        let values = self.v.forward(x)?;
        let mut queries = vec![0.0; HEADS * DIM];
        let mut gates = vec![0.0; HEADS * DIM];
        for head in 0..HEADS {
            let source = head * DIM * 2;
            queries[head * DIM..(head + 1) * DIM].copy_from_slice(&projected[source..source + DIM]);
            gates[head * DIM..(head + 1) * DIM]
                .copy_from_slice(&projected[source + DIM..source + 2 * DIM]);
            let normalized = rms_norm(&queries[head * DIM..(head + 1) * DIM], &self.q_norm, 1e-6)?;
            queries[head * DIM..(head + 1) * DIM].copy_from_slice(&normalized);
            rope(&mut queries[head * DIM..(head + 1) * DIM], position);
        }
        for head in 0..KV_HEADS {
            let normalized = rms_norm(&keys[head * DIM..(head + 1) * DIM], &self.k_norm, 1e-6)?;
            keys[head * DIM..(head + 1) * DIM].copy_from_slice(&normalized);
            rope(&mut keys[head * DIM..(head + 1) * DIM], position);
        }
        state.keys.extend_from_slice(&keys);
        state.values.extend_from_slice(&values);
        let visible = state.len();
        let mut attended = vec![0.0; HEADS * DIM];
        for head in 0..HEADS {
            let kv_head = head / (HEADS / KV_HEADS);
            let query = &queries[head * DIM..(head + 1) * DIM];
            let mut scores = Vec::with_capacity(visible);
            for token in 0..visible {
                let start = (token * KV_HEADS + kv_head) * DIM;
                scores.push(dot(query, &state.keys[start..start + DIM]) / 16.0);
            }
            let probabilities = softmax(&scores)?;
            for token in 0..visible {
                let start = (token * KV_HEADS + kv_head) * DIM;
                for column in 0..DIM {
                    attended[head * DIM + column] +=
                        probabilities[token] * state.values[start + column];
                }
            }
            for column in 0..DIM {
                let index = head * DIM + column;
                attended[index] *= sigmoid(gates[index]);
            }
        }
        self.out.forward(&attended)
    }
}

fn rope(x: &mut [f64], position: usize) {
    let original = x[..ROTARY].to_vec();
    for index in 0..ROTARY {
        let frequency = index % (ROTARY / 2);
        let inverse = 1.0 / 10_000_000f64.powf((2 * frequency) as f64 / ROTARY as f64);
        let angle = position as f64 * inverse;
        let rotated = if index < ROTARY / 2 {
            -original[index + ROTARY / 2]
        } else {
            original[index - ROTARY / 2]
        };
        x[index] = original[index] * angle.cos() + rotated * angle.sin();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rope_zero_is_identity_and_preserves_norm() {
        let mut x: Vec<f64> = (0..DIM).map(|i| i as f64 / 100.0).collect();
        let original = x.clone();
        rope(&mut x, 0);
        assert_eq!(x, original);
        rope(&mut x, 7);
        let a = original[..ROTARY].iter().map(|v| v * v).sum::<f64>();
        let b = x[..ROTARY].iter().map(|v| v * v).sum::<f64>();
        assert!((a - b).abs() < 1e-12);
    }
}
