use super::dequant::{bf16_at, float_tensor, i64_tensor, tensor, Dense64};
use super::ops::{dot, grouped_rms_norm, sigmoid, silu};
use anyhow::{ensure, Result};
use loader::{DType, Pack};

const HIDDEN: usize = 2048;
const STREAMS: usize = 4;
const FLAT: usize = HIDDEN * STREAMS;
const HEADS: usize = 16;
const HEAD_DIM: usize = 128;
const EOS: i64 = 248044;

pub struct PleState64 {
    conv: Vec<f64>,
    history: [i64; 2],
}
impl Default for PleState64 {
    fn default() -> Self {
        Self {
            conv: vec![0.0; 9 * FLAT],
            history: [EOS; 2],
        }
    }
}
impl PleState64 {
    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

struct Constants {
    multipliers: Vec<i64>,
    sizes: Vec<i64>,
    offsets: Vec<i64>,
}
impl Constants {
    fn rows(&self, id: u32, previous: [i64; 2]) -> Result<[i64; HEADS]> {
        ensure!(
            self.multipliers.len() == 3
                && self.sizes.len() == HEADS
                && self.offsets.len() == HEADS
                && self.sizes.iter().all(|&x| x > 0),
            "invalid PLE n-gram constants"
        );
        let history = [previous[0], previous[1], i64::from(id)];
        let mut shifted = vec![vec![EOS; 3]; 3];
        shifted[0].copy_from_slice(&history);
        for shift in 1..=2 {
            for position in 0..3 {
                let segment = history[..position]
                    .iter()
                    .rposition(|&x| x == EOS)
                    .map_or(0, |p| p + 1);
                if position >= shift && position - segment >= shift {
                    shifted[shift][position] = history[position - shift];
                }
            }
        }
        let mut rows = [0i64; HEADS];
        for order in 2..=3usize {
            let mut mixed = shifted[0][2].wrapping_mul(self.multipliers[0]);
            for part in 1..order {
                mixed ^= shifted[part][2].wrapping_mul(self.multipliers[part]);
            }
            for head in (order - 2) * 8..(order - 1) * 8 {
                rows[head] = mixed.rem_euclid(self.sizes[head]) + self.offsets[head];
            }
        }
        Ok(rows)
    }
}

struct Sidecar<'a> {
    weight: &'a [u8],
    scales: &'a [u8],
    biases: &'a [u8],
    rows: usize,
}
impl<'a> Sidecar<'a> {
    fn load(pack: &'a Pack) -> Result<Self> {
        let (wm, weight) = tensor(pack, "ngram.weight")?;
        let (sm, scales) = tensor(pack, "ngram.scales")?;
        let (bm, biases) = tensor(pack, "ngram.biases")?;
        ensure!(
            wm.dtype == DType::U32
                && sm.dtype == DType::BF16
                && bm.dtype == DType::BF16
                && wm.shape.len() == 2
                && wm.shape[1] == 16
                && sm.shape == [wm.shape[0], 4]
                && bm.shape == sm.shape,
            "invalid n-gram sidecar"
        );
        Ok(Self {
            weight,
            scales,
            biases,
            rows: wm.shape[0],
        })
    }
    fn gather(&self, rows: &[i64; HEADS]) -> Result<Vec<f64>> {
        let mut output = vec![0.0; HEADS * HEAD_DIM];
        for (index, &row) in rows.iter().enumerate() {
            ensure!(
                row >= 0 && (row as usize) < self.rows,
                "n-gram row {row} out of bounds"
            );
            let row = row as usize;
            for word_index in 0..16 {
                let offset = (row * 16 + word_index) * 4;
                let word = u32::from_le_bytes(
                    self.weight[offset..offset + 4]
                        .try_into()
                        .expect("validated sidecar word"),
                );
                let group = word_index / 4;
                let scale = bf16_at(self.scales, (row * 4 + group) * 2);
                let bias = bf16_at(self.biases, (row * 4 + group) * 2);
                for lane in 0..8 {
                    let q = ((word >> (lane * 4)) & 0xf) as f64;
                    output[index * HEAD_DIM + word_index * 8 + lane] = q * scale + bias;
                }
            }
        }
        Ok(output)
    }
}

pub struct Ple64<'a> {
    key: Dense64<'a>,
    value: Dense64<'a>,
    norm_key: Vec<f64>,
    norm_query: Vec<f64>,
    norm_conv: Vec<f64>,
    conv_weight: Vec<f64>,
    constants: Constants,
    sidecar: Sidecar<'a>,
}
impl<'a> Ple64<'a> {
    pub fn load(pack: &'a Pack, layer: usize) -> Result<Self> {
        let base = format!("language_model.model.layers.{layer}.ple");
        let key = Dense64::new(pack, &format!("{base}.key_proj"))?;
        let value = Dense64::new(pack, &format!("{base}.value_proj"))?;
        ensure!(
            key.dims() == (FLAT, HIDDEN) && value.dims() == (HIDDEN, HIDDEN),
            "invalid PLE projection shapes"
        );
        let norm_key = float_tensor(pack, &format!("{base}.norm_key.weight"), &[FLAT])?;
        let norm_query = float_tensor(pack, &format!("{base}.norm_query.weight"), &[FLAT])?;
        let norm_conv = float_tensor(pack, &format!("{base}.norm_conv.weight"), &[FLAT])?;
        let conv_weight = float_tensor(pack, &format!("{base}.conv_weight"), &[FLAT, 4, 1])?;
        let eb = format!("{base}.ple_embedding");
        let constants = Constants {
            multipliers: i64_tensor(pack, &format!("{eb}.layer_multipliers"), 3)?,
            sizes: i64_tensor(pack, &format!("{eb}.ngram_heads_vocab_sizes"), HEADS)?,
            offsets: i64_tensor(pack, &format!("{eb}.ngram_heads_offsets"), HEADS)?,
        };
        let sidecar = Sidecar::load(pack)?;
        Ok(Self {
            key,
            value,
            norm_key,
            norm_query,
            norm_conv,
            conv_weight,
            constants,
            sidecar,
        })
    }

    pub fn forward(&self, hyper: &[f64], id: u32, state: &mut PleState64) -> Result<Vec<f64>> {
        ensure!(hyper.len() == FLAT, "PLE input must have {FLAT} values");
        let rows = self.constants.rows(id, state.history)?;
        let embedding = self.sidecar.gather(&rows)?;
        let key = grouped_rms_norm(&self.key.forward(&embedding)?, &self.norm_key, HIDDEN, 1e-6)?;
        let value = self.value.forward(&embedding)?;
        let query = grouped_rms_norm(hyper, &self.norm_query, HIDDEN, 1e-6)?;
        let mut gated = vec![0.0; FLAT];
        for stream in 0..STREAMS {
            let range = stream * HIDDEN..(stream + 1) * HIDDEN;
            let raw = dot(&key[range.clone()], &query[range]) / (HIDDEN as f64).sqrt();
            let gate = raw.abs().max(1e-6).sqrt() * raw.signum();
            let gain = sigmoid(gate);
            for column in 0..HIDDEN {
                gated[stream * HIDDEN + column] = value[column] * gain;
            }
        }
        let normalized = grouped_rms_norm(&gated, &self.norm_conv, HIDDEN, 1e-6)?;
        let mut output = gated;
        for channel in 0..FLAT {
            let mut convolution = normalized[channel] * self.conv_weight[channel * 4 + 3];
            for tap in 0..3 {
                convolution +=
                    state.conv[tap * 3 * FLAT + channel] * self.conv_weight[channel * 4 + tap];
            }
            output[channel] += silu(convolution);
        }
        state.conv.copy_within(FLAT.., 0);
        state.conv[8 * FLAT..].copy_from_slice(&normalized);
        state.history = [state.history[1], i64::from(id)];
        Ok(output)
    }
}
