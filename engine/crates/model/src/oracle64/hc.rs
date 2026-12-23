use super::dequant::{Dense64, float_tensor};
use super::ops::{grouped_rms_norm, sigmoid, silu};
use anyhow::{Result, ensure};
use loader::Pack;

pub const HIDDEN: usize = 2048;
pub const STREAMS: usize = 4;
pub const FLAT: usize = HIDDEN * STREAMS;
const LOWRANK: usize = 256;
const EPS: f64 = 1e-6;

pub struct Hc64<'a> {
    norm: Vec<f64>,
    down: Dense64<'a>,
    up: Dense64<'a>,
    inject: Dense64<'a>,
}

impl<'a> Hc64<'a> {
    pub fn load(pack: &'a Pack, layer: usize, which: &str) -> Result<Self> {
        let base = format!("language_model.model.layers.{layer}.{which}_hyper_connection");
        let down = Dense64::new(pack, &format!("{base}.input_mix_weight_down"))?;
        let up = Dense64::new(pack, &format!("{base}.input_mix_weight_up"))?;
        let inject = Dense64::new(pack, &format!("{base}.block_inject_weight"))?;
        ensure!(
            down.dims() == (LOWRANK, FLAT)
                && up.dims() == (FLAT, LOWRANK)
                && inject.dims() == (STREAMS, FLAT),
            "invalid HC shapes in {base}"
        );
        let norm = float_tensor(pack, &format!("{base}.hc_norm.weight"), &[FLAT])?;
        Ok(Self {
            norm,
            down,
            up,
            inject,
        })
    }

    pub fn read(&self, hyper: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
        ensure!(hyper.len() == FLAT, "HC input must have {FLAT} values");
        let normed = grouped_rms_norm(hyper, &self.norm, HIDDEN, EPS)?;
        let mixed = mix_streams(&normed, &self.down, &self.up)?;
        let injection = self.inject.forward(&normed)?;
        Ok((
            mixed,
            injection
                .into_iter()
                .map(|x| 2.0 * sigmoid(x / STREAMS as f64))
                .collect(),
        ))
    }
}

pub struct Mixer64<'a> {
    norm: Vec<f64>,
    down: Dense64<'a>,
    up: Dense64<'a>,
}
impl<'a> Mixer64<'a> {
    pub fn load(pack: &'a Pack) -> Result<Self> {
        let base = "language_model.model.hyper_connection_mixer";
        let down = Dense64::new(pack, &format!("{base}.input_mix_weight_down"))?;
        let up = Dense64::new(pack, &format!("{base}.input_mix_weight_up"))?;
        ensure!(
            down.dims() == (LOWRANK, FLAT) && up.dims() == (FLAT, LOWRANK),
            "invalid top mixer shapes"
        );
        let norm = float_tensor(pack, &format!("{base}.hc_norm.weight"), &[FLAT])?;
        Ok(Self { norm, down, up })
    }
    pub fn forward(&self, hyper: &[f64]) -> Result<Vec<f64>> {
        ensure!(hyper.len() == FLAT, "mixer input must have {FLAT} values");
        let normed = grouped_rms_norm(hyper, &self.norm, HIDDEN, EPS)?;
        mix_streams(&normed, &self.down, &self.up)
    }
}

fn mix_streams(normed: &[f64], down: &Dense64<'_>, up: &Dense64<'_>) -> Result<Vec<f64>> {
    let projected = down.forward(normed)?;
    let low: Vec<f64> = projected
        .into_iter()
        .map(|x| silu(x / STREAMS as f64))
        .collect();
    let gates: Vec<f64> = up.forward(&low)?.into_iter().map(sigmoid).collect();
    let mut mixed = vec![0.0; HIDDEN];
    for stream in 0..STREAMS {
        for column in 0..HIDDEN {
            let index = stream * HIDDEN + column;
            mixed[column] += gates[index] * normed[index];
        }
    }
    for value in &mut mixed {
        *value /= STREAMS as f64;
    }
    Ok(mixed)
}

pub fn write(hyper: &[f64], block: &[f64], inject: &[f64]) -> Result<Vec<f64>> {
    ensure!(
        hyper.len() == FLAT && block.len() == HIDDEN && inject.len() == STREAMS,
        "HC write shape mismatch"
    );
    let mut output = hyper.to_vec();
    for stream in 0..STREAMS {
        for column in 0..HIDDEN {
            let index = stream * HIDDEN + column;
            output[index] += inject[stream] * block[column];
        }
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn write_updates_unnormalized_streams() {
        let h = vec![1.0; FLAT];
        let b = vec![2.0; HIDDEN];
        let out = write(&h, &b, &[0.5, 1.0, 2.0, -1.0]).unwrap();
        assert_eq!(out[0], 2.0);
        assert_eq!(out[HIDDEN], 3.0);
        assert_eq!(out[2 * HIDDEN], 5.0);
        assert_eq!(out[3 * HIDDEN], -1.0);
    }
}
