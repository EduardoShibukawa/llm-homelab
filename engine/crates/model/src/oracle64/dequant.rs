use anyhow::{Context, Result, bail, ensure};
use loader::{DType, Pack, TensorMeta};
use rayon::prelude::*;

/// Affine-quantized matrix evaluated entirely in f64.
pub struct Linear64<'a> {
    weight: &'a [u8],
    scales: &'a [u8],
    biases: &'a [u8],
    out: usize,
    input: usize,
    kpacked: usize,
    groups: usize,
    group_size: usize,
    bits: usize,
}

impl<'a> Linear64<'a> {
    pub fn new(pack: &'a Pack, base: &str, group_size: usize) -> Result<Self> {
        let (wm, weight) = tensor(pack, &format!("{base}.weight"))?;
        let (sm, scales) = tensor(pack, &format!("{base}.scales"))?;
        let (bm, biases) = tensor(pack, &format!("{base}.biases"))?;
        ensure!(
            wm.dtype == DType::U32 && sm.dtype == DType::BF16 && bm.dtype == DType::BF16,
            "{base}: expected U32/BF16/BF16 quantized tensors"
        );
        ensure!(
            wm.shape.len() == 2 && sm.shape.len() == 2 && bm.shape == sm.shape,
            "{base}: expected 2-D weight/scales/biases"
        );
        Self::from_bytes(
            weight,
            scales,
            biases,
            wm.shape[0],
            wm.shape[1],
            sm.shape[1],
            group_size,
        )
        .with_context(|| format!("invalid oracle matrix {base}"))
    }

    pub fn expert(pack: &'a Pack, base: &str, expert: usize) -> Result<Self> {
        let (wm, weight) = tensor(pack, &format!("{base}.weight"))?;
        let (sm, scales) = tensor(pack, &format!("{base}.scales"))?;
        let (bm, biases) = tensor(pack, &format!("{base}.biases"))?;
        ensure!(
            wm.dtype == DType::U32 && sm.dtype == DType::BF16 && bm.dtype == DType::BF16,
            "{base}: expected U32/BF16/BF16 expert tensors"
        );
        ensure!(
            wm.shape.len() == 3 && sm.shape.len() == 3 && bm.shape == sm.shape,
            "{base}: expected 3-D expert weight/scales/biases"
        );
        let (experts, out, kpacked) = (wm.shape[0], wm.shape[1], wm.shape[2]);
        ensure!(
            expert < experts && sm.shape[0] == experts && sm.shape[1] == out,
            "{base}: invalid expert {expert} or scale shape"
        );
        let groups = sm.shape[2];
        let wstride = out * kpacked * 4;
        let sstride = out * groups * 2;
        let w = weight
            .get(expert * wstride..(expert + 1) * wstride)
            .context("expert weight slice out of bounds")?;
        let s = scales
            .get(expert * sstride..(expert + 1) * sstride)
            .context("expert scales slice out of bounds")?;
        let b = biases
            .get(expert * sstride..(expert + 1) * sstride)
            .context("expert biases slice out of bounds")?;
        Self::from_bytes(w, s, b, out, kpacked, groups, 64)
    }

    fn from_bytes(
        weight: &'a [u8],
        scales: &'a [u8],
        biases: &'a [u8],
        out: usize,
        kpacked: usize,
        groups: usize,
        group_size: usize,
    ) -> Result<Self> {
        ensure!(
            out > 0 && kpacked > 0 && groups > 0 && group_size > 0,
            "oracle matrix dimensions must be non-zero"
        );
        let input = groups
            .checked_mul(group_size)
            .context("matrix input overflow")?;
        let total_bits = kpacked.checked_mul(32).context("packed shape overflow")?;
        ensure!(total_bits % input == 0, "packed shape does not match input");
        let bits = total_bits / input;
        ensure!(
            bits == 4 || bits == 8,
            "only q4/q8 are supported, got {bits}"
        );
        ensure!(
            weight.len() == out * kpacked * 4
                && scales.len() == out * groups * 2
                && biases.len() == scales.len(),
            "quantized tensor byte length mismatch"
        );
        Ok(Self {
            weight,
            scales,
            biases,
            out,
            input,
            kpacked,
            groups,
            group_size,
            bits,
        })
    }

    pub fn dims(&self) -> (usize, usize, usize) {
        (self.out, self.input, self.bits)
    }

    pub fn forward(&self, x: &[f64]) -> Result<Vec<f64>> {
        ensure!(
            x.len() == self.input,
            "matrix input {} != {}",
            x.len(),
            self.input
        );
        Ok((0..self.out)
            .into_par_iter()
            .map(|row| self.dot_row(row, x))
            .collect())
    }

    /// Decode one row. This is used for embedding gathers and never for a full matrix.
    pub fn row(&self, row: usize) -> Result<Vec<f64>> {
        ensure!(
            row < self.out,
            "matrix row {row} is outside 0..{}",
            self.out
        );
        Ok((0..self.input)
            .map(|column| self.value(row, column))
            .collect())
    }

    fn dot_row(&self, row: usize, x: &[f64]) -> f64 {
        let mut sum = 0.0f64;
        for group in 0..self.groups {
            let offset = (row * self.groups + group) * 2;
            let scale = bf16_at(self.scales, offset);
            let bias = bf16_at(self.biases, offset);
            let start = group * self.group_size;
            for column in start..start + self.group_size {
                let values_per_word = 32 / self.bits;
                let word_offset = (row * self.kpacked + column / values_per_word) * 4;
                let word = u32::from_le_bytes(
                    self.weight[word_offset..word_offset + 4]
                        .try_into()
                        .expect("validated packed word width"),
                );
                let mask = (1u32 << self.bits) - 1;
                let q = ((word >> ((column % values_per_word) * self.bits)) & mask) as f64;
                sum += (q * scale + bias) * x[column];
            }
        }
        sum
    }

    fn value(&self, row: usize, column: usize) -> f64 {
        let group = column / self.group_size;
        let offset = (row * self.groups + group) * 2;
        let scale = bf16_at(self.scales, offset);
        let bias = bf16_at(self.biases, offset);
        let values_per_word = 32 / self.bits;
        let word_offset = (row * self.kpacked + column / values_per_word) * 4;
        let word = u32::from_le_bytes(
            self.weight[word_offset..word_offset + 4]
                .try_into()
                .expect("validated packed word width"),
        );
        let mask = (1u32 << self.bits) - 1;
        let q = ((word >> ((column % values_per_word) * self.bits)) & mask) as f64;
        q * scale + bias
    }
}

/// BF16 dense matrix with f64 conversion and accumulation.
pub struct Dense64<'a> {
    weight: &'a [u8],
    out: usize,
    input: usize,
}
impl<'a> Dense64<'a> {
    pub fn new(pack: &'a Pack, base: &str) -> Result<Self> {
        let name = format!("{base}.weight");
        let (meta, weight) = tensor(pack, &name)?;
        ensure!(
            meta.dtype == DType::BF16 && meta.shape.len() == 2,
            "{name}: expected a 2-D BF16 tensor"
        );
        Ok(Self {
            weight,
            out: meta.shape[0],
            input: meta.shape[1],
        })
    }
    pub fn dims(&self) -> (usize, usize) {
        (self.out, self.input)
    }
    pub fn forward(&self, x: &[f64]) -> Result<Vec<f64>> {
        ensure!(
            x.len() == self.input,
            "dense input {} != {}",
            x.len(),
            self.input
        );
        Ok((0..self.out)
            .into_par_iter()
            .map(|row| {
                let start = row * self.input * 2;
                (0..self.input)
                    .map(|column| bf16_at(self.weight, start + column * 2) * x[column])
                    .sum()
            })
            .collect())
    }
}

pub fn tensor<'a>(pack: &'a Pack, name: &str) -> Result<(&'a TensorMeta, &'a [u8])> {
    let (file, meta) = pack
        .tensor(name)
        .with_context(|| format!("missing tensor {name}"))?;
    Ok((meta, file.view_bytes(name)?))
}

pub fn bf16_at(bytes: &[u8], offset: usize) -> f64 {
    half::bf16::from_bits(u16::from_le_bytes([bytes[offset], bytes[offset + 1]])).to_f32() as f64
}

pub fn float_tensor(pack: &Pack, name: &str, shape: &[usize]) -> Result<Vec<f64>> {
    let (meta, bytes) = tensor(pack, name)?;
    ensure!(
        meta.shape == shape,
        "{name}: shape {:?} != {shape:?}",
        meta.shape
    );
    let values = match meta.dtype {
        DType::BF16 => bytes
            .chunks_exact(2)
            .map(|b| half::bf16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32() as f64)
            .collect(),
        DType::F16 => bytes
            .chunks_exact(2)
            .map(|b| half::f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32() as f64)
            .collect(),
        DType::F32 => bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().expect("four-byte chunk")) as f64)
            .collect(),
        other => bail!("{name}: unsupported float dtype {other:?}"),
    };
    Ok(values)
}

pub fn i64_tensor(pack: &Pack, name: &str, len: usize) -> Result<Vec<i64>> {
    let (meta, bytes) = tensor(pack, name)?;
    ensure!(
        meta.dtype == DType::I64 && meta.shape == [len],
        "{name}: invalid I64 tensor"
    );
    Ok(bytes
        .chunks_exact(8)
        .map(|b| i64::from_le_bytes(b.try_into().expect("eight-byte chunk")))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantized_dot_uses_exact_affine_values_in_f64() {
        let packed = 0x8765_4321u32;
        let weight = packed.to_le_bytes();
        let scale = half::bf16::from_f32(0.333).to_le_bytes();
        let bias = half::bf16::from_f32(-0.125).to_le_bytes();
        let matrix = Linear64::from_bytes(&weight, &scale, &bias, 1, 1, 1, 8).unwrap();
        let input: Vec<f64> = (1..=8).map(|x| x as f64 + 0.1).collect();
        let scale = half::bf16::from_f32(0.333).to_f32() as f64;
        let bias = half::bf16::from_f32(-0.125).to_f32() as f64;
        let expected = (0..8)
            .map(|column| {
                let q = ((packed >> (column * 4)) & 0xf) as f64;
                (q * scale + bias) * input[column]
            })
            .sum::<f64>();
        assert_eq!(matrix.forward(&input).unwrap(), vec![expected]);
        let row = matrix.row(0).unwrap();
        assert_eq!(row.len(), 8);
        assert_eq!(row[7], 8.0 * scale + bias);
    }
}
