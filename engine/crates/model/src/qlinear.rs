use anyhow::{Context, Result, bail};
use loader::{DType, Pack, TensorMeta};
use rayon::prelude::*;

const RAYON_OUTPUT_ROWS: usize = 64;

/// Affine-quantized matrix stored as packed U32 words and BF16 scales/biases.
/// Weight rows are read directly from the pack's memory maps.
pub struct QLinear<'a> {
    weight: &'a [u8],
    scales: &'a [u8],
    biases: &'a [u8],
    out: usize,
    kpacked: usize,
    groups: usize,
    group_size: usize,
    input: usize,
    bits: u8,
}

impl<'a> QLinear<'a> {
    /// Open a 2-D quantized tensor using `base.weight`, `base.scales`, and
    /// `base.biases`. `group_size` comes from the model quantization config.
    pub fn new(pack: &'a Pack, base: &str, group_size: usize) -> Result<Self> {
        let weight_name = format!("{base}.weight");
        let scales_name = format!("{base}.scales");
        let biases_name = format!("{base}.biases");
        let (weight_meta, weight) = tensor(pack, &weight_name)?;
        let (scales_meta, scales) = tensor(pack, &scales_name)?;
        let (biases_meta, biases) = tensor(pack, &biases_name)?;
        if weight_meta.dtype != DType::U32 {
            bail!(
                "{weight_name} must have dtype U32, got {:?}",
                weight_meta.dtype
            );
        }
        if scales_meta.dtype != DType::BF16 || biases_meta.dtype != DType::BF16 {
            bail!(
                "{base} scales and biases must have dtype BF16, got {:?} and {:?}",
                scales_meta.dtype,
                biases_meta.dtype
            );
        }
        if weight_meta.shape.len() != 2 || scales_meta.shape.len() != 2 {
            bail!(
                "{base} must be 2-D, got weight {:?} and scales {:?}",
                weight_meta.shape,
                scales_meta.shape
            );
        }
        if biases_meta.shape != scales_meta.shape {
            bail!(
                "{base} bias shape {:?} does not match scales {:?}",
                biases_meta.shape,
                scales_meta.shape
            );
        }
        let out = weight_meta.shape[0];
        let kpacked = weight_meta.shape[1];
        if scales_meta.shape[0] != out {
            bail!(
                "{base} scales have {} output rows, expected {out}",
                scales_meta.shape[0]
            );
        }
        Self::from_bytes(
            weight,
            scales,
            biases,
            out,
            kpacked,
            scales_meta.shape[1],
            group_size,
        )
        .with_context(|| format!("invalid QLinear tensor {base}"))
    }

    /// Construct a QLinear over borrowed synthetic or manually sliced bytes.
    pub fn from_bytes(
        weight: &'a [u8],
        scales: &'a [u8],
        biases: &'a [u8],
        out: usize,
        kpacked: usize,
        groups: usize,
        group_size: usize,
    ) -> Result<Self> {
        if out == 0 || kpacked == 0 || groups == 0 || group_size == 0 {
            bail!("QLinear dimensions and group_size must be non-zero");
        }
        let input = groups
            .checked_mul(group_size)
            .context("QLinear input size overflow")?;
        let total_bits = kpacked
            .checked_mul(32)
            .context("QLinear packed bit count overflow")?;
        if total_bits % input != 0 {
            bail!(
                "QLinear shape is inconsistent: kpacked={kpacked}, groups={groups}, group_size={group_size}"
            );
        }
        let bits = total_bits / input;
        if !matches!(bits, 4 | 8) {
            bail!("QLinear supports 4-bit or 8-bit weights, inferred {bits}-bit");
        }
        let expected_weight = checked_byte_len(&[out, kpacked], 4, "weight")?;
        let expected_scales = checked_byte_len(&[out, groups], 2, "scales")?;
        if weight.len() != expected_weight {
            bail!(
                "QLinear weight byte length mismatch: got {}, expected {expected_weight}",
                weight.len()
            );
        }
        if scales.len() != expected_scales || biases.len() != expected_scales {
            bail!(
                "QLinear scale/bias byte length mismatch: got {}/{}, expected {expected_scales} each",
                scales.len(),
                biases.len()
            );
        }
        Ok(Self {
            weight,
            scales,
            biases,
            out,
            kpacked,
            groups,
            group_size,
            input,
            bits: bits as u8,
        })
    }

    /// Select expert `expert` from 3-D `[experts, out, kpacked]` tensors.
    ///
    /// MoE experts are 4-bit in this architecture, so their group size is
    /// inferred from the packed and scale shapes. Use
    /// `expert_with_group_size` when reading an explicitly configured variant.
    pub fn expert(pack: &'a Pack, base: &str, expert: usize) -> Result<Self> {
        Self::expert_impl(pack, base, expert, None)
    }

    /// Select an expert with an explicit group size from the model config.
    pub fn expert_with_group_size(
        pack: &'a Pack,
        base: &str,
        expert: usize,
        group_size: usize,
    ) -> Result<Self> {
        Self::expert_impl(pack, base, expert, Some(group_size))
    }

    fn expert_impl(
        pack: &'a Pack,
        base: &str,
        expert: usize,
        configured_group_size: Option<usize>,
    ) -> Result<Self> {
        let weight_name = format!("{base}.weight");
        let scales_name = format!("{base}.scales");
        let biases_name = format!("{base}.biases");
        let (weight_meta, all_weight) = tensor(pack, &weight_name)?;
        let (scales_meta, all_scales) = tensor(pack, &scales_name)?;
        let (biases_meta, all_biases) = tensor(pack, &biases_name)?;
        if weight_meta.dtype != DType::U32 {
            bail!(
                "{weight_name} must have dtype U32, got {:?}",
                weight_meta.dtype
            );
        }
        if scales_meta.dtype != DType::BF16 || biases_meta.dtype != DType::BF16 {
            bail!(
                "{base} scales and biases must have dtype BF16, got {:?} and {:?}",
                scales_meta.dtype,
                biases_meta.dtype
            );
        }
        if weight_meta.shape.len() != 3 || scales_meta.shape.len() != 3 {
            bail!(
                "{base} expert tensors must be 3-D, got weight {:?} and scales {:?}",
                weight_meta.shape,
                scales_meta.shape
            );
        }
        if biases_meta.shape != scales_meta.shape {
            bail!(
                "{base} bias shape {:?} does not match scales {:?}",
                biases_meta.shape,
                scales_meta.shape
            );
        }
        let experts = weight_meta.shape[0];
        let out = weight_meta.shape[1];
        let kpacked = weight_meta.shape[2];
        if expert >= experts {
            bail!("{base} expert index {expert} is outside 0..{experts}");
        }
        if scales_meta.shape[0] != experts || scales_meta.shape[1] != out {
            bail!(
                "{base} scale shape {:?} is inconsistent with weight {:?}",
                scales_meta.shape,
                weight_meta.shape
            );
        }
        let groups = scales_meta.shape[2];
        let group_size = match configured_group_size {
            Some(group_size) => group_size,
            None => {
                let numerator = kpacked
                    .checked_mul(32)
                    .context("expert packed bit count overflow")?;
                let denominator = groups
                    .checked_mul(4)
                    .context("expert group count overflow")?;
                if denominator == 0 || numerator % denominator != 0 {
                    bail!(
                        "cannot infer 4-bit expert group size for {base}: kpacked={kpacked}, groups={groups}"
                    );
                }
                numerator / denominator
            }
        };

        let weight_stride = checked_byte_len(&[out, kpacked], 4, "expert weight")?;
        let scales_stride = checked_byte_len(&[out, groups], 2, "expert scales")?;
        let weight_start = expert
            .checked_mul(weight_stride)
            .context("expert weight offset overflow")?;
        let scales_start = expert
            .checked_mul(scales_stride)
            .context("expert scales offset overflow")?;
        let weight = all_weight
            .get(weight_start..weight_start + weight_stride)
            .with_context(|| format!("expert weight slice is out of bounds for {base}"))?;
        let scales = all_scales
            .get(scales_start..scales_start + scales_stride)
            .with_context(|| format!("expert scales slice is out of bounds for {base}"))?;
        let biases = all_biases
            .get(scales_start..scales_start + scales_stride)
            .with_context(|| format!("expert biases slice is out of bounds for {base}"))?;
        Self::from_bytes(weight, scales, biases, out, kpacked, groups, group_size)
            .with_context(|| format!("invalid QLinear expert tensor {base}[{expert}]"))
    }

    pub fn in_features(&self) -> usize {
        self.input
    }

    pub fn out_features(&self) -> usize {
        self.out
    }

    pub fn group_size(&self) -> usize {
        self.group_size
    }

    pub fn bits(&self) -> u8 {
        self.bits
    }

    /// Number of mmap-backed bytes touched by a full forward pass.
    pub fn storage_bytes(&self) -> usize {
        self.weight.len() + self.scales.len() + self.biases.len()
    }

    /// Apply the matrix to `x` with shape `[rows, in_features]`.
    /// The result has row-major shape `[rows, out_features]`.
    pub fn forward(&self, x: &[f32], rows: usize) -> Vec<f32> {
        assert!(rows > 0, "QLinear::forward requires at least one row");
        let input_len = rows
            .checked_mul(self.input)
            .expect("QLinear input length overflow");
        assert_eq!(
            x.len(),
            input_len,
            "QLinear input length does not match [rows, in_features]"
        );
        let mut columns = vec![0.0f32; self.out * rows];
        let rayon_chunk_len = rows
            .checked_mul(RAYON_OUTPUT_ROWS)
            .expect("QLinear Rayon chunk length overflow");
        columns
            .par_chunks_mut(rayon_chunk_len)
            .enumerate()
            .for_each_init(
                || Vec::with_capacity(self.input),
                |decoded, (chunk_index, output_rows)| {
                    let first_output_row = chunk_index * RAYON_OUTPUT_ROWS;
                    for (offset, column) in output_rows.chunks_mut(rows).enumerate() {
                        let output_row = first_output_row + offset;
                        self.decode_row(output_row, decoded);
                        for (input_row, output) in column.iter_mut().enumerate() {
                            let x = &x[input_row * self.input..(input_row + 1) * self.input];
                            *output = dot_f32x4(decoded, x);
                        }
                    }
                },
            );
        columns_to_rows(columns, rows, self.out)
    }

    fn decode_row(&self, row: usize, decoded: &mut Vec<f32>) {
        match self.bits {
            4 => self.decode_row_packed::<8>(row, decoded),
            8 => self.decode_row_packed::<4>(row, decoded),
            _ => unreachable!("QLinear validates 4-bit or 8-bit weights"),
        }
    }

    fn decode_row_packed<const VALUES_PER_WORD: usize>(&self, row: usize, decoded: &mut Vec<f32>) {
        decoded.clear();
        let row_start = row * self.kpacked * 4;
        let bits = 32 / VALUES_PER_WORD;
        let mask = (1u32 << bits) - 1;
        for group in 0..self.groups {
            let scale_index = (row * self.groups + group) * 2;
            let scale = bf16_at(self.scales, scale_index);
            let bias = bf16_at(self.biases, scale_index);
            let group_start = group * self.group_size;
            if self.group_size % VALUES_PER_WORD == 0 {
                let first_word = group_start / VALUES_PER_WORD;
                for word_offset in 0..self.group_size / VALUES_PER_WORD {
                    let offset = row_start + (first_word + word_offset) * 4;
                    let word = u32::from_le_bytes([
                        self.weight[offset],
                        self.weight[offset + 1],
                        self.weight[offset + 2],
                        self.weight[offset + 3],
                    ]);
                    if VALUES_PER_WORD == 8 {
                        decode_word_4bit(word, scale, bias, decoded);
                    } else {
                        decode_word_8bit(word, scale, bias, decoded);
                    }
                }
            } else {
                // Preserve support for synthetic tensors whose group boundary
                // is not aligned to a packed word. Model tensors use g64.
                for column in group_start..group_start + self.group_size {
                    let word_index = column / VALUES_PER_WORD;
                    let offset = row_start + word_index * 4;
                    let word = u32::from_le_bytes([
                        self.weight[offset],
                        self.weight[offset + 1],
                        self.weight[offset + 2],
                        self.weight[offset + 3],
                    ]);
                    let shift = (column % VALUES_PER_WORD) * bits;
                    let quantized = ((word >> shift) & mask) as f32;
                    decoded.push(quantized * scale + bias);
                }
            }
        }
    }
}

#[inline(always)]
fn dot_f32x4(weights: &[f32], inputs: &[f32]) -> f32 {
    debug_assert_eq!(weights.len(), inputs.len());
    let mut accumulators = [0.0f32; 4];
    let mut weight_chunks = weights.chunks_exact(4);
    let mut input_chunks = inputs.chunks_exact(4);
    for (weight, input) in weight_chunks.by_ref().zip(input_chunks.by_ref()) {
        for lane in 0..4 {
            accumulators[lane] += weight[lane] * input[lane];
        }
    }
    let mut sum = (accumulators[0] + accumulators[1]) + (accumulators[2] + accumulators[3]);
    for (&weight, &input) in weight_chunks
        .remainder()
        .iter()
        .zip(input_chunks.remainder())
    {
        sum += weight * input;
    }
    sum
}

#[inline(always)]
fn decode_word_4bit(word: u32, scale: f32, bias: f32, decoded: &mut Vec<f32>) {
    decoded.push((word & 0xf) as f32 * scale + bias);
    decoded.push(((word >> 4) & 0xf) as f32 * scale + bias);
    decoded.push(((word >> 8) & 0xf) as f32 * scale + bias);
    decoded.push(((word >> 12) & 0xf) as f32 * scale + bias);
    decoded.push(((word >> 16) & 0xf) as f32 * scale + bias);
    decoded.push(((word >> 20) & 0xf) as f32 * scale + bias);
    decoded.push(((word >> 24) & 0xf) as f32 * scale + bias);
    decoded.push(((word >> 28) & 0xf) as f32 * scale + bias);
}

#[inline(always)]
fn decode_word_8bit(word: u32, scale: f32, bias: f32, decoded: &mut Vec<f32>) {
    decoded.push((word & 0xff) as f32 * scale + bias);
    decoded.push(((word >> 8) & 0xff) as f32 * scale + bias);
    decoded.push(((word >> 16) & 0xff) as f32 * scale + bias);
    decoded.push(((word >> 24) & 0xff) as f32 * scale + bias);
}

/// BF16 matrix read directly from a pack memory map.
pub struct DenseBf16<'a> {
    weight: &'a [u8],
    out: usize,
    input: usize,
}

impl<'a> DenseBf16<'a> {
    pub fn new(pack: &'a Pack, base: &str) -> Result<Self> {
        let weight_name = format!("{base}.weight");
        let (meta, weight) = tensor(pack, &weight_name)?;
        if meta.dtype != DType::BF16 {
            bail!("{weight_name} must have dtype BF16, got {:?}", meta.dtype);
        }
        if meta.shape.len() != 2 {
            bail!("{weight_name} must be 2-D, got {:?}", meta.shape);
        }
        Self::from_bytes(weight, meta.shape[0], meta.shape[1])
            .with_context(|| format!("invalid DenseBf16 tensor {base}"))
    }

    pub fn from_bytes(weight: &'a [u8], out: usize, input: usize) -> Result<Self> {
        if out == 0 || input == 0 {
            bail!("DenseBf16 dimensions must be non-zero");
        }
        let expected = checked_byte_len(&[out, input], 2, "BF16 weight")?;
        if weight.len() != expected {
            bail!(
                "DenseBf16 weight byte length mismatch: got {}, expected {expected}",
                weight.len()
            );
        }
        Ok(Self { weight, out, input })
    }

    pub fn in_features(&self) -> usize {
        self.input
    }

    pub fn out_features(&self) -> usize {
        self.out
    }

    /// Apply the matrix to `x` with shape `[rows, in_features]`.
    pub fn forward(&self, x: &[f32], rows: usize) -> Vec<f32> {
        assert!(rows > 0, "DenseBf16::forward requires at least one row");
        let input_len = rows
            .checked_mul(self.input)
            .expect("DenseBf16 input length overflow");
        assert_eq!(
            x.len(),
            input_len,
            "DenseBf16 input length does not match [rows, in_features]"
        );
        let mut columns = vec![0.0f32; self.out * rows];
        columns.par_chunks_mut(rows).enumerate().for_each_init(
            || Vec::with_capacity(self.input),
            |decoded, (output_row, column)| {
                decoded.clear();
                let row_start = output_row * self.input * 2;
                for input in 0..self.input {
                    decoded.push(bf16_at(self.weight, row_start + input * 2));
                }
                for (input_row, output) in column.iter_mut().enumerate() {
                    let x = &x[input_row * self.input..(input_row + 1) * self.input];
                    let mut accumulator = 0.0f32;
                    for (&weight, &input) in decoded.iter().zip(x) {
                        accumulator += weight * input;
                    }
                    *output = accumulator;
                }
            },
        );
        columns_to_rows(columns, rows, self.out)
    }
}

fn tensor<'a>(pack: &'a Pack, name: &str) -> Result<(&'a TensorMeta, &'a [u8])> {
    let (file, meta) = pack
        .tensor(name)
        .with_context(|| format!("missing tensor {name}"))?;
    let bytes = file.view_bytes(name)?;
    Ok((meta, bytes))
}

fn checked_byte_len(shape: &[usize], element_size: usize, label: &str) -> Result<usize> {
    shape.iter().try_fold(element_size, |size, &dimension| {
        size.checked_mul(dimension)
            .with_context(|| format!("{label} byte length overflow"))
    })
}

fn bf16_at(bytes: &[u8], offset: usize) -> f32 {
    half::bf16::from_bits(u16::from_le_bytes([bytes[offset], bytes[offset + 1]])).to_f32()
}

fn columns_to_rows(columns: Vec<f32>, rows: usize, out: usize) -> Vec<f32> {
    if rows == 1 {
        return columns;
    }
    let mut output = vec![0.0f32; columns.len()];
    output
        .par_chunks_mut(out)
        .enumerate()
        .for_each(|(input_row, output_row)| {
            for (output_column, value) in output_row.iter_mut().enumerate() {
                *value = columns[output_column * rows + input_row];
            }
        });
    output
}
