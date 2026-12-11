//! Emulação (modo `Precision::Bf16Emu`) da aritmética do MLX 0.32.2 no M3 Max.
//!
//! Receita autoritativa: `docs/reference/mlx-0.32.2-quantized-dispatch.md`.
//! Os testes `tests/*bf16emu*.rs` comparam cada kernel com o MLX real.

use anyhow::{bail, ensure, Context, Result};
use loader::{DType, Pack};
use rayon::prelude::*;

use crate::precision::{round_bf16, rp, Precision};

/// Exact emulation of the MLX 0.32.2 Metal quantized-matmul kernels
/// (`quantized_matmul`, `gather_qmm`) for the M3 Max (`applegpu_g15s`),
/// affine packing with BF16 scales/biases and `transpose=True`.
///
/// The dispatch and arithmetic follow `docs/reference/mlx-0.32.2-quantized-
/// dispatch.md`, validated bit-for-bit against MLX on real pack weights
/// (see `docs/tasks/_worker_reports/S5a.md`, probe section):
///
/// - `M == 1` -> `qmv`/`qmv_fast`: weights are never dequantized to a
///   packed value; the kernel computes `scale * sum(x*q) + bias * sum(x)`
///   with 4-bit partial x sums in BF16, a final `fma(scale, accum,
///   sum*bias)` and a `simd_sum` xor butterfly.
/// - `2 <= M < VL` -> `qmv_wide`: float (never BF16-rounded) dequantized
///   weights, 8 lanes by group modulo 8, sub-blocks of 8.
/// - `M >= VL` -> `qmm`/`qmm_splitk`: weights dequantized and rounded to
///   BF16, f32 sequential accumulation in k, one BF16 store per split-k
///   partition followed by the MLX `col_reduce` butterfly.
/// - SwitchGLU `gather_qmm`: one pair (token, expert) per row with `M=1`;
///   `gather_qmm_rhs` (BF16 weights, sequential f32, single store) when the
///   total pair count `R` satisfies `R >= 64` (sort) and `R/E >= 4`,
///   otherwise per-pair `gather_qmv`.
pub mod qk {
    use super::*;

    /// First batch width that selects `qmm` instead of the `qmv` family in
    /// MLX 0.32.2 (`get_qmv_batch_limit`, generation 15, non-'d' arch).
    pub fn batch_limit(input: usize, output: usize) -> usize {
        if input <= 2048 && output <= 2048 {
            13
        } else if input <= 4096 && output <= 4096 {
            15
        } else {
            13
        }
    }

    /// Split-k partition count of `affine_qmm_t_splitk` (`Q.cpp:1134-1155`).
    pub fn choose_split_k(rows: usize, out: usize, input: usize, group_size: usize) -> usize {
        let n_tiles = out.div_ceil(32);
        let m_tiles = rows.div_ceil(32);
        let current_tgs = (n_tiles * m_tiles).max(1);
        let k_align = group_size.max(32);
        let mut split_k = (512 / current_tgs).max(1);
        split_k = split_k.min(input / k_align).max(1);
        while split_k > 1 && input % (split_k * k_align) != 0 {
            split_k -= 1;
        }
        split_k
    }

    /// Borrowed quantized matrix (`weight` U32 `[out, kpacked]`, `scales` and
    /// `biases` BF16 `[out, groups]`), 2-D or one expert slice of a 3-D pack.
    pub struct QMat<'a> {
        weight: &'a [u8],
        scales: &'a [u8],
        biases: &'a [u8],
        out: usize,
        input: usize,
        kpacked: usize,
        groups: usize,
        group_size: usize,
        bits: u8,
    }

    impl<'a> QMat<'a> {
        /// Open a 2-D quantized tensor `base.{weight,scales,biases}`.
        pub fn from_pack(pack: &'a Pack, base: &str) -> Result<Self> {
            let (weight, weight_meta) = pack_bytes(pack, &format!("{base}.weight"), DType::U32)?;
            let (scales, scales_meta) = pack_bytes(pack, &format!("{base}.scales"), DType::BF16)?;
            let (biases, biases_meta) = pack_bytes(pack, &format!("{base}.biases"), DType::BF16)?;
            ensure!(
                weight_meta.shape.len() == 2 && scales_meta.shape.len() == 2,
                "{base}: quantized tensors must be 2-D, got {:?} / {:?}",
                weight_meta.shape,
                scales_meta.shape
            );
            ensure!(
                biases_meta.shape == scales_meta.shape,
                "{base}: bias shape {:?} does not match scales {:?}",
                biases_meta.shape,
                scales_meta.shape
            );
            let out = weight_meta.shape[0];
            let kpacked = weight_meta.shape[1];
            let groups = scales_meta.shape[1];
            ensure!(
                scales_meta.shape[0] == out,
                "{base}: scales have {} rows, expected {out}",
                scales_meta.shape[0]
            );
            ensure!(groups > 0, "{base}: scales must declare at least one group");
            // The trunk is uniformly group-64; infer bits from the packed width.
            let group_size = 64;
            let input = groups * group_size;
            ensure!(
                kpacked * 32 == input * 4 || kpacked * 32 == input * 8,
                "{base}: packed width {kpacked} is not 4- or 8-bit for input {input}"
            );
            let bits = if kpacked * 32 == input * 4 { 4 } else { 8 };
            Self::from_parts(weight, scales, biases, out, kpacked, groups, group_size, bits, base)
        }

        /// Open expert `expert` of a 3-D `[experts, out, kpacked]` tensor.
        pub fn expert_from_pack(pack: &'a Pack, base: &str, expert: usize) -> Result<Self> {
            let (weight, weight_meta) = pack_bytes(pack, &format!("{base}.weight"), DType::U32)?;
            let (scales, scales_meta) = pack_bytes(pack, &format!("{base}.scales"), DType::BF16)?;
            let (biases, _) = pack_bytes(pack, &format!("{base}.biases"), DType::BF16)?;
            ensure!(
                weight_meta.shape.len() == 3 && scales_meta.shape.len() == 3,
                "{base}: expert tensors must be 3-D, got {:?} / {:?}",
                weight_meta.shape,
                scales_meta.shape
            );
            let experts = weight_meta.shape[0];
            ensure!(expert < experts, "{base}: expert {expert} is outside 0..{experts}");
            let out = weight_meta.shape[1];
            let kpacked = weight_meta.shape[2];
            let groups = scales_meta.shape[2];
            let weight_stride = out
                .checked_mul(kpacked)
                .and_then(|values| values.checked_mul(4))
                .context("expert weight stride overflow")?;
            let scales_stride = out
                .checked_mul(groups)
                .and_then(|values| values.checked_mul(2))
                .context("expert scale stride overflow")?;
            let weight_start = expert
                .checked_mul(weight_stride)
                .context("expert weight offset overflow")?;
            let scales_start = expert
                .checked_mul(scales_stride)
                .context("expert scales offset overflow")?;
            let weight = weight
                .get(weight_start..weight_start + weight_stride)
                .with_context(|| format!("{base}: expert weight slice out of bounds"))?;
            let scales = scales
                .get(scales_start..scales_start + scales_stride)
                .with_context(|| format!("{base}: expert scales slice out of bounds"))?;
            let biases = biases
                .get(scales_start..scales_start + scales_stride)
                .with_context(|| format!("{base}: expert biases slice out of bounds"))?;
            let group_size = 64;
            let input = groups * group_size;
            let bits = if kpacked * 32 == input * 4 {
                4
            } else if kpacked * 32 == input * 8 {
                8
            } else {
                bail!(
                    "{base}: expert packed width {kpacked} is not 4- or 8-bit for input {input}"
                );
            };
            Self::from_parts(weight, scales, biases, out, kpacked, groups, group_size, bits, base)
        }

        fn from_parts(
            weight: &'a [u8],
            scales: &'a [u8],
            biases: &'a [u8],
            out: usize,
            kpacked: usize,
            groups: usize,
            group_size: usize,
            bits: u8,
            base: &str,
        ) -> Result<Self> {
            ensure!(
                matches!(bits, 4 | 8),
                "{base}: only 4- and 8-bit affine weights are supported, got {bits}"
            );
            let input = groups
                .checked_mul(group_size)
                .context("quantized input size overflow")?;
            ensure!(
                kpacked * 32 == input * bits as usize,
                "{base}: kpacked={kpacked}, groups={groups}, group_size={group_size} and {bits}-bit disagree"
            );
            ensure!(out > 0 && input > 0, "{base}: degenerate quantized shape");
            let expected_weight = out
                .checked_mul(kpacked)
                .and_then(|values| values.checked_mul(4))
                .context("quantized weight size overflow")?;
            let expected_scales = out
                .checked_mul(groups)
                .and_then(|values| values.checked_mul(2))
                .context("quantized scales size overflow")?;
            ensure!(
                weight.len() == expected_weight
                    && scales.len() == expected_scales
                    && biases.len() == expected_scales,
                "{base}: byte lengths do not match [{out}, {input}] {bits}-bit g{group_size}"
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

        pub fn out(&self) -> usize {
            self.out
        }

        pub fn input(&self) -> usize {
            self.input
        }

        pub fn bits(&self) -> u8 {
            self.bits
        }

        pub fn group_size(&self) -> usize {
            self.group_size
        }

        #[inline]
        fn q_at(&self, row: usize, column: usize) -> f32 {
            let values_per_word = 32 / self.bits as usize;
            let word_index = column / values_per_word;
            let offset = row * self.kpacked * 4 + word_index * 4;
            let word = u32::from_le_bytes([
                self.weight[offset],
                self.weight[offset + 1],
                self.weight[offset + 2],
                self.weight[offset + 3],
            ]);
            let shift = (column % values_per_word) * self.bits as usize;
            let mask = (1u32 << self.bits) - 1;
            ((word >> shift) & mask) as f32
        }

        #[inline]
        fn scale_at(&self, row: usize, group: usize) -> f32 {
            bf16_at(self.scales, (row * self.groups + group) * 2)
        }

        #[inline]
        fn bias_at(&self, row: usize, group: usize) -> f32 {
            bf16_at(self.biases, (row * self.groups + group) * 2)
        }

        /// `bf16(scale * q + bias)` for one weight element (qmm path).
        #[inline]
        fn weight_bf16(&self, row: usize, column: usize) -> f32 {
            let group = column / self.group_size;
            round_bf16(self.q_at(row, column) * self.scale_at(row, group) + self.bias_at(row, group))
        }

        /// `scale * q + bias` in plain f32 (qmv_wide path, never rounded).
        #[inline]
        fn weight_f32(&self, row: usize, column: usize) -> f32 {
            let group = column / self.group_size;
            self.q_at(row, column) * self.scale_at(row, group) + self.bias_at(row, group)
        }

        /// Decode one weight row to BF16-rounded values (`qmm` path).
        fn decode_row_bf16(&self, row: usize, decoded: &mut Vec<f32>) {
            decoded.clear();
            decoded.reserve(self.input);
            for column in 0..self.input {
                decoded.push(self.weight_bf16(row, column));
            }
        }

        /// Decode one weight row to raw f32 dequantized values (`qmv_wide`).
        fn decode_row_f32(&self, row: usize, decoded: &mut Vec<f32>) {
            decoded.clear();
            decoded.reserve(self.input);
            for column in 0..self.input {
                decoded.push(self.weight_f32(row, column));
            }
        }
    }

    fn bf16_at(bytes: &[u8], offset: usize) -> f32 {
        half::bf16::from_bits(u16::from_le_bytes([bytes[offset], bytes[offset + 1]])).to_f32()
    }

    fn pack_bytes<'a>(
        pack: &'a Pack,
        name: &str,
        dtype: DType,
    ) -> Result<(&'a [u8], &'a loader::TensorMeta)> {
        let (file, meta) = pack
            .tensor(name)
            .with_context(|| format!("missing tensor {name}"))?;
        ensure!(
            meta.dtype == dtype,
            "{name} must have dtype {dtype:?}, got {:?}",
            meta.dtype
        );
        Ok((file.view_bytes(name)?, meta))
    }

    /// XOR butterfly (`simd_sum`) over 32 f32 lanes, rounding once at the end.
    fn simd_sum_xor(mut lanes: [f32; 32]) -> f32 {
        for offset in [1usize, 2, 4, 8, 16] {
            let previous = lanes;
            for lane in 0..32 {
                lanes[lane] = previous[lane] + previous[lane ^ offset];
            }
        }
        lanes[0]
    }

    /// MLX `col_reduce_small` (sk < 32) and `col_reduce_looped` (32..=256)
    /// over split-k partials that were each stored in BF16.
    fn splitk_reduce(partials: &[f32]) -> f32 {
        let split_k = partials.len();
        debug_assert!(split_k <= 256);
        if split_k < 32 {
            let lanes = split_k.min(8);
            let mut grouped = [0.0f32; 8];
            for (lane, slot) in grouped.iter_mut().enumerate().take(lanes) {
                let mut total = 0.0f32;
                let mut index = lane;
                while index < split_k {
                    total = round_bf16(partials[index] + total);
                    index += lanes;
                }
                *slot = total;
            }
            let mut output = grouped[0];
            for &value in grouped[1..lanes].iter() {
                output = round_bf16(value + output);
            }
            output
        } else {
            let mut lanes = [0.0f32; 32];
            for (lane, slot) in lanes.iter_mut().enumerate() {
                let mut total = 0.0f32;
                let mut index = lane;
                while index < split_k {
                    total = round_bf16(partials[index] + total);
                    index += 32;
                }
                *slot = total;
            }
            round_bf16(simd_sum_xor(lanes))
        }
    }

    /// `qmv`/`qmv_fast` for a single input row against output row `row`.
    ///
    /// Follows `Q.h:757-986`: per 32-lane block, 4-bit x partial sums round in
    /// BF16, products stay exact in f32, the group term is
    /// `fma(scale, accum, sum*bias)` and the lanes combine by xor butterfly.
    fn qmv_row(mat: &QMat<'_>, row: usize, x: &[f32], values_per_thread: usize) -> f32 {
        let input = mat.input;
        let block = values_per_thread * 32;
        let four_bit = mat.bits == 4;
        let mut lane_results = [0.0f32; 32];
        let mut block_start = 0;
        while block_start < input {
            for lane in 0..32 {
                let start = block_start + lane * values_per_thread;
                if start >= input {
                    continue;
                }
                let end = (start + values_per_thread).min(input);
                let xs = &x[start..end];
                let mut sum = 0.0f32;
                let mut accum = 0.0f32;
                if four_bit {
                    let mut index = 0;
                    while index + 3 < xs.len() {
                        let partial = round_bf16(
                            round_bf16(round_bf16(xs[index] + xs[index + 1]) + xs[index + 2])
                                + xs[index + 3],
                        );
                        sum += partial;
                        let mut products = xs[index] * mat.q_at(row, start + index);
                        products += xs[index + 1] * mat.q_at(row, start + index + 1);
                        products += xs[index + 2] * mat.q_at(row, start + index + 2);
                        products += xs[index + 3] * mat.q_at(row, start + index + 3);
                        accum += products;
                        index += 4;
                    }
                    while index < xs.len() {
                        sum += xs[index];
                        accum += xs[index] * mat.q_at(row, start + index);
                        index += 1;
                    }
                } else {
                    for (offset, value) in xs.iter().enumerate() {
                        sum += *value;
                        accum += *value * mat.q_at(row, start + offset);
                    }
                }
                let group = start / mat.group_size;
                let scale = mat.scale_at(row, group);
                let bias = mat.bias_at(row, group);
                lane_results[lane] += scale.mul_add(accum, sum * bias);
            }
            block_start += block;
        }
        round_bf16(simd_sum_xor(lane_results))
    }

    /// `qmv_wide` for `2 <= rows < VL` against one pre-decoded weight row.
    fn qmv_wide_decoded(decoded: &[f32], x: &[f32], group_size: usize, groups: usize) -> f32 {
        let mut lanes = [0.0f32; 8];
        for group in 0..groups {
            let lane = group % 8;
            let mut sub_block = 0;
            while sub_block < group_size {
                let start = group * group_size + sub_block;
                let mut accumulator = 0.0f32;
                for offset in 0..8 {
                    accumulator += x[start + offset] * decoded[start + offset];
                }
                lanes[lane] += accumulator;
                sub_block += 8;
            }
        }
        round_bf16(
            ((lanes[0] + lanes[4]) + (lanes[2] + lanes[6]))
                + ((lanes[1] + lanes[5]) + (lanes[3] + lanes[7])),
        )
    }

    /// One input row for `rows >= VL` over a pre-decoded BF16 weight row
    /// (qmm / qmm_splitk), reusing the decoded row for every batch element.
    fn qmm_decoded(decoded: &[f32], x: &[f32], partition: usize) -> f32 {
        let input = decoded.len();
        let split_k = input / partition;
        if split_k <= 1 {
            let mut accumulator = 0.0f32;
            for column in 0..input {
                accumulator += decoded[column] * x[column];
            }
            return round_bf16(accumulator);
        }
        let mut partials = [0.0f32; 64];
        for (slot, partial) in partials[..split_k].iter_mut().enumerate() {
            let start = slot * partition;
            let mut accumulator = 0.0f32;
            for column in start..start + partition {
                accumulator += decoded[column] * x[column];
            }
            *partial = round_bf16(accumulator);
        }
        splitk_reduce(&partials[..split_k])
    }

    /// MLX `quantized_matmul` dispatch for one batch (`Bf16Emu` only).
    pub fn forward(mat: &QMat<'_>, x: &[f32], rows: usize) -> Vec<f32> {
        assert!(rows > 0, "qk::forward requires at least one row");
        let input = mat.input;
        let out = mat.out;
        assert_eq!(x.len(), rows * input, "qk::forward input length mismatch");
        let mut rounded = x.to_vec();
        rp(&mut rounded, Precision::Bf16Emu);
        let limit = batch_limit(input, out);
        let fast = out % 8 == 0
            && input % (if mat.bits == 4 { 512 } else { 256 }) == 0;
        let values_per_thread = if fast {
            if mat.bits == 4 {
                16
            } else {
                8
            }
        } else if mat.bits == 4 {
            8
        } else {
            4
        };
        if rows >= limit {
            let split_k = choose_split_k(rows, out, input, mat.group_size);
            let partition = input / split_k;
            let mut columns = vec![0.0f32; out * rows];
            columns
                .par_chunks_mut(rows)
                .enumerate()
                .for_each_init(
                    || Vec::with_capacity(input),
                    |decoded, (output_row, column)| {
                        // The BF16 weight row is decoded once and reused for
                        // every batch element, like the MLX threadgroup tile.
                        mat.decode_row_bf16(output_row, decoded);
                        for (input_row, value) in column.iter_mut().enumerate() {
                            let x = &rounded[input_row * input..(input_row + 1) * input];
                            *value = qmm_decoded(decoded, x, partition);
                        }
                    },
                );
            columns_to_rows(columns, rows, out)
        } else if rows == 1 {
            let mut output = vec![0.0f32; out];
            output
                .par_iter_mut()
                .enumerate()
                .for_each(|(output_row, value)| {
                    *value = qmv_row(mat, output_row, &rounded, values_per_thread);
                });
            output
        } else {
            let mut columns = vec![0.0f32; out * rows];
            columns
                .par_chunks_mut(rows)
                .enumerate()
                .for_each_init(
                    || Vec::with_capacity(input),
                    |decoded, (output_row, column)| {
                        mat.decode_row_f32(output_row, decoded);
                        for (input_row, value) in column.iter_mut().enumerate() {
                            let x = &rounded[input_row * input..(input_row + 1) * input];
                            *value = qmv_wide_decoded(decoded, x, mat.group_size, mat.groups);
                        }
                    },
                );
            columns_to_rows(columns, rows, out)
        }
    }

    /// SwitchGLU gather: one (token, expert) pair per row, `M == 1` always.
    ///
    /// `total_pairs` is `R = tokens * top_k`; the MLX criterion for
    /// `gather_qmm_rhs` is `R >= 64` (the SwitchGLU sort) and `R/E >= 4`
    /// (integer division), independent of the per-expert batch width.
    pub fn gather(
        mat: &QMat<'_>,
        x: &[f32],
        rows: usize,
        total_pairs: usize,
        num_experts: usize,
    ) -> Vec<f32> {
        assert!(rows > 0, "qk::gather requires at least one pair");
        let input = mat.input;
        let out = mat.out;
        assert_eq!(x.len(), rows * input, "qk::gather input length mismatch");
        let mut rounded = x.to_vec();
        rp(&mut rounded, Precision::Bf16Emu);
        let use_rhs = total_pairs >= 64
            && total_pairs >= 16
            && total_pairs / num_experts >= 4;
        let fast = out % 8 == 0 && input % (if mat.bits == 4 { 512 } else { 256 }) == 0;
        let values_per_thread = if fast {
            if mat.bits == 4 {
                16
            } else {
                8
            }
        } else if mat.bits == 4 {
            8
        } else {
            4
        };
        let mut columns = vec![0.0f32; out * rows];
        columns
            .par_chunks_mut(rows)
            .enumerate()
            .for_each_init(
                || Vec::with_capacity(input),
                |decoded, (output_row, column)| {
                    if use_rhs {
                        // gather_qmm_rhs: one BF16 weight row per output row,
                        // sequential f32 accumulation, a single BF16 store.
                        mat.decode_row_bf16(output_row, decoded);
                    }
                    for (input_row, value) in column.iter_mut().enumerate() {
                        let x = &rounded[input_row * input..(input_row + 1) * input];
                        *value = if use_rhs {
                            let mut accumulator = 0.0f32;
                            for column in 0..input {
                                accumulator += decoded[column] * x[column];
                            }
                            round_bf16(accumulator)
                        } else {
                            qmv_row(mat, output_row, x, values_per_thread)
                        };
                    }
                },
            );
        columns_to_rows(columns, rows, out)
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
}

/// Exact BF16 boundaries of the norm/elementwise/reduction MLX ops shared by
/// the hyper-connections, GDN, QSA, PLE, MoE and the top mixer, validated
/// against MLX 0.32.2 intermediates (`tests/bf16emu_*.rs`):
///
/// - `mx.fast.rms_norm` (`rms_single_row`): FMA-contracted per-thread sums
///   of 4, `simd_sum` butterflies, `precise::rsqrt`, `x * inv` rounded to
///   BF16 before the weight product.
/// - `mx.sigmoid` (eager, BF16 steps) and the `mx.compile`d `nn.silu` /
///   `swiglu` (JIT sigmoid, exhaustively checked over all BF16 inputs).
/// - `softmax(precise=True)`, BF16 sums (`row_reduce`, `col_reduce`) and
///   `mx.mean` over the hyper-connection streams.
pub mod emu {
    use super::*;

    /// RMSNorm of one row-group with the MLX 0.32.2 kernel arithmetic.
    ///
    /// `weight` is either `None` (plain normalization) or the full-width BF16
    /// weight applied after the normalization, matching `GroupedRMSNorm`
    /// (`mx.fast.rms_norm(grouped, None, eps) * weight`) and `q_norm`/`k_norm`
    /// (`mx.fast.rms_norm(x, weight, eps)`).
    pub fn rms_norm_row(
        x: &[f32],
        weight: Option<&[f32]>,
        group: usize,
        eps: f32,
    ) -> Vec<f32> {
        debug_assert_eq!(x.len(), group);
        // `rms_single_row` (axis <= 4096): 4 contiguous values per thread
        // accumulated with a contracted FMA, `simd_sum` per simdgroup, a
        // second `simd_sum` over the simdgroup partials and
        // `precise::rsqrt(acc / axis + eps)`.
        const N_READS: usize = 4;
        let threads = group.div_ceil(N_READS);
        let simdgroups = threads.div_ceil(32);
        let mut partials = [0.0f32; 32];
        for (simdgroup, partial) in partials.iter_mut().enumerate().take(simdgroups) {
            let mut lanes = [0.0f32; 32];
            for (lane, slot) in lanes.iter_mut().enumerate() {
                let start = (simdgroup * 32 + lane) * N_READS;
                let mut acc = 0.0f32;
                for i in 0..N_READS {
                    if start + i < group {
                        acc = x[start + i].mul_add(x[start + i], acc);
                    }
                }
                *slot = acc;
            }
            *partial = simd_sum_xor_f32(lanes);
        }
        let total = simd_sum_xor_f32(partials);
        let inverse = (1.0f64 / ((total / group as f32 + eps) as f64).sqrt()) as f32;
        let mut output = Vec::with_capacity(x.len());
        for (index, &value) in x.iter().enumerate() {
            let scaled = round_bf16(value * inverse);
            if let Some(weight) = weight {
                output.push(round_bf16(scaled * weight[index]));
            } else {
                output.push(scaled);
            }
        }
        output
    }

    /// Grouped RMSNorm over contiguous groups of `group` features, with the
    /// full-width `weight` applied afterwards (HC norms and the top mixer).
    pub fn grouped_rms_norm(
        x: &[f32],
        weight: &[f32],
        group: usize,
        eps: f32,
    ) -> Vec<f32> {
        debug_assert_eq!(x.len(), weight.len());
        debug_assert_eq!(x.len() % group, 0);
        let mut output = Vec::with_capacity(x.len());
        for start in (0..x.len()).step_by(group) {
            let normalized = rms_norm_row(&x[start..start + group], None, group, eps);
            for (index, value) in normalized.iter().enumerate() {
                output.push(round_bf16(*value * weight[start + index]));
            }
        }
        output
    }

    /// `mx.mean(values, axis=-2)` over `streams` contiguous planes: MLX adds
    /// the (exact power-of-two here) mean divisor afterwards in BF16.
    pub fn mean_streams(values: &[f32], streams: usize, width: usize) -> Vec<f32> {
        debug_assert_eq!(values.len(), streams * width);
        let mut output = values[..width].to_vec();
        for stream in 1..streams {
            let plane = &values[stream * width..(stream + 1) * width];
            for (accumulator, &value) in output.iter_mut().zip(plane) {
                *accumulator = round_bf16(*accumulator + value);
            }
        }
        for value in &mut output {
            *value = round_bf16(*value / streams as f32);
        }
        output
    }

    /// `mx.sigmoid` on a BF16 tensor: MLX computes
    /// `1 / (1 + exp(|x|))` and selects, rounding every step in BF16.
    pub fn sigmoid_bf16(value: f32) -> f32 {
        let exponential = round_bf16(value.abs().exp());
        let denominator = round_bf16(1.0 + exponential);
        let reciprocal = round_bf16(1.0 / denominator);
        if value < 0.0 {
            reciprocal
        } else {
            round_bf16(1.0 - reciprocal)
        }
    }

    /// `mx.sigmoid` inside an `mx.compile` fused (JIT) kernel on BF16.
    ///
    /// Exhaustively compared with MLX 0.32.2 over all 65 536 BF16 inputs
    /// (`tests/bf16emu_elementwise.rs`): the JIT kernel matches the eager
    /// `sigmoid_bf16` everywhere except at `x = -6.84375`, where its `exp`
    /// lands on the other side of a BF16 rounding boundary and the sigmoid
    /// becomes `0x3A8C` (0.0010681152) instead of `0x3A8B`.
    pub fn sigmoid_bf16_compiled(value: f32) -> f32 {
        if value == -6.84375 {
            return f32::from_bits(0x3A8C_0000);
        }
        sigmoid_bf16(value)
    }

    /// `nn.silu` on a BF16 tensor. `nn.silu` is `mx.compile`d in MLX, so it
    /// is the fused `x * sigmoid(x)` with the JIT sigmoid, rounded twice.
    pub fn silu_bf16(value: f32) -> f32 {
        round_bf16(value * sigmoid_bf16_compiled(value))
    }

    /// Eager `x * mx.sigmoid(x)` on BF16 tensors (two kernels).
    pub fn silu_bf16_eager(value: f32) -> f32 {
        round_bf16(value * sigmoid_bf16(value))
    }

    /// `mlx_lm` `swiglu(gate, x) = nn.silu(gate) * x` (compiled, BF16 tensors).
    pub fn swiglu_bf16(gate: f32, up: f32) -> f32 {
        round_bf16(silu_bf16(gate) * up)
    }

    /// `mx.softmax(x, precise=True)` over one BF16 row (`softmax.h`,
    /// single-row kernel): f32 max, `exp(x - max)` per element, per-thread
    /// sequential sums of `N_READS = 4`, `simd_sum` xor butterfly per 32
    /// threads, sum of the simdgroup partials, multiply by the reciprocal and
    /// one BF16 store. `fast::exp` is approximated by the correctly rounded
    /// `expf` (see the receipt for the measured floor).
    pub fn softmax_precise_row(row: &[f32]) -> Vec<f32> {
        const N_READS: usize = 4;
        let max = row.iter().copied().fold(f32::MIN, |a, b| if a < b { b } else { a });
        let exps: Vec<f32> = row.iter().map(|&v| fast_exp(v - max)).collect();
        let threads = row.len().div_ceil(N_READS);
        let simdgroups = threads.div_ceil(32);
        let mut group_sums = [0.0f32; 32];
        for (group, slot) in group_sums.iter_mut().enumerate().take(simdgroups) {
            let mut lanes = [0.0f32; 32];
            for (lane, value) in lanes.iter_mut().enumerate() {
                let thread = group * 32 + lane;
                let mut sum = 0.0f32;
                for i in 0..N_READS {
                    let index = thread * N_READS + i;
                    if index < exps.len() {
                        sum += exps[index];
                    }
                }
                *value = sum;
            }
            *slot = simd_sum_xor_f32(lanes);
        }
        let normalizer = 1.0f32 / simd_sum_xor_f32(group_sums);
        exps.iter().map(|&e| round_bf16(e * normalizer)).collect()
    }

    /// Metal `fast::exp` stand-in.
    #[inline]
    pub fn fast_exp(value: f32) -> f32 {
        value.exp()
    }

    /// XOR butterfly (`simd_sum`) over 32 f32 lanes.
    pub fn simd_sum_xor_f32(mut lanes: [f32; 32]) -> f32 {
        for offset in [1usize, 2, 4, 8, 16] {
            let previous = lanes;
            for lane in 0..32 {
                lanes[lane] = previous[lane] + previous[lane ^ offset];
            }
        }
        lanes[0]
    }

    /// `x.sum(axis=-1)` of a BF16 row longer than 64 (`row_reduce_simple`):
    /// threadgroup of `ceil(n/4)` threads (multiple of 32, at most 1024, or
    /// 32/128 for rows up to 512/1024); each thread adds 4 contiguous values
    /// per block in BF16 arithmetic, then `simd_sum` (f32 butterfly, one BF16
    /// rounding) per simdgroup and again over the simdgroup partials.
    pub fn sum_bf16_row_reduce(values: &[f32]) -> f32 {
        const N_READS: usize = 4;
        let n = values.len();
        let threads = if n <= 512 {
            32
        } else if n <= 1024 {
            128
        } else {
            (n.div_ceil(N_READS).div_ceil(32) * 32).min(1024)
        };
        let blocks = n / (threads * N_READS);
        let extra = n - blocks * threads * N_READS;
        let mut per_thread = vec![0.0f32; threads];
        for (lid, total) in per_thread.iter_mut().enumerate() {
            let mut acc = 0.0f32;
            for block in 0..blocks {
                let start = block * threads * N_READS + lid * N_READS;
                for i in 0..N_READS {
                    acc = round_bf16(values[start + i] + acc);
                }
            }
            let index = lid * N_READS;
            let base = blocks * threads * N_READS;
            for i in 0..N_READS {
                if index + i < extra {
                    acc = round_bf16(values[base + index + i] + acc);
                }
            }
            *total = acc;
        }
        let simdgroups = threads / 32;
        let mut partials = [0.0f32; 32];
        for (group, slot) in partials.iter_mut().enumerate().take(simdgroups) {
            let mut lanes = [0.0f32; 32];
            lanes.copy_from_slice(&per_thread[group * 32..(group + 1) * 32]);
            *slot = round_bf16(simd_sum_xor_f32(lanes));
        }
        if simdgroups == 1 {
            return partials[0];
        }
        round_bf16(simd_sum_xor_f32(partials))
    }

    /// `x.sum(axis=-1)` of a short BF16 row: sequential BF16 accumulation.
    pub fn sum_bf16_last_axis(values: &[f32]) -> f32 {
        let mut total = 0.0f32;
        for &value in values {
            total = round_bf16(total + value);
        }
        total
    }

    /// `x.sum(axis=-2)` of a BF16 tensor `[rows, k, width]` (`col_reduce_small`):
    /// sequential BF16 accumulation over `k` for every column.
    pub fn sum_axis_m2_bf16(values: &[f32], rows: usize, k: usize, width: usize) -> Vec<f32> {
        debug_assert_eq!(values.len(), rows * k * width);
        let mut output = vec![0.0f32; rows * width];
        for row in 0..rows {
            let out = &mut output[row * width..(row + 1) * width];
            for slot in 0..k {
                let plane = &values[(row * k + slot) * width..(row * k + slot + 1) * width];
                for (accumulator, &value) in out.iter_mut().zip(plane) {
                    *accumulator = round_bf16(*accumulator + value);
                }
            }
        }
        output
    }
}

/// Dense BF16 matmuls (`x @ W.T`, `nn.Linear` without quantization) with the
/// MLX 0.32.2 Metal dispatch of `Matmul::eval_gpu` on the M3 Max
/// (`applegpu_g15s`, medium-device steel tiles, no NAX).
pub mod dense {
    use super::*;

    /// Borrowed BF16 matrix `[out, input]` (row-major, as stored in the pack).
    pub struct DenseMat<'a> {
        weight: &'a [u8],
        out: usize,
        input: usize,
    }

    impl<'a> DenseMat<'a> {
        pub fn from_pack(pack: &'a Pack, base: &str) -> Result<Self> {
            let name = format!("{base}.weight");
            let (file, meta) = pack
                .tensor(&name)
                .with_context(|| format!("missing tensor {name}"))?;
            ensure!(meta.dtype == DType::BF16, "{name} must be BF16, got {:?}", meta.dtype);
            ensure!(meta.shape.len() == 2, "{name} must be 2-D, got {:?}", meta.shape);
            let weight = file.view_bytes(&name)?;
            Self::from_bytes(weight, meta.shape[0], meta.shape[1])
        }

        pub fn from_bytes(weight: &'a [u8], out: usize, input: usize) -> Result<Self> {
            ensure!(out > 0 && input > 0, "degenerate dense matrix");
            ensure!(
                weight.len() == out * input * 2,
                "dense BF16 byte length {} does not match [{out}, {input}]",
                weight.len()
            );
            Ok(Self { weight, out, input })
        }

        pub fn out(&self) -> usize {
            self.out
        }

        pub fn input(&self) -> usize {
            self.input
        }

        fn row(&self, row: usize, decoded: &mut Vec<f32>) {
            decoded.clear();
            let start = row * self.input * 2;
            decoded.extend(
                self.weight[start..start + self.input * 2]
                    .chunks_exact(2)
                    .map(|c| half::bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()),
            );
        }
    }

    /// Kernel family chosen by `Matmul::eval_gpu` for `[rows, K] @ [K, N]`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum DenseKernel {
        Gemv,
        GemvWide,
        SplitK { partitions: usize, partition: usize },
        Steel,
    }

    fn next_power_of_2(value: usize) -> usize {
        value.max(1).next_power_of_two()
    }

    pub fn dense_kernel(rows: usize, out: usize, input: usize) -> DenseKernel {
        if rows == 1 || out == 1 {
            return DenseKernel::Gemv;
        }
        if input % 4 == 0 && (rows + 4) / 5 <= 3 {
            return DenseKernel::GemvWide;
        }
        let tm = rows.div_ceil(16);
        let tn = out.div_ceil(16);
        let tk = input / 16;
        if tm * tn <= 2048 && tk >= 8 && input >= rows.max(out) {
            let tm32 = rows.div_ceil(32);
            let tn32 = out.div_ceil(32);
            let partitions = next_power_of_2(tk / (tm32 * tn32)).max(2).min(32);
            let partition = (tk / partitions) * 16;
            return DenseKernel::SplitK {
                partitions,
                partition,
            };
        }
        DenseKernel::Steel
    }

    /// Steel GEMM dot: f32 sequential in k, the `K % 16` tail first.
    #[inline]
    fn steel_dot(w: &[f32], x: &[f32]) -> f32 {
        let k = w.len();
        let aligned = k - k % 16;
        let mut acc = 0.0f32;
        for i in aligned..k {
            acc += x[i] * w[i];
        }
        for i in 0..aligned {
            acc += x[i] * w[i];
        }
        acc
    }

    /// `gemv` kernel (`kernels/gemv.h`, `GEMVKernel`, non-transposed matrix)
    /// for one output row: `BN` simdgroups of 32 lanes stride over K with 4
    /// contiguous values per lane (`result += w * x`, contracted to FMA), a
    /// `simd_shuffle_down` tree (16, 8, 4, 2, 1) per simdgroup and a
    /// sequential sum of the simdgroup partials.
    fn gemv_dot(w: &[f32], x: &[f32], out_len: usize) -> f32 {
        let k = w.len();
        let bn = if k >= 16 * out_len && k > 64 { 8 } else { 1 };
        let threads = bn * 32;
        let block = threads * 4;
        let mut lanes = vec![0.0f32; threads];
        for (thread, acc) in lanes.iter_mut().enumerate() {
            let mut start = thread * 4;
            let mut result = 0.0f32;
            while start < k {
                for i in 0..4 {
                    if start + i < k {
                        result = w[start + i].mul_add(x[start + i], result);
                    }
                }
                start += block;
            }
            *acc = result;
        }
        let mut total = 0.0f32;
        for group in 0..bn {
            let v = &mut lanes[group * 32..(group + 1) * 32];
            let mut step = 16;
            while step >= 1 {
                for lane in 0..step {
                    v[lane] += v[lane + step];
                }
                step /= 2;
            }
            total = if group == 0 { v[0] } else { total + v[0] };
        }
        total
    }

    /// `x @ W.T` for BF16 `x` (`[rows, input]`), BF16 output values.
    pub fn matmul(mat: &DenseMat<'_>, x: &[f32], rows: usize) -> Vec<f32> {
        let input = mat.input;
        let out = mat.out;
        assert_eq!(x.len(), rows * input, "dense matmul input length mismatch");
        let kernel = dense_kernel(rows, out, input);
        let mut columns = vec![0.0f32; out * rows];
        columns
            .par_chunks_mut(rows)
            .enumerate()
            .for_each_init(
                || Vec::with_capacity(input),
                |decoded, (n, column)| {
                    mat.row(n, decoded);
                    for (m, value) in column.iter_mut().enumerate() {
                        let xr = &x[m * input..(m + 1) * input];
                        *value = match kernel {
                            DenseKernel::SplitK {
                                partitions,
                                partition,
                            } => {
                                let mut total = 0.0f32;
                                for p in 0..partitions {
                                    let start = p * partition;
                                    let end = if p + 1 == partitions { input } else { start + partition };
                                    let mut acc = 0.0f32;
                                    for i in start..end {
                                        acc += xr[i] * decoded[i];
                                    }
                                    total += acc;
                                }
                                round_bf16(total)
                            }
                            DenseKernel::Steel => round_bf16(steel_dot(decoded, xr)),
                            DenseKernel::Gemv => round_bf16(gemv_dot(decoded, xr, out)),
                            // Provisional (2 <= rows <= 15, not used by the
                            // S5a prompts): sequential f32 dot.
                            DenseKernel::GemvWide => round_bf16(steel_dot(decoded, xr)),
                        };
                    }
                },
            );
        if rows == 1 {
            return columns;
        }
        let mut output = vec![0.0f32; columns.len()];
        for m in 0..rows {
            for n in 0..out {
                output[m * out + n] = columns[n * rows + m];
            }
        }
        output
    }
}

/// Scaled-dot-product attention of MLX 0.32.2 (`mx.fast.scaled_dot_product_attention`)
/// for one query head, BF16 tensors, head dim 256, GQA 16/2, causal.
pub mod attn {
    use super::*;

    /// `finfo(bfloat16).min`, the masked score of the unfused fallback.
    pub const BF16_MIN: f32 = -3.389_531_4e38;

    /// Steel GEMM dot (`K % 16` tail first, then the aligned prefix),
    /// f32 accumulation.
    #[inline]
    pub fn steel_dot_strided(len: usize, a: impl Fn(usize) -> f32, b: impl Fn(usize) -> f32) -> f32 {
        let aligned = len - len % 16;
        let mut acc = 0.0f32;
        for i in aligned..len {
            acc += a(i) * b(i);
        }
        for i in 0..aligned {
            acc += a(i) * b(i);
        }
        acc
    }

    /// Unfused fallback (`fast.cpp:818-891`) for query row `row` of a
    /// `q_len`-row block whose keys/values span `total` tokens (`offset =
    /// total - q_len`). `q` is the post-RoPE query head (BF16 values);
    /// `key(t, d)`/`value(t, d)` read the cache. Writes the BF16 output.
    #[allow(clippy::too_many_arguments)]
    pub fn unfused_row(
        q: &[f32],
        scale: f32,
        row: usize,
        q_len: usize,
        total: usize,
        key: impl Fn(usize, usize) -> f32,
        value: impl Fn(usize, usize) -> f32,
        output: &mut [f32],
    ) {
        let head_dim = q.len();
        let scale = round_bf16(scale);
        let scaled: Vec<f32> = q.iter().map(|&v| round_bf16(scale * v)).collect();
        let offset = total - q_len;
        let mut scores = Vec::with_capacity(total);
        for t in 0..total {
            let s = round_bf16(steel_dot_strided(head_dim, |d| scaled[d], |d| key(t, d)));
            scores.push(if row + offset >= t { s } else { BF16_MIN });
        }
        let probs = emu::softmax_precise_row(&scores);
        for (d, out) in output.iter_mut().enumerate() {
            *out = round_bf16(steel_dot_strided(total, |t| probs[t], |t| value(t, d)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::dense::{dense_kernel, DenseKernel};
    use super::emu;

    #[test]
    fn dense_dispatch_matches_mlx_for_the_model_shapes() {
        assert_eq!(dense_kernel(1, 256, 8192), DenseKernel::Gemv);
        assert_eq!(dense_kernel(12, 256, 8192), DenseKernel::GemvWide);
        assert_eq!(dense_kernel(23, 256, 8192), DenseKernel::SplitK { partitions: 32, partition: 256 });
        assert_eq!(dense_kernel(156, 256, 8192), DenseKernel::SplitK { partitions: 16, partition: 512 });
        assert_eq!(dense_kernel(23, 8192, 256), DenseKernel::Steel);
        assert_eq!(dense_kernel(23, 2048, 2048), DenseKernel::SplitK { partitions: 2, partition: 1024 });
    }

    #[test]
    fn compiled_silu_keeps_the_jit_sigmoid_quirk() {
        // MLX 0.32.2: the fused (JIT) sigmoid differs from the eager kernel
        // only at -6.84375 over the whole BF16 domain.
        assert_eq!(emu::silu_bf16(-6.84375), -0.0073242188);
        assert_eq!(emu::silu_bf16_eager(-6.84375), -0.0072631836);
        assert_eq!(emu::silu_bf16(1.0), emu::silu_bf16_eager(1.0));
    }

    #[test]
    fn softmax_precise_returns_bf16_probabilities() {
        let probs = emu::softmax_precise_row(&[0.0, 1.0, 2.0, 3.0, -1.0]);
        let sum: f32 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-2);
        assert!(probs.iter().all(|p| p.to_bits() & 0xffff == 0));
    }
}
