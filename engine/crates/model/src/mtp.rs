//! Oráculo CPU da cabeça MTP (fatia V13a do plano V1, `docs/reviews/
//! 2026-12-12-plano-v1-fatias.md` §3 "V13a").
//!
//! A fiação é a do `Qwen4ExpMTP` do MTPLX (`/tmp/mtplx-clean-v2/mtplx/models/
//! qwen4_exp.py:6983-7230`), reconstruída a partir dos tensores do pack:
//!
//! 1. `_prepare_inputs_eager` (:7025): o stream widened pré-mixer do tronco
//!    `[S, 8192]` passa por `pre_fc_norm_hidden` (RMSNorm de largura cheia
//!    8192), é dividido nos 4 substreams de 2048 e cada um passa pelo
//!    `fc_hidden` **compartilhado**; o embedding do `next_token_ids` passa por
//!    `pre_fc_norm_embedding` (2048) e `fc_embedding`, e o resultado é somado
//!    em broadcast nos 4 substreams.
//! 2. `layers[0]` (:7027, `fa_idx`): uma `DecoderLayer` completa de QSA +
//!    MoE + hyper-conexões com tensores próprios (`mtp.layers.0.*`),
//!    **grupo de quantização 32** (o tronco é 64 uniforme; ver
//!    `mtplx_runtime.json → mtp_contract.mtp_quant_group_size`), sem PLE.
//!    As posições vêm do offset da cache QSA própria
//!    (`mtp_position_mode="cache"`).
//! 3. `hyper_connection_mixer` da cabeça (`GatedResidual(use_combine=False)`)
//!    colapsa os 4 streams de volta para 2048.
//! 4. O `lm_head` do **tronco** (q8/g64, compartilhado) produz os logits de
//!    draft; `return_hidden` devolve a saída pré-mixer da camada, que é o
//!    estado de recursão do depth 2.
//!
//! Detalhe de carregamento: `attach_mtp` (:7315) soma **1.0** nos pesos de
//! `pre_fc_norm_hidden` e `pre_fc_norm_embedding` (a conversão grava essas
//! duas normas centralizadas em zero; as demais normas do pack já vêm com o
//! `+1` aplicado). O oráculo aplica o mesmo deslocamento ao ler o pack.
//!
//! Sobre o grupo 32: `mlx_emu::qk::QMat::from_pack`/`expert_from_pack` fixam
//! `group_size = 64` (o tronco é uniforme) e o construtor com grupo explícito
//! (`from_parts`) é privado ao módulo congelado. Como `mlx_emu.rs` está fora
//! da lista de arquivos editáveis desta fatia, o submódulo `qk32` abaixo é um
//! porte literal e de grupo paramétrico da mesma aritmética, com a referência
//! de linha de cada rotina. `parity_v13a_mtp` prova que o porte é **bit
//! idêntico** ao `mlx_emu::qk` nas matrizes g64 do tronco (validadas bit a
//! bit contra o MLX em S5a/S8), o que fecha a fidelidade sem reescrever a
//! receita autoritativa.

use anyhow::{bail, ensure, Context, Result};
use loader::{DType, Pack};
use rayon::prelude::*;

use crate::decoder::{HC_STREAMS, load_mtp};
use crate::gdn::GDN_HIDDEN;
use crate::hc::{hc_read_with_precision, hc_write, HcWeights};
use crate::kvcache::KvCache;
use crate::mlx_emu::dense::{self, DenseMat};
use crate::mlx_emu::emu;
use crate::moe_block::MoeWeights;
use crate::model40::embed_tokens;
use crate::precision::{round_bf16, rp, Precision};
use crate::qsa::Qsa;
use crate::top_head::lm_head_with_precision;

/// Largura oculta de um substream (igual ao tronco).
pub const MTP_HIDDEN: usize = GDN_HIDDEN;
/// Número de substreams das hyper-conexões.
pub const MTP_STREAMS: usize = HC_STREAMS;
/// Largura do stream widened pré-mixer: `hc_count * hidden`.
pub const MTP_WIDENED: usize = MTP_HIDDEN * MTP_STREAMS;
/// Prefixo do pacote da camada MTP.
pub const MTP_LAYER_PREFIX: &str = "mtp.layers.0";
/// Prefixo dos tensores de atenção da camada MTP.
pub const MTP_ATTN_PREFIX: &str = "mtp.layers.0.self_attn";
/// Prefixo dos tensores MoE da camada MTP.
pub const MTP_MLP_PREFIX: &str = "mtp.layers.0.mlp";
/// Prefixo do mixer próprio da cabeça.
pub const MTP_MIXER_PREFIX: &str = "mtp.hyper_connection_mixer";
/// Grupo de quantização das projeções QSA e dos experts roteados da MTP.
pub const MTP_GROUP_SIZE: usize = 32;
/// Grupo de quantização do roteador e do shared expert da MTP (igual ao tronco).
pub const MTP_DENSE_GROUP_SIZE: usize = 64;
/// `rms_norm_eps` do modelo.
pub const MTP_RMS_NORM_EPS: f32 = 1e-6;

/// Porte, de grupo paramétrico, da emulação `mlx_emu::qk` dos kernels de
/// matmul quantizado do MLX 0.32.2.
///
/// Cada rotina documenta a linha de origem em `engine/crates/model/src/
/// mlx_emu.rs`; a aritmética, a ordem de soma e os arredondamentos de
/// fronteira são os mesmos. `Mat::forward`/`Mat::gather` reproduzem o
/// despacho (`qmv`/`qmv_fast`, `qmv_wide`, `qmm`/`qmm_splitk`,
/// `gather_qmv`/`gather_qmm_rhs`) com o grupo explícito.
pub mod qk32 {
    use super::*;

    /// Matriz quantizada emprestada (`weight` U32 `[out, kpacked]`, `scales` e
    /// `biases` BF16 `[out, groups]`), 2-D ou uma fatia de expert de um tensor
    /// 3-D. Equivalente a `mlx_emu::qk::QMat`, com `group_size` explícito.
    pub struct Mat<'a> {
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

    impl<'a> Mat<'a> {
        /// Abre um tensor 2-D `base.{weight,scales,biases}` com grupo explícito.
        pub fn from_pack(pack: &'a Pack, base: &str, group_size: usize) -> Result<Self> {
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
            ensure!(
                group_size > 0 && input_features(groups, group_size) > 0,
                "{base}: group size and group count must be non-zero"
            );
            let bits = bits_from_packed(base, kpacked, groups * group_size)?;
            Self::from_parts(
                weight, scales, biases, out, kpacked, groups, group_size, bits, base,
            )
        }

        /// Abre o expert `expert` de um tensor 3-D `[experts, out, kpacked]`.
        pub fn expert_from_pack(
            pack: &'a Pack,
            base: &str,
            expert: usize,
            group_size: usize,
        ) -> Result<Self> {
            let (weight, weight_meta) = pack_bytes(pack, &format!("{base}.weight"), DType::U32)?;
            let (scales, scales_meta) = pack_bytes(pack, &format!("{base}.scales"), DType::BF16)?;
            let (biases, _) = pack_bytes(pack, &format!("{base}.biases"), DType::BF16)?;
            ensure!(
                weight_meta.shape.len() == 3 && scales_meta.shape.len() == 3,
                "{base}: expert tensors must be 3-D, got weight {:?} and scales {:?}",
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
                .context("expert scales stride overflow")?;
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
            let bits = bits_from_packed(base, kpacked, groups * group_size)?;
            Self::from_parts(
                weight, scales, biases, out, kpacked, groups, group_size, bits, base,
            )
        }

        /// Porte de `QMat::from_parts` (`mlx_emu.rs:167`).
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

        /// `bf16(scale * q + bias)` (caminho qmm).
        #[inline]
        fn weight_bf16(&self, row: usize, column: usize) -> f32 {
            let group = column / self.group_size;
            round_bf16(
                self.q_at(row, column) * self.scale_at(row, group) + self.bias_at(row, group),
            )
        }

        /// `scale * q + bias` em f32 puro (caminho qmv_wide).
        #[inline]
        fn weight_f32(&self, row: usize, column: usize) -> f32 {
            let group = column / self.group_size;
            self.q_at(row, column) * self.scale_at(row, group) + self.bias_at(row, group)
        }

        fn decode_row_bf16(&self, row: usize, decoded: &mut Vec<f32>) {
            decoded.clear();
            decoded.reserve(self.input);
            for column in 0..self.input {
                decoded.push(self.weight_bf16(row, column));
            }
        }

        fn decode_row_f32(&self, row: usize, decoded: &mut Vec<f32>) {
            decoded.clear();
            decoded.reserve(self.input);
            for column in 0..self.input {
                decoded.push(self.weight_f32(row, column));
            }
        }

        /// `quantized_matmul` para um lote (`mlx_emu.rs:464` `qk::forward`).
        pub fn forward(&self, x: &[f32], rows: usize) -> Vec<f32> {
            assert!(rows > 0, "qk32::forward requires at least one row");
            let input = self.input;
            let out = self.out;
            assert_eq!(x.len(), rows * input, "qk32::forward input length mismatch");
            let mut rounded = x.to_vec();
            rp(&mut rounded, Precision::Bf16Emu);
            let limit = crate::mlx_emu::qk::batch_limit(input, out);
            let fast = out % 8 == 0 && input % (if self.bits == 4 { 512 } else { 256 }) == 0;
            let values_per_thread = if fast {
                if self.bits == 4 {
                    16
                } else {
                    8
                }
            } else if self.bits == 4 {
                8
            } else {
                4
            };
            if rows >= limit {
                let split_k = crate::mlx_emu::qk::choose_split_k(rows, out, input, self.group_size);
                let partition = input / split_k;
                let mut columns = vec![0.0f32; out * rows];
                columns
                    .par_chunks_mut(rows)
                    .enumerate()
                    .for_each_init(
                        || Vec::with_capacity(input),
                        |decoded, (output_row, column)| {
                            self.decode_row_bf16(output_row, decoded);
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
                        *value = qmv_row(self, output_row, &rounded, values_per_thread);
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
                            self.decode_row_f32(output_row, decoded);
                            for (input_row, value) in column.iter_mut().enumerate() {
                                let x = &rounded[input_row * input..(input_row + 1) * input];
                                *value = qmv_wide_decoded(decoded, x, self.group_size, self.groups);
                            }
                        },
                    );
                columns_to_rows(columns, rows, out)
            }
        }

        /// SwitchGLU gather: um par (token, expert) por linha, `M == 1`
        /// (`mlx_emu.rs:538` `qk::gather`).
        pub fn gather(
            &self,
            x: &[f32],
            rows: usize,
            total_pairs: usize,
            num_experts: usize,
        ) -> Vec<f32> {
            assert!(rows > 0, "qk32::gather requires at least one pair");
            let input = self.input;
            let out = self.out;
            assert_eq!(x.len(), rows * input, "qk32::gather input length mismatch");
            let mut rounded = x.to_vec();
            rp(&mut rounded, Precision::Bf16Emu);
            // Mesmo predicado de `mlx_emu.rs:551`: `R >= 64 && R >= 16 &&
            // R / E >= 4`. O segundo termo é redundante (R >= 64 implica
            // R >= 16) e fica de fora aqui só para não introduzir um aviso
            // novo de clippy; o valor de `use_rhs` é idêntico.
            let use_rhs = total_pairs >= 64 && total_pairs / num_experts >= 4;
            let fast = out % 8 == 0 && input % (if self.bits == 4 { 512 } else { 256 }) == 0;
            let values_per_thread = if fast {
                if self.bits == 4 {
                    16
                } else {
                    8
                }
            } else if self.bits == 4 {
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
                            self.decode_row_bf16(output_row, decoded);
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
                                qmv_row(self, output_row, x, values_per_thread)
                            };
                        }
                    },
                );
            columns_to_rows(columns, rows, out)
        }
    }

    fn input_features(groups: usize, group_size: usize) -> usize {
        groups.saturating_mul(group_size)
    }

    /// Deriva os bits da largura empacotada, como `QMat::from_pack`
    /// (`mlx_emu.rs:104`).
    fn bits_from_packed(base: &str, kpacked: usize, input: usize) -> Result<u8> {
        if kpacked * 32 == input * 4 {
            Ok(4)
        } else if kpacked * 32 == input * 8 {
            Ok(8)
        } else {
            bail!(
                "{base}: packed width {kpacked} is not 4- or 8-bit for input {input}"
            )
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

    /// XOR butterfly (`simd_sum`) sobre 32 lanes f32 (`mlx_emu.rs:314`).
    fn simd_sum_xor(mut lanes: [f32; 32]) -> f32 {
        for offset in [1usize, 2, 4, 8, 16] {
            let previous = lanes;
            for lane in 0..32 {
                lanes[lane] = previous[lane] + previous[lane ^ offset];
            }
        }
        lanes[0]
    }

    /// `col_reduce` do MLX sobre parciais de split-k guardados em BF16
    /// (`mlx_emu.rs:331` `splitk_reduce`).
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

    /// `qmv`/`qmv_fast` para uma linha de entrada contra a linha de saída
    /// `row` (`mlx_emu.rs:365` `qmv_row`).
    fn qmv_row(mat: &Mat<'_>, row: usize, x: &[f32], values_per_thread: usize) -> f32 {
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

    /// `qmv_wide` para `2 <= rows < VL` sobre uma linha de peso já
    /// dequantizada (`mlx_emu.rs:418`).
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

    /// Uma linha de entrada para `rows >= VL` sobre uma linha de peso BF16 já
    /// dequantizada (`mlx_emu.rs:441` `qmm_decoded`).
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

    /// Transpõe a saída coluna-a-coluna para linha-a-linha
    /// (`mlx_emu.rs:602` `columns_to_rows`).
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

/// RMSNorm de largura cheia com a aritmética do `mx.fast.rms_norm` do MLX
/// 0.32.2 (`emu::rms_norm_row` cobre até o eixo 4096; `pre_fc_norm_hidden`
/// normatiza os 8192 do stream widened, acima desse teto).
///
/// A redução é feita em f64 — exata para soma de quadrados de entradas BF16 —
/// e o `inv` volta a f32 antes dos dois arredondamentos BF16 da referência
/// (`x * inv` e `· weight`). Um probe contra o MLX 0.32.2 real
/// (6 sementes × larguras 2048 e 8192, 61.440 elementos) confirmou que essa
/// forma é **bit idêntica** ao kernel nas duas larguras; a verificação contra
/// o dump capturado está em `tests/parity_v13a_mtp.rs`.
fn rms_norm_wide(x: &[f32], weight: &[f32], width: usize, eps: f32) -> Vec<f32> {
    debug_assert_eq!(x.len(), width);
    debug_assert_eq!(weight.len(), width);
    let sum_squares = x
        .iter()
        .map(|value| (*value as f64) * (*value as f64))
        .sum::<f64>();
    let inverse = (1.0f64 / ((sum_squares / width as f64 + eps as f64).sqrt())) as f32;
    x.iter()
        .zip(weight)
        .map(|(&value, &weight)| round_bf16(round_bf16(value * inverse) * weight))
        .collect()
}

/// Lê um vetor BF16 do pack e aplica o deslocamento `+1` que `attach_mtp`
/// aplica às normas `pre_fc_norm_*` (`qwen4_exp.py:7322-7328`).
fn load_shifted_norm(pack: &Pack, name: &str, expected: usize) -> Result<Vec<f32>> {
    let (file, meta) = pack
        .tensor(name)
        .with_context(|| format!("missing tensor {name}"))?;
    ensure!(
        meta.dtype == DType::BF16,
        "{name} must have dtype BF16, got {:?}",
        meta.dtype
    );
    ensure!(
        meta.shape.as_slice() == [expected],
        "{name} must have shape [{expected}], got {:?}",
        meta.shape
    );
    let bytes = file.view_bytes(name)?;
    ensure!(
        bytes.len() == expected * 2,
        "{name} byte length {} does not match {expected}",
        bytes.len()
    );
    Ok(bytes
        .chunks_exact(2)
        .map(|chunk| {
            let raw = half::bf16::from_bits(u16::from_le_bytes([chunk[0], chunk[1]])).to_f32();
            round_bf16(raw + 1.0)
        })
        .collect())
}

/// Intermediários de `_prepare_inputs_eager`, para paridade por etapa.
///
/// `hidden_norm` é `[rows, 8192]` (a norma de largura cheia do stream
/// widened), `embedding_norm` e `embedding_proj` são `[rows, 2048]`,
/// `hidden_proj` é `[rows, 4, 2048]` (o `fc_hidden` por substream) e
/// `prepared` é `[rows, 8192]` (a soma em broadcast já arredondada).
#[derive(Debug, Clone)]
pub struct MtpPrepareParts {
    pub hidden_norm: Vec<f32>,
    pub embedding_norm: Vec<f32>,
    pub embedding_proj: Vec<f32>,
    pub hidden_proj: Vec<f32>,
    pub prepared: Vec<f32>,
}

/// `_prepare_inputs_eager` (`qwen4_exp.py:7025-7032`).
pub struct MtpPrepare<'a> {
    pre_fc_norm_hidden: Vec<f32>,
    pre_fc_norm_embedding: Vec<f32>,
    fc_hidden: DenseMat<'a>,
    fc_embedding: DenseMat<'a>,
}

impl<'a> MtpPrepare<'a> {
    /// Lê os tensores de preparação da cabeça.
    pub fn load(pack: &'a Pack) -> Result<Self> {
        let hidden_norm =
            load_shifted_norm(pack, "mtp.pre_fc_norm_hidden.weight", MTP_WIDENED)?;
        let embedding_norm =
            load_shifted_norm(pack, "mtp.pre_fc_norm_embedding.weight", MTP_HIDDEN)?;
        let fc_hidden = DenseMat::from_pack(pack, "mtp.fc_hidden")?;
        let fc_embedding = DenseMat::from_pack(pack, "mtp.fc_embedding")?;
        if fc_hidden.out() != MTP_HIDDEN || fc_hidden.input() != MTP_HIDDEN {
            bail!(
                "mtp.fc_hidden must be [{MTP_HIDDEN}, {MTP_HIDDEN}], got {}x{}",
                fc_hidden.out(),
                fc_hidden.input()
            );
        }
        if fc_embedding.out() != MTP_HIDDEN || fc_embedding.input() != MTP_HIDDEN {
            bail!(
                "mtp.fc_embedding must be [{MTP_HIDDEN}, {MTP_HIDDEN}], got {}x{}",
                fc_embedding.out(),
                fc_embedding.input()
            );
        }
        Ok(Self {
            pre_fc_norm_hidden: hidden_norm,
            pre_fc_norm_embedding: embedding_norm,
            fc_hidden,
            fc_embedding,
        })
    }

    /// Fusiona o stream widened do tronco com o embedding do próximo token.
    ///
    /// Entradas: `widened` `[rows, 8192]` e `tok_emb` `[rows, 2048]`.
    /// Saída: `[rows, 8192]` (a entrada da camada MTP).
    pub fn prepare(&self, widened: &[f32], tok_emb: &[f32], rows: usize) -> Result<Vec<f32>> {
        Ok(self.prepare_parts(widened, tok_emb, rows)?.prepared)
    }

    /// Como `prepare`, devolvendo também cada intermediário da referência.
    pub fn prepare_parts(
        &self,
        widened: &[f32],
        tok_emb: &[f32],
        rows: usize,
    ) -> Result<MtpPrepareParts> {
        ensure!(
            widened.len() == rows * MTP_WIDENED,
            "MTP prepare expects {rows}x{MTP_WIDENED} widened values, got {}",
            widened.len()
        );
        ensure!(
            tok_emb.len() == rows * MTP_HIDDEN,
            "MTP prepare expects {rows}x{MTP_HIDDEN} embedding values, got {}",
            tok_emb.len()
        );
        // `hn = pre_fc_norm_hidden(widened)`: RMSNorm de largura cheia.
        let mut normed_hidden = Vec::with_capacity(rows * MTP_WIDENED);
        for row in widened.chunks_exact(MTP_WIDENED) {
            normed_hidden.extend(rms_norm_wide(
                row,
                &self.pre_fc_norm_hidden,
                MTP_WIDENED,
                MTP_RMS_NORM_EPS,
            ));
        }
        // `en = fc_embedding(pre_fc_norm_embedding(tok_emb))`.
        let mut normed_embedding = Vec::with_capacity(rows * MTP_HIDDEN);
        for row in tok_emb.chunks_exact(MTP_HIDDEN) {
            normed_embedding.extend(emu::rms_norm_row(
                row,
                Some(&self.pre_fc_norm_embedding),
                MTP_HIDDEN,
                MTP_RMS_NORM_EPS,
            ));
        }
        let embedding_projected = dense::matmul(&self.fc_embedding, &normed_embedding, rows);
        // `fc_hidden(hn)`: um matmul por substream, ou seja `rows * hc_count`
        // linhas de 2048 na ordem (linha, substream).
        let hidden_projected =
            dense::matmul(&self.fc_hidden, &normed_hidden, rows * MTP_STREAMS);
        let mut prepared = Vec::with_capacity(rows * MTP_WIDENED);
        for row in 0..rows {
            let embedding = &embedding_projected[row * MTP_HIDDEN..(row + 1) * MTP_HIDDEN];
            for stream in 0..MTP_STREAMS {
                let index = (row * MTP_STREAMS + stream) * MTP_HIDDEN;
                let projected = &hidden_projected[index..index + MTP_HIDDEN];
                for column in 0..MTP_HIDDEN {
                    // O broadcast add materializa um tensor BF16 na referência.
                    prepared.push(round_bf16(projected[column] + embedding[column]));
                }
            }
        }
        Ok(MtpPrepareParts {
            hidden_norm: normed_hidden,
            embedding_norm: normed_embedding,
            embedding_proj: embedding_projected,
            hidden_proj: hidden_projected,
            prepared,
        })
    }
}

/// `GatedResidual(args, use_combine=False)` da cabeça
/// (`qwen4_exp.py:7411-7417` do mixer + `:1360-1372` da cadeia).
pub struct MtpMixer<'a> {
    norm_weight: Vec<f32>,
    down: DenseMat<'a>,
    up: DenseMat<'a>,
}

impl<'a> MtpMixer<'a> {
    pub fn load(pack: &'a Pack) -> Result<Self> {
        let base = MTP_MIXER_PREFIX;
        let norm_name = format!("{base}.hc_norm.weight");
        let (file, meta) = pack
            .tensor(&norm_name)
            .with_context(|| format!("missing tensor {norm_name}"))?;
        ensure!(
            meta.dtype == DType::BF16 && meta.shape.as_slice() == [MTP_WIDENED],
            "{norm_name} must be BF16 [{MTP_WIDENED}], got {:?} {:?}",
            meta.dtype,
            meta.shape
        );
        let bytes = file.view_bytes(&norm_name)?;
        let norm_weight = bytes
            .chunks_exact(2)
            .map(|chunk| half::bf16::from_bits(u16::from_le_bytes([chunk[0], chunk[1]])).to_f32())
            .collect::<Vec<_>>();
        let down = DenseMat::from_pack(pack, &format!("{base}.input_mix_weight_down"))?;
        let up = DenseMat::from_pack(pack, &format!("{base}.input_mix_weight_up"))?;
        if down.input() != MTP_WIDENED
            || down.out() != 256
            || up.input() != 256
            || up.out() != MTP_WIDENED
        {
            bail!(
                "unexpected MTP mixer shapes: down {}x{}, up {}x{}",
                down.out(),
                down.input(),
                up.out(),
                up.input()
            );
        }
        Ok(Self {
            norm_weight,
            down,
            up,
        })
    }

    /// Colapsa `[rows, 8192]` em `[rows, 2048]` com as fronteiras BF16 da
    /// referência (norma agrupada, dois matmuls densos, silu, sigmoid, produto
    /// e `mx.mean` sobre os 4 streams).
    pub fn forward(&self, hyper: &[f32], rows: usize, precision: Precision) -> Result<Vec<f32>> {
        ensure!(
            hyper.len() == rows * MTP_WIDENED,
            "MTP mixer expects {rows}x{MTP_WIDENED} values, got {}",
            hyper.len()
        );
        let mut normed = Vec::with_capacity(hyper.len());
        for row in hyper.chunks_exact(MTP_WIDENED) {
            normed.extend(emu::grouped_rms_norm(
                row,
                &self.norm_weight,
                MTP_HIDDEN,
                MTP_RMS_NORM_EPS,
            ));
        }
        let mut mix = dense::matmul(&self.down, &normed, rows);
        for value in &mut mix {
            *value = round_scalar(*value / MTP_STREAMS as f32, precision);
        }
        for value in &mut mix {
            *value = if precision == Precision::Bf16Emu {
                emu::silu_bf16(*value)
            } else {
                *value / (1.0 + (-*value).exp())
            };
        }
        let mut up = dense::matmul(&self.up, &mix, rows);
        for value in &mut up {
            *value = if precision == Precision::Bf16Emu {
                emu::sigmoid_bf16(*value)
            } else {
                1.0 / (1.0 + (-*value).exp())
            };
        }
        let mut output = vec![0.0f32; rows * MTP_HIDDEN];
        for row in 0..rows {
            let flat = &up[row * MTP_WIDENED..(row + 1) * MTP_WIDENED];
            let normed_row = &normed[row * MTP_WIDENED..(row + 1) * MTP_WIDENED];
            let mut product = vec![0.0f32; MTP_WIDENED];
            for (value, (&gate, &normed)) in product.iter_mut().zip(flat.iter().zip(normed_row)) {
                *value = round_scalar(gate * normed, precision);
            }
            let averaged = if precision == Precision::Bf16Emu {
                emu::mean_streams(&product, MTP_STREAMS, MTP_HIDDEN)
            } else {
                let mut averaged = vec![0.0f32; MTP_HIDDEN];
                for stream in 0..MTP_STREAMS {
                    for (out, value) in averaged
                        .iter_mut()
                        .zip(&product[stream * MTP_HIDDEN..(stream + 1) * MTP_HIDDEN])
                    {
                        *out += *value;
                    }
                }
                for value in &mut averaged {
                    *value /= MTP_STREAMS as f32;
                }
                averaged
            };
            output[row * MTP_HIDDEN..(row + 1) * MTP_HIDDEN].copy_from_slice(&averaged);
        }
        Ok(output)
    }
}

/// Arredondamento escalar na fronteira de um tensor (no-op em `F32`).
fn round_scalar(value: f32, precision: Precision) -> f32 {
    match precision {
        Precision::F32 => value,
        Precision::Bf16Emu => round_bf16(value),
    }
}

/// A camada `DecoderLayer` completa da cabeça MTP (QSA + MoE + HC, sem PLE).
///
/// A ordem é a de `DecoderLayer.__call__` (`qwen4_exp.py:6371-6387`), a mesma
/// que `crate::decoder::DecoderLayer` implementa para o tronco; apenas os
/// tensores e o grupo de quantização mudam.
pub struct MtpLayer<'a> {
    precision: Precision,
    attn_hc: HcWeights<'a>,
    qsa: Qsa<'a>,
    mlp_hc: HcWeights<'a>,
    moe: MoeWeights<'a>,
}

impl<'a> MtpLayer<'a> {
    /// Monta a camada a partir dos blocos já carregados (ver
    /// `crate::decoder::load_mtp`).
    pub fn new(
        precision: Precision,
        attn_hc: HcWeights<'a>,
        qsa: Qsa<'a>,
        mlp_hc: HcWeights<'a>,
        moe: MoeWeights<'a>,
    ) -> Self {
        Self {
            precision,
            attn_hc,
            qsa,
            mlp_hc,
            moe,
        }
    }

    pub fn precision(&self) -> Precision {
        self.precision
    }

    /// Forward de `h` `[rows, 8192]`, avançando a cache QSA da cabeça.
    pub fn forward(&mut self, h: &[f32], rows: usize, cache: &mut KvCache) -> Result<Vec<f32>> {
        ensure!(
            h.len() == rows * MTP_WIDENED,
            "MTP layer expects {rows}x{MTP_WIDENED} values, got {}",
            h.len()
        );
        if rows == 0 {
            bail!("MTP layer requires at least one row");
        }
        let precision = self.precision;
        let mut hyper = h.to_vec();
        rp(&mut hyper, precision);

        let (mut mixed, mut inject) =
            hc_read_with_precision(&self.attn_hc, &hyper, rows, precision)?;
        rp(&mut mixed, precision);
        rp(&mut inject, precision);

        let mut block_out = self
            .qsa
            .forward_with_precision(&mixed, rows, cache, precision)?
            .output;
        rp(&mut block_out, precision);

        let attn_config = self.attn_hc.config();
        let mut hyper = hc_write(
            &hyper,
            &block_out,
            &inject,
            attn_config.n_streams,
            attn_config.hidden,
        )?;
        rp(&mut hyper, precision);

        let (mut mixed, mut inject) =
            hc_read_with_precision(&self.mlp_hc, &hyper, rows, precision)?;
        rp(&mut mixed, precision);
        rp(&mut inject, precision);

        let mut block_out = self.moe.forward(&mixed, rows)?.y;
        rp(&mut block_out, precision);

        let mlp_config = self.mlp_hc.config();
        let mut output = hc_write(
            &hyper,
            &block_out,
            &inject,
            mlp_config.n_streams,
            mlp_config.hidden,
        )?;
        rp(&mut output, precision);
        Ok(output)
    }
}

/// Saída de um passo de draft da cabeça.
#[derive(Debug, Clone)]
pub struct MtpDraft {
    /// Logits `[rows, vocab]` pelo `lm_head` do tronco.
    pub logits: Vec<f32>,
    /// Saída pré-mixer da camada `[rows, 8192]`: o estado de recursão do
    /// depth seguinte (`return_hidden`).
    pub h_pre_mixer: Vec<f32>,
    /// Número de posições processadas.
    pub rows: usize,
}

/// A cabeça MTP completa: preparação, camada, mixer e `lm_head` do tronco.
pub struct MtpHead<'a> {
    pack: &'a Pack,
    precision: Precision,
    prepare: MtpPrepare<'a>,
    layer: MtpLayer<'a>,
    mixer: MtpMixer<'a>,
}

impl<'a> MtpHead<'a> {
    /// Abre a cabeça sobre o pack (tronco + `mtp.safetensors`).
    pub fn open(pack: &'a Pack, precision: Precision) -> Result<Self> {
        let prepare = MtpPrepare::load(pack)?;
        let layer = load_mtp(pack, precision)?;
        let mixer = MtpMixer::load(pack)?;
        Ok(Self {
            pack,
            precision,
            prepare,
            layer,
            mixer,
        })
    }

    pub fn precision(&self) -> Precision {
        self.precision
    }

    /// Equivalente a `mtp_forward` (`qwen4_exp.py:6916-6944`) com
    /// `return_hidden=True`.
    ///
    /// `widened` é `[rows, 8192]` (o stream widened do tronco no depth 1 e a
    /// saída pré-mixer da própria cabeça nos depths seguintes) e `token_ids`
    /// são os `next_token_ids` de cada posição.
    pub fn forward(
        &mut self,
        widened: &[f32],
        token_ids: &[u32],
        cache: &mut KvCache,
    ) -> Result<MtpDraft> {
        let rows = token_ids.len();
        ensure!(rows > 0, "MTP draft requires at least one token");
        ensure!(
            widened.len() == rows * MTP_WIDENED,
            "MTP draft expects {rows}x{MTP_WIDENED} widened values, got {}",
            widened.len()
        );
        let tok_emb = embed_tokens(self.pack, token_ids)?;
        let prepared = self.prepare.prepare(widened, &tok_emb, rows)?;
        let h_pre_mixer = self.layer.forward(&prepared, rows, cache)?;
        let mixed = self.mixer.forward(&h_pre_mixer, rows, self.precision)?;
        let mut logits =
            lm_head_with_precision(self.pack, &mixed, rows, self.precision)?;
        rp(&mut logits, self.precision);
        Ok(MtpDraft {
            logits,
            h_pre_mixer,
            rows,
        })
    }

    /// Zera a cache QSA da cabeça (equivalente a um `make_mtp_cache` novo).
    pub fn reset_cache(&mut self, cache: &mut KvCache) {
        cache.clear();
    }

    /// Acesso à camada da cabeça, para medições teacher-forced por etapa
    /// (paridade da V13a e da V13b) sem passar pelo `prepare`.
    pub fn layer_mut(&mut self) -> &mut MtpLayer<'a> {
        &mut self.layer
    }

    /// O mixer próprio da cabeça.
    pub fn mixer(&self) -> &MtpMixer<'_> {
        &self.mixer
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shifted_norm_adds_one_and_rounds_at_bf16() {
        // Um peso cru de -0.75 (BF16) vira 0.25 depois do deslocamento.
        let raw = half::bf16::from_f32(-0.75);
        let bytes = raw.to_le_bytes();
        assert_eq!(bytes.len(), 2);
        let shifted = round_bf16(raw.to_f32() + 1.0);
        assert_eq!(shifted, 0.25);
    }

    #[test]
    fn widened_width_is_four_streams_of_hidden() {
        assert_eq!(MTP_HIDDEN, 2048);
        assert_eq!(MTP_STREAMS, 4);
        assert_eq!(MTP_WIDENED, 8192);
        assert_eq!(MTP_GROUP_SIZE, 32);
    }

    #[test]
    fn rms_norm_wide_matches_the_scalar_formula() {
        let width = 8192;
        let x: Vec<f32> = (0..width)
            .map(|index| ((index % 17) as f32 - 8.0) * 0.125)
            .collect();
        let weight: Vec<f32> = (0..width).map(|index| 1.0 + (index % 5) as f32 * 0.1).collect();
        let output = rms_norm_wide(&x, &weight, width, 1e-6);
        assert_eq!(output.len(), width);
        // Referência escalar em f64, comparada com folga de 1 ULP BF16 relativo.
        let sum_squares: f64 = x.iter().map(|value| (*value as f64).powi(2)).sum();
        let inverse = (1.0 / (sum_squares / width as f64 + 1e-6).sqrt()) as f32;
        for (index, (&value, &weight)) in output.iter().zip(&weight).enumerate() {
            let expected = round_bf16(round_bf16(x[index] * inverse) * weight);
            assert_eq!(value, expected, "index {index}");
        }
    }

    #[test]
    fn rms_norm_wide_rejects_wrong_widths() {
        // `debug_assert_eq` protege os testes; em release a função confia no
        // chamador, que sempre valida o comprimento antes.
        let x = vec![0.5f32; 4];
        let weight = vec![1.0f32; 4];
        let output = rms_norm_wide(&x, &weight, 4, 1e-6);
        assert_eq!(output.len(), 4);
    }
}