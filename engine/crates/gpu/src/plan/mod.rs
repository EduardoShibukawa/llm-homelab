//! V11a — pre-resolved decode dispatch plan, DAG wave scheduling and
//! double-buffered host inputs.
//!
//! Built once during `MetalEngine::open` by capturing every dispatch emitted
//! by the validated V1–V8a blocks into a capture-only `Recorder`, analyzing
//! exact RAW / WAW / WAR buffer-location hazards, and organizing independent
//! dispatches into concurrent waves separated by `memoryBarrierWithScope(Buffers)`.
//!
//! Per token, `DecodePlan`:
//! - writes only the tiny host-side inputs (`token`, precomputed RoPE `cos/sin`,
//!   PLE CPU sidecar gather) into the active double-buffer slot (`0` or `1`);
//! - patches the 20 position-dependent `u32` parameters (`kv_append` and `sdpa`
//!   across the 10 QSA layers);
//! - replays all ~2,052 pre-resolved dispatches in a single tight loop on one
//!   `MTLDispatchType::Concurrent` encoder with zero heap allocations, zero
//!   pipeline cache lookups, and zero arithmetic changes (bit-identical to V9).
//!
//! Slice R5 (movimento mecânico): o módulo foi dividido em submódulos —
//! `schedule` (ondas DAG, RW masks e patches de posição), `fuse` (rewrites de
//! kernels fundidos V11b/IDXf), `decode` (orquestração do `DecodePlan`) e
//! `profile` (diagnósticos IDXj). A API pública `crate::plan::*` é preservada
//! 100% pelos `pub use` abaixo.

mod decode;
mod fuse;
mod profile;
mod schedule;

pub use decode::DecodePlan;
pub use fuse::{FusionScratch, FusionStats, fuse_captured_dispatches};
pub use profile::{ablation_profile, profile_by_shape};
pub use schedule::{
    ScheduledPlan, clone_plan_with_swaps, kernel_rw_mask, schedule_concurrent,
    schedule_concurrent_gated, schedule_serial, splice_two_pass_sdpa,
};

use anyhow::{Context, Result, ensure};
use loader::Pack;
use model::ple::{PLE_CONTEXT_LEN, PLE_EMBED_DIM, PLE_EOS_ID, PleWeights};

use crate::arena::BufView;
use crate::k_attn;

#[cfg(test)]
use crate::k_fused::{self, FusionConfig};
#[cfg(test)]
use crate::{
    blk_gdn, blk_hc, blk_moe, blk_ple, blk_top, k_dense, k_elem, k_gather, k_gdn, k_index, k_qmv,
};
#[cfg(test)]
use backend::recorder::CapturedDispatch;
#[cfg(test)]
use backend::{MetalContext, PipelineCache, Recorder};
#[cfg(test)]
use fuse::buf_eq;
#[cfg(test)]
use objc2::rc::Retained;
#[cfg(test)]
use objc2::runtime::ProtocolObject;
#[cfg(test)]
use objc2_metal::MTLBuffer;
#[cfg(test)]
use schedule::pos_patch_spec;

/// Cap denso (sem indexer): o teto do `threadgroup` dos kernels de atenção.
pub const DENSE_CONTEXT: usize = 2048;
/// Cap longo de contexto (indexer QSA ligado). Fonte canônica para planos.
pub const LONG_CONTEXT: usize = 262_144;

/// O indexer QSA está ligado no processo (`LLMH_QSA_INDEXER=1`)?
pub fn qsa_indexer_enabled() -> bool {
    matches!(std::env::var("LLMH_QSA_INDEXER").as_deref(), Ok("1"))
}

/// Should the trunk KV cache cap follow `LLMH_BATCH_CAP` when batch decode is on?
pub fn trunk_kv_follows_batch_enabled() -> bool {
    matches!(
        std::env::var("LLMH_TRUNK_KV_FOLLOWS_BATCH")
            .as_deref()
            .map(str::trim),
        Ok("1") | Ok("true") | Ok("on")
    )
}

/// Parameters for [`resolve_qsa_context_cap`].
#[derive(Debug, Clone, Copy)]
pub struct TrunkCapArgs {
    pub model_max_pos: usize,
    pub num_qsa_layers: usize,
    pub indexer_enabled: bool,
    pub env_kv_cap: Option<usize>,
    pub budget_bytes: usize,
    pub batch_decode: bool,
    pub follow_batch: bool,
    pub batch_cap: Option<usize>,
}

/// Pure resolver for the trunk KV context cap (env-free for unit tests).
pub fn resolve_qsa_context_cap(args: TrunkCapArgs) -> usize {
    if !args.indexer_enabled {
        return DENSE_CONTEXT;
    }
    let bpt = crate::paged_kv::qwen4_kv_bytes_per_token(args.num_qsa_layers.max(1), 2, 256, 128, 4);
    let effective_override = match (args.env_kv_cap, args.batch_decode && args.follow_batch) {
        (Some(v), _) => Some(v),
        (None, true) => Some(args.batch_cap.unwrap_or(DENSE_CONTEXT)),
        (None, false) => None,
    };
    let derived = crate::paged_kv::effective_kv_cap(
        args.model_max_pos,
        bpt,
        args.budget_bytes,
        effective_override,
    );
    derived.clamp(DENSE_CONTEXT, LONG_CONTEXT)
}

/// Derive the runtime KV cache cap from the model's declared max context,
/// `LLMH_KV_BUDGET_MB` (default 8 GiB), and optional `LLMH_KV_CAP` override.
/// When `LLMH_BATCH_DECODE=1` and `LLMH_TRUNK_KV_FOLLOWS_BATCH=1`, the trunk
/// cap follows `LLMH_BATCH_CAP` instead of reserving the full 262K budget.
pub fn qsa_context_cap_for_model(model_max_pos: usize, num_qsa_layers: usize) -> usize {
    let env_cap = std::env::var("LLMH_KV_CAP")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&v| v > 0);
    let batch_decode = matches!(
        std::env::var("LLMH_BATCH_DECODE").as_deref().map(str::trim),
        Ok("1") | Ok("true") | Ok("on")
    );
    let batch_cap = std::env::var("LLMH_BATCH_CAP")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&v| v > 0);
    let budget = crate::paged_kv::kv_budget_bytes_from_env();
    resolve_qsa_context_cap(TrunkCapArgs {
        model_max_pos,
        num_qsa_layers,
        indexer_enabled: qsa_indexer_enabled(),
        env_kv_cap: env_cap,
        budget_bytes: budget,
        batch_decode,
        follow_batch: trunk_kv_follows_batch_enabled(),
        batch_cap,
    })
}

/// Cap do cache KV: o denso para sem indexer, o longo derivado por orçamento com o indexer ligado.
pub fn qsa_context_cap() -> usize {
    qsa_context_cap_for_model(LONG_CONTEXT, 10)
}

/// How a position-dependent dispatch is updated before replaying `pos0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PosPatchKind {
    /// Set `params[param_idx] = pos0 as u32`.
    Pos0,
    /// Set `params[param_idx] = (pos0 + rows) as u32` (`kv_len` in sparse attention; `rows=1` -> `pos0+1`).
    ///
    /// `rows` is read from `params[3]`, so this is only valid for kernels that
    /// actually carry `rows` there. For those that do not, use
    /// [`PosPatchKind::Pos0Plus1Fixed`].
    Pos0Plus1,
    /// Set `params[param_idx] = pos0 + 1` unconditionally.
    ///
    /// Same intent as [`PosPatchKind::Pos0Plus1`] for single-row decode, but
    /// without reading `rows` from `params[3]`. Required for kernels whose
    /// `params[3]` is something else: `k_sdpa_vector_i8` passes
    /// `scale.to_bits()` there, which would blow up `kv_len` to ~1e9.
    Pos0Plus1Fixed,
    /// Update `k_index_pool` for M=1 at `pos0` (`n_blocks` = 0/1, `block_offset`).
    IndexPool,
    /// Update `k_index_score` / `k_index_score_bf16` at `pos0` (`n_blocks`, `pos_start`, and grid width).
    IndexScore,
    /// Update `k_index_topk_parallel` at `pos0` (`n_blocks`).
    IndexTopk { ratio: usize },
}

/// Coordinates of one position-dependent dispatch inside a scheduled plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PosPatch {
    pub dispatch_idx: usize,
    pub param_idx: usize,
    pub kind: PosPatchKind,
}

/// Precompute the `[MAX_CONTEXT][64]` RoPE `cos/sin` lookup table once at load
/// time (bit-identical to `k_attn::rope_tables_rows`).
pub fn precompute_rope_tables(max_context: usize) -> Vec<[f32; k_attn::QSA_ROTARY_DIM]> {
    let freqs = k_attn::rope_inverse_frequencies();
    let half = k_attn::QSA_ROTARY_DIM / 2;
    let mut table = Vec::with_capacity(max_context);
    for pos in 0..max_context {
        let mut row = [0.0f32; k_attn::QSA_ROTARY_DIM];
        let pos_f = pos as f32;
        for index in 0..half {
            let angle = pos_f * freqs[index];
            row[index] = angle.cos();
            row[half + index] = angle.sin();
        }
        table.push(row);
    }
    table
}

/// Host-side PLE state for one PLE-equipped layer inside `DecodePlan`.
pub struct PlePlanSlot {
    cpu_weights: PleWeights<'static>,
    history: [i64; PLE_CONTEXT_LEN],
    embedding_views: [BufView; 2],
}

// SAFETY: `PleWeights<'static>` only holds immutable references into the
// memory-mapped pack owned by `MetalEngine::cpu_pack`; `MetalEngine::Drop`
// drops `plan` before releasing `cpu_pack`.
unsafe impl Send for PlePlanSlot {}

impl PlePlanSlot {
    pub fn open(
        cpu_pack: &'static Pack,
        layer: usize,
        slot0_embedding: BufView,
        slot1_embedding: BufView,
    ) -> Result<Self> {
        ensure!(
            slot0_embedding.elements() == PLE_EMBED_DIM
                && slot1_embedding.elements() == PLE_EMBED_DIM,
            "PLE plan slot embedding views must have {PLE_EMBED_DIM} f32 elements"
        );
        let cpu_weights = PleWeights::load(cpu_pack, layer)
            .with_context(|| format!("load PLE CPU weights for layer {layer}"))?;
        Ok(Self {
            cpu_weights,
            history: [PLE_EOS_ID; PLE_CONTEXT_LEN],
            embedding_views: [slot0_embedding, slot1_embedding],
        })
    }

    pub fn prepare(&mut self, id: u32, slot: usize) -> Result<()> {
        let emb = self.cpu_weights.embedding(&[id], self.history)?;
        self.embedding_views[slot].fill_f32(&emb.values);
        self.history = emb.next_history;
        Ok(())
    }

    pub fn reset(&mut self) {
        self.history = [PLE_EOS_ID; PLE_CONTEXT_LEN];
    }

    pub fn history(&self) -> [i64; PLE_CONTEXT_LEN] {
        self.history
    }

    pub fn set_history(&mut self, history: [i64; PLE_CONTEXT_LEN]) {
        self.history = history;
    }

    pub fn embedding_views(&self) -> (&BufView, &BufView) {
        (&self.embedding_views[0], &self.embedding_views[1])
    }
}

#[cfg(test)]
mod tests {
    use super::LONG_CONTEXT;
    use super::*;
    use backend::{DispatchShape, PipelineKey};
    use model::engine_api::LmEngine;

    fn read_binding_f32(
        binding: &(Retained<ProtocolObject<dyn MTLBuffer>>, usize),
        element_offset: usize,
        elements: usize,
    ) -> Vec<f32> {
        let base = binding.0.contents().as_ptr().cast::<f32>();
        // SAFETY: pointer/len come from a live buffer mapping validated at allocation/load time.
        unsafe { std::slice::from_raw_parts(base.add(binding.1 / 4 + element_offset), elements) }
            .to_vec()
    }

    fn read_binding_bf16_u32(
        binding: &(Retained<ProtocolObject<dyn MTLBuffer>>, usize),
        word_offset: usize,
        words: usize,
    ) -> Vec<f32> {
        let base = binding.0.contents().as_ptr().cast::<u32>();
        // SAFETY: invariants upheld by caller; see surrounding context.
        let packed =
            unsafe { std::slice::from_raw_parts(base.add(binding.1 / 4 + word_offset), words) };
        packed
            .iter()
            .flat_map(|word| {
                [
                    f32::from_bits((word & 0xFFFF) << 16),
                    f32::from_bits(word & 0xFFFF_0000),
                ]
            })
            .collect()
    }

    fn read_binding_u32(
        binding: &(Retained<ProtocolObject<dyn MTLBuffer>>, usize),
        words: usize,
    ) -> Vec<u32> {
        let base = binding.0.contents().as_ptr().cast::<u32>();
        // SAFETY: pointer/len come from a live buffer mapping validated at allocation/load time.
        unsafe { std::slice::from_raw_parts(base.add(binding.1 / 4), words) }.to_vec()
    }

    fn round_f64_to_bf16(value: f64) -> f32 {
        let f = value as f32;
        let bits = f.to_bits();
        let lsb = (bits >> 16) & 1;
        f32::from_bits((bits + 0x7fff + lsb) & 0xffff_0000)
    }

    fn replay_captured(
        ctx: &MetalContext,
        pipelines: &PipelineCache,
        captures: &[CapturedDispatch],
        pos0: usize,
    ) -> Result<()> {
        let mut plan = schedule_serial(captures.to_vec());
        plan.patch_position(pos0);
        let mut rec = Recorder::new(ctx, pipelines);
        rec.begin_step()?;
        rec.replay_resolved(&plan.dispatches)?;
        rec.commit_and_wait()?;
        Ok(())
    }

    fn rel_l2_trace(got: &[f32], want: &[f32]) -> f64 {
        let (num, den) = got
            .iter()
            .zip(want)
            .fold((0.0f64, 0.0f64), |(n, d), (a, b)| {
                let delta = (*a as f64) - (*b as f64);
                (n + delta * delta, d + (*b as f64) * (*b as f64))
            });
        (num / den.max(1e-30)).sqrt()
    }

    fn qsa_trace_outputs(
        raw: &[CapturedDispatch],
        start: usize,
        _pos0: usize,
    ) -> Vec<(&'static str, Vec<f32>)> {
        let c = &raw[start..start + 13];
        vec![
            ("q_proj", read_binding_f32(&c[0].buffers[4], 0, 8192)),
            ("k_raw", read_binding_f32(&c[1].buffers[4], 0, 512)),
            ("v_proj", read_binding_f32(&c[2].buffers[4], 0, 512)),
            ("q_split", read_binding_f32(&c[3].buffers[1], 0, 4096)),
            ("gate", read_binding_f32(&c[3].buffers[2], 0, 4096)),
            ("q_norm", read_binding_f32(&c[4].buffers[2], 0, 4096)),
            ("q_post", read_binding_f32(&c[5].buffers[1], 0, 4096)),
            ("k_norm", read_binding_f32(&c[6].buffers[2], 0, 512)),
            ("k_post", read_binding_f32(&c[7].buffers[1], 0, 512)),
            // Include the whole cache: an incorrect stride may corrupt any
            // token while leaving the just-written row apparently correct.
            (
                "kcache_all",
                read_binding_bf16_u32(&c[8].buffers[2], 0, LONG_CONTEXT * 256),
            ),
            (
                "vcache_all",
                read_binding_bf16_u32(&c[8].buffers[3], 0, LONG_CONTEXT * 256),
            ),
            ("index_qk", read_binding_f32(&c[9].buffers[4], 0, 640)),
            (
                "index_raw_keys_all",
                read_binding_f32(&c[10].buffers[2], 0, LONG_CONTEXT * 128),
            ),
            ("index_q", read_binding_f32(&c[11].buffers[2], 0, 512)),
            (
                "index_pooled_all",
                read_binding_f32(&c[12].buffers[2], 0, (LONG_CONTEXT / 4) * 128),
            ),
            (
                "index_pooled_bf16_all",
                read_binding_bf16_u32(&c[12].buffers[3], 0, (LONG_CONTEXT / 4) * 64),
            ),
        ]
    }

    #[test]
    #[ignore = "requires aligned pack and Metal GPU; run under lockf --release --ignored --test-threads=1"]
    fn idxh_qsa_prep_all_tensor_trace() -> Result<()> {
        let pack = std::env::var_os("LLMH_PACK")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                std::path::PathBuf::from(std::env::var_os("HOME").expect("HOME"))
                    .join(".cache/llm-homelab/pack-aligned")
            });
        // SAFETY: serialized test/process context; no concurrent env mutation.
        unsafe { std::env::set_var("LLMH_QSA_INDEXER", "1") };
        let mut engine = crate::metal_engine::MetalEngine::open(&pack)?;
        let qsa_config = FusionConfig {
            idxf_qsa_prep_all: true,
            ..FusionConfig::validated_v11b()
        };
        engine.set_fusion_config(qsa_config)?;
        engine.set_encode_mode(crate::metal_engine::EncodeMode::PlanSerial);
        let prompt: Vec<u32> = (0..32).map(|i| 100 + (i * 37) % 1000).collect();
        let _ = engine.prefill(&prompt)?;

        let plan = engine.plan.as_mut().context("decode plan missing")?;
        // Trace the first pooling boundary: the full PlanSerial run first
        // departs from LegacySerial at prompt token 5, after the block closes at pos0=3.
        let pos0 = 3usize;
        let raw = plan.raw_captured_1pass.clone();
        let scratch = plan.fusion_scratch.clone();
        let (fused, _) = fuse_captured_dispatches(&raw, &engine.pipelines, qsa_config, &scratch)?;

        let mut starts = Vec::new();
        for i in 0..raw.len().saturating_sub(12) {
            if raw[i].kernel_name == k_qmv::KERNEL_FAST_Q8
                && raw[i + 1].kernel_name == k_qmv::KERNEL_FAST_Q8
                && raw[i + 2].kernel_name == k_qmv::KERNEL_FAST_Q8
                && raw[i + 3].kernel_name == k_attn::KERNEL_SPLIT_Q_GATE
                && raw[i + 4].kernel_name == k_elem::KERNEL_RMS_NORM_ROW
                && raw[i + 5].kernel_name == k_attn::KERNEL_ROPE_PARTIAL
                && raw[i + 6].kernel_name == k_elem::KERNEL_RMS_NORM_ROW
                && raw[i + 7].kernel_name == k_attn::KERNEL_ROPE_PARTIAL
                && raw[i + 8].kernel_name == k_attn::KERNEL_KV_APPEND
                && raw[i + 9].kernel_name == k_qmv::KERNEL_FAST_Q8
                && raw[i + 10].kernel_name == k_index::KERNEL_SPLIT_QK
                && raw[i + 11].kernel_name == k_index::KERNEL_PREPARE
                && raw[i + 12].kernel_name == k_index::KERNEL_POOL_BF16
            {
                starts.push(i);
            }
        }
        assert_eq!(starts.len(), 10, "expected one QSA input segment per layer");
        let fused_starts: Vec<usize> = fused
            .iter()
            .enumerate()
            .filter_map(|(i, d)| (d.kernel_name == k_fused::KERNEL_QMV_QUAD_Q8).then_some(i))
            .collect();
        assert_eq!(
            fused_starts.len(),
            10,
            "expected one fused QMV segment per layer"
        );

        for (layer, (start, qmv_fused)) in starts.into_iter().zip(fused_starts).enumerate() {
            let _ = engine.prefill(&prompt[..pos0])?;
            engine
                .plan
                .as_mut()
                .context("decode plan missing")?
                .prepare_inputs(prompt[pos0], pos0, 0)?;
            assert_eq!(
                fused[qmv_fused + 1].kernel_name,
                k_fused::KERNEL_QSA_PREP_ALL
            );
            // Recreate the exact candidate prefix through the dispatch before
            // this QSA layer so raw and fused sequences see identical inputs.
            let raw_segment = &raw[start..start + 13];
            let mut raw_prefix = fused[..qmv_fused].to_vec();
            raw_prefix.extend_from_slice(raw_segment);
            replay_captured(&engine.ctx, &engine.pipelines, &raw_prefix, pos0)?;
            let serial = qsa_trace_outputs(&raw, start, pos0);
            let _ = engine.prefill(&prompt[..pos0])?;
            engine
                .plan
                .as_mut()
                .context("decode plan missing")?
                .prepare_inputs(prompt[pos0], pos0, 0)?;
            replay_captured(
                &engine.ctx,
                &engine.pipelines,
                &fused[..qmv_fused + 2],
                pos0,
            )?;
            let fused_outputs = qsa_trace_outputs(&raw, start, pos0);
            let mut first_bad = None;
            for ((name, expected), (_, got)) in serial.iter().zip(&fused_outputs) {
                let l2 = rel_l2_trace(got, expected);
                let diffs = got
                    .iter()
                    .zip(expected)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                println!(
                    "IDXh QSA trace layer={layer} tensor={name} rel_l2={l2:.3e} bit_diffs={diffs}"
                );
                if diffs > 0 && first_bad.is_none() {
                    let index = got
                        .iter()
                        .zip(expected)
                        .position(|(a, b)| a.to_bits() != b.to_bits());
                    first_bad = index.map(|index| (*name, index, expected[index], got[index], l2));
                }
            }
            println!("IDXh QSA first divergence layer={layer}: {first_bad:?}");
            if layer == 8 {
                if let Some(("q_proj", row, serial_value, fused_value, _)) = first_bad {
                    let qmv = &raw_segment[0];
                    let in_size = qmv.params[0] as usize;
                    let out_size = qmv.params[1] as usize;
                    let group_size = qmv.params[2] as usize;
                    let groups = in_size / group_size;
                    let words_per_row = in_size / 4;
                    let weights = read_binding_u32(&qmv.buffers[1], out_size * words_per_row);
                    let scales = read_binding_bf16_u32(&qmv.buffers[2], 0, out_size * groups / 2);
                    let biases = read_binding_bf16_u32(&qmv.buffers[3], 0, out_size * groups / 2);
                    let input = read_binding_f32(&qmv.buffers[0], 0, in_size);
                    let mut accum = vec![0.0f64; groups];
                    let mut sums = vec![0.0f64; groups];
                    for k in 0..in_size {
                        let bits = input[k].to_bits();
                        let x = f32::from_bits((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff_0000);
                        let word = weights[row * words_per_row + (k >> 2)];
                        let q = ((word >> (8 * (k & 3))) & 0xff) as f64;
                        let group = k / group_size;
                        accum[group] += (x as f64) * q;
                        sums[group] += x as f64;
                    }
                    let mut oracle = 0.0f64;
                    for group in 0..groups {
                        let idx = row * groups + group;
                        oracle += (scales[idx] as f64) * accum[group]
                            + sums[group] * (biases[idx] as f64);
                    }
                    println!(
                        "IDXh QSA QMV f64 layer={layer} row={row} serial={serial_value} fused={fused_value} oracle_f64={oracle:.12e} oracle_bf16={} serial_abs_err={:.12e} fused_abs_err={:.12e}",
                        round_f64_to_bf16(oracle),
                        (serial_value as f64 - oracle).abs(),
                        (fused_value as f64 - oracle).abs(),
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires aligned pack and Metal GPU; run under lockf --release --ignored --test-threads=1"]
    fn idxh_qmv_q8_hc_write_tensor_trace() -> Result<()> {
        let pack = std::env::var_os("LLMH_PACK")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                std::path::PathBuf::from(std::env::var_os("HOME").expect("HOME"))
                    .join(".cache/llm-homelab/pack-aligned")
            });
        // SAFETY: serialized test/process context; no concurrent env mutation.
        unsafe { std::env::set_var("LLMH_QSA_INDEXER", "1") };
        let mut engine = crate::metal_engine::MetalEngine::open(&pack)?;
        let qmv_hc_config = FusionConfig {
            idxf_qmv_q8_hc_write: true,
            ..FusionConfig::validated_v11b()
        };
        engine.set_fusion_config(qmv_hc_config)?;
        engine.set_encode_mode(crate::metal_engine::EncodeMode::PlanSerial);
        let prompt: Vec<u32> = (0..32).map(|i| 100 + (i * 37) % 1000).collect();
        let _ = engine.prefill(&prompt)?;

        let plan = engine.plan.as_mut().context("decode plan missing")?;
        let pos0 = 32usize;
        let raw = plan.raw_captured_1pass.clone();
        let scratch = plan.fusion_scratch.clone();
        let (mut fused, _) =
            fuse_captured_dispatches(&raw, &engine.pipelines, qmv_hc_config, &scratch)?;
        let raw_starts: Vec<usize> = (0..raw.len().saturating_sub(1))
            .filter(|&i| {
                raw[i].kernel_name == k_qmv::KERNEL_FAST_Q8
                    && raw[i + 1].kernel_name == blk_hc::KERNEL_WRITE
                    && buf_eq(&raw[i + 1].buffers[1], &raw[i].buffers[4])
            })
            .collect();
        let fused_starts: Vec<usize> = fused
            .iter()
            .enumerate()
            .filter_map(|(i, d)| (d.kernel_name == k_fused::KERNEL_QMV_Q8_HC_WRITE).then_some(i))
            .collect();
        assert_eq!(raw_starts.len(), 40);
        assert_eq!(fused_starts.len(), raw_starts.len());

        for (layer, (start, fused_idx)) in raw_starts.into_iter().zip(fused_starts).enumerate() {
            let _ = engine.prefill(&prompt)?;
            engine
                .plan
                .as_mut()
                .context("decode plan missing")?
                .prepare_inputs(500, pos0, 0)?;
            let qmv = &raw[start];
            let hc = &raw[start + 1];
            let hyper_binding = &hc.buffers[0];
            let mut raw_prefix = fused[..fused_idx].to_vec();
            raw_prefix.extend_from_slice(&raw[start..start + 2]);
            replay_captured(&engine.ctx, &engine.pipelines, &raw_prefix, pos0)?;
            let serial_qmv = read_binding_f32(&qmv.buffers[4], 0, 2048);
            let serial_hyper = read_binding_f32(hyper_binding, 0, 8192);

            let _ = engine.prefill(&prompt)?;
            engine
                .plan
                .as_mut()
                .context("decode plan missing")?
                .prepare_inputs(500, pos0, 0)?;
            fused[fused_idx].params[3] = 1;
            replay_captured(
                &engine.ctx,
                &engine.pipelines,
                &fused[..fused_idx + 1],
                pos0,
            )?;
            let fused_qmv = read_binding_f32(&fused[fused_idx].buffers[6], 0, 2048);
            let fused_hyper = read_binding_f32(hyper_binding, 0, 8192);
            fused[fused_idx].params[3] = 0;
            let qmv_l2 = rel_l2_trace(&fused_qmv, &serial_qmv);
            let hyper_l2 = rel_l2_trace(&fused_hyper, &serial_hyper);
            let qmv_diffs = fused_qmv
                .iter()
                .zip(&serial_qmv)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            let qmv_first_diff = fused_qmv
                .iter()
                .zip(&serial_qmv)
                .position(|(a, b)| a.to_bits() != b.to_bits());
            let hyper_diffs = fused_hyper
                .iter()
                .zip(&serial_hyper)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            let hc_first_diff = fused_hyper
                .iter()
                .zip(&serial_hyper)
                .position(|(a, b)| a.to_bits() != b.to_bits());
            let hc_stream_l2: Vec<f64> = (0..4)
                .map(|stream| {
                    let start = stream * 2048;
                    rel_l2_trace(
                        &fused_hyper[start..start + 2048],
                        &serial_hyper[start..start + 2048],
                    )
                })
                .collect();
            println!(
                "IDXh QMV+HC trace layer={layer} in_size={} out_size={} gs={} qmv_rel_l2={qmv_l2:.3e} qmv_bit_diffs={qmv_diffs} qmv_first_diff={qmv_first_diff:?} hc_rel_l2={hyper_l2:.3e} hc_bit_diffs={hyper_diffs} hc_first_diff={hc_first_diff:?} hc_stream_rel_l2={hc_stream_l2:?}",
                qmv.params[0], qmv.params[1], qmv.params[2],
            );
            if let Some(row) = qmv_first_diff {
                let in_size = qmv.params[0] as usize;
                let out_size = qmv.params[1] as usize;
                let group_size = qmv.params[2] as usize;
                let groups = in_size / group_size;
                let weights = read_binding_u32(&qmv.buffers[1], out_size * (in_size / 4));
                let scales = read_binding_bf16_u32(&qmv.buffers[2], 0, out_size * groups / 2);
                let biases = read_binding_bf16_u32(&qmv.buffers[3], 0, out_size * groups / 2);
                let input = read_binding_f32(&qmv.buffers[0], 0, in_size);
                let mut accum = vec![0.0f64; groups];
                let mut sums = vec![0.0f64; groups];
                let words_per_row = in_size / 4;
                for k in 0..in_size {
                    let xf = input[k];
                    let xbits = xf.to_bits();
                    let lsb = (xbits >> 16) & 1;
                    let x = f32::from_bits((xbits + 0x7fff + lsb) & 0xffff_0000);
                    let word = weights[row * words_per_row + (k >> 2)];
                    let q = ((word >> (8 * (k & 3))) & 0xff) as f64;
                    let group = k / group_size;
                    accum[group] += (x as f64) * q;
                    sums[group] += x as f64;
                }
                let mut oracle = 0.0f64;
                for group in 0..groups {
                    let idx = row * groups + group;
                    oracle +=
                        (scales[idx] as f64) * accum[group] + sums[group] * (biases[idx] as f64);
                }
                println!(
                    "IDXh QMV f64 row={row} serial={} fused={} oracle_f64={oracle:.12e} oracle_bf16={} serial_abs_err={:.12e} fused_abs_err={:.12e}",
                    serial_qmv[row],
                    fused_qmv[row],
                    round_f64_to_bf16(oracle),
                    (serial_qmv[row] as f64 - oracle).abs(),
                    (fused_qmv[row] as f64 - oracle).abs(),
                );
            }
        }
        Ok(())
    }

    #[test]
    fn rope_precompute_matches_k_attn_bit_for_bit() {
        let table = precompute_rope_tables(16);
        for pos in [0usize, 1, 7, 15] {
            let expected = k_attn::rope_tables_rows(&[pos]);
            assert_eq!(table[pos].len(), expected.len());
            for (a, b) in table[pos].iter().zip(&expected) {
                assert_eq!(a.to_bits(), b.to_bits(), "RoPE mismatch at pos {pos}");
            }
        }
    }

    #[test]
    fn dag_scheduler_overlaps_independent_branches_and_respects_raw_war_waw() {
        let ctx = match MetalContext::new() {
            Ok(ctx) => ctx,
            Err(error) => {
                eprintln!("skip: no Metal device ({error})");
                return;
            }
        };
        const SRC: &str = r#"
            #include <metal_stdlib>
            using namespace metal;
            kernel void k_qmv_fast_q4(device const float* x [[buffer(0)]],
                                      device const uint* w [[buffer(1)]],
                                      device const ushort* s [[buffer(2)]],
                                      device const ushort* b [[buffer(3)]],
                                      device float* y [[buffer(4)]],
                                      uint tid [[thread_position_in_grid]]) { y[tid] = x[tid]; }
            kernel void k_add_rp(device const float* a [[buffer(0)]],
                                 device const float* b [[buffer(1)]],
                                 device float* y [[buffer(2)]],
                                 uint tid [[thread_position_in_grid]]) { y[tid] = a[tid] + b[tid]; }
        "#;
        let pipelines = PipelineCache::new(&ctx, SRC).expect("compile");
        let w = ctx.buffer_zeros(256).expect("w");
        let x = ctx.buffer_zeros(256).expect("x");
        let a = ctx.buffer_zeros(256).expect("a");
        let b = ctx.buffer_zeros(256).expect("b");
        let c = ctx.buffer_zeros(256).expect("c");

        let mut cap = Recorder::new_capture(&ctx, &pipelines);
        let shape = DispatchShape::linear(1, 32);
        // 0: qmv(x -> a)
        cap.dispatch(
            &PipelineKey::new(k_qmv::KERNEL_FAST_Q4),
            &[(&*x, 0), (&*w, 0), (&*w, 64), (&*w, 128), (&*a, 0)],
            &[],
            5,
            shape,
        )
        .unwrap();
        // 1: qmv(x -> b) — independent of 0, should share wave 0!
        cap.dispatch(
            &PipelineKey::new(k_qmv::KERNEL_FAST_Q4),
            &[(&*x, 0), (&*w, 0), (&*w, 64), (&*w, 128), (&*b, 0)],
            &[],
            5,
            shape,
        )
        .unwrap();
        // 2: add(a, b -> c) — RAW on a and b, must be wave 1 with barrier_before=true!
        cap.dispatch(
            &PipelineKey::new(k_elem::KERNEL_ADD_RP),
            &[(&*a, 0), (&*b, 0), (&*c, 0)],
            &[],
            3,
            shape,
        )
        .unwrap();
        // 3: qmv(c -> a) — RAW on c + WAR on a (read by 2), must be wave 2!
        cap.dispatch(
            &PipelineKey::new(k_qmv::KERNEL_FAST_Q4),
            &[(&*c, 0), (&*w, 0), (&*w, 64), (&*w, 128), (&*a, 0)],
            &[],
            5,
            shape,
        )
        .unwrap();

        let scheduled = schedule_concurrent(cap.take_captured());
        assert_eq!(scheduled.unknown_kernels, 0);
        assert_eq!(scheduled.dispatches.len(), 4);
        assert_eq!(scheduled.waves, 3);
        assert_eq!(scheduled.barriers, 2);
        assert!(!scheduled.dispatches[0].barrier_before);
        assert!(!scheduled.dispatches[1].barrier_before);
        assert!(scheduled.dispatches[2].barrier_before);
        assert!(scheduled.dispatches[3].barrier_before);
    }

    #[test]
    fn every_known_decode_kernel_has_rw_mask() {
        for name in [
            k_elem::KERNEL_EMBED_ROWS,
            k_elem::KERNEL_TILE_EMBED,
            k_elem::KERNEL_RMS_NORM_ROW,
            k_dense::KERNEL_GEMV_BN1,
            k_dense::KERNEL_GEMV_BN8,
            blk_hc::KERNEL_DOWN_SILU,
            blk_hc::KERNEL_SIGMOID,
            blk_hc::KERNEL_INJECT,
            blk_hc::KERNEL_WRITE,
            k_qmv::KERNEL_FAST_Q4,
            k_qmv::KERNEL_FAST_Q8,
            k_qmv::KERNEL_SLOW_Q8,
            k_gdn::KERNEL_CONV1D,
            blk_gdn::KERNEL_L2NORM_PRECISE,
            k_gdn::KERNEL_GATES,
            blk_gdn::KERNEL_COMPUTE_G_PRECISE,
            blk_gdn::KERNEL_RECURRENCE,
            blk_gdn::KERNEL_SIGMOID_GATE,
            blk_ple::KERNEL_GATE,
            blk_ple::KERNEL_CONV1D,
            k_attn::KERNEL_SPLIT_Q_GATE,
            k_attn::KERNEL_ROPE_PARTIAL,
            k_attn::KERNEL_NORM_ROPE_PARTIAL,
            k_attn::KERNEL_KV_APPEND,
            k_attn::KERNEL_SDPA_VECTOR,
            k_attn::KERNEL_SDPA_2PASS,
            k_attn::KERNEL_SDPA_2PASS_COMBINE,
            k_attn::KERNEL_ATTN_SPARSE,
            k_attn::KERNEL_ATTN_SPARSE_2PASS_1,
            k_attn::KERNEL_ATTN_SPARSE_2PASS_2,
            k_attn::KERNEL_OUTPUT_GATE,
            k_index::KERNEL_POOL,
            k_index::KERNEL_SCORE,
            k_index::KERNEL_TOPK,
            k_index::KERNEL_TOPK_PARALLEL,
            k_index::KERNEL_SPLIT_QK,
            k_index::KERNEL_PREPARE,
            k_index::KERNEL_PREP_POOL,
            k_gather::KERNEL_ROUTER_SOFTMAX,
            k_gather::KERNEL_ROUTER_TOPK,
            k_gather::KERNEL_ROUTER_NORM,
            k_gather::KERNEL_GATHER_FAST_Q4,
            blk_moe::KERNEL_REPEAT_ROW,
            blk_moe::KERNEL_COMBINE,
            blk_top::KERNEL_ARGMAX_BLOCK,
            blk_top::KERNEL_ARGMAX_REDUCE,
            blk_top::KERNEL_TOPK_BLOCK,
            blk_top::KERNEL_TOPK_REDUCE,
            k_fused::KERNEL_GDN_PRE,
            k_fused::KERNEL_GDN_NORM_GATE,
            k_fused::KERNEL_GDN_OUT,
            k_fused::KERNEL_HC_READ_DOWN,
            k_fused::KERNEL_HC_READ_UP,
            k_fused::KERNEL_ROUTER_SELECT,
            k_fused::KERNEL_MOE_GATE_UP_SWIGLU,
            k_fused::KERNEL_SHARED_GATE_UP_SWIGLU,
            k_fused::KERNEL_LM_HEAD_ARGMAX,
            k_fused::KERNEL_LM_HEAD_TOPK,
            k_fused::KERNEL_TOPK_REDUCE,
            k_fused::KERNEL_HC_READ_DOWN_OPT,
            k_fused::KERNEL_HC_READ_UP_OPT,
            k_fused::KERNEL_QMV_QUAD_Q4,
            k_fused::KERNEL_QMV_QUAD_Q8,
            k_fused::KERNEL_QSA_PREP_ALL,
            k_fused::KERNEL_GDN_REC_NORM_GATE,
            k_fused::KERNEL_QMV_Q8_HC_WRITE,
            k_fused::KERNEL_MOE_ROUTER_SHARED,
            k_fused::KERNEL_MOE_SELECT_GATE_UP,
            k_fused::KERNEL_MOE_DOWN_COMBINE_HC,
            k_index::KERNEL_POOL_BF16,
            k_index::KERNEL_SCORE_BF16,
            k_index::KERNEL_PREP_POOL_MULTI,
            k_index::KERNEL_ATTN_SPARSE_GQA,
            k_index::KERNEL_ATTN_SPARSE_2PASS_1_OPT,
            k_index::KERNEL_ATTN_SPARSE_2PASS_2_GATE,
        ] {
            assert!(
                kernel_rw_mask(name, 8, &[0, 0, 0]).is_some(),
                "missing RW mask for {name}"
            );
        }
    }

    /// `LLMH_KV_DTYPE=int8` usa três kernels próprios. Sem máscara RW e sem spec
    /// de patch de posição o `DecodePlan` trata cada um como desconhecido e
    /// serializa por completo (fallback eager).
    #[test]
    fn int8_kernels_have_rw_masks_and_pos_patch_specs() {
        // 0:k, 1:v | 2:keys(W), 3:values(W), 4:k_scales(W), 5:v_scales(W), 6:k_mins(W), 7:v_mins(W)
        assert_eq!(
            kernel_rw_mask(k_attn::KERNEL_KV_APPEND_I8, 8, &[]),
            Some((0b00_0011, 0b1111_1100))
        );
        // 0:q, 1:k, 2:v, 3:ks, 4:vs, 5:km, 6:vm | 7:out(W)
        assert_eq!(
            kernel_rw_mask(k_attn::KERNEL_SDPA_VECTOR_I8, 8, &[]),
            Some((0b0111_1111, 0b1000_0000))
        );
        // 0:q, 1..=6:k/v/ks/vs/km/vm, 7..=9:partials/sums/maxs(W), 10:ids, 11:valid
        assert_eq!(
            kernel_rw_mask(k_attn::KERNEL_ATTN_SPARSE_2PASS_1_I8, 12, &[]),
            Some((0b1100_0111_1111, 0b0011_1000_0000))
        );

        assert_eq!(
            pos_patch_spec(k_attn::KERNEL_KV_APPEND_I8, 4),
            Some((1, PosPatchKind::Pos0))
        );
        // k_sdpa_vector_i8 passes scale.to_bits() in params[3], so Pos0Plus1
        // would read the scale bits as `rows`. It needs Pos0Plus1Fixed.
        assert_eq!(
            pos_patch_spec(k_attn::KERNEL_SDPA_VECTOR_I8, 4),
            Some((2, PosPatchKind::Pos0Plus1Fixed))
        );
        assert_ne!(
            pos_patch_spec(k_attn::KERNEL_SDPA_VECTOR_I8, 4),
            Some((2, PosPatchKind::Pos0Plus1))
        );
        assert_eq!(
            pos_patch_spec(k_attn::KERNEL_ATTN_SPARSE_2PASS_1_I8, 4),
            Some((2, PosPatchKind::Pos0Plus1))
        );

        // Nenhuma leitura/escrita de um kernel int8 fica fora do seu mask: a
        // união tem de cobrir todos os bindings reais do dispatch.
        assert_eq!(0b00_0011 | 0b1111_1100, (1u32 << 8) - 1);
        assert_eq!(0b0111_1111 | 0b1000_0000, (1u32 << 8) - 1);
        assert_eq!(0b1100_0111_1111 | 0b0011_1000_0000, (1u32 << 12) - 1);
    }

    #[test]
    fn trunk_kv_cap_follows_batch_cap() {
        let budget_8g = 8usize * 1024 * 1024 * 1024;
        let base = TrunkCapArgs {
            model_max_pos: LONG_CONTEXT,
            num_qsa_layers: 10,
            indexer_enabled: true,
            env_kv_cap: None,
            budget_bytes: budget_8g,
            batch_decode: true,
            follow_batch: false,
            batch_cap: Some(65536),
        };
        assert_eq!(resolve_qsa_context_cap(base), LONG_CONTEXT);
        assert_eq!(
            resolve_qsa_context_cap(TrunkCapArgs {
                follow_batch: true,
                ..base
            }),
            65536
        );
        assert_eq!(
            resolve_qsa_context_cap(TrunkCapArgs {
                follow_batch: true,
                batch_cap: Some(16384),
                ..base
            }),
            16384
        );
        assert_eq!(
            resolve_qsa_context_cap(TrunkCapArgs {
                batch_decode: false,
                follow_batch: true,
                batch_cap: Some(16384),
                ..base
            }),
            LONG_CONTEXT
        );
        assert_eq!(
            resolve_qsa_context_cap(TrunkCapArgs {
                env_kv_cap: Some(32768),
                follow_batch: true,
                ..base
            }),
            32768
        );
        assert_eq!(
            resolve_qsa_context_cap(TrunkCapArgs {
                indexer_enabled: false,
                follow_batch: true,
                ..base
            }),
            DENSE_CONTEXT
        );
    }
}
