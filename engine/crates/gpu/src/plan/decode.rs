//! Complete pre-resolved decode plan for `MetalEngine`: fusion + scheduling
//! orchestration, double-buffered host inputs and per-step encode.
//!
//! Slice R5 (movimento mecânico) de `plan.rs`: `DecodePlan` e seu `impl`.

use std::collections::HashMap;

use anyhow::{Result, ensure};
use backend::recorder::{CapturedDispatch, ResolvedDispatch};
use backend::{MetalContext, PipelineCache, Recorder};
use model::model40::MAX_CONTEXT;
use model::ple::PLE_CONTEXT_LEN;

use super::*;
use crate::arena::BufView;
use crate::k_attn;
use crate::k_fused::FusionConfig;

/// Complete pre-resolved decode plan for `MetalEngine`.
pub struct DecodePlan {
    rope_cache: Vec<[f32; k_attn::QSA_ROTARY_DIM]>,
    token_views: [BufView; 2],
    rope_views: [BufView; 2],
    ple_slots: Vec<PlePlanSlot>,
    pub(super) raw_captured_1pass: Vec<CapturedDispatch>,
    two_pass_pairs: Vec<[CapturedDispatch; 2]>,
    pub(super) fusion_scratch: FusionScratch,
    fusion_config: FusionConfig,
    fusion_stats: FusionStats,
    plan_1pass: [ScheduledPlan; 2],
    plan_2pass: [ScheduledPlan; 2],
    plan_1pass_serial: ScheduledPlan,
    plan_2pass_serial: ScheduledPlan,
    use_concurrent: bool,
    qsa_layer_count: usize,
}

impl DecodePlan {
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        captured_1pass: Vec<CapturedDispatch>,
        two_pass_pairs: Vec<[CapturedDispatch; 2]>,
        token_views: [BufView; 2],
        rope_views: [BufView; 2],
        ple_slots: Vec<PlePlanSlot>,
        pipelines: &PipelineCache,
        fusion_config: FusionConfig,
        fusion_scratch: FusionScratch,
        qsa_layer_count: Option<usize>,
        max_context: usize,
    ) -> Result<Self> {
        let qsa_layer_count = qsa_layer_count.unwrap_or(two_pass_pairs.len());
        let max_context = if max_context == 0 {
            MAX_CONTEXT
        } else {
            max_context
        };
        let (fused_1pass, fusion_stats) =
            fuse_captured_dispatches(&captured_1pass, pipelines, fusion_config, &fusion_scratch)?;
        let (plan_1pass, plan_2pass, plan_1pass_serial, plan_2pass_serial) = Self::compile_plans(
            &fused_1pass,
            &two_pass_pairs,
            &token_views,
            &rope_views,
            &ple_slots,
            qsa_layer_count,
            fusion_stats.index_prep_pool,
            fusion_stats.qsa_prep_all,
        )?;
        let rope_cache = precompute_rope_tables(max_context);

        Ok(Self {
            rope_cache,
            token_views,
            rope_views,
            ple_slots,
            raw_captured_1pass: captured_1pass,
            two_pass_pairs,
            fusion_scratch,
            fusion_config,
            fusion_stats,
            plan_1pass,
            plan_2pass,
            plan_1pass_serial,
            plan_2pass_serial,
            use_concurrent: true,
            qsa_layer_count,
        })
    }

    fn compile_plans(
        fused_1pass: &[CapturedDispatch],
        two_pass_pairs: &[[CapturedDispatch; 2]],
        token_views: &[BufView; 2],
        rope_views: &[BufView; 2],
        ple_slots: &[PlePlanSlot],
        qsa_layer_count: usize,
        fused_index_prep_pool: usize,
        fused_qsa_prep_all: usize,
    ) -> Result<(
        [ScheduledPlan; 2],
        [ScheduledPlan; 2],
        ScheduledPlan,
        ScheduledPlan,
    )> {
        let captured_2pass = if two_pass_pairs.is_empty() {
            fused_1pass.to_vec()
        } else {
            splice_two_pass_sdpa(fused_1pass, two_pass_pairs.to_vec())?
        };
        let plan_1pass_serial = schedule_serial(fused_1pass.to_vec());
        let plan_2pass_serial = schedule_serial(captured_2pass.clone());
        let plan_1pass_slot0 = schedule_concurrent(fused_1pass.to_vec());
        let plan_2pass_slot0 = schedule_concurrent(captured_2pass);

        ensure!(
            plan_1pass_slot0.unknown_kernels == 0 && plan_2pass_slot0.unknown_kernels == 0,
            "DecodePlan encountered unknown kernels ({} / {})",
            plan_1pass_slot0.unknown_kernels,
            plan_2pass_slot0.unknown_kernels
        );
        // Denso: KV_APPEND + SDPA (2 por camada QSA, +1 com KV_APPEND_I8 em int8).
        // Indexer: KV_APPEND + split_qk + prepare + pool + score + topk_parallel + attn_sparse (7 por camada QSA,
        // reduzido em 2 por `index_prep_pool` ou em 3 por `qsa_prep_all`, +1 com KV_APPEND_I8 em int8).
        let extra_int8 = if crate::config::kv_dtype() == crate::config::KvDtype::Int8 {
            qsa_layer_count
        } else {
            0
        };
        let expected_dense = qsa_layer_count * 2 + extra_int8;
        let expected_indexer =
            qsa_layer_count * 7 - fused_index_prep_pool * 2 - fused_qsa_prep_all * 3 + extra_int8;
        let expected_patches = if two_pass_pairs.is_empty() && qsa_layer_count > 0 {
            expected_indexer
        } else {
            expected_dense
        };
        let ok = (plan_1pass_slot0.pos_patches.len() == expected_patches
            && plan_2pass_slot0.pos_patches.len() == expected_patches)
            || (plan_1pass_slot0.pos_patches.len() == expected_dense
                && plan_2pass_slot0.pos_patches.len() == expected_dense);
        ensure!(
            ok,
            "unexpected QSA position patch count: 1pass={} 2pass={} expected={} (dense={})",
            plan_1pass_slot0.pos_patches.len(),
            plan_2pass_slot0.pos_patches.len(),
            expected_patches,
            expected_dense
        );

        let mut swaps: Vec<(&BufView, &BufView)> = Vec::with_capacity(2 + ple_slots.len());
        swaps.push((&token_views[0], &token_views[1]));
        swaps.push((&rope_views[0], &rope_views[1]));
        for ple in ple_slots {
            swaps.push(ple.embedding_views());
        }

        let plan_1pass_slot1 = clone_plan_with_swaps(&plan_1pass_slot0, &swaps);
        let plan_2pass_slot1 = clone_plan_with_swaps(&plan_2pass_slot0, &swaps);

        Ok((
            [plan_1pass_slot0, plan_1pass_slot1],
            [plan_2pass_slot0, plan_2pass_slot1],
            plan_1pass_serial,
            plan_2pass_serial,
        ))
    }

    /// Rebuild scheduled plans in place for a different [`FusionConfig`] (fast A/B).
    pub fn rebuild_with_fusions(
        &mut self,
        pipelines: &PipelineCache,
        config: FusionConfig,
    ) -> Result<()> {
        let (fused_1pass, fusion_stats) = fuse_captured_dispatches(
            &self.raw_captured_1pass,
            pipelines,
            config,
            &self.fusion_scratch,
        )?;
        let (plan_1pass, plan_2pass, plan_1pass_serial, plan_2pass_serial) = Self::compile_plans(
            &fused_1pass,
            &self.two_pass_pairs,
            &self.token_views,
            &self.rope_views,
            &self.ple_slots,
            self.qsa_layer_count,
            fusion_stats.index_prep_pool,
            fusion_stats.qsa_prep_all,
        )?;
        self.fusion_config = config;
        self.fusion_stats = fusion_stats;
        self.plan_1pass = plan_1pass;
        self.plan_2pass = plan_2pass;
        self.plan_1pass_serial = plan_1pass_serial;
        self.plan_2pass_serial = plan_2pass_serial;
        Ok(())
    }

    pub fn fusion_config(&self) -> FusionConfig {
        self.fusion_config
    }

    pub fn fusion_stats(&self) -> &FusionStats {
        &self.fusion_stats
    }

    /// Capture the 2-pass SDPA dispatch pair for one QSA layer at load time.
    pub fn capture_qsa_two_pass(
        ctx: &MetalContext,
        pipelines: &PipelineCache,
        qsa_ws: &crate::blk_qsa::QsaWorkspace,
        keys: &crate::pack::GpuTensor,
        values: &crate::pack::GpuTensor,
    ) -> Result<[CapturedDispatch; 2]> {
        let mut cap = Recorder::new_capture(ctx, pipelines);
        let args = k_attn::SdpaArgs {
            q: &qsa_ws.q_post,
            keys,
            values,
            out: &qsa_ws.attended,
            heads: k_attn::QSA_HEADS,
            kv_heads: k_attn::QSA_KV_HEADS,
            kv_len: k_attn::SDPA_2PASS_MIN_KEYS,
            pos0: k_attn::SDPA_2PASS_MIN_KEYS - 1,
            rows: 1,
            scratch: &qsa_ws.two_pass,
        };
        k_attn::sdpa_vector_2pass(&mut cap, &args)?;
        let mut items = cap.take_captured();
        ensure!(
            items.len() == 2,
            "expected 2 dispatches from sdpa_vector_2pass, got {}",
            items.len()
        );
        let pass2 = items.pop().expect("sdpa_vector_2pass pass2");
        let pass1 = items.pop().expect("sdpa_vector_2pass pass1");
        Ok([pass1, pass2])
    }

    pub fn set_concurrent(&mut self, concurrent: bool) {
        self.use_concurrent = concurrent;
    }

    pub fn is_concurrent(&self) -> bool {
        self.use_concurrent
    }

    pub fn dispatches_1pass(&self) -> usize {
        self.plan_1pass[0].dispatches.len()
    }

    pub fn waves_1pass(&self) -> usize {
        self.plan_1pass[0].waves
    }

    pub fn barriers_1pass(&self) -> usize {
        self.plan_1pass[0].barriers
    }

    pub fn dispatches_2pass(&self) -> usize {
        self.plan_2pass[0].dispatches.len()
    }

    pub fn qsa_layer_count(&self) -> usize {
        self.qsa_layer_count
    }

    /// Write host-side inputs for `(id, pos0)` into double-buffer `slot` (`0` or `1`).
    pub fn prepare_inputs(&mut self, id: u32, pos0: usize, slot: usize) -> Result<()> {
        debug_assert!(slot < 2);
        debug_assert!(pos0 < self.rope_cache.len());
        self.token_views[slot].as_bytes_mut()[..4].copy_from_slice(&id.to_le_bytes());
        self.rope_views[slot]
            .as_f32_mut()
            .copy_from_slice(&self.rope_cache[pos0]);
        for ple in &mut self.ple_slots {
            ple.prepare(id, slot)?;
        }
        Ok(())
    }

    /// Replay the pre-resolved plan for `(pos0, slot)` into `rec`.
    pub fn encode_step(&mut self, rec: &mut Recorder<'_>, pos0: usize, slot: usize) -> Result<()> {
        let two_pass = !self.two_pass_pairs.is_empty() && pos0 + 1 >= k_attn::SDPA_2PASS_MIN_KEYS;
        let plan = if self.use_concurrent {
            if two_pass {
                &mut self.plan_2pass[slot]
            } else {
                &mut self.plan_1pass[slot]
            }
        } else if two_pass {
            &mut self.plan_2pass_serial
        } else {
            &mut self.plan_1pass_serial
        };
        plan.patch_position(pos0);
        rec.replay_resolved(&plan.dispatches)
    }

    /// IDXj diagnostic: [`ablation_profile`] of the concurrent decode plan at `pos0`.
    pub fn ablation_profile_at(
        &mut self,
        ctx: &MetalContext,
        pipelines: &PipelineCache,
        pos0: usize,
        reps: usize,
    ) -> Result<(f64, Vec<(String, usize, f64)>)> {
        let two_pass = !self.two_pass_pairs.is_empty() && pos0 + 1 >= k_attn::SDPA_2PASS_MIN_KEYS;
        let plan = if two_pass {
            &mut self.plan_2pass[0]
        } else {
            &mut self.plan_1pass[0]
        };
        plan.patch_position(pos0);
        ablation_profile(ctx, pipelines, plan, reps)
    }

    pub fn reset(&mut self) {
        for ple in &mut self.ple_slots {
            ple.reset();
        }
    }

    /// Current PLE n-gram history tracked by `DecodePlan` (V14 verify/commit sync).
    pub fn ple_history(&self) -> Option<[i64; PLE_CONTEXT_LEN]> {
        self.ple_slots.first().map(PlePlanSlot::history)
    }

    /// Synchronize `DecodePlan`'s PLE n-gram history after V14 verify/commit.
    pub fn set_ple_history(&mut self, history: [i64; PLE_CONTEXT_LEN]) {
        for ple in &mut self.ple_slots {
            ple.set_history(history);
        }
    }

    /// Precomputed RoPE `cos/sin` lookup table shared with V14 verify.
    pub fn rope_cache(&self) -> &[[f32; k_attn::QSA_ROTARY_DIM]] {
        &self.rope_cache
    }

    /// Profile every kernel name in the active plan at `pos0` by replaying all
    /// dispatches of each kernel name together in one command buffer (with
    /// warmup) and returning `(kernel_name, dispatch_count, total_gpu_us)`
    /// sorted descending by GPU time.
    pub fn profile_by_kernel(
        &mut self,
        ctx: &MetalContext,
        pipelines: &PipelineCache,
        pos0: usize,
    ) -> Result<Vec<(String, usize, f64)>> {
        let two_pass = !self.two_pass_pairs.is_empty() && pos0 + 1 >= k_attn::SDPA_2PASS_MIN_KEYS;
        let plan = if two_pass {
            &mut self.plan_2pass_serial
        } else {
            &mut self.plan_1pass_serial
        };
        plan.patch_position(pos0);

        let mut grouped: HashMap<String, Vec<usize>> = HashMap::new();
        for (idx, name) in plan.kernel_names.iter().enumerate() {
            // IDXj: `LLMH_PROFILE_BY_SHAPE=1` splits each kernel by its params.
            let key = if profile_by_shape() {
                format!("{name}{:?}", plan.dispatches[idx].params)
            } else {
                name.clone()
            };
            grouped.entry(key).or_default().push(idx);
        }

        let mut results = Vec::with_capacity(grouped.len());
        let mut rec = Recorder::new(ctx, pipelines);
        for (name, indices) in grouped {
            let subset: Vec<ResolvedDispatch> = indices
                .iter()
                .map(|&i| plan.dispatches[i].clone())
                .collect();
            // Warmup
            rec.begin_step()?;
            rec.replay_resolved(&subset)?;
            rec.commit_and_wait()?;
            // Measure median of 3
            let mut samples = [0.0f64; 3];
            for s in &mut samples {
                rec.begin_step()?;
                rec.replay_resolved(&subset)?;
                rec.commit_and_wait()?;
                *s = rec.gpu_seconds().unwrap_or(0.0) * 1e6;
            }
            samples.sort_by(f64::total_cmp);
            results.push((name, indices.len(), samples[1]));
        }
        results.sort_by(|a, b| b.2.total_cmp(&a.2));
        Ok(results)
    }
}
