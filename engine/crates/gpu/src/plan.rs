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

use std::collections::HashMap;

use anyhow::{Context, Result, ensure};
use backend::recorder::{CapturedDispatch, ResolvedDispatch};
use backend::{MetalContext, PipelineCache, Recorder};
use loader::Pack;
use model::model40::MAX_CONTEXT;
use model::ple::{PLE_CONTEXT_LEN, PLE_EMBED_DIM, PLE_EOS_ID, PleWeights};
use objc2::Message;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::MTLBuffer;

use crate::arena::BufView;
use crate::{
    blk_gdn, blk_hc, blk_moe, blk_ple, blk_top, k_attn, k_dense, k_elem, k_gather, k_gdn, k_qmv,
};

/// Coordinates of one position-dependent `u32` parameter inside a scheduled plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PosPatch {
    pub dispatch_idx: usize,
    pub param_idx: usize,
}

/// A pre-resolved dispatch list ready for `Recorder::replay_resolved`.
#[derive(Debug, Clone)]
pub struct ScheduledPlan {
    pub dispatches: Vec<ResolvedDispatch>,
    pub waves: usize,
    pub barriers: usize,
    pub unknown_kernels: usize,
    pub pos_patches: Vec<PosPatch>,
}

impl ScheduledPlan {
    /// Patch every QSA position parameter (`kv_append` offset and `sdpa` `pos0`).
    #[inline]
    pub fn patch_position(&mut self, pos0: usize) {
        let pos = pos0 as u32;
        for patch in &self.pos_patches {
            self.dispatches[patch.dispatch_idx].params[patch.param_idx] = pos;
        }
    }
}

/// Bitmask pair `(read_mask, write_mask)` over a kernel's `buffer(0..N)` bindings.
///
/// Every decode kernel used by Qwen4 is listed here using the exact `pub const`
/// name from its owning module. Unknown kernels return `None` and fall back to
/// conservative all-read / all-write serialization (zero hazard risk).
pub fn kernel_rw_mask(kernel_name: &str, num_buffers: usize, params: &[u32]) -> Option<(u32, u32)> {
    debug_assert!(num_buffers <= 16);
    let pair = match kernel_name {
        // V3 elementwise, norms and embed
        k_elem::KERNEL_EMBED_ROWS => (0b0_1111, 0b1_0000),
        k_elem::KERNEL_TILE_EMBED
        | k_elem::KERNEL_ROUND_BF16
        | k_elem::KERNEL_SIGMOID_BF16
        | k_elem::KERNEL_SIGMOID_COMPILED
        | k_elem::KERNEL_SILU_COMPILED
        | k_elem::KERNEL_SILU_EAGER
        | k_elem::KERNEL_MEAN_STREAMS => (0b01, 0b10),
        k_elem::KERNEL_ADD_RP | k_elem::KERNEL_MUL_RP | k_elem::KERNEL_RMS_NORM_ROW => {
            (0b011, 0b100)
        }

        // V4a dense BF16 matmul
        k_dense::KERNEL_GEMV_BN1 | k_dense::KERNEL_GEMV_BN8 | k_dense::KERNEL_STEEL => {
            (0b011, 0b100)
        }

        // V4b hyper-connection
        blk_hc::KERNEL_DOWN_SILU | blk_hc::KERNEL_SIGMOID | blk_hc::KERNEL_INJECT => (0b01, 0b10),
        blk_hc::KERNEL_WRITE => (0b0111, 0b1000),

        // V1 quantized matvec
        k_qmv::KERNEL_FAST_Q4
        | k_qmv::KERNEL_FAST_Q8
        | k_qmv::KERNEL_SLOW_Q4
        | k_qmv::KERNEL_SLOW_Q8 => (0b0_1111, 0b1_0000),

        // V5a / V5b GDN
        k_gdn::KERNEL_CONV1D => (0b0111, 0b1100), // buffer(2) is conv state (RW), buffer(3) is out
        k_gdn::KERNEL_SPLIT_L2NORM | blk_gdn::KERNEL_L2NORM_PRECISE => (0b0_0001, 0b1_1110),
        k_gdn::KERNEL_GATES => (0b0000_1111, 0b1111_0000),
        blk_gdn::KERNEL_COMPUTE_G_PRECISE
        | blk_gdn::KERNEL_CONV_CHECKPOINTS
        | blk_gdn::KERNEL_SIGMOID_GATE => (0b011, 0b100),
        blk_gdn::KERNEL_RECURRENCE => {
            let write_ckpt = params.get(2).copied().unwrap_or(1) != 0;
            if write_ckpt {
                (0b0011_1111, 0b1110_0000)
            } else {
                (0b0011_1111, 0b0110_0000)
            }
        }

        // V6 PLE
        blk_ple::KERNEL_GATE => (0b0_0111, 0b1_1000),
        blk_ple::KERNEL_CONV1D => (0b0111, 0b1100), // buffer(2) is conv state (RW), buffer(3) is out

        // V7 QSA attention
        k_attn::KERNEL_SPLIT_Q_GATE => (0b001, 0b110),
        k_attn::KERNEL_ROPE_PARTIAL => (0b101, 0b010), // 0:x, 1:y(W), 2:tables
        k_attn::KERNEL_KV_APPEND => (0b0011, 0b1100),  // 0:k, 1:v, 2:keys(W), 3:values(W)
        k_attn::KERNEL_SDPA_VECTOR | k_attn::KERNEL_SDPA_2PASS_COMBINE => (0b0111, 0b1000),
        k_attn::KERNEL_SDPA_2PASS => (0b00_0111, 0b11_1000),
        k_attn::KERNEL_OUTPUT_GATE => (0b011, 0b100),

        // V2a / V2b MoE
        k_gather::KERNEL_ROUTER_SOFTMAX | blk_moe::KERNEL_REPEAT_ROW => (0b01, 0b10),
        k_gather::KERNEL_ROUTER_TOPK => (0b001, 0b110),
        k_gather::KERNEL_ROUTER_NORM => (0b0_0111, 0b1_1000),
        k_gather::KERNEL_GATHER_FAST_Q4
        | k_gather::KERNEL_GATHER_FAST_Q8
        | k_gather::KERNEL_GATHER_SLOW_Q4
        | k_gather::KERNEL_GATHER_SLOW_Q8 => (0b01_1111, 0b10_0000),
        blk_moe::KERNEL_COMBINE => (0b0_1111, 0b1_0000),

        // V4b top argmax
        blk_top::KERNEL_ARGMAX_BLOCK => (0b001, 0b110),
        blk_top::KERNEL_ARGMAX_REDUCE => (0b0011, 0b1100),

        _ => return None,
    };
    Some(pair)
}

fn pos_param_index(kernel_name: &str) -> Option<usize> {
    match kernel_name {
        k_attn::KERNEL_KV_APPEND => Some(1),
        k_attn::KERNEL_SDPA_VECTOR | k_attn::KERNEL_SDPA_2PASS => Some(2),
        _ => None,
    }
}

/// Schedule captured dispatches into concurrent waves respecting every RAW,
/// WAW, and WAR dependency on `(MTLBuffer pointer, byte offset)`.
///
/// Within each wave, all dispatches are mutually independent and are grouped
/// stably by pipeline pointer to minimize `setComputePipelineState` switches.
pub fn schedule_concurrent(captured: Vec<CapturedDispatch>) -> ScheduledPlan {
    let n = captured.len();
    if n == 0 {
        return ScheduledPlan {
            dispatches: Vec::new(),
            waves: 0,
            barriers: 0,
            unknown_kernels: 0,
            pos_patches: Vec::new(),
        };
    }

    type Loc = (usize, usize);
    let mut last_writer: HashMap<Loc, usize> = HashMap::new();
    let mut last_readers: HashMap<Loc, Vec<usize>> = HashMap::new();
    let mut waves = vec![0usize; n];
    let mut unknown_kernels = 0usize;

    for (idx, item) in captured.iter().enumerate() {
        let num_bufs = item.buffers.len();
        let all_mask = if num_bufs >= 32 {
            u32::MAX
        } else {
            (1u32 << num_bufs) - 1
        };
        let (read_mask, write_mask) = match kernel_rw_mask(&item.kernel_name, num_bufs, &item.params)
        {
            Some(masks) => masks,
            None => {
                unknown_kernels += 1;
                (all_mask, all_mask)
            }
        };

        let mut earliest_wave = 0usize;
        let mut read_locs: Vec<Loc> = Vec::with_capacity(num_bufs);
        let mut write_locs: Vec<Loc> = Vec::with_capacity(num_bufs);

        for (slot, (buf, offset)) in item.buffers.iter().enumerate() {
            let loc = (Retained::as_ptr(buf) as usize, *offset);
            let bit = 1u32 << slot;
            let is_read = (read_mask & bit) != 0;
            let is_write = (write_mask & bit) != 0;

            if is_read {
                // RAW: must run after the most recent writer of `loc`.
                if let Some(&writer) = last_writer.get(&loc) {
                    earliest_wave = earliest_wave.max(waves[writer] + 1);
                }
                read_locs.push(loc);
            }
            if is_write {
                // WAW: must run after the most recent writer of `loc`.
                if let Some(&writer) = last_writer.get(&loc) {
                    earliest_wave = earliest_wave.max(waves[writer] + 1);
                }
                // WAR: must run after every reader of `loc` since the last write.
                if let Some(readers) = last_readers.get(&loc) {
                    for &reader in readers {
                        earliest_wave = earliest_wave.max(waves[reader] + 1);
                    }
                }
                write_locs.push(loc);
            }
        }

        // Unknown kernels act as full serialization fences against every prior
        // dispatch so we never reorder across an unrecognized operation.
        if kernel_rw_mask(&item.kernel_name, num_bufs, &item.params).is_none() && idx > 0 {
            let max_prev = waves[..idx].iter().copied().max().unwrap_or(0);
            earliest_wave = earliest_wave.max(max_prev + 1);
        }

        waves[idx] = earliest_wave;

        for loc in &read_locs {
            if !write_locs.contains(loc) {
                last_readers.entry(*loc).or_default().push(idx);
            }
        }
        for loc in write_locs {
            last_writer.insert(loc, idx);
            last_readers.remove(&loc);
        }
    }

    // Order by (wave, pipeline_ptr, original_index) so every dependency is
    // strictly honored and consecutive dispatches in the same wave share
    // pipeline state whenever possible.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| {
        let pipe = Retained::as_ptr(&captured[i].pipeline) as usize;
        (waves[i], pipe, i)
    });

    let mut slots: Vec<Option<CapturedDispatch>> = captured.into_iter().map(Some).collect();
    let mut dispatches = Vec::with_capacity(n);
    let mut pos_patches = Vec::new();
    let mut barriers = 0usize;
    let mut prev_wave = 0usize;
    let mut max_wave = 0usize;

    for (out_idx, orig_idx) in order.into_iter().enumerate() {
        let wave = waves[orig_idx];
        max_wave = max_wave.max(wave);
        let barrier_before = out_idx > 0 && wave > prev_wave;
        if barrier_before {
            barriers += 1;
        }
        prev_wave = wave;

        let cap = slots[orig_idx]
            .take()
            .expect("each captured dispatch is placed exactly once");
        if let Some(param_idx) = pos_param_index(&cap.kernel_name) {
            pos_patches.push(PosPatch {
                dispatch_idx: out_idx,
                param_idx,
            });
        }
        dispatches.push(ResolvedDispatch::from_captured(cap, barrier_before));
    }

    ScheduledPlan {
        dispatches,
        waves: max_wave + 1,
        barriers,
        unknown_kernels,
        pos_patches,
    }
}

/// Build a pre-resolved plan keeping the exact original serial order (no
/// reordering, no concurrent barriers). Used for A/B diagnostics in `v11a_bench`.
pub fn schedule_serial(captured: Vec<CapturedDispatch>) -> ScheduledPlan {
    let n = captured.len();
    let mut dispatches = Vec::with_capacity(n);
    let mut pos_patches = Vec::new();
    let mut unknown_kernels = 0usize;
    for (idx, cap) in captured.into_iter().enumerate() {
        if kernel_rw_mask(&cap.kernel_name, cap.buffers.len(), &cap.params).is_none() {
            unknown_kernels += 1;
        }
        if let Some(param_idx) = pos_param_index(&cap.kernel_name) {
            pos_patches.push(PosPatch {
                dispatch_idx: idx,
                param_idx,
            });
        }
        dispatches.push(ResolvedDispatch::from_captured(cap, false));
    }
    ScheduledPlan {
        dispatches,
        waves: n,
        barriers: 0,
        unknown_kernels,
        pos_patches,
    }
}

/// Clone a scheduled plan and rebind every reference to `swaps[k].0` onto
/// `swaps[k].1` (used to produce double-buffer slot 1 from slot 0).
pub fn clone_plan_with_swaps(
    base: &ScheduledPlan,
    swaps: &[(&BufView, &BufView)],
) -> ScheduledPlan {
    let mut cloned = base.clone();
    let swap_keys: Vec<((usize, usize), Retained<ProtocolObject<dyn MTLBuffer>>, usize)> = swaps
        .iter()
        .map(|(from, to)| {
            let from_ptr = from.buffer() as *const ProtocolObject<dyn MTLBuffer> as usize;
            let to_buf = to.buffer().retain();
            ((from_ptr, from.offset()), to_buf, to.offset())
        })
        .collect();

    for dispatch in &mut cloned.dispatches {
        for slot in 0..dispatch.buffers.len() {
            let cur_ptr = dispatch.buffer_ptrs[slot] as usize;
            let cur_off = dispatch.buffer_offsets[slot];
            for &((from_ptr, from_off), ref to_buf, to_off) in &swap_keys {
                if cur_ptr == from_ptr && cur_off == from_off {
                    dispatch.replace_buffer(slot, to_buf.clone(), to_off);
                    break;
                }
            }
        }
    }
    cloned
}

/// Replace every `k_sdpa_vector` in `captured_1pass` with its corresponding
/// two-pass pair (`k_sdpa_vector_2pass_1`, `k_sdpa_vector_2pass_2`) captured
/// for the same QSA layer.
pub fn splice_two_pass_sdpa(
    captured_1pass: &[CapturedDispatch],
    two_pass_pairs: Vec<[CapturedDispatch; 2]>,
) -> Result<Vec<CapturedDispatch>> {
    let mut out = Vec::with_capacity(captured_1pass.len() + two_pass_pairs.len());
    let mut pair_iter = two_pass_pairs.into_iter();
    for item in captured_1pass {
        if item.kernel_name == k_attn::KERNEL_SDPA_VECTOR {
            let [pass1, pass2] = pair_iter
                .next()
                .context("fewer 2-pass SDPA pairs than QSA layers")?;
            out.push(pass1);
            out.push(pass2);
        } else {
            out.push(item.clone());
        }
    }
    ensure!(
        pair_iter.next().is_none(),
        "extra unused 2-pass SDPA pairs after splicing"
    );
    Ok(out)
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

    pub fn embedding_views(&self) -> (&BufView, &BufView) {
        (&self.embedding_views[0], &self.embedding_views[1])
    }
}

/// Complete pre-resolved decode plan for `MetalEngine`.
pub struct DecodePlan {
    rope_cache: Vec<[f32; k_attn::QSA_ROTARY_DIM]>,
    token_views: [BufView; 2],
    rope_views: [BufView; 2],
    ple_slots: Vec<PlePlanSlot>,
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
    ) -> Result<Self> {
        let qsa_layer_count = two_pass_pairs.len();
        let captured_2pass = splice_two_pass_sdpa(&captured_1pass, two_pass_pairs)?;

        let plan_1pass_serial = schedule_serial(captured_1pass.clone());
        let plan_2pass_serial = schedule_serial(captured_2pass.clone());
        let plan_1pass_slot0 = schedule_concurrent(captured_1pass);
        let plan_2pass_slot0 = schedule_concurrent(captured_2pass);

        ensure!(
            plan_1pass_slot0.unknown_kernels == 0 && plan_2pass_slot0.unknown_kernels == 0,
            "DecodePlan encountered unknown kernels ({} / {})",
            plan_1pass_slot0.unknown_kernels,
            plan_2pass_slot0.unknown_kernels
        );
        ensure!(
            plan_1pass_slot0.pos_patches.len() == qsa_layer_count * 2
                && plan_2pass_slot0.pos_patches.len() == qsa_layer_count * 2,
            "unexpected QSA position patch count: 1pass={} 2pass={} expected={}",
            plan_1pass_slot0.pos_patches.len(),
            plan_2pass_slot0.pos_patches.len(),
            qsa_layer_count * 2
        );

        let mut swaps: Vec<(&BufView, &BufView)> = Vec::with_capacity(2 + ple_slots.len());
        swaps.push((&token_views[0], &token_views[1]));
        swaps.push((&rope_views[0], &rope_views[1]));
        for ple in &ple_slots {
            swaps.push(ple.embedding_views());
        }

        let plan_1pass_slot1 = clone_plan_with_swaps(&plan_1pass_slot0, &swaps);
        let plan_2pass_slot1 = clone_plan_with_swaps(&plan_2pass_slot0, &swaps);

        let rope_cache = precompute_rope_tables(MAX_CONTEXT);

        Ok(Self {
            rope_cache,
            token_views,
            rope_views,
            ple_slots,
            plan_1pass: [plan_1pass_slot0, plan_1pass_slot1],
            plan_2pass: [plan_2pass_slot0, plan_2pass_slot1],
            plan_1pass_serial,
            plan_2pass_serial,
            use_concurrent: true,
            qsa_layer_count,
        })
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
        let pass2 = items.pop().unwrap();
        let pass1 = items.pop().unwrap();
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
        self.rope_views[slot].as_f32_mut().copy_from_slice(&self.rope_cache[pos0]);
        for ple in &mut self.ple_slots {
            ple.prepare(id, slot)?;
        }
        Ok(())
    }

    /// Replay the pre-resolved plan for `(pos0, slot)` into `rec`.
    pub fn encode_step(&mut self, rec: &mut Recorder<'_>, pos0: usize, slot: usize) -> Result<()> {
        let two_pass = pos0 + 1 >= k_attn::SDPA_2PASS_MIN_KEYS;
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

    pub fn reset(&mut self) {
        for ple in &mut self.ple_slots {
            ple.reset();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use backend::{DispatchShape, PipelineKey};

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
            k_attn::KERNEL_KV_APPEND,
            k_attn::KERNEL_SDPA_VECTOR,
            k_attn::KERNEL_SDPA_2PASS,
            k_attn::KERNEL_SDPA_2PASS_COMBINE,
            k_attn::KERNEL_OUTPUT_GATE,
            k_gather::KERNEL_ROUTER_SOFTMAX,
            k_gather::KERNEL_ROUTER_TOPK,
            k_gather::KERNEL_ROUTER_NORM,
            k_gather::KERNEL_GATHER_FAST_Q4,
            blk_moe::KERNEL_REPEAT_ROW,
            blk_moe::KERNEL_COMBINE,
            blk_top::KERNEL_ARGMAX_BLOCK,
            blk_top::KERNEL_ARGMAX_REDUCE,
        ] {
            assert!(
                kernel_rw_mask(name, 8, &[0, 0, 0]).is_some(),
                "missing RW mask for {name}"
            );
        }
    }
}
