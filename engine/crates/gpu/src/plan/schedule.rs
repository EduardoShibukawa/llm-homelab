//! DAG wave scheduling: RW masks, position-patch specs and the concurrent /
//! gated / serial schedulers that turn captured dispatches into waves.
//!
//! Slice R5 (movimento mecânico) de `plan.rs`: `ScheduledPlan`,
//! `kernel_rw_mask`, `schedule_concurrent[_gated]`, `schedule_serial`,
//! `clone_plan_with_swaps` e `splice_two_pass_sdpa`.

use std::collections::HashMap;

use anyhow::{Context, Result, ensure};
use backend::DispatchShape;
use backend::recorder::{CapturedDispatch, ResolvedDispatch};
use objc2::Message;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::MTLBuffer;

use super::*;
use crate::arena::BufView;
use crate::{
    blk_gdn, blk_hc, blk_moe, blk_ple, blk_top, k_attn, k_dense, k_elem, k_fused, k_gather, k_gdn,
    k_index, k_qmv, verify,
};

/// A pre-resolved dispatch list ready for `Recorder::replay_resolved`.
#[derive(Debug, Clone)]
pub struct ScheduledPlan {
    pub dispatches: Vec<ResolvedDispatch>,
    pub kernel_names: Vec<String>,
    pub waves: usize,
    pub barriers: usize,
    pub unknown_kernels: usize,
    pub pos_patches: Vec<PosPatch>,
}

impl ScheduledPlan {
    /// Patch every QSA/indexer position-dependent parameter and dynamic grid shape.
    #[inline]
    pub fn patch_position(&mut self, pos0: usize) {
        let pos = pos0 as u32;
        let visible = pos0 + 1;
        for patch in &self.pos_patches {
            let dispatch = &mut self.dispatches[patch.dispatch_idx];
            match patch.kind {
                PosPatchKind::Pos0 => {
                    dispatch.params[patch.param_idx] = pos;
                }
                PosPatchKind::Pos0Plus1 => {
                    let rows = dispatch.params.get(3).copied().unwrap_or(1).max(1) as usize;
                    dispatch.params[patch.param_idx] = (pos0 + rows) as u32;
                }
                PosPatchKind::Pos0Plus1Fixed => {
                    dispatch.params[patch.param_idx] = (pos0 + 1) as u32;
                }
                PosPatchKind::IndexPool => {
                    let ratio = dispatch.params[1] as usize;
                    if visible.is_multiple_of(ratio) {
                        dispatch.params[0] = 1;
                        dispatch.params[6] = (pos0 / ratio) as u32;
                    } else {
                        dispatch.params[0] = 0;
                        dispatch.params[6] = 0;
                    }
                }
                PosPatchKind::IndexScore => {
                    let ratio = dispatch.params[4] as usize;
                    if self.kernel_names[patch.dispatch_idx] == k_index::KERNEL_SCORE_BF16 {
                        let rows = dispatch.params[0].max(1) as usize;
                        let n_blocks = (pos0 + rows) / ratio;
                        dispatch.params[3] = n_blocks as u32;
                        dispatch.params[5] = pos;
                        dispatch.shape = DispatchShape::linear(
                            n_blocks
                                .div_ceil(k_index::INDEX_SCORE_BF16_BLOCKS_PER_TG)
                                .max(1),
                            k_index::INDEX_SCORE_BF16_THREADS,
                        );
                    } else {
                        let n_blocks = visible / ratio;
                        dispatch.params[3] = n_blocks as u32;
                        dispatch.params[5] = pos;
                        dispatch.shape = DispatchShape::linear(
                            n_blocks.div_ceil(k_index::INDEX_SCORE_BLOCKS_PER_TG).max(1),
                            k_index::INDEX_THREADS,
                        );
                    }
                }
                PosPatchKind::IndexTopk { ratio } => {
                    let rows = dispatch.params[0].max(1) as usize;
                    let n_blocks = (pos0 + rows) / ratio;
                    dispatch.params[1] = n_blocks as u32;
                }
            }
        }
    }
}

/// Bitmask pair `(read_mask, write_mask)` over a kernel's `buffer(0..N)` bindings.
///
/// Every decode kernel used by Qwen4 is listed here using the exact `pub const`
/// name from its owning module. Unknown kernels return `None` and fall back to
/// conservative all-read / all-write serialization (zero hazard risk).
pub fn kernel_rw_mask(kernel_name: &str, num_buffers: usize, params: &[u32]) -> Option<(u32, u32)> {
    debug_assert!(num_buffers <= 31);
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
        k_attn::KERNEL_NORM_ROPE_PARTIAL => (0b1011, 0b0100), // 0:x, 1:weight, 2:y(W), 3:tables
        k_attn::KERNEL_KV_APPEND => (0b0011, 0b1100),  // 0:k, 1:v, 2:keys(W), 3:values(W)
        k_attn::KERNEL_KV_APPEND_I8 => (0b00_0011, 0b1111_1100), // 0:k, 1:v, 2:keys(W), 3:values(W), 4:k_scales(W), 5:v_scales(W), 6:k_mins(W), 7:v_mins(W)
        k_attn::KERNEL_SDPA_VECTOR
        | k_attn::KERNEL_SDPA_2PASS_COMBINE
        | k_attn::KERNEL_ATTN_SPARSE_2PASS_2 => (0b0111, 0b1000),
        k_attn::KERNEL_SDPA_VECTOR_I8 => (0b0111_1111, 0b1000_0000), // 0:q, 1:k, 2:v, 3:ks, 4:vs, 5:km, 6:vm, 7:out(W)
        k_attn::KERNEL_ATTN_SPARSE | k_index::KERNEL_ATTN_SPARSE_GQA => (0b110111, 0b01000),
        k_attn::KERNEL_ATTN_SPARSE_2PASS_1 | k_index::KERNEL_ATTN_SPARSE_2PASS_1_OPT => {
            (0b1100_0111, 0b0011_1000)
        }
        k_attn::KERNEL_ATTN_SPARSE_2PASS_1_I8 => (0b1100_0111_1111, 0b0011_1000_0000),
        k_index::KERNEL_ATTN_SPARSE_2PASS_2_GATE => (0b01111, 0b10000),
        k_attn::KERNEL_SDPA_2PASS => (0b00_0111, 0b11_1000),
        k_attn::KERNEL_OUTPUT_GATE => (0b011, 0b100),

        // T-IDX indexer
        k_index::KERNEL_POOL => (0b011, 0b100),
        k_index::KERNEL_POOL_BF16 => (0b0011, 0b1100),
        k_index::KERNEL_SCORE | k_index::KERNEL_SCORE_BF16 => (0b011, 0b100),
        k_index::KERNEL_TOPK | k_index::KERNEL_TOPK_PARALLEL => (0b001, 0b110),
        k_index::KERNEL_SPLIT_QK => (0b001, 0b110),
        k_index::KERNEL_PREPARE => (0b011, 0b100),
        k_index::KERNEL_PREP_POOL => (0b01_0111, 0b11_1000),
        k_index::KERNEL_PREP_POOL_MULTI => (0b001_0111, 0b111_1000),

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
        blk_top::KERNEL_TOPK_BLOCK => (0b001, 0b110),
        blk_top::KERNEL_TOPK_REDUCE => (0b0011, 0b1100),

        // V11b profile-guided fused kernels
        k_fused::KERNEL_GDN_PRE => (0b0000_0111_1111, 0b1111_1000_0100), // 2:conv_state RW, 7..11:out
        k_fused::KERNEL_GDN_NORM_GATE => (0b0111, 0b1000),
        k_fused::KERNEL_GDN_OUT => (0b011_1111, 0b100_0000),
        k_fused::KERNEL_HC_READ_DOWN | k_fused::KERNEL_HC_READ_DOWN_OPT => (0b000_1111, 0b111_0000),
        k_fused::KERNEL_HC_READ_UP | k_fused::KERNEL_HC_READ_UP_OPT => (0b01_1111, 0b10_0000),
        k_fused::KERNEL_ROUTER_SELECT => (0b0_0001, 0b1_1110),
        k_fused::KERNEL_MOE_GATE_UP_SWIGLU => (0b0_1111_1111, 0b1_0000_0000),
        k_fused::KERNEL_SHARED_GATE_UP_SWIGLU => (0b0011_1111_1111, 0b1100_0000_0000),
        k_fused::KERNEL_LM_HEAD_ARGMAX | k_fused::KERNEL_LM_HEAD_TOPK => (0b000_1111, 0b111_0000),
        k_fused::KERNEL_TOPK_REDUCE => (0b0011, 0b1100),

        // IDXf deep fused kernels (<500 dispatches/token)
        k_fused::KERNEL_QMV_QUAD_Q4 | k_fused::KERNEL_QMV_QUAD_Q8 => (0x0_EEEF, 0x1_1110),
        k_fused::KERNEL_QSA_PREP_ALL => (0x0_41FF, 0x1_FE00),
        k_fused::KERNEL_GDN_REC_NORM_GATE => (0x0FF, 0x180),
        k_fused::KERNEL_QMV_Q8_HC_WRITE => (0x3F, 0x60),
        k_fused::KERNEL_MOE_ROUTER_SHARED => (0x1FFF, 0xE000),
        k_fused::KERNEL_MOE_SELECT_GATE_UP => (0x0FF, 0x700),
        k_fused::KERNEL_MOE_DOWN_COMBINE_HC => (0x1FFF, 0x1000),

        // V14 speculative verify kernels
        verify::KERNEL_QMV_WIDE_Q4_M2
        | verify::KERNEL_QMV_WIDE_Q4_M3
        | verify::KERNEL_QMV_WIDE_Q4_M4
        | verify::KERNEL_QMV_WIDE_Q8_M2
        | verify::KERNEL_QMV_WIDE_Q8_M3
        | verify::KERNEL_QMV_WIDE_Q8_M4
        | verify::KERNEL_QMV_WIDE_Q4_M2_R2
        | verify::KERNEL_QMV_WIDE_Q4_M3_R2
        | verify::KERNEL_QMV_WIDE_Q4_M4_R2
        | verify::KERNEL_QMV_WIDE_Q8_M2_R2
        | verify::KERNEL_QMV_WIDE_Q8_M3_R2
        | verify::KERNEL_QMV_WIDE_Q8_M4_R2
        | verify::KERNEL_QMV_WIDE_Q4_M2_R1
        | verify::KERNEL_QMV_WIDE_Q4_M3_R1
        | verify::KERNEL_QMV_WIDE_Q4_M4_R1
        | verify::KERNEL_QMV_WIDE_Q8_M2_R1
        | verify::KERNEL_QMV_WIDE_Q8_M3_R1
        | verify::KERNEL_QMV_WIDE_Q8_M4_R1
        | verify::KERNEL_QMV_WIDE_Q4_M2_R8
        | verify::KERNEL_QMV_WIDE_Q4_M3_R8
        | verify::KERNEL_QMV_WIDE_Q4_M4_R8
        | verify::KERNEL_QMV_WIDE_Q8_M2_R8
        | verify::KERNEL_QMV_WIDE_Q8_M3_R8
        | verify::KERNEL_QMV_WIDE_Q8_M4_R8 => (0b0_1111, 0b1_0000),
        verify::KERNEL_DENSE_GEMV_BN1_M2
        | verify::KERNEL_DENSE_GEMV_BN1_M3
        | verify::KERNEL_DENSE_GEMV_BN1_M4 => (0b011, 0b100),
        verify::KERNEL_HC_READ_DOWN_M2
        | verify::KERNEL_HC_READ_DOWN_M3
        | verify::KERNEL_HC_READ_DOWN_M4 => (0b000_1111, 0b111_0000),
        verify::KERNEL_HC_READ_UP_M2
        | verify::KERNEL_HC_READ_UP_M3
        | verify::KERNEL_HC_READ_UP_M4 => (0b01_1111, 0b10_0000),
        verify::KERNEL_GDN_PRE_CKPT => (0b0_0000_0111_1111, 0b1_1111_1000_0100),
        verify::KERNEL_GDN_RECURRENCE_CKPT => (0b0011_1111, 0b1110_0000),
        // S9 fused recurrence+norm+gate: reads q,k,v,g,beta,state,z,norm_w,ckpt
        // (buffers 0..=8), writes state(5), ckpt(8), gated_out(9).
        verify::kernels::KERNEL_GDN_RECURRENCE_NORM_GATE => (0b0001_1111_1111, 0b0011_0010_0000),
        verify::KERNEL_GDN_NORM_GATE => (0b0111, 0b1000),
        verify::KERNEL_GDN_RESTORE => (0b001, 0b110),
        verify::KERNEL_PLE_CONV1D_CKPT => (0b0_0111, 0b1_1100),
        verify::KERNEL_ROUTER_SELECT => (0b00_0001, 0b11_1110),
        verify::KERNEL_MOE_GATE_UP_SWIGLU => (0b0_1111_1111, 0b1_0000_0000),
        verify::KERNEL_MOE_DOWN => (0b01_1111, 0b10_0000),
        verify::KERNEL_SHARED_GATE_UP_M2
        | verify::KERNEL_SHARED_GATE_UP_M3
        | verify::KERNEL_SHARED_GATE_UP_M4 => (0b0011_1111_1111, 0b1100_0000_0000),
        verify::KERNEL_MOE_COMBINE => (0b0_1111, 0b1_0000),

        _ => return None,
    };
    Some(pair)
}

pub(super) fn pos_patch_spec(
    kernel_name: &str,
    index_ratio: usize,
) -> Option<(usize, PosPatchKind)> {
    match kernel_name {
        k_attn::KERNEL_KV_APPEND => Some((1, PosPatchKind::Pos0)),
        k_attn::KERNEL_KV_APPEND_I8 => Some((1, PosPatchKind::Pos0)),
        k_attn::KERNEL_SDPA_VECTOR | k_attn::KERNEL_SDPA_2PASS => Some((2, PosPatchKind::Pos0)),
        // `params[3]` is `scale.to_bits()` here, not `rows`: needs Pos0Plus1Fixed.
        k_attn::KERNEL_SDPA_VECTOR_I8 => Some((2, PosPatchKind::Pos0Plus1Fixed)),
        // `params` is [heads, kv_heads, kv_len, rows, top_k, ratio, scale], so
        // Pos0Plus1 reading `rows` from params[3] is correct.
        k_attn::KERNEL_ATTN_SPARSE_2PASS_1_I8 => Some((2, PosPatchKind::Pos0Plus1)),
        k_attn::KERNEL_ATTN_SPARSE
        | k_attn::KERNEL_ATTN_SPARSE_2PASS_1
        | k_index::KERNEL_ATTN_SPARSE_GQA
        | k_index::KERNEL_ATTN_SPARSE_2PASS_1_OPT => Some((2, PosPatchKind::Pos0Plus1)),
        k_index::KERNEL_SPLIT_QK => Some((3, PosPatchKind::Pos0)),
        k_index::KERNEL_PREPARE => Some((4, PosPatchKind::Pos0)),
        k_index::KERNEL_PREP_POOL
        | k_index::KERNEL_PREP_POOL_MULTI
        | k_fused::KERNEL_QSA_PREP_ALL => Some((0, PosPatchKind::Pos0)),
        k_index::KERNEL_POOL | k_index::KERNEL_POOL_BF16 => Some((0, PosPatchKind::IndexPool)),
        k_index::KERNEL_SCORE | k_index::KERNEL_SCORE_BF16 => Some((5, PosPatchKind::IndexScore)),
        k_index::KERNEL_TOPK_PARALLEL => Some((1, PosPatchKind::IndexTopk { ratio: index_ratio })),
        _ => None,
    }
}

fn captured_index_ratio(captured: &[CapturedDispatch]) -> usize {
    captured
        .iter()
        .find(|item| {
            item.kernel_name == k_index::KERNEL_SCORE
                || item.kernel_name == k_index::KERNEL_SCORE_BF16
        })
        .and_then(|item| item.params.get(4).copied())
        .map(|ratio| ratio as usize)
        .filter(|&ratio| ratio > 0)
        .unwrap_or_else(|| k_index::IndexDims::default().ratio)
}

/// Schedule captured dispatches into concurrent waves respecting every RAW,
/// WAW, and WAR dependency on `(MTLBuffer pointer, byte offset)`.
///
/// Within each wave, all dispatches are mutually independent and are grouped
/// stably by pipeline pointer to minimize `setComputePipelineState` switches.
pub fn schedule_concurrent(captured: Vec<CapturedDispatch>) -> ScheduledPlan {
    schedule_concurrent_impl(captured, None).0
}

/// IDXo: like [`schedule_concurrent`], but every dispatch that reads `gate`
/// (a `(buffer, offset)` input the host writes late), or depends on one that
/// does through any RAW/WAW/WAR edge, is placed after all the others.
/// Returns the plan and the index of the first gated dispatch (`len()` when
/// none): the caller may end the encoder there and make the GPU wait for the
/// host before the gated suffix. The first gated dispatch always carries a
/// barrier, so replaying the whole plan in one encoder is also correct.
/// Every kernel computes the same values; only the order of independent
/// dispatches changes.
pub fn schedule_concurrent_gated(
    captured: Vec<CapturedDispatch>,
    gate: (&ProtocolObject<dyn MTLBuffer>, usize),
) -> (ScheduledPlan, usize) {
    let loc = (
        gate.0 as *const ProtocolObject<dyn MTLBuffer> as usize,
        gate.1,
    );
    schedule_concurrent_impl(captured, Some(loc))
}

fn schedule_concurrent_impl(
    captured: Vec<CapturedDispatch>,
    gate: Option<(usize, usize)>,
) -> (ScheduledPlan, usize) {
    let n = captured.len();
    if n == 0 {
        return (
            ScheduledPlan {
                dispatches: Vec::new(),
                kernel_names: Vec::new(),
                waves: 0,
                barriers: 0,
                unknown_kernels: 0,
                pos_patches: Vec::new(),
            },
            0,
        );
    }

    type Loc = (usize, usize);
    let mut last_writer: HashMap<Loc, usize> = HashMap::new();
    let mut last_readers: HashMap<Loc, Vec<usize>> = HashMap::new();
    let mut waves = vec![0usize; n];
    let mut gated = vec![false; n];
    let mut unknown_kernels = 0usize;

    for (idx, item) in captured.iter().enumerate() {
        let num_bufs = item.buffers.len();
        let all_mask = if num_bufs >= 32 {
            u32::MAX
        } else {
            (1u32 << num_bufs) - 1
        };
        let (read_mask, write_mask) =
            match kernel_rw_mask(&item.kernel_name, num_bufs, &item.params) {
                Some(masks) => masks,
                None => {
                    unknown_kernels += 1;
                    (all_mask, all_mask)
                }
            };

        let mut earliest_wave = 0usize;
        let mut is_gated = false;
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
                    is_gated |= gated[writer];
                }
                is_gated |= gate == Some(loc);
                read_locs.push(loc);
            }
            if is_write {
                // WAW: must run after the most recent writer of `loc`.
                if let Some(&writer) = last_writer.get(&loc) {
                    earliest_wave = earliest_wave.max(waves[writer] + 1);
                    is_gated |= gated[writer];
                }
                // WAR: must run after every reader of `loc` since the last write.
                if let Some(readers) = last_readers.get(&loc) {
                    for &reader in readers {
                        earliest_wave = earliest_wave.max(waves[reader] + 1);
                        is_gated |= gated[reader];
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
            is_gated |= gated[..idx].iter().any(|&g| g);
        }

        waves[idx] = earliest_wave;
        gated[idx] = is_gated;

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
    // IDXo: with a gate, the gated dispatches go last (`gated[i]` is all
    // false without one, so the default order is unchanged).
    order.sort_by_key(|&i| {
        let pipe = Retained::as_ptr(&captured[i].pipeline) as usize;
        (gated[i], waves[i], pipe, i)
    });
    let split = gated.iter().filter(|&&g| !g).count();

    let index_ratio = captured_index_ratio(&captured);
    let mut slots: Vec<Option<CapturedDispatch>> = captured.into_iter().map(Some).collect();
    let mut dispatches = Vec::with_capacity(n);
    let mut kernel_names = Vec::with_capacity(n);
    let mut pos_patches = Vec::new();
    let mut barriers = 0usize;
    let mut prev_wave = 0usize;
    let mut max_wave = 0usize;

    for (out_idx, orig_idx) in order.into_iter().enumerate() {
        let wave = waves[orig_idx];
        max_wave = max_wave.max(wave);
        let barrier_before = out_idx > 0 && (wave > prev_wave || out_idx == split);
        if barrier_before {
            barriers += 1;
        }
        prev_wave = wave;

        let cap = slots[orig_idx]
            .take()
            .expect("each captured dispatch is placed exactly once");
        if let Some((param_idx, kind)) = pos_patch_spec(&cap.kernel_name, index_ratio) {
            pos_patches.push(PosPatch {
                dispatch_idx: out_idx,
                param_idx,
                kind,
            });
        }
        kernel_names.push(cap.kernel_name.clone());
        dispatches.push(ResolvedDispatch::from_captured(cap, barrier_before));
    }

    (
        ScheduledPlan {
            dispatches,
            kernel_names,
            waves: max_wave + 1,
            barriers,
            unknown_kernels,
            pos_patches,
        },
        split,
    )
}

/// Build a pre-resolved plan keeping the exact original serial order (no
/// reordering, no concurrent barriers). Used for A/B diagnostics in `v11a_bench`.
pub fn schedule_serial(captured: Vec<CapturedDispatch>) -> ScheduledPlan {
    let n = captured.len();
    let index_ratio = captured_index_ratio(&captured);
    let mut dispatches = Vec::with_capacity(n);
    let mut kernel_names = Vec::with_capacity(n);
    let mut pos_patches = Vec::new();
    let mut unknown_kernels = 0usize;
    for (idx, cap) in captured.into_iter().enumerate() {
        if kernel_rw_mask(&cap.kernel_name, cap.buffers.len(), &cap.params).is_none() {
            unknown_kernels += 1;
        }
        if let Some((param_idx, kind)) = pos_patch_spec(&cap.kernel_name, index_ratio) {
            pos_patches.push(PosPatch {
                dispatch_idx: idx,
                param_idx,
                kind,
            });
        }
        kernel_names.push(cap.kernel_name.clone());
        dispatches.push(ResolvedDispatch::from_captured(cap, false));
    }
    ScheduledPlan {
        dispatches,
        kernel_names,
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
    let swap_keys: Vec<(
        (usize, usize),
        Retained<ProtocolObject<dyn MTLBuffer>>,
        usize,
    )> = swaps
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
