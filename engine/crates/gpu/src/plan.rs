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
use backend::{DispatchShape, MetalContext, PipelineCache, PipelineKey, Recorder};
use loader::Pack;
use model::model40::MAX_CONTEXT;
use model::ple::{PLE_CONTEXT_LEN, PLE_EMBED_DIM, PLE_EOS_ID, PleWeights};
use objc2::Message;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLSize};

use crate::arena::BufView;
use crate::k_fused::{self, FusionConfig};
use crate::{
    blk_gdn, blk_hc, blk_moe, blk_ple, blk_top, k_attn, k_dense, k_elem, k_gather, k_gdn, k_index, k_qmv,
    verify,
};

/// Cap denso (sem indexer): o teto do `threadgroup` dos kernels de atenção.
pub const DENSE_CONTEXT: usize = 2048;
/// Cap longo de contexto (indexer QSA ligado). Fonte canônica para planos.
pub const LONG_CONTEXT: usize = 262_144;

/// O indexer QSA está ligado no processo (`LLMH_QSA_INDEXER=1`)?
pub fn qsa_indexer_enabled() -> bool {
    matches!(std::env::var("LLMH_QSA_INDEXER").as_deref(), Ok("1"))
}

/// Derive the runtime KV cache cap from the model's declared max context,
/// `LLMH_KV_BUDGET_MB` (default 8 GiB), and optional `LLMH_KV_CAP` override.
pub fn qsa_context_cap_for_model(model_max_pos: usize, num_qsa_layers: usize) -> usize {
    if !qsa_indexer_enabled() {
        return DENSE_CONTEXT;
    }
    let env_cap = std::env::var("LLMH_KV_CAP")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&v| v > 0);
    let bpt = crate::paged_kv::qwen4_kv_bytes_per_token(num_qsa_layers.max(1), 2, 256, 128, 4);
    let budget = crate::paged_kv::kv_budget_bytes_from_env();
    let derived = crate::paged_kv::effective_kv_cap(model_max_pos, bpt, budget, env_cap);
    derived.clamp(DENSE_CONTEXT, LONG_CONTEXT)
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
        k_fused::KERNEL_HC_READ_DOWN | k_fused::KERNEL_HC_READ_DOWN_OPT => {
            (0b000_1111, 0b111_0000)
        }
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

fn pos_patch_spec(kernel_name: &str, index_ratio: usize) -> Option<(usize, PosPatchKind)> {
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
    let loc = (gate.0 as *const ProtocolObject<dyn MTLBuffer> as usize, gate.1);
    schedule_concurrent_impl(captured, Some(loc))
}

fn schedule_concurrent_impl(
    captured: Vec<CapturedDispatch>,
    gate: Option<(usize, usize)>,
) -> (ScheduledPlan, usize) {
    let n = captured.len();
    if n == 0 {
        return (ScheduledPlan {
            dispatches: Vec::new(),
            kernel_names: Vec::new(),
            waves: 0,
            barriers: 0,
            unknown_kernels: 0,
            pos_patches: Vec::new(),
        }, 0);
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
        let (read_mask, write_mask) = match kernel_rw_mask(&item.kernel_name, num_bufs, &item.params)
        {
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

    (ScheduledPlan {
        dispatches,
        kernel_names,
        waves: max_wave + 1,
        barriers,
        unknown_kernels,
        pos_patches,
    }, split)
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

/// Scratch views allocated once in the engine arena for V11b fused kernels.
#[derive(Debug, Clone)]
pub struct FusionScratch {
    /// 4 f32 stream RMS inverses passed from `k_fused_hc_read_down` to `k_fused_hc_read_up`.
    pub hc_rms: BufView,
    /// `lm_head_fused_chunks(vocab)` candidate values for `k_fused_lm_head_argmax`.
    pub top_cand_val: BufView,
    /// `lm_head_fused_chunks(vocab)` candidate indices for `k_fused_lm_head_argmax`.
    pub top_cand_idx: BufView,
}

/// Counts of graph rewrites applied by [`fuse_captured_dispatches`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FusionStats {
    pub gdn_pre: usize,
    pub gdn_out: usize,
    pub hc_read: usize,
    pub moe_router: usize,
    pub moe_gate_up: usize,
    pub moe_shared: usize,
    pub lm_head_argmax: usize,
    pub index_prep_pool: usize,
    pub qmv_quad_q4: usize,
    pub qmv_quad_q8: usize,
    pub qsa_prep_all: usize,
    pub attn_sparse_2pass_gate: usize,
    pub gdn_rec_norm_gate: usize,
    pub qmv_q8_hc_write: usize,
    pub moe_deep: usize,
    pub dispatches_before: usize,
    pub dispatches_after: usize,
}

fn buf_eq(
    a: &(Retained<ProtocolObject<dyn MTLBuffer>>, usize),
    b: &(Retained<ProtocolObject<dyn MTLBuffer>>, usize),
) -> bool {
    Retained::as_ptr(&a.0) == Retained::as_ptr(&b.0) && a.1 == b.1
}

fn view_binding(v: &BufView) -> (Retained<ProtocolObject<dyn MTLBuffer>>, usize) {
    (v.buffer().retain(), v.offset())
}

/// Rewrite a captured unfused decode dispatch stream into its fused equivalent
/// according to `config`. Every fusion is independently toggleable so the
/// unfused path remains intact for A/B benchmarking and per-fusion parity.
pub fn fuse_captured_dispatches(
    captured: &[CapturedDispatch],
    pipelines: &PipelineCache,
    config: FusionConfig,
    scratch: &FusionScratch,
) -> Result<(Vec<CapturedDispatch>, FusionStats)> {
    let mut stats = FusionStats {
        dispatches_before: captured.len(),
        ..FusionStats::default()
    };
    if !config.any_enabled() {
        stats.dispatches_after = captured.len();
        return Ok((captured.to_vec(), stats));
    }

    let mut out = Vec::with_capacity(captured.len());
    let len = captured.len();
    let mut i = 0usize;

    while i < len {
        // 1. Hyper-Connection read: 9 dispatches (layer HC) or 7 (top mixer) -> 2.
        // Note: `dense_gemv_bn{1,8}` binds `[w(0), x(1), y(2)]`.
        if config.hc_read
            && i + 7 <= len
            && captured[i].kernel_name == k_elem::KERNEL_RMS_NORM_ROW
            && captured[i].params.first() == Some(&2048)
            && captured[i].params.get(4) == Some(&4)
            && captured[i + 1].kernel_name == k_dense::KERNEL_GEMV_BN8
            && buf_eq(&captured[i + 1].buffers[1], &captured[i].buffers[2])
            && captured[i + 2].kernel_name == blk_hc::KERNEL_DOWN_SILU
            && buf_eq(&captured[i + 2].buffers[0], &captured[i + 1].buffers[2])
            && captured[i + 3].kernel_name == k_dense::KERNEL_GEMV_BN1
            && buf_eq(&captured[i + 3].buffers[1], &captured[i + 1].buffers[2])
            && captured[i + 4].kernel_name == blk_hc::KERNEL_SIGMOID
            && buf_eq(&captured[i + 4].buffers[0], &captured[i + 3].buffers[2])
            && captured[i + 5].kernel_name == k_elem::KERNEL_MUL_RP
            && buf_eq(&captured[i + 5].buffers[0], &captured[i + 3].buffers[2])
            && buf_eq(&captured[i + 5].buffers[1], &captured[i].buffers[2])
            && captured[i + 6].kernel_name == k_elem::KERNEL_MEAN_STREAMS
            && buf_eq(&captured[i + 6].buffers[0], &captured[i + 5].buffers[2])
        {
            let has_inject = i + 9 <= len
                && captured[i + 7].kernel_name == k_dense::KERNEL_GEMV_BN8
                && buf_eq(&captured[i + 7].buffers[1], &captured[i].buffers[2])
                && captured[i + 8].kernel_name == blk_hc::KERNEL_INJECT
                && buf_eq(&captured[i + 8].buffers[0], &captured[i + 7].buffers[2]);

            let hyper = captured[i].buffers[0].clone();
            let norm_w = captured[i].buffers[1].clone();
            let eps_bits = captured[i].params[3];
            let down_w = captured[i + 1].buffers[0].clone();
            let mix = captured[i + 1].buffers[2].clone();
            let up_w = captured[i + 3].buffers[0].clone();
            let mixed_out = captured[i + 6].buffers[1].clone();
            let (inject_w, inject_out) = if has_inject {
                (
                    captured[i + 7].buffers[0].clone(),
                    captured[i + 7].buffers[2].clone(),
                )
            } else {
                (down_w.clone(), mix.clone())
            };
            let total_rows = if has_inject { 260usize } else { 256usize };
            let rms_buf = view_binding(&scratch.hc_rms);

            let (down_kernel, down_groups, up_kernel) = if config.idxf_hc_read_opt {
                (
                    k_fused::KERNEL_HC_READ_DOWN_OPT,
                    total_rows.div_ceil(2),
                    k_fused::KERNEL_HC_READ_UP_OPT,
                )
            } else {
                (
                    k_fused::KERNEL_HC_READ_DOWN,
                    total_rows.div_ceil(4),
                    k_fused::KERNEL_HC_READ_UP,
                )
            };

            out.push(CapturedDispatch {
                kernel_name: down_kernel.to_string(),
                pipeline: pipelines.get(&PipelineKey::new(down_kernel))?.state,
                buffers: vec![
                    hyper.clone(),
                    norm_w.clone(),
                    down_w,
                    inject_w,
                    mix.clone(),
                    inject_out,
                    rms_buf.clone(),
                ],
                params: vec![eps_bits, u32::from(has_inject)],
                first_param_index: 7,
                shape: DispatchShape::linear(down_groups, 256),
            });
            out.push(CapturedDispatch {
                kernel_name: up_kernel.to_string(),
                pipeline: pipelines.get(&PipelineKey::new(up_kernel))?.state,
                buffers: vec![mix, up_w, hyper, norm_w, rms_buf, mixed_out],
                params: Vec::new(),
                first_param_index: 6,
                shape: DispatchShape::linear(256, 256),
            });
            stats.hc_read += 1;
            i += if has_inject { 9 } else { 7 };
            continue;
        }

        // 1b. IDXf GDN quad input Q4 QMV: in_proj_{qkv,z,b,a} sharing `x` (4 -> 1).
        if config.idxf_qmv_quad_q4
            && i + 4 <= len
            && captured[i].kernel_name == k_qmv::KERNEL_FAST_Q4
            && captured[i + 1].kernel_name == k_qmv::KERNEL_FAST_Q4
            && captured[i + 2].kernel_name == k_qmv::KERNEL_FAST_Q4
            && captured[i + 3].kernel_name == k_qmv::KERNEL_FAST_Q4
            && buf_eq(&captured[i + 1].buffers[0], &captured[i].buffers[0])
            && buf_eq(&captured[i + 2].buffers[0], &captured[i].buffers[0])
            && buf_eq(&captured[i + 3].buffers[0], &captured[i].buffers[0])
            && captured[i].params.len() >= 3
            && captured[i + 1].params.first() == captured[i].params.first()
            && captured[i + 2].params.first() == captured[i].params.first()
            && captured[i + 3].params.first() == captured[i].params.first()
            && captured[i + 1].params.get(2) == captured[i].params.get(2)
            && captured[i + 2].params.get(2) == captured[i].params.get(2)
            && captured[i + 3].params.get(2) == captured[i].params.get(2)
            && captured[i].params[1].is_multiple_of(8)
            && captured[i + 1].params[1].is_multiple_of(8)
            && captured[i + 2].params[1].is_multiple_of(8)
            && captured[i + 3].params[1].is_multiple_of(8)
        {
            let in_size = captured[i].params[0];
            let n0 = captured[i].params[1];
            let n1 = captured[i + 1].params[1];
            let n2 = captured[i + 2].params[1];
            let n3 = captured[i + 3].params[1];
            let gs = captured[i].params[2];
            let total_rows = (n0 + n1 + n2 + n3) as usize;
            out.push(CapturedDispatch {
                kernel_name: k_fused::KERNEL_QMV_QUAD_Q4.to_string(),
                pipeline: pipelines.get(&PipelineKey::new(k_fused::KERNEL_QMV_QUAD_Q4))?.state,
                buffers: vec![
                    captured[i].buffers[0].clone(),
                    captured[i].buffers[1].clone(),
                    captured[i].buffers[2].clone(),
                    captured[i].buffers[3].clone(),
                    captured[i].buffers[4].clone(),
                    captured[i + 1].buffers[1].clone(),
                    captured[i + 1].buffers[2].clone(),
                    captured[i + 1].buffers[3].clone(),
                    captured[i + 1].buffers[4].clone(),
                    captured[i + 2].buffers[1].clone(),
                    captured[i + 2].buffers[2].clone(),
                    captured[i + 2].buffers[3].clone(),
                    captured[i + 2].buffers[4].clone(),
                    captured[i + 3].buffers[1].clone(),
                    captured[i + 3].buffers[2].clone(),
                    captured[i + 3].buffers[3].clone(),
                    captured[i + 3].buffers[4].clone(),
                ],
                params: vec![in_size, n0, n1, n2, n3, gs],
                first_param_index: 17,
                shape: DispatchShape {
                    threadgroups: MTLSize {
                        width: 1,
                        height: total_rows.div_ceil(8),
                        depth: 1,
                    },
                    threads_per_threadgroup: MTLSize {
                        width: 32,
                        height: 2,
                        depth: 1,
                    },
                },
            });
            stats.qmv_quad_q4 += 1;
            i += 4;
            continue;
        }

        // 1c. IDXf QSA input + prep-all + indexer prep/pool (13 -> 2):
        //     [q, k, v](0..3) + split_q_gate(3) + q_norm(4) + rope_q(5) + k_norm(6) + rope_k(7)
        //     + kv_append(8) + index_qk(9) + idx_split(10) + idx_prep(11) + idx_pool_bf16(12).
        if config.idxf_qsa_prep_all
            && i + 13 <= len
            && captured[i].kernel_name == k_qmv::KERNEL_FAST_Q8
            && captured[i + 1].kernel_name == k_qmv::KERNEL_FAST_Q8
            && captured[i + 2].kernel_name == k_qmv::KERNEL_FAST_Q8
            && buf_eq(&captured[i + 1].buffers[0], &captured[i].buffers[0])
            && buf_eq(&captured[i + 2].buffers[0], &captured[i].buffers[0])
            && captured[i + 3].kernel_name == k_attn::KERNEL_SPLIT_Q_GATE
            && buf_eq(&captured[i + 3].buffers[0], &captured[i].buffers[4])
            && captured[i + 4].kernel_name == k_elem::KERNEL_RMS_NORM_ROW
            && captured[i + 4].params.first() == Some(&256)
            && buf_eq(&captured[i + 4].buffers[0], &captured[i + 3].buffers[1])
            && captured[i + 5].kernel_name == k_attn::KERNEL_ROPE_PARTIAL
            && buf_eq(&captured[i + 5].buffers[0], &captured[i + 4].buffers[2])
            && captured[i + 6].kernel_name == k_elem::KERNEL_RMS_NORM_ROW
            && captured[i + 6].params.first() == Some(&256)
            && buf_eq(&captured[i + 6].buffers[0], &captured[i + 1].buffers[4])
            && captured[i + 7].kernel_name == k_attn::KERNEL_ROPE_PARTIAL
            && buf_eq(&captured[i + 7].buffers[0], &captured[i + 6].buffers[2])
            && captured[i + 8].kernel_name == k_attn::KERNEL_KV_APPEND
            && buf_eq(&captured[i + 8].buffers[0], &captured[i + 7].buffers[1])
            && buf_eq(&captured[i + 8].buffers[1], &captured[i + 2].buffers[4])
            && captured[i + 9].kernel_name == k_qmv::KERNEL_FAST_Q8
            && buf_eq(&captured[i + 9].buffers[0], &captured[i].buffers[0])
            && captured[i + 10].kernel_name == k_index::KERNEL_SPLIT_QK
            && captured[i + 10].params.first() == Some(&1)
            && buf_eq(&captured[i + 10].buffers[0], &captured[i + 9].buffers[4])
            && captured[i + 11].kernel_name == k_index::KERNEL_PREPARE
            && buf_eq(&captured[i + 11].buffers[0], &captured[i + 10].buffers[1])
            && captured[i + 11].params.get(2) == Some(&128)
            && captured[i + 11].params.get(3) == Some(&64)
            && captured[i + 12].kernel_name == k_index::KERNEL_POOL_BF16
            && buf_eq(&captured[i + 12].buffers[0], &captured[i + 10].buffers[2])
            && captured[i + 12].params.get(2) == Some(&128)
            && captured[i + 12].params.get(3) == Some(&64)
            && captured[i].params.len() >= 3
            && captured[i + 1].params.first() == captured[i].params.first()
            && captured[i + 2].params.first() == captured[i].params.first()
            && captured[i + 9].params.first() == captured[i].params.first()
            && captured[i + 1].params.get(2) == captured[i].params.get(2)
            && captured[i + 2].params.get(2) == captured[i].params.get(2)
            && captured[i + 9].params.get(2) == captured[i].params.get(2)
            && captured[i].params[1] == 8192
            && captured[i + 1].params[1] == 512
            && captured[i + 2].params[1] == 512
            && captured[i + 9].params[1].is_multiple_of(8)
        {
            let in_size = captured[i].params[0];
            let n0 = captured[i].params[1];
            let n1 = captured[i + 1].params[1];
            let n2 = captured[i + 2].params[1];
            let n3 = captured[i + 9].params[1];
            let gs = captured[i].params[2];
            let total_rows = (n0 + n1 + n2 + n3) as usize;
            out.push(CapturedDispatch {
                kernel_name: k_fused::KERNEL_QMV_QUAD_Q8.to_string(),
                pipeline: pipelines.get(&PipelineKey::new(k_fused::KERNEL_QMV_QUAD_Q8))?.state,
                buffers: vec![
                    captured[i].buffers[0].clone(),
                    captured[i].buffers[1].clone(),
                    captured[i].buffers[2].clone(),
                    captured[i].buffers[3].clone(),
                    captured[i].buffers[4].clone(),
                    captured[i + 1].buffers[1].clone(),
                    captured[i + 1].buffers[2].clone(),
                    captured[i + 1].buffers[3].clone(),
                    captured[i + 1].buffers[4].clone(),
                    captured[i + 2].buffers[1].clone(),
                    captured[i + 2].buffers[2].clone(),
                    captured[i + 2].buffers[3].clone(),
                    captured[i + 2].buffers[4].clone(),
                    captured[i + 9].buffers[1].clone(),
                    captured[i + 9].buffers[2].clone(),
                    captured[i + 9].buffers[3].clone(),
                    captured[i + 9].buffers[4].clone(),
                ],
                params: vec![in_size, n0, n1, n2, n3, gs],
                first_param_index: 17,
                shape: DispatchShape {
                    threadgroups: MTLSize {
                        width: 1,
                        height: total_rows.div_ceil(8),
                        depth: 1,
                    },
                    threads_per_threadgroup: MTLSize {
                        width: 32,
                        height: 2,
                        depth: 1,
                    },
                },
            });
            let idx_n_heads = captured[i + 10].params[1];
            let idx_ratio = captured[i + 12].params[1];
            let idx_rope_theta = captured[i + 11].params[5];
            let idx_eps = captured[i + 11].params[6];
            let qsa_eps = captured[i + 4].params[3];
            out.push(CapturedDispatch {
                kernel_name: k_fused::KERNEL_QSA_PREP_ALL.to_string(),
                pipeline: pipelines.get(&PipelineKey::new(k_fused::KERNEL_QSA_PREP_ALL))?.state,
                buffers: vec![
                    captured[i].buffers[4].clone(),      // q_proj
                    captured[i + 1].buffers[4].clone(),  // k_raw
                    captured[i + 2].buffers[4].clone(),  // v_in
                    captured[i + 5].buffers[2].clone(),  // rope_tables
                    captured[i + 4].buffers[1].clone(),  // q_norm_w
                    captured[i + 6].buffers[1].clone(),  // k_norm_w
                    captured[i + 9].buffers[4].clone(),  // idx_qk
                    captured[i + 11].buffers[1].clone(), // idx_q_norm_w
                    captured[i + 12].buffers[1].clone(), // idx_k_norm_w
                    captured[i + 5].buffers[1].clone(),  // q_post
                    captured[i + 3].buffers[2].clone(),  // gate_out
                    captured[i + 8].buffers[2].clone(),  // kcache
                    captured[i + 8].buffers[3].clone(),  // vcache
                    captured[i + 11].buffers[2].clone(), // idx_q_out
                    captured[i + 10].buffers[2].clone(), // idx_raw_keys (RW)
                    captured[i + 12].buffers[2].clone(), // idx_pooled
                    captured[i + 12].buffers[3].clone(), // idx_pooled_bf16
                ],
                params: vec![0, qsa_eps, idx_n_heads, idx_ratio, idx_rope_theta, idx_eps],
                first_param_index: 17,
                shape: DispatchShape::linear(18 + idx_n_heads as usize + 1, 64),
            });
            stats.qmv_quad_q8 += 1;
            stats.qsa_prep_all += 1;
            i += 13;
            continue;
        }

        // 1d. IDXf QSA sparse 2-pass combine + output gate (2 -> 1).
        if config.idxf_attn_sparse_gate
            && i + 2 <= len
            && captured[i].kernel_name == k_attn::KERNEL_ATTN_SPARSE_2PASS_2
            && captured[i + 1].kernel_name == k_attn::KERNEL_OUTPUT_GATE
            && buf_eq(&captured[i + 1].buffers[0], &captured[i].buffers[3])
            && buf_eq(&captured[i + 1].buffers[2], &captured[i].buffers[3])
        {
            out.push(CapturedDispatch {
                kernel_name: k_index::KERNEL_ATTN_SPARSE_2PASS_2_GATE.to_string(),
                pipeline: pipelines
                    .get(&PipelineKey::new(k_index::KERNEL_ATTN_SPARSE_2PASS_2_GATE))?
                    .state,
                buffers: vec![
                    captured[i].buffers[0].clone(),     // partials
                    captured[i].buffers[1].clone(),     // sums
                    captured[i].buffers[2].clone(),     // maxs
                    captured[i + 1].buffers[1].clone(), // gate
                    captured[i].buffers[3].clone(),     // out
                ],
                params: captured[i].params.clone(),
                first_param_index: 5,
                shape: captured[i].shape,
            });
            stats.attn_sparse_2pass_gate += 1;
            i += 2;
            continue;
        }

        // 2. GDN pre-recurrence: conv1d + silu + l2norm_precise + gates + compute_g_precise (5 -> 1).
        if config.gdn_pre
            && i + 5 <= len
            && captured[i].kernel_name == k_gdn::KERNEL_CONV1D
            && captured[i + 1].kernel_name == k_elem::KERNEL_SILU_COMPILED
            && buf_eq(&captured[i + 1].buffers[0], &captured[i].buffers[3])
            && captured[i + 2].kernel_name == blk_gdn::KERNEL_L2NORM_PRECISE
            && buf_eq(&captured[i + 2].buffers[0], &captured[i + 1].buffers[1])
            && captured[i + 3].kernel_name == k_gdn::KERNEL_GATES
            && captured[i + 4].kernel_name == blk_gdn::KERNEL_COMPUTE_G_PRECISE
            && buf_eq(&captured[i + 4].buffers[0], &captured[i + 3].buffers[7])
            && buf_eq(&captured[i + 4].buffers[2], &captured[i + 3].buffers[4])
        {
            out.push(CapturedDispatch {
                kernel_name: k_fused::KERNEL_GDN_PRE.to_string(),
                pipeline: pipelines.get(&PipelineKey::new(k_fused::KERNEL_GDN_PRE))?.state,
                buffers: vec![
                    captured[i].buffers[0].clone(),     // qkv
                    captured[i].buffers[1].clone(),     // conv_w
                    captured[i].buffers[2].clone(),     // conv_state (RW)
                    captured[i + 3].buffers[0].clone(), // a
                    captured[i + 3].buffers[1].clone(), // b
                    captured[i + 3].buffers[2].clone(), // a_log
                    captured[i + 3].buffers[3].clone(), // dt_bias
                    captured[i + 2].buffers[2].clone(), // q_out
                    captured[i + 2].buffers[3].clone(), // k_out
                    captured[i + 2].buffers[4].clone(), // v_out
                    captured[i + 3].buffers[4].clone(), // g_out
                    captured[i + 3].buffers[5].clone(), // beta_out
                ],
                params: captured[i + 2].params.clone(), // [q_scale, eps]
                first_param_index: 12,
                shape: DispatchShape::linear(17, 32),
            });
            stats.gdn_pre += 1;
            i += 5;
            continue;
        }

        // 3a. IDXf GDN recurrence + per-head RMSNorm + sigmoid gate (M=1, 3 -> 1).
        if config.idxf_gdn_rec_norm_gate
            && i + 3 <= len
            && captured[i].kernel_name == blk_gdn::KERNEL_RECURRENCE
            && captured[i].params.first() == Some(&1)
            && captured[i].params.get(2) == Some(&0)
            && captured[i + 1].kernel_name == k_elem::KERNEL_RMS_NORM_ROW
            && captured[i + 1].params.first() == Some(&128)
            && captured[i + 1].params.get(4) == Some(&1)
            && buf_eq(&captured[i + 1].buffers[0], &captured[i].buffers[6])
            && captured[i + 2].kernel_name == blk_gdn::KERNEL_SIGMOID_GATE
            && buf_eq(&captured[i + 2].buffers[0], &captured[i + 1].buffers[2])
        {
            let eps_bits = captured[i + 1].params[3];
            out.push(CapturedDispatch {
                kernel_name: k_fused::KERNEL_GDN_REC_NORM_GATE.to_string(),
                pipeline: pipelines.get(&PipelineKey::new(k_fused::KERNEL_GDN_REC_NORM_GATE))?.state,
                buffers: vec![
                    captured[i].buffers[0].clone(),     // q
                    captured[i].buffers[1].clone(),     // k
                    captured[i].buffers[2].clone(),     // v
                    captured[i].buffers[3].clone(),     // g
                    captured[i].buffers[4].clone(),     // beta
                    captured[i + 2].buffers[1].clone(), // z
                    captured[i + 1].buffers[1].clone(), // norm_w
                    captured[i].buffers[5].clone(),     // state (RW)
                    captured[i + 2].buffers[2].clone(), // gated_out
                ],
                params: vec![eps_bits],
                first_param_index: 9,
                shape: DispatchShape::linear(32, 256),
            });
            stats.gdn_rec_norm_gate += 1;
            stats.gdn_out += 1;
            i += 3;
            continue;
        }

        // 3. GDN gated norm: per-head RMSNorm + f32 sigmoid gate (2 -> 1), keeping
        //    8.6 MB `out_proj` at full 256-TG `qmv_fast_q8` bandwidth (profile-guided:
        //    fusing `out_proj` itself regressed +0.635 ms/tok due to 64x norm recompute).
        if config.gdn_out
            && i + 2 <= len
            && captured[i].kernel_name == k_elem::KERNEL_RMS_NORM_ROW
            && captured[i].params.first() == Some(&128)
            && captured[i].params.get(4) == Some(&1)
            && captured[i + 1].kernel_name == blk_gdn::KERNEL_SIGMOID_GATE
            && buf_eq(&captured[i + 1].buffers[0], &captured[i].buffers[2])
        {
            let eps_bits = captured[i].params[3];
            out.push(CapturedDispatch {
                kernel_name: k_fused::KERNEL_GDN_NORM_GATE.to_string(),
                pipeline: pipelines.get(&PipelineKey::new(k_fused::KERNEL_GDN_NORM_GATE))?.state,
                buffers: vec![
                    captured[i].buffers[0].clone(),     // y
                    captured[i + 1].buffers[1].clone(), // z
                    captured[i].buffers[1].clone(),     // norm_w
                    captured[i + 1].buffers[2].clone(), // gated_out
                ],
                params: vec![eps_bits],
                first_param_index: 4,
                shape: DispatchShape::linear(32, 32),
            });
            stats.gdn_out += 1;
            i += 2;
            continue;
        }

        // 3b. IDXf Q8 out_proj / o_proj + attn_hc.write (2 -> 1).
        if config.idxf_qmv_q8_hc_write
            && i + 2 <= len
            && captured[i].kernel_name == k_qmv::KERNEL_FAST_Q8
            && captured[i + 1].kernel_name == blk_hc::KERNEL_WRITE
            && buf_eq(&captured[i + 1].buffers[1], &captured[i].buffers[4])
            && buf_eq(&captured[i + 1].buffers[0], &captured[i + 1].buffers[3])
            && captured[i].params.len() >= 3
            && captured[i + 1].params.len() >= 4
            && captured[i + 1].params[0] == captured[i + 1].params[1]
            && captured[i + 1].params[2] == captured[i].params[1]
            && captured[i + 1].params[3] == 4
            && captured[i].params[0].is_multiple_of(256)
            && captured[i].params[1].is_multiple_of(8)
        {
            let in_size = captured[i].params[0];
            let out_size = captured[i].params[1];
            let gs = captured[i].params[2];
            out.push(CapturedDispatch {
                kernel_name: k_fused::KERNEL_QMV_Q8_HC_WRITE.to_string(),
                pipeline: pipelines.get(&PipelineKey::new(k_fused::KERNEL_QMV_Q8_HC_WRITE))?.state,
                buffers: vec![
                    captured[i].buffers[0].clone(),     // x
                    captured[i].buffers[1].clone(),     // w
                    captured[i].buffers[2].clone(),     // scales
                    captured[i].buffers[3].clone(),     // biases
                    captured[i + 1].buffers[2].clone(), // inject
                    captured[i + 1].buffers[0].clone(), // hyper (RW)
                    captured[i].buffers[4].clone(),     // optional QMV trace output
                ],
                params: vec![in_size, out_size, gs, 0],
                first_param_index: 7,
                shape: DispatchShape {
                    threadgroups: MTLSize {
                        width: 1,
                        height: (out_size as usize).div_ceil(8),
                        depth: 1,
                    },
                    threads_per_threadgroup: MTLSize {
                        width: 32,
                        height: 2,
                        depth: 1,
                    },
                },
            });
            stats.qmv_q8_hc_write += 1;
            i += 2;
            continue;
        }

        // 4a. IDXf full MoE block + mlp_hc.write (19 -> 3):
        //     router(0) + softmax(1) + topk(2) + norm(3) + repeat(4) + gate(5) + up(6)
        //     + silu(7) + mul(8) + down(9) + sh_gate(10) + sh_up(11) + silu(12) + mul(13)
        //     + sh_down(14) + sh_sw(15) + sig(16) + combine(17) + hc_write(18).
        if config.idxf_moe_deep
            && i + 19 <= len
            && captured[i].kernel_name == k_qmv::KERNEL_FAST_Q8
            && captured[i + 1].kernel_name == k_gather::KERNEL_ROUTER_SOFTMAX
            && buf_eq(&captured[i + 1].buffers[0], &captured[i].buffers[4])
            && captured[i + 2].kernel_name == k_gather::KERNEL_ROUTER_TOPK
            && buf_eq(&captured[i + 2].buffers[0], &captured[i + 1].buffers[1])
            && captured[i + 2].params.first() == Some(&256)
            && captured[i + 2].params.get(1) == Some(&8)
            && captured[i + 3].kernel_name == k_gather::KERNEL_ROUTER_NORM
            && buf_eq(&captured[i + 3].buffers[0], &captured[i + 1].buffers[1])
            && captured[i + 4].kernel_name == blk_moe::KERNEL_REPEAT_ROW
            && buf_eq(&captured[i + 4].buffers[0], &captured[i].buffers[0])
            && captured[i + 5].kernel_name == k_gather::KERNEL_GATHER_FAST_Q4
            && buf_eq(&captured[i + 5].buffers[0], &captured[i + 4].buffers[1])
            && captured[i + 6].kernel_name == k_gather::KERNEL_GATHER_FAST_Q4
            && buf_eq(&captured[i + 6].buffers[0], &captured[i + 4].buffers[1])
            && buf_eq(&captured[i + 6].buffers[4], &captured[i + 5].buffers[4])
            && captured[i + 7].kernel_name == k_elem::KERNEL_SILU_COMPILED
            && buf_eq(&captured[i + 7].buffers[0], &captured[i + 5].buffers[5])
            && captured[i + 8].kernel_name == k_elem::KERNEL_MUL_RP
            && buf_eq(&captured[i + 8].buffers[0], &captured[i + 7].buffers[1])
            && buf_eq(&captured[i + 8].buffers[1], &captured[i + 6].buffers[5])
            && captured[i + 9].kernel_name == k_gather::KERNEL_GATHER_FAST_Q4
            && buf_eq(&captured[i + 9].buffers[0], &captured[i + 8].buffers[2])
            && captured[i + 10].kernel_name == k_qmv::KERNEL_FAST_Q8
            && buf_eq(&captured[i + 10].buffers[0], &captured[i].buffers[0])
            && captured[i + 11].kernel_name == k_qmv::KERNEL_FAST_Q8
            && buf_eq(&captured[i + 11].buffers[0], &captured[i].buffers[0])
            && captured[i + 12].kernel_name == k_elem::KERNEL_SILU_COMPILED
            && buf_eq(&captured[i + 12].buffers[0], &captured[i + 10].buffers[4])
            && captured[i + 13].kernel_name == k_elem::KERNEL_MUL_RP
            && buf_eq(&captured[i + 13].buffers[0], &captured[i + 12].buffers[1])
            && buf_eq(&captured[i + 13].buffers[1], &captured[i + 11].buffers[4])
            && captured[i + 14].kernel_name == k_qmv::KERNEL_FAST_Q8
            && buf_eq(&captured[i + 14].buffers[0], &captured[i + 13].buffers[2])
            && captured[i + 15].kernel_name == k_qmv::KERNEL_SLOW_Q8
            && buf_eq(&captured[i + 15].buffers[0], &captured[i].buffers[0])
            && captured[i + 16].kernel_name == k_elem::KERNEL_SIGMOID_BF16
            && buf_eq(&captured[i + 16].buffers[0], &captured[i + 15].buffers[4])
            && captured[i + 17].kernel_name == blk_moe::KERNEL_COMBINE
            && buf_eq(&captured[i + 17].buffers[0], &captured[i + 9].buffers[5])
            && buf_eq(&captured[i + 17].buffers[2], &captured[i + 14].buffers[4])
            && captured[i + 18].kernel_name == blk_hc::KERNEL_WRITE
            && buf_eq(&captured[i + 18].buffers[1], &captured[i + 17].buffers[4])
            && buf_eq(&captured[i + 18].buffers[0], &captured[i + 18].buffers[3])
            && captured[i + 18].params.len() >= 4
            && captured[i + 18].params[0] == captured[i + 18].params[1]
            && captured[i + 18].params[3] == 4
            && captured[i].params.get(2) == captured[i + 10].params.get(2)
            && captured[i + 10].params.get(2) == captured[i + 11].params.get(2)
            && captured[i + 10].params.get(2) == captured[i + 15].params.get(2)
            && captured[i + 10].params[1].is_multiple_of(8)
            && captured[i].params[1].is_multiple_of(8)
            && captured[i + 14].params[1].is_multiple_of(8)
        {
            let hidden = captured[i].params[0];
            let router_out = captured[i].params[1];
            let dense_gs = captured[i].params[2];
            let inter_size = captured[i + 10].params[1];
            let exp_gs = captured[i + 5].params[2];
            let experts = captured[i + 2].params[0];
            let top_k = captured[i + 2].params[1];

            // 1. Router q8 + shared gate/up SwiGLU + shared switch sigmoid.
            out.push(CapturedDispatch {
                kernel_name: k_fused::KERNEL_MOE_ROUTER_SHARED.to_string(),
                pipeline: pipelines
                    .get(&PipelineKey::new(k_fused::KERNEL_MOE_ROUTER_SHARED))?
                    .state,
                buffers: vec![
                    captured[i].buffers[0].clone(),      // x
                    captured[i + 10].buffers[1].clone(), // gate_w
                    captured[i + 10].buffers[2].clone(), // gate_s
                    captured[i + 10].buffers[3].clone(), // gate_b
                    captured[i + 11].buffers[1].clone(), // up_w
                    captured[i + 11].buffers[2].clone(), // up_s
                    captured[i + 11].buffers[3].clone(), // up_b
                    captured[i + 15].buffers[1].clone(), // sw_w
                    captured[i + 15].buffers[2].clone(), // sw_s
                    captured[i + 15].buffers[3].clone(), // sw_b
                    captured[i].buffers[1].clone(),      // rt_w
                    captured[i].buffers[2].clone(),      // rt_s
                    captured[i].buffers[3].clone(),      // rt_b
                    captured[i + 13].buffers[2].clone(), // shared_hidden
                    captured[i + 16].buffers[1].clone(), // gain_out
                    captured[i].buffers[4].clone(),      // rt_logits
                ],
                params: vec![hidden, inter_size, router_out, dense_gs],
                first_param_index: 16,
                shape: DispatchShape {
                    threadgroups: MTLSize {
                        width: 1,
                        height: (inter_size as usize).div_ceil(8)
                            + 1
                            + (router_out as usize).div_ceil(8),
                        depth: 1,
                    },
                    threads_per_threadgroup: MTLSize {
                        width: 64,
                        height: 1,
                        depth: 1,
                    },
                },
            });

            // 2. Router select + routed experts gate/up SwiGLU.
            out.push(CapturedDispatch {
                kernel_name: k_fused::KERNEL_MOE_SELECT_GATE_UP.to_string(),
                pipeline: pipelines
                    .get(&PipelineKey::new(k_fused::KERNEL_MOE_SELECT_GATE_UP))?
                    .state,
                buffers: vec![
                    captured[i].buffers[0].clone(),
                    captured[i].buffers[4].clone(),
                    captured[i + 5].buffers[1].clone(),
                    captured[i + 5].buffers[2].clone(),
                    captured[i + 5].buffers[3].clone(),
                    captured[i + 6].buffers[1].clone(),
                    captured[i + 6].buffers[2].clone(),
                    captured[i + 6].buffers[3].clone(),
                    captured[i + 2].buffers[2].clone(),
                    captured[i + 3].buffers[3].clone(),
                    captured[i + 8].buffers[2].clone(),
                ],
                params: vec![hidden, inter_size, exp_gs, experts, top_k],
                first_param_index: 11,
                shape: DispatchShape {
                    threadgroups: MTLSize {
                        width: 1,
                        height: (inter_size as usize).div_ceil(4),
                        depth: top_k as usize,
                    },
                    threads_per_threadgroup: MTLSize {
                        width: 64,
                        height: 1,
                        depth: 1,
                    },
                },
            });

            // Keep the down/combine/HC tail in its original kernels. The deep
            // fused implementation changes accumulation enough to exceed the
            // IDXc 2e-2 parity budget over a decode sequence.
            out.push(captured[i + 9].clone());
            out.push(captured[i + 14].clone());
            out.push(captured[i + 17].clone());
            out.push(captured[i + 18].clone());

            stats.moe_deep += 1;
            stats.moe_router += 1;
            stats.moe_gate_up += 1;
            stats.moe_shared += 1;
            i += 19;
            continue;
        }

        // 4. MoE router softmax + top-8 + normalize (3 -> 1).
        if config.moe_router
            && i + 3 <= len
            && captured[i].kernel_name == k_gather::KERNEL_ROUTER_SOFTMAX
            && captured[i + 1].kernel_name == k_gather::KERNEL_ROUTER_TOPK
            && buf_eq(&captured[i + 1].buffers[0], &captured[i].buffers[1])
            && captured[i + 1].params.first() == Some(&256)
            && captured[i + 1].params.get(1) == Some(&8)
            && captured[i + 2].kernel_name == k_gather::KERNEL_ROUTER_NORM
            && buf_eq(&captured[i + 2].buffers[0], &captured[i].buffers[1])
        {
            out.push(CapturedDispatch {
                kernel_name: k_fused::KERNEL_ROUTER_SELECT.to_string(),
                pipeline: pipelines.get(&PipelineKey::new(k_fused::KERNEL_ROUTER_SELECT))?.state,
                buffers: vec![
                    captured[i].buffers[0].clone(),     // logits
                    captured[i + 1].buffers[1].clone(), // idx_desc
                    captured[i + 1].buffers[2].clone(), // idx_asc
                    captured[i + 2].buffers[3].clone(), // w_asc
                    captured[i + 2].buffers[4].clone(), // w_desc
                ],
                params: captured[i + 1].params.clone(), // [experts, top_k]
                first_param_index: 5,
                shape: DispatchShape::linear(1, 64),
            });
            stats.moe_router += 1;
            i += 3;
            continue;
        }

        // 5. MoE routed experts: repeat_row + gather gate/up + silu + mul (5 -> 1).
        if config.moe_gate_up
            && i + 5 <= len
            && captured[i].kernel_name == blk_moe::KERNEL_REPEAT_ROW
            && captured[i + 1].kernel_name == k_gather::KERNEL_GATHER_FAST_Q4
            && buf_eq(&captured[i + 1].buffers[0], &captured[i].buffers[1])
            && captured[i + 2].kernel_name == k_gather::KERNEL_GATHER_FAST_Q4
            && buf_eq(&captured[i + 2].buffers[0], &captured[i].buffers[1])
            && buf_eq(&captured[i + 2].buffers[4], &captured[i + 1].buffers[4])
            && captured[i + 3].kernel_name == k_elem::KERNEL_SILU_COMPILED
            && buf_eq(&captured[i + 3].buffers[0], &captured[i + 1].buffers[5])
            && captured[i + 4].kernel_name == k_elem::KERNEL_MUL_RP
            && buf_eq(&captured[i + 4].buffers[0], &captured[i + 3].buffers[1])
            && buf_eq(&captured[i + 4].buffers[1], &captured[i + 2].buffers[5])
        {
            let in_size = captured[i + 1].params[0];
            let out_size = captured[i + 1].params[1];
            let group_size = captured[i + 1].params[2];
            let pairs = captured[i + 1].shape.threadgroups.width;
            out.push(CapturedDispatch {
                kernel_name: k_fused::KERNEL_MOE_GATE_UP_SWIGLU.to_string(),
                pipeline: pipelines.get(&PipelineKey::new(k_fused::KERNEL_MOE_GATE_UP_SWIGLU))?.state,
                buffers: vec![
                    captured[i].buffers[0].clone(),     // x
                    captured[i + 1].buffers[1].clone(), // gate_w
                    captured[i + 1].buffers[2].clone(), // gate_s
                    captured[i + 1].buffers[3].clone(), // gate_b
                    captured[i + 2].buffers[1].clone(), // up_w
                    captured[i + 2].buffers[2].clone(), // up_s
                    captured[i + 2].buffers[3].clone(), // up_b
                    captured[i + 1].buffers[4].clone(), // experts (idx_asc)
                    captured[i + 4].buffers[2].clone(), // hidden_out
                ],
                params: vec![in_size, out_size, group_size],
                first_param_index: 9,
                shape: DispatchShape {
                    threadgroups: MTLSize {
                        width: 1,
                        height: (out_size as usize).div_ceil(4),
                        depth: pairs,
                    },
                    threads_per_threadgroup: MTLSize {
                        width: 64,
                        height: 1,
                        depth: 1,
                    },
                },
            });
            stats.moe_gate_up += 1;
            i += 5;
            continue;
        }

        // 6. MoE shared expert: gate/up + silu + mul + (keep shared_down) + shared_switch + sigmoid (7 -> 2).
        if config.moe_shared
            && i + 7 <= len
            && captured[i].kernel_name == k_qmv::KERNEL_FAST_Q8
            && captured[i + 1].kernel_name == k_qmv::KERNEL_FAST_Q8
            && buf_eq(&captured[i + 1].buffers[0], &captured[i].buffers[0])
            && captured[i + 2].kernel_name == k_elem::KERNEL_SILU_COMPILED
            && buf_eq(&captured[i + 2].buffers[0], &captured[i].buffers[4])
            && captured[i + 3].kernel_name == k_elem::KERNEL_MUL_RP
            && buf_eq(&captured[i + 3].buffers[0], &captured[i + 2].buffers[1])
            && buf_eq(&captured[i + 3].buffers[1], &captured[i + 1].buffers[4])
            && captured[i + 4].kernel_name == k_qmv::KERNEL_FAST_Q8
            && buf_eq(&captured[i + 4].buffers[0], &captured[i + 3].buffers[2])
            && captured[i + 5].kernel_name == k_qmv::KERNEL_SLOW_Q8
            && buf_eq(&captured[i + 5].buffers[0], &captured[i].buffers[0])
            && captured[i + 6].kernel_name == k_elem::KERNEL_SIGMOID_BF16
            && buf_eq(&captured[i + 6].buffers[0], &captured[i + 5].buffers[4])
        {
            let in_size = captured[i].params[0];
            let out_size = captured[i].params[1];
            let group_size = captured[i].params[2];
            out.push(CapturedDispatch {
                kernel_name: k_fused::KERNEL_SHARED_GATE_UP_SWIGLU.to_string(),
                pipeline: pipelines.get(&PipelineKey::new(k_fused::KERNEL_SHARED_GATE_UP_SWIGLU))?.state,
                buffers: vec![
                    captured[i].buffers[0].clone(),     // x
                    captured[i].buffers[1].clone(),     // gate_w
                    captured[i].buffers[2].clone(),     // gate_s
                    captured[i].buffers[3].clone(),     // gate_b
                    captured[i + 1].buffers[1].clone(), // up_w
                    captured[i + 1].buffers[2].clone(), // up_s
                    captured[i + 1].buffers[3].clone(), // up_b
                    captured[i + 5].buffers[1].clone(), // sw_w
                    captured[i + 5].buffers[2].clone(), // sw_s
                    captured[i + 5].buffers[3].clone(), // sw_b
                    captured[i + 3].buffers[2].clone(), // shared_hidden
                    captured[i + 6].buffers[1].clone(), // gain_out
                ],
                params: vec![in_size, out_size, group_size],
                first_param_index: 12,
                shape: DispatchShape {
                    threadgroups: MTLSize {
                        width: 1,
                        height: (out_size as usize).div_ceil(8) + 1,
                        depth: 1,
                    },
                    threads_per_threadgroup: MTLSize {
                        width: 64,
                        height: 1,
                        depth: 1,
                    },
                },
            });
            out.push(captured[i + 4].clone()); // shared_down
            stats.moe_shared += 1;
            i += 7;
            continue;
        }

        // 7. Top head: lm_head q8 + argmax pass 1 + argmax reduce (3 -> 2).
        if config.lm_head_argmax
            && i + 3 <= len
            && captured[i].kernel_name == k_qmv::KERNEL_FAST_Q8
            && captured[i + 1].kernel_name == blk_top::KERNEL_ARGMAX_BLOCK
            && buf_eq(&captured[i + 1].buffers[0], &captured[i].buffers[4])
            && captured[i + 2].kernel_name == blk_top::KERNEL_ARGMAX_REDUCE
            && buf_eq(&captured[i + 2].buffers[0], &captured[i + 1].buffers[1])
        {
            let in_size = captured[i].params[0];
            let vocab = captured[i].params[1] as usize;
            let group_size = captured[i].params[2];
            let chunks = k_fused::lm_head_fused_chunks(vocab);
            ensure!(
                chunks <= 256,
                "k_fused_lm_head_argmax: chunks {chunks} exceeds argmax_reduce limit 256"
            );
            let cand_val = view_binding(&scratch.top_cand_val);
            let cand_idx = view_binding(&scratch.top_cand_idx);
            out.push(CapturedDispatch {
                kernel_name: k_fused::KERNEL_LM_HEAD_ARGMAX.to_string(),
                pipeline: pipelines.get(&PipelineKey::new(k_fused::KERNEL_LM_HEAD_ARGMAX))?.state,
                buffers: vec![
                    captured[i].buffers[0].clone(), // x
                    captured[i].buffers[1].clone(), // w
                    captured[i].buffers[2].clone(), // s
                    captured[i].buffers[3].clone(), // b
                    captured[i].buffers[4].clone(), // logits
                    cand_val.clone(),
                    cand_idx.clone(),
                ],
                params: vec![in_size, vocab as u32, group_size],
                first_param_index: 7,
                shape: DispatchShape::linear(chunks, 128),
            });
            let mut reduce = captured[i + 2].clone();
            reduce.buffers[0] = cand_val;
            reduce.buffers[1] = cand_idx;
            reduce.params = vec![chunks as u32];
            out.push(reduce);
            stats.lm_head_argmax += 1;
            i += 3;
            continue;
        }

        // 8. T-IDX indexer: split_qk + prepare + pool (3 -> 1) em M=1.
        if config.index_prep_pool
            && i + 3 <= len
            && captured[i].kernel_name == k_index::KERNEL_SPLIT_QK
            && captured[i].params.first() == Some(&1)
            && captured[i + 1].kernel_name == k_index::KERNEL_PREPARE
            && buf_eq(&captured[i + 1].buffers[0], &captured[i].buffers[1])
            && captured[i + 1].params.get(2) == Some(&128)
            && captured[i + 1].params.get(3) == Some(&64)
            && (captured[i + 2].kernel_name == k_index::KERNEL_POOL
                || captured[i + 2].kernel_name == k_index::KERNEL_POOL_BF16)
            && buf_eq(&captured[i + 2].buffers[0], &captured[i].buffers[2])
            && captured[i + 2].params.get(2) == Some(&128)
            && captured[i + 2].params.get(3) == Some(&64)
        {
            let n_heads = captured[i].params[1];
            let head_dim = captured[i].params[2];
            let rotary_dim = captured[i + 1].params[3];
            let ratio = captured[i + 2].params[1];
            let rope_theta = captured[i + 1].params[5];
            let eps = captured[i + 1].params[6];
            if captured[i + 2].kernel_name == k_index::KERNEL_POOL_BF16 {
                out.push(CapturedDispatch {
                    kernel_name: k_index::KERNEL_PREP_POOL_MULTI.to_string(),
                    pipeline: pipelines
                        .get(&PipelineKey::new(k_index::KERNEL_PREP_POOL_MULTI))?
                        .state,
                    buffers: vec![
                        captured[i].buffers[0].clone(),     // qk
                        captured[i + 1].buffers[1].clone(), // q_norm_w
                        captured[i + 2].buffers[1].clone(), // k_norm_w
                        captured[i + 1].buffers[2].clone(), // q_out
                        captured[i].buffers[2].clone(),     // raw_keys (RW)
                        captured[i + 2].buffers[2].clone(), // pooled
                        captured[i + 2].buffers[3].clone(), // pooled_bf16
                    ],
                    params: vec![0, 1, n_heads, head_dim, rotary_dim, ratio, rope_theta, eps],
                    first_param_index: 7,
                    shape: DispatchShape::linear(
                        n_heads as usize + 1,
                        k_index::INDEX_SIMD_THREADS,
                    ),
                });
            } else {
                out.push(CapturedDispatch {
                    kernel_name: k_index::KERNEL_PREP_POOL.to_string(),
                    pipeline: pipelines.get(&PipelineKey::new(k_index::KERNEL_PREP_POOL))?.state,
                    buffers: vec![
                        captured[i].buffers[0].clone(),     // qk
                        captured[i + 1].buffers[1].clone(), // q_norm_w
                        captured[i + 2].buffers[1].clone(), // k_norm_w
                        captured[i + 1].buffers[2].clone(), // q_out
                        captured[i].buffers[2].clone(),     // raw_keys (RW)
                        captured[i + 2].buffers[2].clone(), // pooled
                    ],
                    params: vec![0, n_heads, head_dim, rotary_dim, ratio, rope_theta, eps],
                    first_param_index: 6,
                    shape: DispatchShape::linear(
                        n_heads as usize + 1,
                        k_index::INDEX_SIMD_THREADS,
                    ),
                });
            }
            stats.index_prep_pool += 1;
            i += 3;
            continue;
        }

        out.push(captured[i].clone());
        i += 1;
    }

    stats.dispatches_after = out.len();
    Ok((out, stats))
}

/// Complete pre-resolved decode plan for `MetalEngine`.
pub struct DecodePlan {
    rope_cache: Vec<[f32; k_attn::QSA_ROTARY_DIM]>,
    token_views: [BufView; 2],
    rope_views: [BufView; 2],
    ple_slots: Vec<PlePlanSlot>,
    raw_captured_1pass: Vec<CapturedDispatch>,
    two_pass_pairs: Vec<[CapturedDispatch; 2]>,
    fusion_scratch: FusionScratch,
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
        let max_context = if max_context == 0 { MAX_CONTEXT } else { max_context };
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
    ) -> Result<([ScheduledPlan; 2], [ScheduledPlan; 2], ScheduledPlan, ScheduledPlan)> {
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
        let expected_indexer = qsa_layer_count * 7 - fused_index_prep_pool * 2 - fused_qsa_prep_all * 3 + extra_int8;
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
        self.rope_views[slot].as_f32_mut().copy_from_slice(&self.rope_cache[pos0]);
        for ple in &mut self.ple_slots {
            ple.prepare(id, slot)?;
        }
        Ok(())
    }

    /// Replay the pre-resolved plan for `(pos0, slot)` into `rec`.
    pub fn encode_step(&mut self, rec: &mut Recorder<'_>, pos0: usize, slot: usize) -> Result<()> {
        let two_pass =
            !self.two_pass_pairs.is_empty() && pos0 + 1 >= k_attn::SDPA_2PASS_MIN_KEYS;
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
        let two_pass =
            !self.two_pass_pairs.is_empty() && pos0 + 1 >= k_attn::SDPA_2PASS_MIN_KEYS;
        let plan = if two_pass { &mut self.plan_2pass[0] } else { &mut self.plan_1pass[0] };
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
        let two_pass =
            !self.two_pass_pairs.is_empty() && pos0 + 1 >= k_attn::SDPA_2PASS_MIN_KEYS;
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

#[cfg(test)]
mod tests {
    use super::*;
    use backend::{DispatchShape, PipelineKey};
    use super::LONG_CONTEXT;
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
        let packed = unsafe {
            std::slice::from_raw_parts(base.add(binding.1 / 4 + word_offset), words)
        };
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
        let (num, den) = got.iter().zip(want).fold((0.0f64, 0.0f64), |(n, d), (a, b)| {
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
            ("kcache_all", read_binding_bf16_u32(&c[8].buffers[2], 0, LONG_CONTEXT * 256)),
            ("vcache_all", read_binding_bf16_u32(&c[8].buffers[3], 0, LONG_CONTEXT * 256)),
            ("index_qk", read_binding_f32(&c[9].buffers[4], 0, 640)),
            ("index_raw_keys_all", read_binding_f32(&c[10].buffers[2], 0, LONG_CONTEXT * 128)),
            ("index_q", read_binding_f32(&c[11].buffers[2], 0, 512)),
            ("index_pooled_all", read_binding_f32(&c[12].buffers[2], 0, (LONG_CONTEXT / 4) * 128)),
            ("index_pooled_bf16_all", read_binding_bf16_u32(&c[12].buffers[3], 0, (LONG_CONTEXT / 4) * 64)),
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
        let (fused, _) = fuse_captured_dispatches(
            &raw,
            &engine.pipelines,
            qsa_config,
            &scratch,
        )?;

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
            .filter_map(|(i, d)| {
                (d.kernel_name == k_fused::KERNEL_QMV_QUAD_Q8).then_some(i)
            })
            .collect();
        assert_eq!(fused_starts.len(), 10, "expected one fused QMV segment per layer");

        for (layer, (start, qmv_fused)) in starts.into_iter().zip(fused_starts).enumerate() {
            let _ = engine.prefill(&prompt[..pos0])?;
            engine
                .plan
                .as_mut()
                .context("decode plan missing")?
                .prepare_inputs(prompt[pos0], pos0, 0)?;
            assert_eq!(fused[qmv_fused + 1].kernel_name, k_fused::KERNEL_QSA_PREP_ALL);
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
                let diffs = got.iter().zip(expected).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                println!("IDXh QSA trace layer={layer} tensor={name} rel_l2={l2:.3e} bit_diffs={diffs}");
                if diffs > 0 && first_bad.is_none() {
                    let index = got.iter().zip(expected).position(|(a, b)| a.to_bits() != b.to_bits());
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
        let (mut fused, _) = fuse_captured_dispatches(
            &raw,
            &engine.pipelines,
            qmv_hc_config,
            &scratch,
        )?;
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
            .filter_map(|(i, d)| {
                (d.kernel_name == k_fused::KERNEL_QMV_Q8_HC_WRITE).then_some(i)
            })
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
                qmv.params[0],
                qmv.params[1],
                qmv.params[2],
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
                    oracle += (scales[idx] as f64) * accum[group]
                        + sums[group] * (biases[idx] as f64);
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
}

/// IDXj diagnostic: group kernel profiles by `(name, params)` instead of name.
pub fn profile_by_shape() -> bool {
    crate::config::profile_by_shape()
}

/// IDXj diagnostic: critical-path contribution per kernel group.
///
/// Replays the whole concurrent `plan` (median of `reps`), then once per
/// group (kernel name, or `(name, params)` with `LLMH_PROFILE_BY_SHAPE=1`)
/// with that group's dispatches removed (a removed dispatch's barrier moves to
/// the next kept one). Returns `(full_us, [(group, count, full - without)])`
/// sorted descending. Buffer contents are stale for the ablated runs, so only
/// the timing is meaningful.
pub fn ablation_profile(
    ctx: &MetalContext,
    pipelines: &PipelineCache,
    plan: &ScheduledPlan,
    reps: usize,
) -> Result<(f64, Vec<(String, usize, f64)>)> {
    let reps = reps.max(3);
    let gap_us: u64 = std::env::var("LLMH_IDXJ_GAP_US")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let once = |subset: &[ResolvedDispatch]| -> Result<f64> {
        if gap_us > 0 {
            std::thread::sleep(std::time::Duration::from_micros(gap_us));
        }
        let mut rec = Recorder::new_concurrent(ctx, pipelines);
        rec.begin_step()?;
        rec.replay_resolved(subset)?;
        rec.commit_and_wait()?;
        Ok(rec.gpu_seconds().unwrap_or(0.0) * 1e6)
    };
    let med = |v: &mut Vec<f64>| -> f64 {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    // Full and ablated replays alternate so clock/thermal drift cancels.
    let run_pair = |subset: &[ResolvedDispatch]| -> Result<(f64, f64)> {
        once(&plan.dispatches)?;
        let (mut f, mut a) = (Vec::with_capacity(reps), Vec::with_capacity(reps));
        for _ in 0..reps {
            f.push(once(&plan.dispatches)?);
            a.push(once(subset)?);
        }
        Ok((med(&mut f), med(&mut a)))
    };
    let (full, _) = run_pair(&plan.dispatches)?;
    if crate::config::profile_only_full() {
        return Ok((full, Vec::new()));
    }
    let mut grouped: HashMap<String, Vec<usize>> = HashMap::new();
    for (idx, name) in plan.kernel_names.iter().enumerate() {
        let key = if profile_by_shape() {
            format!("{name}{:?}", plan.dispatches[idx].params)
        } else {
            name.clone()
        };
        grouped.entry(key).or_default().push(idx);
    }
    let mut out = Vec::with_capacity(grouped.len());
    for (name, indices) in grouped {
        let removed: std::collections::HashSet<usize> = indices.iter().copied().collect();
        let mut subset = Vec::with_capacity(plan.dispatches.len());
        let mut pending_barrier = false;
        for (i, d) in plan.dispatches.iter().enumerate() {
            if removed.contains(&i) {
                pending_barrier |= d.barrier_before;
                continue;
            }
            let mut d = d.clone();
            d.barrier_before |= pending_barrier;
            pending_barrier = false;
            subset.push(d);
        }
        let (f, without) = run_pair(&subset)?;
        out.push((name, indices.len(), f - without));
    }
    out.sort_by(|a, b| b.2.total_cmp(&a.2));
    Ok((full, out))
}
