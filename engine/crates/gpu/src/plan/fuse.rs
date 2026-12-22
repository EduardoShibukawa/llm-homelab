//! Graph rewrites: fuse a captured unfused decode dispatch stream into its
//! fused-kernel equivalents according to a [`FusionConfig`].
//!
//! Slice R5 (movimento mecânico) de `plan.rs`: `FusionScratch`, `FusionStats`
//! e `fuse_captured_dispatches`.

use anyhow::{Result, ensure};
use backend::recorder::CapturedDispatch;
use backend::{DispatchShape, PipelineCache, PipelineKey};
use objc2::Message;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLSize};

use crate::arena::BufView;
use crate::k_fused::{self, FusionConfig};
use crate::{
    blk_gdn, blk_hc, blk_moe, blk_top, k_attn, k_dense, k_elem, k_gather, k_gdn, k_index, k_qmv,
};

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

pub(super) fn buf_eq(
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
                pipeline: pipelines
                    .get(&PipelineKey::new(k_fused::KERNEL_QMV_QUAD_Q4))?
                    .state,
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
                pipeline: pipelines
                    .get(&PipelineKey::new(k_fused::KERNEL_QMV_QUAD_Q8))?
                    .state,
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
                pipeline: pipelines
                    .get(&PipelineKey::new(k_fused::KERNEL_QSA_PREP_ALL))?
                    .state,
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
                pipeline: pipelines
                    .get(&PipelineKey::new(k_fused::KERNEL_GDN_PRE))?
                    .state,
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
                pipeline: pipelines
                    .get(&PipelineKey::new(k_fused::KERNEL_GDN_REC_NORM_GATE))?
                    .state,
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
                pipeline: pipelines
                    .get(&PipelineKey::new(k_fused::KERNEL_GDN_NORM_GATE))?
                    .state,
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
                pipeline: pipelines
                    .get(&PipelineKey::new(k_fused::KERNEL_QMV_Q8_HC_WRITE))?
                    .state,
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
                pipeline: pipelines
                    .get(&PipelineKey::new(k_fused::KERNEL_ROUTER_SELECT))?
                    .state,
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
                pipeline: pipelines
                    .get(&PipelineKey::new(k_fused::KERNEL_MOE_GATE_UP_SWIGLU))?
                    .state,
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
                pipeline: pipelines
                    .get(&PipelineKey::new(k_fused::KERNEL_SHARED_GATE_UP_SWIGLU))?
                    .state,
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
                pipeline: pipelines
                    .get(&PipelineKey::new(k_fused::KERNEL_LM_HEAD_ARGMAX))?
                    .state,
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
                    shape: DispatchShape::linear(n_heads as usize + 1, k_index::INDEX_SIMD_THREADS),
                });
            } else {
                out.push(CapturedDispatch {
                    kernel_name: k_index::KERNEL_PREP_POOL.to_string(),
                    pipeline: pipelines
                        .get(&PipelineKey::new(k_index::KERNEL_PREP_POOL))?
                        .state,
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
                    shape: DispatchShape::linear(n_heads as usize + 1, k_index::INDEX_SIMD_THREADS),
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
