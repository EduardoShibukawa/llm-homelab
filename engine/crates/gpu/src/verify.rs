//! V14 — Speculative verification of width `r ∈ {2, 3, 4}` and exact hybrid-state
//! rollback (`verify` + `commit(n_accept)`).
//!
//! Design:
//! - Wide quantized projections (`k_verify_qmv_wide_q{4,8}_m{2,3,4}`), wide dense
//!   projections (`k_verify_dense_gemv_bn1_m{2,3,4}`), fused multi-row HC read
//!   (`k_verify_hc_read_{down,up}_m{2,3,4}`), fused multi-row GDN pre/recurrence/norm
//!   with per-row checkpoints (`k_verify_gdn_{pre_ckpt,recurrence_ckpt,norm_gate}`),
//!   fused multi-row MoE router/routed/shared/combine (`k_verify_router_select`,
//!   `k_verify_moe_{gate_up_swiglu,down,combine}`, `k_verify_shared_gate_up_swiglu_m{2,3,4}`),
//!   and PLE conv checkpoints (`k_verify_ple_conv1d_ckpt`).
//! - Every wide/multi-row kernel reads weights once across all `r` rows while
//!   preserving the exact floating-point reduction order of the validated M=1
//!   decode path (`#pragma METAL fp contract(off)` + exact explicit FMA on
//!   integer*bf16 products).
//! - Pre-resolved concurrent DAG plans (`ScheduledPlan`) for `r = 2, 3, 4` in
//!   both 1-pass (`pos0 + r < 1024`) and 2-pass (`pos0 + r >= 1024`) SDPA regimes,
//!   compiled lazily on first `verify()` so `MetalEngine::open` startup/RSS and
//!   AR decode paths are completely untouched.
//! - Per-row checkpoints cover `n_accept ∈ {0, 1, ..., r-1}` directly: slot 0
//!   captures the pre-verify state, slot `k` (`1 <= k < r`) captures the state
//!   immediately after row `k - 1`, and `n_accept == r` is a zero-copy no-op
//!   because the live state is already at row `r - 1`.
//! - Rollback on `commit(n_accept < r)` restores all 30 GDN layers on the GPU in
//!   one concurrent command buffer (`k_verify_gdn_restore`), restores PLE conv
//!   state and n-gram history, truncates all 10 QSA KV caches in O(1), and
//!   optionally truncates an MTP head's KV cache.

use std::collections::HashSet;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use backend::recorder::CapturedDispatch;
use backend::{DispatchShape, MetalContext, PipelineCache, PipelineKey, Recorder, RecorderStats};
use model::gdn::{GDN_CONV_DIM, GDN_HEAD_DIM, GDN_HIDDEN, GDN_KEY_DIM, GDN_VALUE_DIM, GDN_VALUE_HEADS};
use model::model40::NUM_LAYERS;
use model::moe_block::{HIDDEN as MOE_HIDDEN, INTERMEDIATE as MOE_INTERMEDIATE, MOE_GROUP_SIZE, NUM_EXPERTS, TOP_K};
use model::ple::{PLE_CONTEXT_LEN, PLE_CONV_STATE_LEN, PLE_EMBED_DIM, PLE_FLAT, PLE_HIDDEN, PLE_STREAMS};
use model::qsa::{HEAD_DIM as QSA_HEAD_DIM, NUM_HEADS as QSA_HEADS, NUM_KV_HEADS as QSA_KV_HEADS};
use objc2::rc::autoreleasepool;
use objc2_metal::MTLSize;

use crate::arena::{Arena, BufView, ElementType};
use crate::blk_gdn::{GDN_CHECKPOINT_LEN, GDN_RMS_EPS, GdnStateGpu};
use crate::blk_hc::{HC_EPS, HC_STREAMS};
use crate::blk_ple::{self, PleBlock};
use crate::blk_qsa::BlkQsa;
use crate::blk_top::{ArgmaxScratch, LM_HEAD_BASE, LM_HEAD_GROUP_SIZE, MIXER_BASE};
use crate::k_attn::{self, QSA_Q_STREAM, QSA_ROTARY_DIM, TwoPassScratch, sub_f32};
use crate::k_elem::{self, RMS_NORM_EPS};
use crate::k_gather::GatherMat;
use crate::k_gdn;
use crate::k_qmv::Qmat;
use crate::metal_engine::host_prof;
use crate::metal_engine::plan::{self, ScheduledPlan};
use crate::pack::{GpuPack, GpuTensor};

pub const MIN_VERIFY_ROWS: usize = 2;
pub const MAX_VERIFY_ROWS: usize = 4;

// Kernel names registered in `plan::kernel_rw_mask`.
pub const KERNEL_QMV_WIDE_Q4_M2: &str = "k_verify_qmv_wide_q4_m2";
pub const KERNEL_QMV_WIDE_Q4_M3: &str = "k_verify_qmv_wide_q4_m3";
pub const KERNEL_QMV_WIDE_Q4_M4: &str = "k_verify_qmv_wide_q4_m4";
pub const KERNEL_QMV_WIDE_Q8_M2: &str = "k_verify_qmv_wide_q8_m2";
pub const KERNEL_QMV_WIDE_Q8_M3: &str = "k_verify_qmv_wide_q8_m3";
pub const KERNEL_QMV_WIDE_Q8_M4: &str = "k_verify_qmv_wide_q8_m4";
pub const KERNEL_QMV_WIDE_Q4_M2_R8: &str = "k_verify_qmv_wide_q4_m2_r8";
pub const KERNEL_QMV_WIDE_Q4_M3_R8: &str = "k_verify_qmv_wide_q4_m3_r8";
pub const KERNEL_QMV_WIDE_Q4_M4_R8: &str = "k_verify_qmv_wide_q4_m4_r8";
pub const KERNEL_QMV_WIDE_Q8_M2_R8: &str = "k_verify_qmv_wide_q8_m2_r8";
pub const KERNEL_QMV_WIDE_Q8_M3_R8: &str = "k_verify_qmv_wide_q8_m3_r8";
pub const KERNEL_QMV_WIDE_Q8_M4_R8: &str = "k_verify_qmv_wide_q8_m4_r8";
pub const KERNEL_QMV_WIDE_Q4_M2_R2: &str = "k_verify_qmv_wide_q4_m2_r2";
pub const KERNEL_QMV_WIDE_Q4_M3_R2: &str = "k_verify_qmv_wide_q4_m3_r2";
pub const KERNEL_QMV_WIDE_Q4_M4_R2: &str = "k_verify_qmv_wide_q4_m4_r2";
pub const KERNEL_QMV_WIDE_Q8_M2_R2: &str = "k_verify_qmv_wide_q8_m2_r2";
pub const KERNEL_QMV_WIDE_Q8_M3_R2: &str = "k_verify_qmv_wide_q8_m3_r2";
pub const KERNEL_QMV_WIDE_Q8_M4_R2: &str = "k_verify_qmv_wide_q8_m4_r2";
pub const KERNEL_QMV_WIDE_Q4_M2_R1: &str = "k_verify_qmv_wide_q4_m2_r1";
pub const KERNEL_QMV_WIDE_Q4_M3_R1: &str = "k_verify_qmv_wide_q4_m3_r1";
pub const KERNEL_QMV_WIDE_Q4_M4_R1: &str = "k_verify_qmv_wide_q4_m4_r1";
pub const KERNEL_QMV_WIDE_Q8_M2_R1: &str = "k_verify_qmv_wide_q8_m2_r1";
pub const KERNEL_QMV_WIDE_Q8_M3_R1: &str = "k_verify_qmv_wide_q8_m3_r1";
pub const KERNEL_QMV_WIDE_Q8_M4_R1: &str = "k_verify_qmv_wide_q8_m4_r1";
pub const KERNEL_DENSE_GEMV_BN1_M2: &str = "k_verify_dense_gemv_bn1_m2";
pub const KERNEL_DENSE_GEMV_BN1_M3: &str = "k_verify_dense_gemv_bn1_m3";
pub const KERNEL_DENSE_GEMV_BN1_M4: &str = "k_verify_dense_gemv_bn1_m4";
pub const KERNEL_HC_READ_DOWN_M2: &str = "k_verify_hc_read_down_m2";
pub const KERNEL_HC_READ_DOWN_M3: &str = "k_verify_hc_read_down_m3";
pub const KERNEL_HC_READ_DOWN_M4: &str = "k_verify_hc_read_down_m4";
pub const KERNEL_HC_READ_UP_M2: &str = "k_verify_hc_read_up_m2";
pub const KERNEL_HC_READ_UP_M3: &str = "k_verify_hc_read_up_m3";
pub const KERNEL_HC_READ_UP_M4: &str = "k_verify_hc_read_up_m4";
pub const KERNEL_GDN_PRE_CKPT: &str = "k_verify_gdn_pre_ckpt";
pub const KERNEL_GDN_RECURRENCE_CKPT: &str = "k_verify_gdn_recurrence_ckpt";
pub const KERNEL_GDN_NORM_GATE: &str = "k_verify_gdn_norm_gate";
pub const KERNEL_GDN_RESTORE: &str = "k_verify_gdn_restore";
pub const KERNEL_PLE_CONV1D_CKPT: &str = "k_verify_ple_conv1d_ckpt";
pub const KERNEL_ROUTER_SELECT: &str = "k_verify_router_select";
pub const KERNEL_MOE_GATE_UP_SWIGLU: &str = "k_verify_moe_gate_up_swiglu";
pub const KERNEL_MOE_DOWN: &str = "k_verify_moe_down";
pub const KERNEL_SHARED_GATE_UP_M2: &str = "k_verify_shared_gate_up_swiglu_m2";
pub const KERNEL_SHARED_GATE_UP_M3: &str = "k_verify_shared_gate_up_swiglu_m3";
pub const KERNEL_SHARED_GATE_UP_M4: &str = "k_verify_shared_gate_up_swiglu_m4";
pub const KERNEL_MOE_COMBINE: &str = "k_verify_moe_combine";

/// Wide QMV kernels compiled FIRST in `combined_kernel_source` with Metal's
/// default FP mode (no `fp contract(off)`), mirroring `k_qmv.metal` at the top
/// of `MetalEngine::kernel_source()`.
pub const WIDE_QMV_KERNEL_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

constant constexpr uint V14_QMV_SIMD = 32;

inline float v14_qmv_qdot_q8(
    uint w0,
    uint w1,
    const thread float* x_arr,
    float scale,
    float bias,
    float sum) {
    const uint wl[2] = { w0, w1 };
    float accum = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        const uint word = wl[i >> 2];
        const uint q = (word >> (8u * (i & 3u))) & 0xFFu;
        accum += x_arr[i] * float(q);
    }
    return fma(scale, accum, sum * bias);
}

inline float v14_qmv_round_bf16(float value) {
    return float(bfloat(value));
}

inline float v14_qmv_round_bf16_barrier(float value) {
    const uint bits = as_type<uint>(value);
    const uint lsb = (bits >> 16) & 1u;
    return as_type<float>(((bits + 0x7FFFu + lsb) >> 16) << 16);
}

inline float v14_qmv_bf16_at(device const uint32_t* packed, size_t index) {
    const uint word = packed[index >> 1];
    return (index & 1u) != 0u ? as_type<float>(word & 0xFFFF0000u)
                              : as_type<float>(word << 16u);
}

template <uint VECS, uint ROWS_PER_SG>
METAL_FUNC void v14_qmv_wide_q4_impl(
    device const float*    x,
    device const uint32_t* w,
    device const uint32_t* scales,
    device const uint32_t* biases,
    device float*          y,
    uint in_vec_size,
    uint out_vec_size,
    uint group_size,
    uint3 tid,
    uint sg,
    uint sl) {
    constexpr uint VPT = 16;
    constexpr uint BLOCK = VPT * V14_QMV_SIMD;     // 512
    constexpr uint BLOCK_WORDS = BLOCK / 8u;       // 64
    // IDXj: ROWS_PER_SG in {1, 2, 4, 8} only changes which output rows a
    // simdgroup owns; each row's reduction order is unchanged (bit-exact).
    constexpr uint ROWS_PER_TG = 2u * ROWS_PER_SG;

    const uint out_row = tid.y * ROWS_PER_TG + sg * ROWS_PER_SG;
    if (out_row >= out_vec_size) return;

    const uint words_per_row = in_vec_size / 8u;
    const uint groups_per_row = in_vec_size / group_size;
    const uint groups_per_block = BLOCK / group_size;
    const uint scale_step = group_size / VPT;
    const uint lane_group = sl / scale_step;

    device const uint32_t* wl = w + size_t(out_row) * words_per_row + size_t(sl) * 2u;
    size_t sb_base = size_t(out_row) * groups_per_row + lane_group;

    float result[ROWS_PER_SG][VECS];
    #pragma unroll
    for (uint r = 0u; r < ROWS_PER_SG; ++r) {
        #pragma unroll
        for (uint v = 0u; v < VECS; ++v) result[r][v] = 0.0f;
    }

    for (uint k = 0u; k < in_vec_size; k += BLOCK) {
        bfloat4 x_bf[VECS][4];
        float x_sum[VECS];
        #pragma unroll
        for (uint v = 0u; v < VECS; ++v) {
            device const float4* xv4 = reinterpret_cast<device const float4*>(
                x + size_t(v) * in_vec_size + k + sl * VPT);
            float sum = 0.0f;
            #pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                const float4 f = xv4[q];
                const float a0 = v14_qmv_round_bf16(f.x);
                const float a1 = v14_qmv_round_bf16(f.y);
                const float a2 = v14_qmv_round_bf16(f.z);
                const float a3 = v14_qmv_round_bf16(f.w);
                const float partial = v14_qmv_round_bf16_barrier(v14_qmv_round_bf16_barrier(v14_qmv_round_bf16_barrier(
                    a0 + a1) + a2) + a3);
                sum += partial;
                x_bf[v][q] = bfloat4(
                    bfloat(a0),
                    bfloat(a1 / 16.0f),
                    bfloat(a2 / 256.0f),
                    bfloat(a3 / 4096.0f));
            }
            x_sum[v] = sum;
        }

        #pragma unroll
        for (uint r = 0u; r < ROWS_PER_SG; ++r) {
            const uint row_n = out_row + r;
            if (row_n < out_vec_size) {
                const uint2 wp = *reinterpret_cast<const device uint2*>(wl + size_t(r) * words_per_row);
                const size_t sb_idx = sb_base + size_t(r) * groups_per_row;
                const float sc = v14_qmv_bf16_at(scales, sb_idx);
                const float bi = v14_qmv_bf16_at(biases, sb_idx);
                const uint h[4] = {
                    wp.x & 0xFFFFu,
                    wp.x >> 16u,
                    wp.y & 0xFFFFu,
                    wp.y >> 16u,
                };
                #pragma unroll
                for (uint v = 0u; v < VECS; ++v) {
                    float accum = 0.0f;
                    #pragma unroll
                    for (uint g = 0u; g < 4u; ++g) {
                        const bfloat4 xv = x_bf[v][g];
                        const uint packed = h[g];
                        const float p = float(xv.x) * float(packed & 0x000Fu)
                                      + float(xv.y) * float(packed & 0x00F0u)
                                      + float(xv.z) * float(packed & 0x0F00u)
                                      + float(xv.w) * float(packed & 0xF000u);
                        accum += p;
                    }
                    result[r][v] += fma(sc, accum, x_sum[v] * bi);
                }
            }
        }
        wl += BLOCK_WORDS;
        sb_base += groups_per_block;
    }

    #pragma unroll
    for (uint r = 0u; r < ROWS_PER_SG; ++r) {
        const uint row_n = out_row + r;
        if (row_n < out_vec_size) {
            #pragma unroll
            for (uint v = 0u; v < VECS; ++v) {
                const float total = simd_sum(result[r][v]);
                if (sl == 0u) {
                    y[size_t(v) * out_vec_size + row_n] = v14_qmv_round_bf16_barrier(total);
                }
            }
        }
    }
}

template <uint VECS, uint ROWS_PER_SG>
METAL_FUNC void v14_qmv_wide_q8_impl(
    device const float*    x,
    device const uint32_t* w,
    device const uint32_t* scales,
    device const uint32_t* biases,
    device float*          y,
    uint in_vec_size,
    uint out_vec_size,
    uint group_size,
    uint3 tid,
    uint sg,
    uint sl) {
    constexpr uint VPT = 8;
    constexpr uint BLOCK = VPT * V14_QMV_SIMD;     // 256
    constexpr uint BLOCK_WORDS = BLOCK / 4u;       // 64
    // IDXj: ROWS_PER_SG in {1, 2, 4, 8} only changes which output rows a
    // simdgroup owns; each row's reduction order is unchanged (bit-exact).
    constexpr uint ROWS_PER_TG = 2u * ROWS_PER_SG;

    const uint out_row = tid.y * ROWS_PER_TG + sg * ROWS_PER_SG;
    if (out_row >= out_vec_size) return;

    const uint words_per_row = in_vec_size / 4u;
    const uint groups_per_row = in_vec_size / group_size;
    const uint groups_per_block = BLOCK / group_size;
    const uint scale_step = group_size / VPT;
    const uint lane_group = sl / scale_step;

    device const uint32_t* wl = w + size_t(out_row) * words_per_row + size_t(sl) * 2u;
    size_t sb_base = size_t(out_row) * groups_per_row + lane_group;

    float result[ROWS_PER_SG][VECS];
    #pragma unroll
    for (uint r = 0u; r < ROWS_PER_SG; ++r) {
        #pragma unroll
        for (uint v = 0u; v < VECS; ++v) result[r][v] = 0.0f;
    }

    for (uint k = 0u; k < in_vec_size; k += BLOCK) {
        bfloat4 x_bf[VECS][2];
        float x_sum[VECS];
        #pragma unroll
        for (uint v = 0u; v < VECS; ++v) {
            device const float4* xv4 = reinterpret_cast<device const float4*>(
                x + size_t(v) * in_vec_size + k + sl * VPT);
            const float4 f0 = xv4[0];
            const float4 f1 = xv4[1];
            const float x0 = v14_qmv_round_bf16(f0.x);
            const float x1 = v14_qmv_round_bf16(f0.y);
            const float x2 = v14_qmv_round_bf16(f0.z);
            const float x3 = v14_qmv_round_bf16(f0.w);
            const float x4 = v14_qmv_round_bf16(f1.x);
            const float x5 = v14_qmv_round_bf16(f1.y);
            const float x6 = v14_qmv_round_bf16(f1.z);
            const float x7 = v14_qmv_round_bf16(f1.w);
            float sum = 0.0f;
            sum += x0; sum += x1; sum += x2; sum += x3;
            sum += x4; sum += x5; sum += x6; sum += x7;
            x_sum[v] = sum;
            x_bf[v][0] = bfloat4(bfloat(x0), bfloat(x1), bfloat(x2), bfloat(x3));
            x_bf[v][1] = bfloat4(bfloat(x4), bfloat(x5), bfloat(x6), bfloat(x7));
        }

        #pragma unroll
        for (uint r = 0u; r < ROWS_PER_SG; ++r) {
            const uint row_n = out_row + r;
            if (row_n < out_vec_size) {
                const uint2 wp = *reinterpret_cast<const device uint2*>(wl + size_t(r) * words_per_row);
                const size_t sb_idx = sb_base + size_t(r) * groups_per_row;
                const float sc = v14_qmv_bf16_at(scales, sb_idx);
                const float bi = v14_qmv_bf16_at(biases, sb_idx);
                #pragma unroll
                for (uint v = 0u; v < VECS; ++v) {
                    const bfloat4 b0 = x_bf[v][0];
                    const bfloat4 b1 = x_bf[v][1];
                    const float x_arr[8] = {
                        float(b0.x), float(b0.y), float(b0.z), float(b0.w),
                        float(b1.x), float(b1.y), float(b1.z), float(b1.w),
                    };
                    result[r][v] += v14_qmv_qdot_q8(wp.x, wp.y, x_arr, sc, bi, x_sum[v]);
                }
            }
        }
        wl += BLOCK_WORDS;
        sb_base += groups_per_block;
    }

    #pragma unroll
    for (uint r = 0u; r < ROWS_PER_SG; ++r) {
        const uint row_n = out_row + r;
        if (row_n < out_vec_size) {
            #pragma unroll
            for (uint v = 0u; v < VECS; ++v) {
                const float total = simd_sum(result[r][v]);
                if (sl == 0u) {
                    y[size_t(v) * out_vec_size + row_n] = v14_qmv_round_bf16_barrier(total);
                }
            }
        }
    }
}

#define V14_QMV_KERNEL_RPS(M, RPS, SUFFIX) \
kernel void k_verify_qmv_wide_q4_m##M##SUFFIX( \
    device const float* x [[buffer(0)]], \
    device const uint32_t* w [[buffer(1)]], \
    device const uint32_t* scales [[buffer(2)]], \
    device const uint32_t* biases [[buffer(3)]], \
    device float* y [[buffer(4)]], \
    constant uint32_t& in_vec_size [[buffer(5)]], \
    constant uint32_t& out_vec_size [[buffer(6)]], \
    constant uint32_t& group_size [[buffer(7)]], \
    uint3 tid [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint sl [[thread_index_in_simdgroup]]) { \
    v14_qmv_wide_q4_impl<M, RPS>(x, w, scales, biases, y, in_vec_size, out_vec_size, group_size, tid, sg, sl); \
} \
kernel void k_verify_qmv_wide_q8_m##M##SUFFIX( \
    device const float* x [[buffer(0)]], \
    device const uint32_t* w [[buffer(1)]], \
    device const uint32_t* scales [[buffer(2)]], \
    device const uint32_t* biases [[buffer(3)]], \
    device float* y [[buffer(4)]], \
    constant uint32_t& in_vec_size [[buffer(5)]], \
    constant uint32_t& out_vec_size [[buffer(6)]], \
    constant uint32_t& group_size [[buffer(7)]], \
    uint3 tid [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint sl [[thread_index_in_simdgroup]]) { \
    v14_qmv_wide_q8_impl<M, RPS>(x, w, scales, biases, y, in_vec_size, out_vec_size, group_size, tid, sg, sl); \
}

#define V14_QMV_KERNELS(M) \
V14_QMV_KERNEL_RPS(M, 8, _r8) \
V14_QMV_KERNEL_RPS(M, 4, ) \
V14_QMV_KERNEL_RPS(M, 2, _r2) \
V14_QMV_KERNEL_RPS(M, 1, _r1)

V14_QMV_KERNELS(2)
V14_QMV_KERNELS(3)
V14_QMV_KERNELS(4)
#undef V14_QMV_KERNELS
#undef V14_QMV_KERNEL_RPS
"#;

pub const KERNEL_SOURCE: &str = r#"
// V14 — Speculative verify kernels (width r in {2,3,4}) and GDN/PLE checkpoints.
// Zero atomics. All helpers prefixed with `v14_`. Exact M=1 FP reduction order.

#include <metal_stdlib>
using namespace metal;

#pragma METAL fp contract(off)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)

constant constexpr uint V14_SIMD = 32;
constant constexpr uint V14_HC_STREAMS = 4;
constant constexpr uint V14_HC_HIDDEN = 2048;
constant constexpr uint V14_HC_FLAT = V14_HC_STREAMS * V14_HC_HIDDEN; // 8192
constant constexpr uint V14_HC_LOWRANK = 256;

constant constexpr uint V14_GDN_KEY_HEADS = 16;
constant constexpr uint V14_GDN_VALUE_HEADS = 32;
constant constexpr uint V14_GDN_HEAD_DIM = 128;
constant constexpr uint V14_GDN_KEY_DIM = V14_GDN_KEY_HEADS * V14_GDN_HEAD_DIM;     // 2048
constant constexpr uint V14_GDN_VALUE_DIM = V14_GDN_VALUE_HEADS * V14_GDN_HEAD_DIM; // 4096
constant constexpr uint V14_GDN_CONV_DIM = 2 * V14_GDN_KEY_DIM + V14_GDN_VALUE_DIM; // 8192
constant constexpr uint V14_GDN_CONV_KERNEL = 4;
constant constexpr uint V14_GDN_CONV_STATE_LEN = (V14_GDN_CONV_KERNEL - 1u) * V14_GDN_CONV_DIM;

constant constexpr uint V14_PLE_FLAT = 8192;
constant constexpr uint V14_PLE_CONV_KERNEL = 4;
constant constexpr uint V14_PLE_CONV_DILATION = 3;
constant constexpr uint V14_PLE_CONV_STATE_LEN = (V14_PLE_CONV_KERNEL - 1u) * V14_PLE_CONV_DILATION;

inline float v14_round_bf16(float value) {
    return float(bfloat(value));
}

inline float v14_bf16_u16(ushort bits) {
    return as_type<float>(uint(bits) << 16u);
}

inline float v14_bf16_at(device const uint32_t* packed, size_t index) {
    const uint word = packed[index >> 1];
    return (index & 1u) != 0u ? as_type<float>(word & 0xFFFF0000u)
                              : as_type<float>(word << 16u);
}

inline uint v14_word_half(const device uint32_t* wl, uint g) {
    const uint word = wl[g >> 1];
    return (g & 1u) != 0u ? (word >> 16u) : (word & 0xFFFFu);
}

inline float v14_simd_sum_desc(float value) {
    value += simd_shuffle_down(value, 16);
    value += simd_shuffle_down(value, 8);
    value += simd_shuffle_down(value, 4);
    value += simd_shuffle_down(value, 2);
    value += simd_shuffle_down(value, 1);
    return value;
}

inline float v14_sigmoid_bf16_fast(float value) {
    const float exponential = v14_round_bf16(exp(abs(value)));
    const float denominator = v14_round_bf16(1.0f + exponential);
    const float reciprocal = v14_round_bf16(1.0f / denominator);
    if (value < 0.0f) return reciprocal;
    return v14_round_bf16(1.0f - reciprocal);
}

inline float v14_sigmoid_compiled_fast(float value) {
    if (value == -6.84375f) return as_type<float>(0x3A8C0000u);
    return v14_sigmoid_bf16_fast(value);
}

inline float v14_silu_compiled_fast(float value) {
    return v14_round_bf16(value * v14_sigmoid_compiled_fast(value));
}

inline float v14_sigmoid_bf16_precise(float value) {
    const float exponential = v14_round_bf16(precise::exp(abs(value)));
    const float denominator = v14_round_bf16(1.0f + exponential);
    const float reciprocal = v14_round_bf16(1.0f / denominator);
    if (value < 0.0f) return reciprocal;
    return v14_round_bf16(1.0f - reciprocal);
}

inline float v14_sigmoid_compiled_precise(float value) {
    if (value == -6.84375f) return as_type<float>(0x3A8C0000u);
    return v14_sigmoid_bf16_precise(value);
}

// -------------------------------------------- 1. Wide Dense GEMV BN=1 (PLE)

template <uint VECS>
METAL_FUNC void v14_dense_gemv_bn1_impl(
    device const ushort* w,
    device const float*  x,
    device float*        y,
    uint K,
    uint N,
    uint rows_per_tg,
    uint tgid,
    uint sgid,
    uint lane) {
    const uint row = tgid * rows_per_tg + sgid;
    if (row >= N) return;
    device const ushort* wrow = w + size_t(row) * K;
    float res[VECS];
    #pragma unroll
    for (uint v = 0u; v < VECS; ++v) res[v] = 0.0f;

    for (uint start = lane * 4u; start < K; start += 128u) {
        const ushort4 wv = *reinterpret_cast<device const ushort4*>(wrow + start);
        const float w0 = v14_bf16_u16(wv.x);
        const float w1 = v14_bf16_u16(wv.y);
        const float w2 = v14_bf16_u16(wv.z);
        const float w3 = v14_bf16_u16(wv.w);
        #pragma unroll
        for (uint v = 0u; v < VECS; ++v) {
            const float4 xv = *reinterpret_cast<device const float4*>(x + size_t(v) * K + start);
            res[v] = fma(w0, xv.x, res[v]);
            res[v] = fma(w1, xv.y, res[v]);
            res[v] = fma(w2, xv.z, res[v]);
            res[v] = fma(w3, xv.w, res[v]);
        }
    }
    #pragma unroll
    for (uint v = 0u; v < VECS; ++v) {
        const float total = v14_simd_sum_desc(res[v]);
        if (lane == 0u) {
            y[size_t(v) * N + row] = v14_round_bf16(total);
        }
    }
}

#define V14_DENSE_KERNEL(M) \
kernel void k_verify_dense_gemv_bn1_m##M( \
    device const ushort* w [[buffer(0)]], \
    device const float*  x [[buffer(1)]], \
    device float*        y [[buffer(2)]], \
    constant uint32_t&   K [[buffer(3)]], \
    constant uint32_t&   N [[buffer(4)]], \
    constant uint32_t&   rows_per_tg [[buffer(5)]], \
    uint tgid [[threadgroup_position_in_grid]], \
    uint sgid [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    v14_dense_gemv_bn1_impl<M>(w, x, y, K, N, rows_per_tg, tgid, sgid, lane); \
}

V14_DENSE_KERNEL(2)
V14_DENSE_KERNEL(3)
V14_DENSE_KERNEL(4)
#undef V14_DENSE_KERNEL

// ----------------------------------------- 3. Wide Fused HC Read (down / up)

template <uint VECS>
METAL_FUNC void v14_hc_read_down_impl(
    device const float*  hyper,
    device const ushort* norm_w,
    device const ushort* down_w,
    device const ushort* inject_w,
    device float*        mix_out,
    device float*        inject_out,
    device float*        rms_out,
    float eps,
    uint has_inject,
    uint tgid,
    uint sgid,
    uint lane,
    threadgroup float* tree,
    threadgroup float* rms_sh,
    threadgroup float* partials) {
    constexpr uint NSG = 8;
    constexpr uint ROWS_PER_TG = 2;
    const uint tid = sgid * 32u + lane;
    const uint total_rows = has_inject != 0u ? (V14_HC_LOWRANK + V14_HC_STREAMS) : V14_HC_LOWRANK;

    for (uint v = 0u; v < VECS; ++v) {
        device const float* hrow = hyper + size_t(v) * V14_HC_FLAT;
        for (uint h = 0u; h < V14_HC_STREAMS; ++h) {
            if (tid < 32u) tree[tid] = 0.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint stream_base = h * V14_HC_HIDDEN;
            #pragma unroll
            for (uint half_pass = 0u; half_pass < 2u; ++half_pass) {
                const uint lsg = sgid + half_pass * NSG;
                const uint start = (lsg * 32u + lane) * 4u;
                const float4 xv = *reinterpret_cast<device const float4*>(hrow + stream_base + start);
                float acc = 0.0f;
                acc = fma(xv.x, xv.x, acc);
                acc = fma(xv.y, xv.y, acc);
                acc = fma(xv.z, xv.z, acc);
                acc = fma(xv.w, xv.w, acc);
                const float p = simd_sum(acc);
                if (lane == 0u) tree[lsg] = p;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 32u) {
                float val = tree[tid];
                #pragma unroll
                for (uint off = 1u; off < 32u; off <<= 1u) {
                    val += simd_shuffle_xor(val, off);
                }
                if (tid == 0u) {
                    rms_sh[v * V14_HC_STREAMS + h] = 1.0f / sqrt(val / float(V14_HC_HIDDEN) + eps);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (tgid == 0u && tid < VECS * V14_HC_STREAMS) {
        rms_out[tid] = rms_sh[tid];
    }

    const uint row0 = tgid * ROWS_PER_TG;
    device const ushort* wrows[ROWS_PER_TG];
    uint row_idx[ROWS_PER_TG];
    #pragma unroll
    for (uint r = 0u; r < ROWS_PER_TG; ++r) {
        const uint row = row0 + r;
        row_idx[r] = row;
        if (row < V14_HC_LOWRANK) {
            wrows[r] = down_w + size_t(row) * V14_HC_FLAT;
        } else if (row < total_rows) {
            wrows[r] = inject_w + size_t(row - V14_HC_LOWRANK) * V14_HC_FLAT;
        } else {
            wrows[r] = down_w;
        }
    }

    float res[ROWS_PER_TG][VECS];
    #pragma unroll
    for (uint r = 0u; r < ROWS_PER_TG; ++r) {
        #pragma unroll
        for (uint v = 0u; v < VECS; ++v) res[r][v] = 0.0f;
    }

    for (uint start = sgid * 128u + lane * 4u; start < V14_HC_FLAT; start += 1024u) {
        const uint h = start / V14_HC_HIDDEN;
        const ushort4 wnv = *reinterpret_cast<device const ushort4*>(norm_w + start);
        const float wn0 = v14_bf16_u16(wnv.x);
        const float wn1 = v14_bf16_u16(wnv.y);
        const float wn2 = v14_bf16_u16(wnv.z);
        const float wn3 = v14_bf16_u16(wnv.w);

        float w0[ROWS_PER_TG], w1[ROWS_PER_TG], w2[ROWS_PER_TG], w3[ROWS_PER_TG];
        #pragma unroll
        for (uint r = 0u; r < ROWS_PER_TG; ++r) {
            if (row_idx[r] < total_rows) {
                const ushort4 wv = *reinterpret_cast<device const ushort4*>(wrows[r] + start);
                w0[r] = v14_bf16_u16(wv.x);
                w1[r] = v14_bf16_u16(wv.y);
                w2[r] = v14_bf16_u16(wv.z);
                w3[r] = v14_bf16_u16(wv.w);
            } else {
                w0[r] = 0.0f; w1[r] = 0.0f; w2[r] = 0.0f; w3[r] = 0.0f;
            }
        }

        #pragma unroll
        for (uint v = 0u; v < VECS; ++v) {
            const float inv = rms_sh[v * V14_HC_STREAMS + h];
            const float4 xv = *reinterpret_cast<device const float4*>(
                hyper + size_t(v) * V14_HC_FLAT + start);
            const float nx0 = v14_round_bf16(v14_round_bf16(xv.x * inv) * wn0);
            const float nx1 = v14_round_bf16(v14_round_bf16(xv.y * inv) * wn1);
            const float nx2 = v14_round_bf16(v14_round_bf16(xv.z * inv) * wn2);
            const float nx3 = v14_round_bf16(v14_round_bf16(xv.w * inv) * wn3);
            #pragma unroll
            for (uint r = 0u; r < ROWS_PER_TG; ++r) {
                res[r][v] = fma(w0[r], nx0, res[r][v]);
                res[r][v] = fma(w1[r], nx1, res[r][v]);
                res[r][v] = fma(w2[r], nx2, res[r][v]);
                res[r][v] = fma(w3[r], nx3, res[r][v]);
            }
        }
    }

    #pragma unroll
    for (uint r = 0u; r < ROWS_PER_TG; ++r) {
        #pragma unroll
        for (uint v = 0u; v < VECS; ++v) {
            const float s = v14_simd_sum_desc(res[r][v]);
            if (lane == 0u) partials[(r * VECS + v) * NSG + sgid] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u && lane < ROWS_PER_TG * VECS) {
        const uint r = lane / VECS;
        const uint v = lane % VECS;
        const uint row = row_idx[r];
        if (row < total_rows) {
            const uint pbase = (r * VECS + v) * NSG;
            float sum = partials[pbase];
            #pragma unroll
            for (uint g = 1u; g < NSG; ++g) sum += partials[pbase + g];
            const float val = v14_round_bf16(sum);
            const float scaled = v14_round_bf16(val / float(V14_HC_STREAMS));
            if (row < V14_HC_LOWRANK) {
                mix_out[size_t(v) * V14_HC_LOWRANK + row] =
                    v14_round_bf16(scaled * v14_sigmoid_compiled_precise(scaled));
            } else {
                inject_out[size_t(v) * V14_HC_STREAMS + (row - V14_HC_LOWRANK)] =
                    v14_round_bf16(2.0f * v14_sigmoid_bf16_precise(scaled));
            }
        }
    }
}

template <uint VECS>
METAL_FUNC void v14_hc_read_up_impl(
    device const float*  mix,
    device const ushort* up_w,
    device const float*  hyper,
    device const ushort* norm_w,
    device const float*  rms_in,
    device float*        mixed_out,
    uint tgid,
    uint sgid,
    uint lane,
    threadgroup float* mix_sh,
    threadgroup float* rms_sh) {
    constexpr uint NSG = 8;
    const uint tid = sgid * 32u + lane;
    const uint d = tgid * NSG + sgid;

    #pragma unroll
    for (uint v = 0u; v < VECS; ++v) {
        mix_sh[v * V14_HC_LOWRANK + tid] = mix[size_t(v) * V14_HC_LOWRANK + tid];
    }
    if (tid < VECS * V14_HC_STREAMS) {
        rms_sh[tid] = rms_in[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (d >= V14_HC_HIDDEN) return;

    const uint s0 = lane * 4u;
    const uint s1 = s0 + 128u;
    float4 m0[VECS], m1[VECS];
    #pragma unroll
    for (uint v = 0u; v < VECS; ++v) {
        m0[v] = *reinterpret_cast<threadgroup const float4*>(mix_sh + v * V14_HC_LOWRANK + s0);
        m1[v] = *reinterpret_cast<threadgroup const float4*>(mix_sh + v * V14_HC_LOWRANK + s1);
    }

    float acc[VECS];
    #pragma unroll
    for (uint v = 0u; v < VECS; ++v) acc[v] = 0.0f;

    #pragma unroll
    for (uint h = 0u; h < V14_HC_STREAMS; ++h) {
        const uint row = h * V14_HC_HIDDEN + d;
        device const ushort* wrow = up_w + size_t(row) * V14_HC_LOWRANK;
        const ushort4 w0 = *reinterpret_cast<device const ushort4*>(wrow + s0);
        const ushort4 w1 = *reinterpret_cast<device const ushort4*>(wrow + s1);
        const float f0 = v14_bf16_u16(w0.x);
        const float f1 = v14_bf16_u16(w0.y);
        const float f2 = v14_bf16_u16(w0.z);
        const float f3 = v14_bf16_u16(w0.w);
        const float f4 = v14_bf16_u16(w1.x);
        const float f5 = v14_bf16_u16(w1.y);
        const float f6 = v14_bf16_u16(w1.z);
        const float f7 = v14_bf16_u16(w1.w);
        const float nw = (lane == 0u) ? v14_bf16_u16(norm_w[row]) : 0.0f;

        #pragma unroll
        for (uint v = 0u; v < VECS; ++v) {
            float res = 0.0f;
            res = fma(f0, m0[v].x, res);
            res = fma(f1, m0[v].y, res);
            res = fma(f2, m0[v].z, res);
            res = fma(f3, m0[v].w, res);
            res = fma(f4, m1[v].x, res);
            res = fma(f5, m1[v].y, res);
            res = fma(f6, m1[v].z, res);
            res = fma(f7, m1[v].w, res);
            const float total = v14_simd_sum_desc(res);
            if (lane == 0u) {
                const float gate = v14_sigmoid_bf16_precise(v14_round_bf16(total));
                const float normed = v14_round_bf16(
                    v14_round_bf16(hyper[size_t(v) * V14_HC_FLAT + row] * rms_sh[v * V14_HC_STREAMS + h]) * nw);
                const float prod = v14_round_bf16(gate * normed);
                acc[v] = (h == 0u) ? prod : v14_round_bf16(acc[v] + prod);
            }
        }
    }
    if (lane == 0u) {
        #pragma unroll
        for (uint v = 0u; v < VECS; ++v) {
            mixed_out[size_t(v) * V14_HC_HIDDEN + d] =
                v14_round_bf16(acc[v] / float(V14_HC_STREAMS));
        }
    }
}

#define V14_HC_KERNELS(M) \
kernel void k_verify_hc_read_down_m##M( \
    device const float*  hyper      [[buffer(0)]], \
    device const ushort* norm_w     [[buffer(1)]], \
    device const ushort* down_w     [[buffer(2)]], \
    device const ushort* inject_w   [[buffer(3)]], \
    device float*        mix_out    [[buffer(4)]], \
    device float*        inject_out [[buffer(5)]], \
    device float*        rms_out    [[buffer(6)]], \
    constant float&      eps        [[buffer(7)]], \
    constant uint32_t&   has_inject [[buffer(8)]], \
    uint tgid [[threadgroup_position_in_grid]], \
    uint sgid [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float tree[32]; \
    threadgroup float rms_sh[(M) * V14_HC_STREAMS]; \
    threadgroup float partials[2 * (M) * 8]; \
    v14_hc_read_down_impl<M>(hyper, norm_w, down_w, inject_w, mix_out, inject_out, rms_out, eps, has_inject, tgid, sgid, lane, tree, rms_sh, partials); \
} \
kernel void k_verify_hc_read_up_m##M( \
    device const float*  mix        [[buffer(0)]], \
    device const ushort* up_w       [[buffer(1)]], \
    device const float*  hyper      [[buffer(2)]], \
    device const ushort* norm_w     [[buffer(3)]], \
    device const float*  rms_in     [[buffer(4)]], \
    device float*        mixed_out  [[buffer(5)]], \
    uint tgid [[threadgroup_position_in_grid]], \
    uint sgid [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float mix_sh[(M) * V14_HC_LOWRANK]; \
    threadgroup float rms_sh[(M) * V14_HC_STREAMS]; \
    v14_hc_read_up_impl<M>(mix, up_w, hyper, norm_w, rms_in, mixed_out, tgid, sgid, lane, mix_sh, rms_sh); \
}

V14_HC_KERNELS(2)
V14_HC_KERNELS(3)
V14_HC_KERNELS(4)
#undef V14_HC_KERNELS

// ------------------------------- 4. GDN Pre + Recurrence + NormGate + Restore

struct V14Df { float hi; float lo; };

inline V14Df v14_df_two_sum(float a, float b) {
    const float s = a + b;
    const float bb = s - a;
    const float err = (a - (s - bb)) + (b - bb);
    return {s, err};
}

inline V14Df v14_df_normalize(float hi, float lo) {
    const V14Df sum = v14_df_two_sum(hi, lo);
    return {sum.hi + sum.lo, sum.hi - (sum.hi + sum.lo) + sum.lo};
}

inline V14Df v14_df_add(V14Df a, V14Df b) {
    const V14Df sum = v14_df_two_sum(a.hi, b.hi);
    return v14_df_normalize(sum.hi, sum.lo + a.lo + b.lo);
}

inline V14Df v14_df_neg(V14Df a) {
    return {-a.hi, -a.lo};
}

inline V14Df v14_df_mul(V14Df a, V14Df b) {
    const float hi = a.hi * b.hi;
    const float residual = fma(a.hi, b.hi, -hi)
        + a.hi * b.lo + a.lo * b.hi + a.lo * b.lo;
    return v14_df_normalize(hi, residual);
}

inline V14Df v14_df_mul_float(V14Df a, float b) {
    return v14_df_mul(a, {b, 0.0f});
}

inline float v14_exp_df(float x) {
    const float nf = round(x * 1.4426950216293335f);
    const V14Df ln2 = {0.6931471824645996f, -1.9046542121259336e-9f};
    const V14Df reduced = v14_df_add({x, 0.0f}, v14_df_neg(v14_df_mul_float(ln2, nf)));
    V14Df sum = {1.0f, 0.0f};
    V14Df term = {1.0f, 0.0f};
    #pragma unroll
    for (uint i = 1u; i <= 14u; ++i) {
        term = v14_df_mul_float(v14_df_mul(term, reduced), 1.0f / (float)i);
        sum = v14_df_add(sum, term);
    }
    if (nf < -126.0f) {
        const V14Df units_df = v14_df_mul_float(sum, exp2(nf + 149.0f));
        const float units = units_df.hi + units_df.lo;
        return as_type<float>((uint)rint(units));
    }
    return v14_df_mul_float(sum, exp2(nf)).hi;
}

inline float v14_log1p(float x) {
    if (x < 0.0625f) {
        const float x2 = x * x;
        const float series = 1.0f - 0.5f * x + x2 * (1.0f / 3.0f) - 0.25f * x2 * x;
        return x * series;
    }
    return log(1.0f + x);
}

inline void v14_conv_ch_rows(
    device const float*    qkv,
    device const uint32_t* weight,
    device float*          conv_state,
    device float*          ckpt,
    uint ch,
    uint rows,
    uint ckpt_stride,
    thread float out_act[4]) {
    float s0 = conv_state[0u * V14_GDN_CONV_DIM + ch];
    float s1 = conv_state[1u * V14_GDN_CONV_DIM + ch];
    float s2 = conv_state[2u * V14_GDN_CONV_DIM + ch];
    const float w0 = v14_bf16_at(weight, ch * V14_GDN_CONV_KERNEL + 0u);
    const float w1 = v14_bf16_at(weight, ch * V14_GDN_CONV_KERNEL + 1u);
    const float w2 = v14_bf16_at(weight, ch * V14_GDN_CONV_KERNEL + 2u);
    const float w3 = v14_bf16_at(weight, ch * V14_GDN_CONV_KERNEL + 3u);

    // Slot 0 = pre-verify conv state (for commit(0)).
    ckpt[0u * V14_GDN_CONV_DIM + ch] = s0;
    ckpt[1u * V14_GDN_CONV_DIM + ch] = s1;
    ckpt[2u * V14_GDN_CONV_DIM + ch] = s2;

    for (uint row = 0u; row < rows; ++row) {
        const float xnew = qkv[row * V14_GDN_CONV_DIM + ch];
        float acc = 0.0f;
        acc += s0 * w0;
        acc += s1 * w1;
        acc += s2 * w2;
        acc += xnew * w3;
        out_act[row] = v14_silu_compiled_fast(v14_round_bf16(acc));
        s0 = s1;
        s1 = s2;
        s2 = xnew;
        if (row + 1u < rows) {
            const uint base = (row + 1u) * ckpt_stride;
            ckpt[base + 0u * V14_GDN_CONV_DIM + ch] = s0;
            ckpt[base + 1u * V14_GDN_CONV_DIM + ch] = s1;
            ckpt[base + 2u * V14_GDN_CONV_DIM + ch] = s2;
        }
    }
    conv_state[0u * V14_GDN_CONV_DIM + ch] = s0;
    conv_state[1u * V14_GDN_CONV_DIM + ch] = s1;
    conv_state[2u * V14_GDN_CONV_DIM + ch] = s2;
}

/// Fused multi-row GDN pre-recurrence with conv checkpoints (slots 0..rows-1).
kernel void k_verify_gdn_pre_ckpt(
    device const float*    qkv        [[buffer(0)]],
    device const uint32_t* conv_w     [[buffer(1)]],
    device float*          conv_state [[buffer(2)]],
    device const float*    a          [[buffer(3)]],
    device const float*    b          [[buffer(4)]],
    device const uint32_t* a_log      [[buffer(5)]],
    device const uint32_t* dt_bias    [[buffer(6)]],
    device float*          q_out      [[buffer(7)]],
    device float*          k_out      [[buffer(8)]],
    device float*          v_out      [[buffer(9)]],
    device float*          g_out      [[buffer(10)]],
    device float*          beta_out   [[buffer(11)]],
    device float*          ckpt       [[buffer(12)]],
    constant float&        q_scale    [[buffer(13)]],
    constant float&        eps        [[buffer(14)]],
    constant uint32_t&     rows       [[buffer(15)]],
    constant uint32_t&     ckpt_stride [[buffer(16)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    if (tgid == V14_GDN_KEY_HEADS) {
        const uint head = lane;
        const float log_decay = v14_bf16_at(a_log, head);
        const float neg_exp_a = -v14_exp_df(log_decay);
        const float dtb = v14_bf16_at(dt_bias, head);
        for (uint row = 0u; row < rows; ++row) {
            const uint idx = row * V14_GDN_VALUE_HEADS + head;
            const float sum = v14_round_bf16(a[idx] + dtb);
            const float maxval = max(sum, 0.0f);
            const float minval = min(sum, 0.0f);
            const float exponential = v14_round_bf16(exp(minval - maxval));
            const float logarithm = v14_round_bf16(v14_log1p(exponential));
            const float sp = v14_round_bf16(maxval + logarithm);
            g_out[idx] = v14_exp_df(neg_exp_a * sp);
            beta_out[idx] = v14_sigmoid_bf16_fast(b[idx]);
        }
        return;
    }

    const uint head = tgid;
    const uint start = lane * 4u;
    const uint q_ch_base = head * V14_GDN_HEAD_DIM + start;
    const uint k_ch_base = V14_GDN_KEY_DIM + head * V14_GDN_HEAD_DIM + start;

    float q_act[4][4];
    float k_act[4][4];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        v14_conv_ch_rows(qkv, conv_w, conv_state, ckpt, q_ch_base + i, rows, ckpt_stride, q_act[i]);
        v14_conv_ch_rows(qkv, conv_w, conv_state, ckpt, k_ch_base + i, rows, ckpt_stride, k_act[i]);
    }

    for (uint row = 0u; row < rows; ++row) {
        float q_acc = 0.0f;
        float k_acc = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            q_acc += q_act[i][row] * q_act[i][row];
            k_acc += k_act[i][row] * k_act[i][row];
        }
        const float q_inv = precise::rsqrt(simd_sum(q_acc) + eps);
        const float k_inv = precise::rsqrt(simd_sum(k_acc) + eps);
        const uint out_base = row * V14_GDN_KEY_DIM + head * V14_GDN_HEAD_DIM + start;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const float q_norm = v14_round_bf16(q_act[i][row] * q_inv);
            q_out[out_base + i] = v14_round_bf16(q_scale * q_norm);
            k_out[out_base + i] = v14_round_bf16(k_act[i][row] * k_inv);
        }
    }

    #pragma unroll
    for (uint pair = 0u; pair < 2u; ++pair) {
        const uint vh = 2u * head + pair;
        const uint v_out_head = vh * V14_GDN_HEAD_DIM + start;
        const uint v_ch_base = 2u * V14_GDN_KEY_DIM + v_out_head;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            float v_act[4];
            v14_conv_ch_rows(qkv, conv_w, conv_state, ckpt, v_ch_base + i, rows, ckpt_stride, v_act);
            for (uint row = 0u; row < rows; ++row) {
                v_out[row * V14_GDN_VALUE_DIM + v_out_head + i] = v_act[row];
            }
        }
    }
}

/// Register-resident multi-row GDN recurrence with checkpoints for slots 0..rows-1.
/// Slot 0 = pre-verify state (commit(0)); slot k = state after row k-1 (commit(k));
/// live `state` ends at state after row rows-1 (commit(rows)).
kernel void k_verify_gdn_recurrence_ckpt(
    device const float* q           [[buffer(0)]],
    device const float* k           [[buffer(1)]],
    device const float* v           [[buffer(2)]],
    device const float* g           [[buffer(3)]],
    device const float* beta        [[buffer(4)]],
    device float*       state       [[buffer(5)]],
    device float*       y           [[buffer(6)]],
    device float*       ckpt        [[buffer(7)]],
    constant uint32_t&  rows        [[buffer(8)]],
    constant uint32_t&  ckpt_stride [[buffer(9)]],
    constant uint32_t&  keep_slot0  [[buffer(10)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint head = tgid / V14_GDN_HEAD_DIM;
    const uint dv = tgid % V14_GDN_HEAD_DIM;
    const uint qk_head = head / 2u;
    const uint start = lane * 4u;
    const uint state_base = (head * V14_GDN_HEAD_DIM + dv) * V14_GDN_HEAD_DIM + start;
    const uint state_vec = state_base >> 2u;
    const uint ckpt_conv4 = V14_GDN_CONV_STATE_LEN >> 2u;
    const uint ckpt_stride4 = ckpt_stride >> 2u;
    device float4* state4 = reinterpret_cast<device float4*>(state);
    device float4* ckpt4 = reinterpret_cast<device float4*>(ckpt);

    float4 sv = state4[state_vec];
    // Slot 0 = pre-verify recurrent state (for commit(0)). IDXj: the
    // speculative loop always commits >= 1 row, so it skips this 2 MiB/layer
    // write (`keep_slot0 == 0`); commit(0) is then refused on the host.
    if (keep_slot0 != 0u) {
        ckpt4[ckpt_conv4 + state_vec] = sv;
    }

    for (uint row = 0u; row < rows; ++row) {
        const uint qk_base = row * V14_GDN_KEY_DIM + qk_head * V14_GDN_HEAD_DIM + start;
        const float4 kv_vec = *reinterpret_cast<device const float4*>(k + qk_base);
        const float4 qv_vec = *reinterpret_cast<device const float4*>(q + qk_base);
        const float decay = g[row * V14_GDN_VALUE_HEADS + head];
        const float b = beta[row * V14_GDN_VALUE_HEADS + head];

        sv.x = sv.x * decay;
        sv.y = sv.y * decay;
        sv.z = sv.z * decay;
        sv.w = sv.w * decay;
        float kv = 0.0f;
        kv = fma(sv.x, kv_vec.x, kv);
        kv = fma(sv.y, kv_vec.y, kv);
        kv = fma(sv.z, kv_vec.z, kv);
        kv = fma(sv.w, kv_vec.w, kv);
        const float kv_sum = simd_sum(kv);
        const uint value_index = row * V14_GDN_VALUE_DIM + head * V14_GDN_HEAD_DIM + dv;
        const float delta = (v[value_index] - kv_sum) * b;

        sv.x = fma(kv_vec.x, delta, sv.x);
        sv.y = fma(kv_vec.y, delta, sv.y);
        sv.z = fma(kv_vec.z, delta, sv.z);
        sv.w = fma(kv_vec.w, delta, sv.w);
        float out = 0.0f;
        out = fma(sv.x, qv_vec.x, out);
        out = fma(sv.y, qv_vec.y, out);
        out = fma(sv.z, qv_vec.z, out);
        out = fma(sv.w, qv_vec.w, out);
        y[value_index] = v14_round_bf16(simd_sum(out));

        if (row + 1u < rows) {
            ckpt4[(row + 1u) * ckpt_stride4 + ckpt_conv4 + state_vec] = sv;
        }
    }

    state4[state_vec] = sv;
}

/// Multi-row GDN per-head RMSNorm + f32 sigmoid gate.
/// Grid: `rows * 32` threadgroups of 32 threads.
kernel void k_verify_gdn_norm_gate(
    device const float*    y         [[buffer(0)]],
    device const float*    z         [[buffer(1)]],
    device const uint32_t* norm_w    [[buffer(2)]],
    device float*          gated_out [[buffer(3)]],
    constant float&        eps       [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint row = tgid / V14_GDN_VALUE_HEADS;
    const uint head = tgid % V14_GDN_VALUE_HEADS;
    const uint start = lane * 4u;
    const uint base = row * V14_GDN_VALUE_DIM + head * V14_GDN_HEAD_DIM + start;
    float xv[4];
    float acc = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        xv[i] = y[base + i];
        acc = fma(xv[i], xv[i], acc);
    }
    const float inv = 1.0f / sqrt(simd_sum(acc) / float(V14_GDN_HEAD_DIM) + eps);
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const float scaled = v14_round_bf16(xv[i] * inv);
        const float normed = v14_round_bf16(scaled * v14_bf16_at(norm_w, start + i));
        const float gate = z[base + i];
        const float rec = 1.0f / (1.0f + precise::exp(abs(gate)));
        const float sig = gate < 0.0f ? rec : (1.0f - rec);
        gated_out[base + i] = v14_round_bf16(sig * normed);
    }
}

/// Fast vectorized GPU restore of one GDN layer's conv + recurrent state from `ckpt[slot]`.
kernel void k_verify_gdn_restore(
    device const float4* ckpt        [[buffer(0)]],
    device float4*       conv_state  [[buffer(1)]],
    device float4*       rec_state   [[buffer(2)]],
    constant uint32_t&   slot        [[buffer(3)]],
    constant uint32_t&   ckpt_stride [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
    const uint total4 = ckpt_stride >> 2u;
    if (tid >= total4) return;
    const uint conv4 = V14_GDN_CONV_STATE_LEN >> 2u;
    const float4 val = ckpt[size_t(slot) * total4 + tid];
    if (tid < conv4) {
        conv_state[tid] = val;
    } else {
        rec_state[tid - conv4] = val;
    }
}

// ---------------------------------------------- 5. PLE Conv1d with Checkpoints

/// Dilated causal depthwise convolution (kernel=4, dilation=3) saving checkpoints
/// for slots 0..rows-1 (slot 0 = pre-verify state; slot k = post row k-1).
kernel void k_verify_ple_conv1d_ckpt(
    device const float*    normed      [[buffer(0)]],
    device const uint32_t* weight      [[buffer(1)]],
    device float*          state       [[buffer(2)]],
    device float*          convolution [[buffer(3)]],
    device float*          ckpt        [[buffer(4)]],
    constant uint32_t&     rows        [[buffer(5)]],
    uint channel [[thread_position_in_grid]]) {
    if (channel >= V14_PLE_FLAT) return;
    constexpr uint STATE_ELEMS = V14_PLE_CONV_STATE_LEN * V14_PLE_FLAT;

    // Slot 0 = pre-verify state (for commit(0)).
    #pragma unroll
    for (uint t = 0u; t < V14_PLE_CONV_STATE_LEN; ++t) {
        ckpt[t * V14_PLE_FLAT + channel] = state[t * V14_PLE_FLAT + channel];
    }

    for (uint row = 0u; row < rows; ++row) {
        float acc = 0.0f;
        #pragma unroll
        for (uint tap = 0u; tap < V14_PLE_CONV_KERNEL; ++tap) {
            const uint source = row + tap * V14_PLE_CONV_DILATION;
            const float input = source < V14_PLE_CONV_STATE_LEN
                ? state[source * V14_PLE_FLAT + channel]
                : normed[(source - V14_PLE_CONV_STATE_LEN) * V14_PLE_FLAT + channel];
            const float w = v14_bf16_at(weight, channel * V14_PLE_CONV_KERNEL + tap);
            acc += input * w;
        }
        convolution[row * V14_PLE_FLAT + channel] = v14_round_bf16(acc);

        if (row + 1u < rows) {
            const uint dst_base = (row + 1u) * STATE_ELEMS;
            const uint prefix = row + 1u;
            #pragma unroll
            for (uint target = 0u; target < V14_PLE_CONV_STATE_LEN; ++target) {
                const uint source = prefix + target;
                ckpt[dst_base + target * V14_PLE_FLAT + channel] = source < V14_PLE_CONV_STATE_LEN
                    ? state[source * V14_PLE_FLAT + channel]
                    : normed[(source - V14_PLE_CONV_STATE_LEN) * V14_PLE_FLAT + channel];
            }
        }
    }

    #pragma unroll
    for (uint target = 0u; target < V14_PLE_CONV_STATE_LEN; ++target) {
        const uint source = rows + target;
        state[target * V14_PLE_FLAT + channel] = source < V14_PLE_CONV_STATE_LEN
            ? state[source * V14_PLE_FLAT + channel]
            : normed[(source - V14_PLE_CONV_STATE_LEN) * V14_PLE_FLAT + channel];
    }
}

// ----------------------------------------------------- 6. Multi-row Fused MoE

/// Multi-row router softmax + warp top-8 + normalize + unique-expert dedup in ONE TG.
/// Launch: 1 TG of `rows * 64` threads (128, 192, or 256 threads).
/// Writes `idx_desc`, `idx_asc`, `w_asc`, `w_desc`, AND `uniq_table` (zero extra dispatch!).
kernel void k_verify_router_select(
    device const float* logits     [[buffer(0)]],
    device uint32_t*    idx_desc   [[buffer(1)]],
    device uint32_t*    idx_asc    [[buffer(2)]],
    device float*       w_asc      [[buffer(3)]],
    device float*       w_desc     [[buffer(4)]],
    device uint32_t*    uniq_table [[buffer(5)]],
    constant uint32_t&  experts    [[buffer(6)]],
    constant uint32_t&  top_k      [[buffer(7)]],
    constant uint32_t&  rows       [[buffer(8)]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint sl  [[thread_index_in_simdgroup]]) {
    constexpr uint N_READS = 4;
    threadgroup float tg_max[4][2];
    threadgroup float tg_sum[4][2];
    threadgroup float tg_probs[4][256];
    threadgroup uint  tg_idx_asc[32];
    threadgroup uint  tg_uniq_e[32];

    const uint row = sg >> 1u;
    const uint local_sg = sg & 1u;
    device const float* row_logits = logits + size_t(row) * experts;
    const uint t = local_sg * V14_SIMD + sl;
    const uint base = t * N_READS;
    float v[N_READS];
    #pragma unroll
    for (uint i = 0u; i < N_READS; ++i) {
        const uint idx = base + i;
        v[i] = (idx < experts) ? row_logits[idx] : -INFINITY;
    }
    const float lane_max = simd_max(max(max(v[0], v[1]), max(v[2], v[3])));
    if (sl == 0u) tg_max[row][local_sg] = lane_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float row_max = max(tg_max[row][0], tg_max[row][1]);

    float e[N_READS];
    #pragma unroll
    for (uint i = 0u; i < N_READS; ++i) {
        e[i] = fast::exp(v[i] - row_max);
    }
    const float thread_sum = ((e[0] + e[1]) + e[2]) + e[3];
    const float lane_sum = simd_sum(thread_sum);
    if (sl == 0u) tg_sum[row][local_sg] = lane_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float normalizer = 1.0f / (tg_sum[row][0] + tg_sum[row][1]);

    #pragma unroll
    for (uint i = 0u; i < N_READS; ++i) {
        const uint idx = base + i;
        if (idx < 256u) {
            tg_probs[row][idx] = (idx < experts) ? v14_round_bf16(e[i] * normalizer) : -INFINITY;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (local_sg == 0u) {
        float p[8];
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            p[i] = tg_probs[row][sl * 8u + i];
        }
        uint used = 0u;
        float sel_p[8];

        const uint out_off = row * top_k;
        for (uint step = 0u; step < top_k; ++step) {
            float best_val = -INFINITY;
            uint best_idx = 0u;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                if (((used >> i) & 1u) == 0u) {
                    const float pv = p[i];
                    const uint idx = sl * 8u + i;
                    if (pv >= best_val) {
                        best_val = pv;
                        best_idx = idx;
                    }
                }
            }
            const float gmax = simd_max(best_val);
            const uint cand = (best_val == gmax) ? best_idx : 0u;
            const uint winner = simd_max(cand);
            if ((winner >> 3) == sl) {
                used |= (1u << (winner & 7u));
            }
            if (sl == 0u) {
                const uint asc_pos = top_k - 1u - step;
                idx_desc[out_off + step] = winner;
                idx_asc[out_off + asc_pos] = winner;
                tg_idx_asc[out_off + asc_pos] = winner;
                sel_p[asc_pos] = gmax;
            }
        }

        if (sl == 0u) {
            float sum = 0.0f;
            for (uint i = 0u; i < top_k; ++i) {
                sum = v14_round_bf16(sum + sel_p[i]);
            }
            for (uint i = 0u; i < top_k; ++i) {
                const float w = v14_round_bf16(sel_p[i] / sum);
                w_asc[out_off + i] = w;
                w_desc[out_off + (top_k - 1u - i)] = w;
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    // IDXj: parallel unique-expert dedup (one thread per (row, k) pair).
    // Produces exactly the table of the former single-thread scan: unique
    // experts in first-occurrence pair order, and per unique expert its
    // (row, pair) entries in pair order.
    const uint pairs = rows * top_k;
    const uint t_flat = sg * V14_SIMD + sl;
    uint my_first = 0u;
    uint my_slot = 0u;
    uint my_ex = 0u;
    if (t_flat < pairs) {
        my_ex = tg_idx_asc[t_flat];
        my_first = t_flat;
        for (uint p = 0u; p < t_flat; ++p) {
            if (tg_idx_asc[p] == my_ex) {
                if (my_first == t_flat) my_first = p;
                ++my_slot;
            }
        }
        tg_uniq_e[t_flat] = my_first;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t_flat < pairs) {
        uint uid = 0u;
        for (uint q = 0u; q < my_first; ++q) {
            uid += (tg_uniq_e[q] == q) ? 1u : 0u;
        }
        if (my_first == t_flat) {
            uint count = 0u;
            for (uint q = t_flat; q < pairs; ++q) {
                count += (tg_uniq_e[q] == t_flat) ? 1u : 0u;
            }
            uniq_table[1u + uid] = my_ex;
            uniq_table[33u + uid] = count;
        }
        uniq_table[65u + uid * 4u + my_slot] = t_flat / top_k;
        uniq_table[193u + uid * 4u + my_slot] = t_flat;
        if (t_flat == 0u) {
            uint num_unique = 0u;
            for (uint q = 0u; q < pairs; ++q) {
                num_unique += (tg_uniq_e[q] == q) ? 1u : 0u;
            }
            uniq_table[0] = num_unique;
        }
    }
}

template <uint N_ACT>
METAL_FUNC void v14_moe_gate_up_n(
    device const float*    x,
    device const uint32_t* gate_w,
    device const uint32_t* gate_s,
    device const uint32_t* gate_b,
    device const uint32_t* up_w,
    device const uint32_t* up_s,
    device const uint32_t* up_b,
    device float*          hidden_out,
    uint expert,
    const thread uint* active_rows,
    const thread uint* active_pairs,
    uint in_size,
    uint out_size,
    uint group_size,
    uint out_row,
    uint sl) {
    constexpr uint VPT = 16;
    constexpr uint BLOCK = VPT * V14_SIMD;        // 512
    constexpr uint BLOCK_WORDS = BLOCK / 8u;      // 64
    constexpr uint ROWS_PER_SG = 2;

    const uint words_per_row = in_size / 8u;
    const uint groups_per_row = in_size / group_size;
    const uint groups_per_block = BLOCK / group_size;
    const uint scale_step = group_size / VPT;
    const uint lane_group = sl / scale_step;

    const size_t expert_row_base = size_t(expert) * out_size + out_row;
    device const uint32_t* g_wl = gate_w + expert_row_base * words_per_row + size_t(sl) * 2u;
    device const uint32_t* u_wl = up_w + expert_row_base * words_per_row + size_t(sl) * 2u;
    size_t sb_base = expert_row_base * groups_per_row + lane_group;

    float g_res[ROWS_PER_SG][N_ACT];
    float u_res[ROWS_PER_SG][N_ACT];
    #pragma unroll
    for (uint row = 0u; row < ROWS_PER_SG; ++row) {
        #pragma unroll
        for (uint a = 0u; a < N_ACT; ++a) {
            g_res[row][a] = 0.0f;
            u_res[row][a] = 0.0f;
        }
    }

    for (uint k = 0u; k < in_size; k += BLOCK) {
        bfloat4 x_bf[N_ACT][4];
        float x_sum[N_ACT];
        #pragma unroll
        for (uint a = 0u; a < N_ACT; ++a) {
            device const float4* xv4 = reinterpret_cast<device const float4*>(
                x + size_t(active_rows[a]) * in_size + k + sl * VPT);
            float sum = 0.0f;
            #pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                const float4 f = xv4[q];
                const bfloat a0 = bfloat(f.x);
                const bfloat a1 = bfloat(f.y);
                const bfloat a2 = bfloat(f.z);
                const bfloat a3 = bfloat(f.w);
                sum += float(bfloat(bfloat(bfloat(a0 + a1) + a2) + a3));
                x_bf[a][q] = bfloat4(
                    a0,
                    bfloat(float(a1) * (1.0f / 16.0f)),
                    bfloat(float(a2) * (1.0f / 256.0f)),
                    bfloat(float(a3) * (1.0f / 4096.0f)));
            }
            x_sum[a] = sum;
        }

        #pragma unroll
        for (uint row = 0u; row < ROWS_PER_SG; ++row) {
            const size_t g_idx = sb_base + size_t(row) * groups_per_row;
            // Gate
            {
                const uint2 wp = *reinterpret_cast<const device uint2*>(g_wl + size_t(row) * words_per_row);
                const float sc = v14_bf16_at(gate_s, g_idx);
                const float bi = v14_bf16_at(gate_b, g_idx);
                const uint h0 = wp.x & 0xFFFFu;
                const uint h1 = wp.x >> 16u;
                const uint h2 = wp.y & 0xFFFFu;
                const uint h3 = wp.y >> 16u;
                float acc[N_ACT];
                {
                    const float q0 = float(h0 & 0x000Fu), q1 = float(h0 & 0x00F0u), q2 = float(h0 & 0x0F00u), q3 = float(h0 & 0xF000u);
                    #pragma unroll
                    for (uint a = 0u; a < N_ACT; ++a) {
                        const bfloat4 xv = x_bf[a][0];
                        float p = float(xv.x) * q0; p = fma(float(xv.y), q1, p); p = fma(float(xv.z), q2, p); p = fma(float(xv.w), q3, p);
                        acc[a] = p;
                    }
                }
                {
                    const float q0 = float(h1 & 0x000Fu), q1 = float(h1 & 0x00F0u), q2 = float(h1 & 0x0F00u), q3 = float(h1 & 0xF000u);
                    #pragma unroll
                    for (uint a = 0u; a < N_ACT; ++a) {
                        const bfloat4 xv = x_bf[a][1];
                        float p = float(xv.x) * q0; p = fma(float(xv.y), q1, p); p = fma(float(xv.z), q2, p); p = fma(float(xv.w), q3, p);
                        acc[a] += p;
                    }
                }
                {
                    const float q0 = float(h2 & 0x000Fu), q1 = float(h2 & 0x00F0u), q2 = float(h2 & 0x0F00u), q3 = float(h2 & 0xF000u);
                    #pragma unroll
                    for (uint a = 0u; a < N_ACT; ++a) {
                        const bfloat4 xv = x_bf[a][2];
                        float p = float(xv.x) * q0; p = fma(float(xv.y), q1, p); p = fma(float(xv.z), q2, p); p = fma(float(xv.w), q3, p);
                        acc[a] += p;
                    }
                }
                {
                    const float q0 = float(h3 & 0x000Fu), q1 = float(h3 & 0x00F0u), q2 = float(h3 & 0x0F00u), q3 = float(h3 & 0xF000u);
                    #pragma unroll
                    for (uint a = 0u; a < N_ACT; ++a) {
                        const bfloat4 xv = x_bf[a][3];
                        float p = float(xv.x) * q0; p = fma(float(xv.y), q1, p); p = fma(float(xv.z), q2, p); p = fma(float(xv.w), q3, p);
                        g_res[row][a] += fma(sc, acc[a] + p, x_sum[a] * bi);
                    }
                }
            }
            // Up
            {
                const uint2 wp = *reinterpret_cast<const device uint2*>(u_wl + size_t(row) * words_per_row);
                const float sc = v14_bf16_at(up_s, g_idx);
                const float bi = v14_bf16_at(up_b, g_idx);
                const uint h0 = wp.x & 0xFFFFu;
                const uint h1 = wp.x >> 16u;
                const uint h2 = wp.y & 0xFFFFu;
                const uint h3 = wp.y >> 16u;
                float acc[N_ACT];
                {
                    const float q0 = float(h0 & 0x000Fu), q1 = float(h0 & 0x00F0u), q2 = float(h0 & 0x0F00u), q3 = float(h0 & 0xF000u);
                    #pragma unroll
                    for (uint a = 0u; a < N_ACT; ++a) {
                        const bfloat4 xv = x_bf[a][0];
                        float p = float(xv.x) * q0; p = fma(float(xv.y), q1, p); p = fma(float(xv.z), q2, p); p = fma(float(xv.w), q3, p);
                        acc[a] = p;
                    }
                }
                {
                    const float q0 = float(h1 & 0x000Fu), q1 = float(h1 & 0x00F0u), q2 = float(h1 & 0x0F00u), q3 = float(h1 & 0xF000u);
                    #pragma unroll
                    for (uint a = 0u; a < N_ACT; ++a) {
                        const bfloat4 xv = x_bf[a][1];
                        float p = float(xv.x) * q0; p = fma(float(xv.y), q1, p); p = fma(float(xv.z), q2, p); p = fma(float(xv.w), q3, p);
                        acc[a] += p;
                    }
                }
                {
                    const float q0 = float(h2 & 0x000Fu), q1 = float(h2 & 0x00F0u), q2 = float(h2 & 0x0F00u), q3 = float(h2 & 0xF000u);
                    #pragma unroll
                    for (uint a = 0u; a < N_ACT; ++a) {
                        const bfloat4 xv = x_bf[a][2];
                        float p = float(xv.x) * q0; p = fma(float(xv.y), q1, p); p = fma(float(xv.z), q2, p); p = fma(float(xv.w), q3, p);
                        acc[a] += p;
                    }
                }
                {
                    const float q0 = float(h3 & 0x000Fu), q1 = float(h3 & 0x00F0u), q2 = float(h3 & 0x0F00u), q3 = float(h3 & 0xF000u);
                    #pragma unroll
                    for (uint a = 0u; a < N_ACT; ++a) {
                        const bfloat4 xv = x_bf[a][3];
                        float p = float(xv.x) * q0; p = fma(float(xv.y), q1, p); p = fma(float(xv.z), q2, p); p = fma(float(xv.w), q3, p);
                        u_res[row][a] += fma(sc, acc[a] + p, x_sum[a] * bi);
                    }
                }
            }
        }
        g_wl += BLOCK_WORDS;
        u_wl += BLOCK_WORDS;
        sb_base += groups_per_block;
    }

    #pragma unroll
    for (uint a = 0u; a < N_ACT; ++a) {
        const uint pair = active_pairs[a];
        #pragma unroll
        for (uint row = 0u; row < ROWS_PER_SG; ++row) {
            const float gv = simd_sum(g_res[row][a]);
            const float uv = simd_sum(u_res[row][a]);
            if (sl == 0u) {
                const float g_bf = v14_round_bf16(gv);
                const float u_bf = v14_round_bf16(uv);
                const float s_bf = v14_silu_compiled_fast(g_bf);
                hidden_out[size_t(pair) * out_size + out_row + row] = v14_round_bf16(s_bf * u_bf);
            }
        }
    }
}

/// Multi-row fused routed-expert gather gate/up + SwiGLU coalesced by unique expert.
kernel void k_verify_moe_gate_up_swiglu(
    device const float*    x          [[buffer(0)]],
    device const uint32_t* gate_w     [[buffer(1)]],
    device const uint32_t* gate_s     [[buffer(2)]],
    device const uint32_t* gate_b     [[buffer(3)]],
    device const uint32_t* up_w       [[buffer(4)]],
    device const uint32_t* up_s       [[buffer(5)]],
    device const uint32_t* up_b       [[buffer(6)]],
    device const uint32_t* uniq_table [[buffer(7)]],
    device float*          hidden_out [[buffer(8)]],
    constant uint32_t&     in_size    [[buffer(9)]],
    constant uint32_t&     out_size   [[buffer(10)]],
    constant uint32_t&     group_size [[buffer(11)]],
    constant uint32_t&     top_k      [[buffer(12)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint sl   [[thread_index_in_simdgroup]]) {
    const uint u = tid.x;
    if (u >= uniq_table[0]) return;
    const uint expert = uniq_table[1u + u];
    const uint n_active = uniq_table[33u + u];
    const uint out_row = tid.y * 4u + sg * 2u;
    uint ar[4] = {0u, 0u, 0u, 0u};
    uint ap[4] = {0u, 0u, 0u, 0u};
    for (uint a = 0u; a < n_active; ++a) {
        ar[a] = uniq_table[65u + u * 4u + a];
        ap[a] = uniq_table[193u + u * 4u + a];
    }
    if (n_active == 1u) {
        v14_moe_gate_up_n<1>(x, gate_w, gate_s, gate_b, up_w, up_s, up_b, hidden_out, expert, ar, ap, in_size, out_size, group_size, out_row, sl);
    } else if (n_active == 2u) {
        v14_moe_gate_up_n<2>(x, gate_w, gate_s, gate_b, up_w, up_s, up_b, hidden_out, expert, ar, ap, in_size, out_size, group_size, out_row, sl);
    } else if (n_active == 3u) {
        v14_moe_gate_up_n<3>(x, gate_w, gate_s, gate_b, up_w, up_s, up_b, hidden_out, expert, ar, ap, in_size, out_size, group_size, out_row, sl);
    } else {
        v14_moe_gate_up_n<4>(x, gate_w, gate_s, gate_b, up_w, up_s, up_b, hidden_out, expert, ar, ap, in_size, out_size, group_size, out_row, sl);
    }
}

template <uint N_ACT>
METAL_FUNC void v14_moe_down_n(
    device const float*    x,
    device const uint32_t* w,
    device const uint32_t* scales,
    device const uint32_t* biases,
    device float*          y,
    uint expert,
    const thread uint* active_pairs,
    uint in_size,
    uint out_size,
    uint group_size,
    uint out_row,
    uint sl) {
    constexpr uint VPT = 16;
    constexpr uint BLOCK = VPT * V14_SIMD;        // 512
    constexpr uint BLOCK_WORDS = BLOCK / 8u;      // 64
    constexpr uint ROWS_PER_SG = 4;

    const uint words_per_row = in_size / 8u;
    const uint groups_per_row = in_size / group_size;
    const uint groups_per_block = BLOCK / group_size;
    const uint scale_step = group_size / VPT;
    const uint lane_group = sl / scale_step;

    const size_t expert_row_base = size_t(expert) * out_size + out_row;
    device const uint32_t* wl = w + expert_row_base * words_per_row + size_t(sl) * 2u;
    size_t sb_base = expert_row_base * groups_per_row + lane_group;

    float result[ROWS_PER_SG][N_ACT];
    #pragma unroll
    for (uint row = 0u; row < ROWS_PER_SG; ++row) {
        #pragma unroll
        for (uint a = 0u; a < N_ACT; ++a) result[row][a] = 0.0f;
    }

    for (uint k = 0u; k < in_size; k += BLOCK) {
        bfloat4 x_bf[N_ACT][4];
        float x_sum[N_ACT];
        #pragma unroll
        for (uint a = 0u; a < N_ACT; ++a) {
            device const float4* xv4 = reinterpret_cast<device const float4*>(
                x + size_t(active_pairs[a]) * in_size + k + sl * VPT);
            float sum = 0.0f;
            #pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                const float4 f = xv4[q];
                const bfloat a0 = bfloat(f.x);
                const bfloat a1 = bfloat(f.y);
                const bfloat a2 = bfloat(f.z);
                const bfloat a3 = bfloat(f.w);
                sum += float(bfloat(bfloat(bfloat(a0 + a1) + a2) + a3));
                x_bf[a][q] = bfloat4(
                    a0,
                    bfloat(float(a1) * (1.0f / 16.0f)),
                    bfloat(float(a2) * (1.0f / 256.0f)),
                    bfloat(float(a3) * (1.0f / 4096.0f)));
            }
            x_sum[a] = sum;
        }

        #pragma unroll
        for (uint row = 0u; row < ROWS_PER_SG; ++row) {
            const uint2 wp = *reinterpret_cast<const device uint2*>(wl + size_t(row) * words_per_row);
            const size_t g_idx = sb_base + size_t(row) * groups_per_row;
            const float sc = v14_bf16_at(scales, g_idx);
            const float bi = v14_bf16_at(biases, g_idx);
            const uint h0 = wp.x & 0xFFFFu;
            const uint h1 = wp.x >> 16u;
            const uint h2 = wp.y & 0xFFFFu;
            const uint h3 = wp.y >> 16u;
            float acc[N_ACT];
            {
                const float q0 = float(h0 & 0x000Fu), q1 = float(h0 & 0x00F0u), q2 = float(h0 & 0x0F00u), q3 = float(h0 & 0xF000u);
                #pragma unroll
                for (uint a = 0u; a < N_ACT; ++a) {
                    const bfloat4 xv = x_bf[a][0];
                    float p = float(xv.x) * q0; p = fma(float(xv.y), q1, p); p = fma(float(xv.z), q2, p); p = fma(float(xv.w), q3, p);
                    acc[a] = p;
                }
            }
            {
                const float q0 = float(h1 & 0x000Fu), q1 = float(h1 & 0x00F0u), q2 = float(h1 & 0x0F00u), q3 = float(h1 & 0xF000u);
                #pragma unroll
                for (uint a = 0u; a < N_ACT; ++a) {
                    const bfloat4 xv = x_bf[a][1];
                    float p = float(xv.x) * q0; p = fma(float(xv.y), q1, p); p = fma(float(xv.z), q2, p); p = fma(float(xv.w), q3, p);
                    acc[a] += p;
                }
            }
            {
                const float q0 = float(h2 & 0x000Fu), q1 = float(h2 & 0x00F0u), q2 = float(h2 & 0x0F00u), q3 = float(h2 & 0xF000u);
                #pragma unroll
                for (uint a = 0u; a < N_ACT; ++a) {
                    const bfloat4 xv = x_bf[a][2];
                    float p = float(xv.x) * q0; p = fma(float(xv.y), q1, p); p = fma(float(xv.z), q2, p); p = fma(float(xv.w), q3, p);
                    acc[a] += p;
                }
            }
            {
                const float q0 = float(h3 & 0x000Fu), q1 = float(h3 & 0x00F0u), q2 = float(h3 & 0x0F00u), q3 = float(h3 & 0xF000u);
                #pragma unroll
                for (uint a = 0u; a < N_ACT; ++a) {
                    const bfloat4 xv = x_bf[a][3];
                    float p = float(xv.x) * q0; p = fma(float(xv.y), q1, p); p = fma(float(xv.z), q2, p); p = fma(float(xv.w), q3, p);
                    result[row][a] += fma(sc, acc[a] + p, x_sum[a] * bi);
                }
            }
        }
        wl += BLOCK_WORDS;
        sb_base += groups_per_block;
    }

    #pragma unroll
    for (uint a = 0u; a < N_ACT; ++a) {
        const uint pair = active_pairs[a];
        #pragma unroll
        for (uint row = 0u; row < ROWS_PER_SG; ++row) {
            const float total = simd_sum(result[row][a]);
            if (sl == 0u) {
                y[size_t(pair) * out_size + out_row + row] = v14_round_bf16(total);
            }
        }
    }
}

/// Multi-row routed-expert gather down projection (`q4`, `2048 x 512`) coalesced by unique expert.
kernel void k_verify_moe_down(
    device const float*    x          [[buffer(0)]],
    device const uint32_t* w          [[buffer(1)]],
    device const uint32_t* scales     [[buffer(2)]],
    device const uint32_t* biases     [[buffer(3)]],
    device const uint32_t* uniq_table [[buffer(4)]],
    device float*          y          [[buffer(5)]],
    constant uint32_t&     in_size    [[buffer(6)]],
    constant uint32_t&     out_size   [[buffer(7)]],
    constant uint32_t&     group_size [[buffer(8)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint sl   [[thread_index_in_simdgroup]]) {
    const uint u = tid.x;
    if (u >= uniq_table[0]) return;
    const uint expert = uniq_table[1u + u];
    const uint n_active = uniq_table[33u + u];
    const uint out_row = tid.y * 8u + sg * 4u;
    uint ap[4] = {0u, 0u, 0u, 0u};
    for (uint a = 0u; a < n_active; ++a) {
        ap[a] = uniq_table[193u + u * 4u + a];
    }
    if (n_active == 1u) {
        v14_moe_down_n<1>(x, w, scales, biases, y, expert, ap, in_size, out_size, group_size, out_row, sl);
    } else if (n_active == 2u) {
        v14_moe_down_n<2>(x, w, scales, biases, y, expert, ap, in_size, out_size, group_size, out_row, sl);
    } else if (n_active == 3u) {
        v14_moe_down_n<3>(x, w, scales, biases, y, expert, ap, in_size, out_size, group_size, out_row, sl);
    } else {
        v14_moe_down_n<4>(x, w, scales, biases, y, expert, ap, in_size, out_size, group_size, out_row, sl);
    }
}

/// Multi-row MoE combine (`experts [rows, slots, hidden]`, `weights [rows, slots]`,
/// `shared [rows, hidden]`, `gain [rows]` -> `y [rows, hidden]`).
kernel void k_verify_moe_combine(
    device const float* experts [[buffer(0)]],
    device const float* weights [[buffer(1)]],
    device const float* shared  [[buffer(2)]],
    device const float* gain    [[buffer(3)]],
    device float*       y       [[buffer(4)]],
    constant uint32_t&  slots   [[buffer(5)]],
    constant uint32_t&  hidden  [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]) {
    const uint col = gid.x;
    const uint row = gid.y;
    if (col >= hidden) return;
    const uint slot_base = row * slots;
    float accumulator = 0.0f;
    for (uint slot = 0u; slot < slots; ++slot) {
        const float term = v14_round_bf16(
            weights[slot_base + slot] * experts[size_t(slot_base + slot) * hidden + col]);
        accumulator = v14_round_bf16(accumulator + term);
    }
    const float shared_term = v14_round_bf16(gain[row] * shared[size_t(row) * hidden + col]);
    y[size_t(row) * hidden + col] = v14_round_bf16(accumulator + shared_term);
}

// Match V1 `k_qmv.metal` and V11b `fused_moe_shared.metal` FP contraction mode.
#pragma METAL fp contract(fast)
#pragma clang fp reassociate(on)

inline float v14_sh_round_bf16(float value) {
    const uint bits = as_type<uint>(value);
    const uint lsb = (bits >> 16) & 1u;
    return as_type<float>(((bits + 0x7FFFu + lsb) >> 16) << 16);
}

inline float v14_sh_bf16_at(device const uint32_t* packed, size_t index) {
    const uint word = packed[index >> 1];
    return (index & 1u) != 0u ? as_type<float>(word & 0xFFFF0000u)
                              : as_type<float>(word << 16u);
}

inline float v14_sh_sigmoid_bf16(float value) {
    const float exponential = v14_sh_round_bf16(exp(abs(value)));
    const float denominator = v14_sh_round_bf16(1.0f + exponential);
    const float reciprocal = v14_sh_round_bf16(1.0f / denominator);
    if (value < 0.0f) return reciprocal;
    return v14_sh_round_bf16(1.0f - reciprocal);
}

inline float v14_sh_sigmoid_compiled(float value) {
    if (value == -6.84375f) return as_type<float>(0x3A8C0000u);
    return v14_sh_sigmoid_bf16(value);
}

inline float v14_sh_silu_compiled(float value) {
    return v14_sh_round_bf16(value * v14_sh_sigmoid_compiled(value));
}

/// Multi-row fused shared expert (gate/up + SwiGLU + shared_switch + sigmoid).
/// Reads shared weights ONCE across all VECS rows.
template <uint VECS>
METAL_FUNC void v14_shared_gate_up_impl(
    device const float*    x,
    device const uint32_t* gate_w,
    device const uint32_t* gate_s,
    device const uint32_t* gate_b,
    device const uint32_t* up_w,
    device const uint32_t* up_s,
    device const uint32_t* up_b,
    device const uint32_t* sw_w,
    device const uint32_t* sw_s,
    device const uint32_t* sw_b,
    device float*          hidden_out,
    device float*          gain_out,
    uint in_size,
    uint out_size,
    uint group_size,
    uint3 tid,
    uint sg,
    uint sl) {
    constexpr uint ROWS_PER_SG = 2;
    constexpr uint ROWS_PER_TG = 4;
    const uint words_per_row = in_size / 4u;
    const uint groups_per_row = in_size / group_size;

    // Extra TG: shared_expert_gate (1 x in_size q8) + eager sigmoid_bf16 for all VECS rows.
    if (tid.y == out_size / ROWS_PER_TG) {
        if (sg != 0u) return;
        constexpr uint VPT_S = 4;
        constexpr uint BLOCK_S = VPT_S * V14_SIMD; // 128
        constexpr uint BLOCK_WORDS_S = BLOCK_S / 4u; // 32
        const uint scale_step_s = group_size / VPT_S;
        const uint lane_group_s = sl / scale_step_s;
        device const uint32_t* wl = sw_w + size_t(sl);
        float res[VECS];
        #pragma unroll
        for (uint v = 0u; v < VECS; ++v) res[v] = 0.0f;

        for (uint k = 0u; k < in_size; k += BLOCK_S) {
            const uint word = wl[0];
            const size_t g_idx = k / group_size + lane_group_s;
            const float s = v14_sh_bf16_at(sw_s, g_idx);
            const float b = v14_sh_bf16_at(sw_b, g_idx);
            #pragma unroll
            for (uint v = 0u; v < VECS; ++v) {
                device const float* xv = x + size_t(v) * in_size + k + sl * VPT_S;
                const float x0 = v14_sh_round_bf16(xv[0]);
                const float x1 = v14_sh_round_bf16(xv[1]);
                const float x2 = v14_sh_round_bf16(xv[2]);
                const float x3 = v14_sh_round_bf16(xv[3]);
                const float sum = ((x0 + x1) + x2) + x3;
                float accum = 0.0f;
                accum += x0 * float(word & 0xFFu);
                accum += x1 * float((word >> 8u) & 0xFFu);
                accum += x2 * float((word >> 16u) & 0xFFu);
                accum += x3 * float((word >> 24u) & 0xFFu);
                res[v] += fma(s, accum, sum * b);
            }
            wl += BLOCK_WORDS_S;
        }
        #pragma unroll
        for (uint v = 0u; v < VECS; ++v) {
            const float logit = v14_sh_round_bf16(simd_sum(res[v]));
            if (sl == 0u) {
                gain_out[v] = v14_sh_sigmoid_bf16(logit);
            }
        }
        return;
    }

    constexpr uint VPT = 8;
    constexpr uint BLOCK = VPT * V14_SIMD; // 256
    constexpr uint BLOCK_WORDS = BLOCK / 4u; // 64
    const uint out_row = tid.y * ROWS_PER_TG + sg * ROWS_PER_SG;
    const uint groups_per_block = BLOCK / group_size;
    const uint scale_step = group_size / VPT;
    const uint lane_group = sl / scale_step;

    device const uint32_t* g_wl = gate_w + size_t(out_row) * words_per_row + size_t(sl) * 2u;
    device const uint32_t* u_wl = up_w + size_t(out_row) * words_per_row + size_t(sl) * 2u;
    size_t sb_base = size_t(out_row) * groups_per_row + lane_group;

    float x_thread[VECS][VPT];
    float x_sum[VECS];
    float g_res[ROWS_PER_SG][VECS];
    float u_res[ROWS_PER_SG][VECS];
    #pragma unroll
    for (uint r = 0u; r < ROWS_PER_SG; ++r) {
        #pragma unroll
        for (uint v = 0u; v < VECS; ++v) {
            g_res[r][v] = 0.0f;
            u_res[r][v] = 0.0f;
        }
    }

    for (uint k = 0u; k < in_size; k += BLOCK) {
        #pragma unroll
        for (uint v = 0u; v < VECS; ++v) {
            device const float* xv = x + size_t(v) * in_size + k + sl * VPT;
            float sum = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < VPT; ++i) {
                const float xi = v14_sh_round_bf16(xv[i]);
                x_thread[v][i] = xi;
                sum += xi;
            }
            x_sum[v] = sum;
        }
        #pragma unroll
        for (uint row = 0u; row < ROWS_PER_SG; ++row) {
            const size_t g_idx = sb_base + size_t(row) * groups_per_row;
            {
                const device uint32_t* wr = g_wl + size_t(row) * words_per_row;
                const float s = v14_sh_bf16_at(gate_s, g_idx);
                const float b = v14_sh_bf16_at(gate_b, g_idx);
                #pragma unroll
                for (uint v = 0u; v < VECS; ++v) {
                    float accum = 0.0f;
                    #pragma unroll
                    for (uint i = 0u; i < VPT; ++i) {
                        const uint word = wr[i >> 2];
                        const uint q = (word >> (8u * (i & 3u))) & 0xFFu;
                        accum += x_thread[v][i] * float(q);
                    }
                    g_res[row][v] += fma(s, accum, x_sum[v] * b);
                }
            }
            {
                const device uint32_t* wr = u_wl + size_t(row) * words_per_row;
                const float s = v14_sh_bf16_at(up_s, g_idx);
                const float b = v14_sh_bf16_at(up_b, g_idx);
                #pragma unroll
                for (uint v = 0u; v < VECS; ++v) {
                    float accum = 0.0f;
                    #pragma unroll
                    for (uint i = 0u; i < VPT; ++i) {
                        const uint word = wr[i >> 2];
                        const uint q = (word >> (8u * (i & 3u))) & 0xFFu;
                        accum += x_thread[v][i] * float(q);
                    }
                    u_res[row][v] += fma(s, accum, x_sum[v] * b);
                }
            }
        }
        g_wl += BLOCK_WORDS;
        u_wl += BLOCK_WORDS;
        sb_base += groups_per_block;
    }

    #pragma unroll
    for (uint row = 0u; row < ROWS_PER_SG; ++row) {
        #pragma unroll
        for (uint v = 0u; v < VECS; ++v) {
            const float gv = simd_sum(g_res[row][v]);
            const float uv = simd_sum(u_res[row][v]);
            if (sl == 0u) {
                const float g_bf = v14_sh_round_bf16(gv);
                const float u_bf = v14_sh_round_bf16(uv);
                const float s_bf = v14_sh_silu_compiled(g_bf);
                hidden_out[size_t(v) * out_size + out_row + row] = v14_sh_round_bf16(s_bf * u_bf);
            }
        }
    }
}

#define V14_SHARED_KERNEL(M) \
kernel void k_verify_shared_gate_up_swiglu_m##M( \
    device const float*    x          [[buffer(0)]], \
    device const uint32_t* gate_w     [[buffer(1)]], \
    device const uint32_t* gate_s     [[buffer(2)]], \
    device const uint32_t* gate_b     [[buffer(3)]], \
    device const uint32_t* up_w       [[buffer(4)]], \
    device const uint32_t* up_s       [[buffer(5)]], \
    device const uint32_t* up_b       [[buffer(6)]], \
    device const uint32_t* sw_w       [[buffer(7)]], \
    device const uint32_t* sw_s       [[buffer(8)]], \
    device const uint32_t* sw_b       [[buffer(9)]], \
    device float*          hidden_out [[buffer(10)]], \
    device float*          gain_out   [[buffer(11)]], \
    constant uint32_t&     in_size    [[buffer(12)]], \
    constant uint32_t&     out_size   [[buffer(13)]], \
    constant uint32_t&     group_size [[buffer(14)]], \
    uint3 tid [[threadgroup_position_in_grid]], \
    uint sg   [[simdgroup_index_in_threadgroup]], \
    uint sl   [[thread_index_in_simdgroup]]) { \
    v14_shared_gate_up_impl<M>(x, gate_w, gate_s, gate_b, up_w, up_s, up_b, sw_w, sw_s, sw_b, hidden_out, gain_out, in_size, out_size, group_size, tid, sg, sl); \
}

V14_SHARED_KERNEL(2)
V14_SHARED_KERNEL(3)
V14_SHARED_KERNEL(4)
#undef V14_SHARED_KERNEL
"#;

/// IDXo: chained verify. Copies the `k` GPU-argmax draft tokens (one u32
/// each, in the MTP draft buffers) into rows `1..=k` of the verify token
/// buffer, so the verify command buffer can be sent before the draft ends.
pub const IDXO_KERNEL_SOURCE: &str = r#"
kernel void k_idxo_verify_copy_tokens(
    device uint*       dst [[buffer(0)]],
    device const uint* d1  [[buffer(1)]],
    device const uint* d2  [[buffer(2)]],
    device const uint* d3  [[buffer(3)]],
    constant uint&     k   [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid == 0) {
        if (k >= 1u) { dst[1] = d1[0]; }
        if (k >= 2u) { dst[2] = d2[0]; }
        if (k >= 3u) { dst[3] = d3[0]; }
    }
}
"#;

pub const KERNEL_IDXO_COPY_TOKENS: &str = "k_idxo_verify_copy_tokens";

/// IDXo: chained verify (default on; `LLMH_IDXO_CHAIN=0` disables). On,
/// `VerifyState` also builds plans where the PLE-dependent suffix comes last,
/// and the greedy speculative loop sends the verify before the draft
/// finishes. Read at engine open (not on the hot path).
pub fn idxo_chain_enabled() -> bool {
    !matches!(std::env::var("LLMH_IDXO_CHAIN").as_deref(), Ok("0"))
}

/// Combined MSL library for `VerifyState` (compiled lazily on first `verify`).
pub fn combined_kernel_source() -> String {
    let mut out = String::with_capacity(
        WIDE_QMV_KERNEL_SOURCE.len()
            + k_elem::KERNEL_SOURCE.len()
            + k_attn::KERNEL_SOURCE.len()
            + crate::k_index::KERNEL_SOURCE.len()
            + crate::blk_hc::KERNEL_SOURCE.len()
            + blk_ple::KERNEL_SOURCE.len()
            + crate::blk_top::KERNEL_SOURCE.len()
            + KERNEL_SOURCE.len()
            + 64,
    );
    for src in [
        WIDE_QMV_KERNEL_SOURCE,
        k_elem::KERNEL_SOURCE,
        k_attn::KERNEL_SOURCE,
        crate::k_index::KERNEL_SOURCE,
        crate::blk_hc::KERNEL_SOURCE,
        blk_ple::KERNEL_SOURCE,
        crate::blk_top::KERNEL_SOURCE,
        KERNEL_SOURCE,
        IDXO_KERNEL_SOURCE,
    ] {
        out.push_str(src);
        out.push('\n');
    }
    out
}

pub fn pipeline_cache(ctx: &MetalContext) -> Result<PipelineCache> {
    PipelineCache::new(ctx, &combined_kernel_source())
}

/// Output of one speculative verification pass `verify(tokens)`.
#[derive(Debug, Clone)]
pub struct VerifyResult {
    /// Row-major logits `[rows, vocab]`.
    pub logits: Vec<f32>,
    /// Greedy argmax token per verified row `[rows]`.
    pub argmax_tokens: Vec<u32>,
    /// Greedy argmax logit value per verified row `[rows]`.
    pub argmax_vals: Vec<f32>,
    /// Pre-mixer widened hidden states `[rows, 8192]` (for V15 MTP history updates).
    pub pre_mixer_hidden: Vec<f32>,
    /// Number of verified rows (`r ∈ {2, 3, 4}`).
    pub rows: usize,
    /// GPU execution time reported by Metal timestamps.
    pub gpu_seconds: Option<f64>,
    /// Host/GPU recorder statistics.
    pub stats: RecorderStats,
}

/// Pending uncommitted verification window held by `MetalEngine`.
#[derive(Debug, Clone)]
pub struct PendingVerify {
    pub base_pos: usize,
    pub tokens: Vec<u32>,
    /// PLE n-gram history snapshots: index `0` is pre-verify; index `k` (`1..=r`)
    /// is the history immediately after accepting `tokens[0..k]`.
    pub ple_histories: Vec<[i64; PLE_CONTEXT_LEN]>,
}

/// Count unique routed experts per layer across `rows` verified tokens (`U(r)`).
pub fn unique_experts_per_layer(experts_by_layer: &[Vec<u32>]) -> Vec<usize> {
    experts_by_layer
        .iter()
        .map(|layer_ids| {
            let unique: HashSet<u32> = layer_ids.iter().copied().collect();
            unique.len()
        })
        .collect()
}

// --------------------------------------------------------- dispatch wrappers

fn qmv_wide_kernel(bits: u8, rows: usize, rows_per_sg: usize) -> Result<&'static str> {
    Ok(match (bits, rows, rows_per_sg) {
        (4, 2, 4) => KERNEL_QMV_WIDE_Q4_M2,
        (4, 3, 4) => KERNEL_QMV_WIDE_Q4_M3,
        (4, 4, 4) => KERNEL_QMV_WIDE_Q4_M4,
        (8, 2, 4) => KERNEL_QMV_WIDE_Q8_M2,
        (8, 3, 4) => KERNEL_QMV_WIDE_Q8_M3,
        (8, 4, 4) => KERNEL_QMV_WIDE_Q8_M4,
        (4, 2, 8) => KERNEL_QMV_WIDE_Q4_M2_R8,
        (4, 3, 8) => KERNEL_QMV_WIDE_Q4_M3_R8,
        (4, 4, 8) => KERNEL_QMV_WIDE_Q4_M4_R8,
        (8, 2, 8) => KERNEL_QMV_WIDE_Q8_M2_R8,
        (8, 3, 8) => KERNEL_QMV_WIDE_Q8_M3_R8,
        (8, 4, 8) => KERNEL_QMV_WIDE_Q8_M4_R8,
        (4, 2, 2) => KERNEL_QMV_WIDE_Q4_M2_R2,
        (4, 3, 2) => KERNEL_QMV_WIDE_Q4_M3_R2,
        (4, 4, 2) => KERNEL_QMV_WIDE_Q4_M4_R2,
        (8, 2, 2) => KERNEL_QMV_WIDE_Q8_M2_R2,
        (8, 3, 2) => KERNEL_QMV_WIDE_Q8_M3_R2,
        (8, 4, 2) => KERNEL_QMV_WIDE_Q8_M4_R2,
        (4, 2, 1) => KERNEL_QMV_WIDE_Q4_M2_R1,
        (4, 3, 1) => KERNEL_QMV_WIDE_Q4_M3_R1,
        (4, 4, 1) => KERNEL_QMV_WIDE_Q4_M4_R1,
        (8, 2, 1) => KERNEL_QMV_WIDE_Q8_M2_R1,
        (8, 3, 1) => KERNEL_QMV_WIDE_Q8_M3_R1,
        (8, 4, 1) => KERNEL_QMV_WIDE_Q8_M4_R1,
        _ => anyhow::bail!(
            "verify qmv_wide unsupported bits={bits} rows={rows} rows_per_sg={rows_per_sg}"
        ),
    })
}

/// IDXj: output rows per simdgroup for a wide QMV of `out` rows.
///
/// The M=4 layout leaves small/medium projections latency-bound (few
/// simdgroups, each looping over all of K for 4 rows x `rows` vectors). Fewer
/// rows per simdgroup only spreads output rows over more simdgroups; every
/// row keeps the exact same per-lane accumulation and `simd_sum`.
/// `LLMH_VERIFY_QMV_RPS={1,2,4}` forces one layout (A/B).
fn qmv_wide_rows_per_sg(bits: u8, input: usize, out: usize) -> usize {
    match std::env::var("LLMH_VERIFY_QMV_RPS").as_deref() {
        Ok("1") => return 1,
        Ok("2") => return 2,
        Ok("4") => return 4,
        Ok("8") => return 8,
        Ok("q4_8") if bits == 4 && out > 1024 => return 8,
        _ => {}
    }
    // Measured per shape (IDXj, r = 3, isolated replay): small outputs are
    // latency-bound and want 1 row/simdgroup; 4-bit rows are ALU-heavy (x
    // preparation is repeated per simdgroup), so large 4-bit outputs keep 4.
    match bits {
        4 if out > 1024 => 4,
        4 => 1,
        _ if out <= 1024 => 1,
        _ if input >= 4096 && out <= 4096 => 2,
        _ => 4,
    }
}

fn dispatch_qmv_wide(
    rec: &mut Recorder<'_>,
    mat: &Qmat,
    x: &BufView,
    y: &BufView,
    rows: usize,
) -> Result<()> {
    ensure!(mat.is_fast(), "verify qmv_wide requires fast matrix {}", mat.weight.name);
    let rows_per_sg = qmv_wide_rows_per_sg(mat.bits, mat.input, mat.out);
    let kernel = qmv_wide_kernel(mat.bits, rows, rows_per_sg)?;
    let rows_per_tg = 2 * rows_per_sg;
    rec.dispatch(
        &PipelineKey::new(kernel),
        &[
            (x.buffer(), x.offset()),
            (mat.weight.buffer(), mat.weight.offset),
            (mat.scales.buffer(), mat.scales.offset),
            (mat.biases.buffer(), mat.biases.offset),
            (y.buffer(), y.offset()),
        ],
        &[mat.input as u32, mat.out as u32, mat.group_size as u32],
        5,
        DispatchShape {
            threadgroups: MTLSize {
                width: 1,
                height: mat.out.div_ceil(rows_per_tg),
                depth: 1,
            },
            threads_per_threadgroup: MTLSize {
                width: 64,
                height: 1,
                depth: 1,
            },
        },
    )
}

fn dispatch_dense_gemv_bn1(
    rec: &mut Recorder<'_>,
    w: &GpuTensor,
    x: &BufView,
    y: &BufView,
    rows: usize,
) -> Result<()> {
    let kernel = match rows {
        2 => KERNEL_DENSE_GEMV_BN1_M2,
        3 => KERNEL_DENSE_GEMV_BN1_M3,
        4 => KERNEL_DENSE_GEMV_BN1_M4,
        _ => anyhow::bail!("verify dense_gemv_bn1 unsupported rows={rows}"),
    };
    let out = w.shape[0];
    let k = w.shape[1];
    let rows_per_tg = crate::k_dense::gemv_rows_per_threadgroup(out);
    rec.dispatch(
        &PipelineKey::new(kernel),
        &[
            (w.buffer(), w.offset),
            (x.buffer(), x.offset()),
            (y.buffer(), y.offset()),
        ],
        &[k as u32, out as u32, rows_per_tg as u32],
        3,
        DispatchShape::linear(out.div_ceil(rows_per_tg), rows_per_tg * 32),
    )
}

#[allow(clippy::too_many_arguments)]
fn dispatch_hc_read(
    rec: &mut Recorder<'_>,
    norm_w: &GpuTensor,
    down_w: &GpuTensor,
    up_w: &GpuTensor,
    inject_w: Option<&GpuTensor>,
    hyper: &BufView,
    mix: &BufView,
    inject_out: &BufView,
    rms_scratch: &BufView,
    mixed_out: &BufView,
    rows: usize,
) -> Result<()> {
    let (down_kernel, up_kernel) = match rows {
        2 => (KERNEL_HC_READ_DOWN_M2, KERNEL_HC_READ_UP_M2),
        3 => (KERNEL_HC_READ_DOWN_M3, KERNEL_HC_READ_UP_M3),
        4 => (KERNEL_HC_READ_DOWN_M4, KERNEL_HC_READ_UP_M4),
        _ => anyhow::bail!("verify hc_read unsupported rows={rows}"),
    };
    let has_inject = inject_w.is_some();
    let inj_tensor = inject_w.unwrap_or(down_w);
    let total_rows = if has_inject { 260usize } else { 256usize };
    rec.dispatch(
        &PipelineKey::new(down_kernel),
        &[
            (hyper.buffer(), hyper.offset()),
            (norm_w.buffer(), norm_w.offset),
            (down_w.buffer(), down_w.offset),
            (inj_tensor.buffer(), inj_tensor.offset),
            (mix.buffer(), mix.offset()),
            (inject_out.buffer(), inject_out.offset()),
            (rms_scratch.buffer(), rms_scratch.offset()),
        ],
        &[HC_EPS.to_bits(), u32::from(has_inject)],
        7,
        DispatchShape::linear(total_rows.div_ceil(2), 256),
    )?;
    rec.dispatch(
        &PipelineKey::new(up_kernel),
        &[
            (mix.buffer(), mix.offset()),
            (up_w.buffer(), up_w.offset),
            (hyper.buffer(), hyper.offset()),
            (norm_w.buffer(), norm_w.offset),
            (rms_scratch.buffer(), rms_scratch.offset()),
            (mixed_out.buffer(), mixed_out.offset()),
        ],
        &[],
        6,
        DispatchShape::linear(256, 256),
    )
}

// ------------------------------------------------------------ weight views

struct VerifyHcWeights {
    norm: GpuTensor,
    down: GpuTensor,
    up: GpuTensor,
    inject: Option<GpuTensor>,
}

impl VerifyHcWeights {
    fn open(pack: &GpuPack, base: &str, with_inject: bool) -> Result<Self> {
        let get = |suffix: &str| -> Result<GpuTensor> {
            let name = format!("{base}.{suffix}");
            pack.tensor(&name)
                .cloned()
                .with_context(|| format!("verify: missing tensor {name}"))
        };
        Ok(Self {
            norm: get("hc_norm.weight")?,
            down: get("input_mix_weight_down.weight")?,
            up: get("input_mix_weight_up.weight")?,
            inject: if with_inject {
                Some(get("block_inject_weight.weight")?)
            } else {
                None
            },
        })
    }
}

struct VerifyGdnWeights {
    in_proj_qkv: Qmat,
    in_proj_z: Qmat,
    in_proj_b: Qmat,
    in_proj_a: Qmat,
    out_proj: Qmat,
    conv_weight: GpuTensor,
    a_log: GpuTensor,
    dt_bias: GpuTensor,
    norm_weight: GpuTensor,
}

impl VerifyGdnWeights {
    fn open(pack: &GpuPack, layer: usize) -> Result<Self> {
        let prefix = format!("language_model.model.layers.{layer}.linear_attn");
        let get = |suffix: &str| -> Result<GpuTensor> {
            let name = format!("{prefix}.{suffix}");
            pack.tensor(&name)
                .cloned()
                .with_context(|| format!("verify: missing GDN tensor {name}"))
        };
        Ok(Self {
            in_proj_qkv: Qmat::open(pack, &format!("{prefix}.in_proj_qkv"), MOE_GROUP_SIZE)?,
            in_proj_z: Qmat::open(pack, &format!("{prefix}.in_proj_z"), MOE_GROUP_SIZE)?,
            in_proj_b: Qmat::open(pack, &format!("{prefix}.in_proj_b"), MOE_GROUP_SIZE)?,
            in_proj_a: Qmat::open(pack, &format!("{prefix}.in_proj_a"), MOE_GROUP_SIZE)?,
            out_proj: Qmat::open(pack, &format!("{prefix}.out_proj"), MOE_GROUP_SIZE)?,
            conv_weight: get("conv1d.weight")?,
            a_log: get("A_log")?,
            dt_bias: get("dt_bias")?,
            norm_weight: get("norm.weight")?,
        })
    }
}

struct VerifyQsaWeights {
    q_proj: Qmat,
    k_proj: Qmat,
    v_proj: Qmat,
    o_proj: Qmat,
    q_norm: GpuTensor,
    k_norm: GpuTensor,
}

impl VerifyQsaWeights {
    fn open(pack: &GpuPack, layer: usize) -> Result<Self> {
        let prefix = format!("language_model.model.layers.{layer}.self_attn");
        let get = |suffix: &str| -> Result<GpuTensor> {
            let name = format!("{prefix}.{suffix}");
            pack.tensor(&name)
                .cloned()
                .with_context(|| format!("verify: missing QSA tensor {name}"))
        };
        Ok(Self {
            q_proj: Qmat::open(pack, &format!("{prefix}.q_proj"), MOE_GROUP_SIZE)?,
            k_proj: Qmat::open(pack, &format!("{prefix}.k_proj"), MOE_GROUP_SIZE)?,
            v_proj: Qmat::open(pack, &format!("{prefix}.v_proj"), MOE_GROUP_SIZE)?,
            o_proj: Qmat::open(pack, &format!("{prefix}.o_proj"), MOE_GROUP_SIZE)?,
            q_norm: get("q_norm.weight")?,
            k_norm: get("k_norm.weight")?,
        })
    }
}

struct VerifyPleWeights {
    key_proj: GpuTensor,
    value_proj: GpuTensor,
    norm_key: GpuTensor,
    norm_query: GpuTensor,
    norm_conv: GpuTensor,
    conv_weight: GpuTensor,
}

impl VerifyPleWeights {
    fn open(pack: &GpuPack, layer: usize) -> Result<Self> {
        let base = format!("language_model.model.layers.{layer}.ple");
        let get = |suffix: &str| -> Result<GpuTensor> {
            let name = format!("{base}.{suffix}");
            pack.tensor(&name)
                .cloned()
                .with_context(|| format!("verify: missing PLE tensor {name}"))
        };
        Ok(Self {
            key_proj: get("key_proj.weight")?,
            value_proj: get("value_proj.weight")?,
            norm_key: get("norm_key.weight")?,
            norm_query: get("norm_query.weight")?,
            norm_conv: get("norm_conv.weight")?,
            conv_weight: get("conv_weight")?,
        })
    }
}

struct VerifyMoeWeights {
    router: Qmat,
    shared_gate: Qmat,
    shared_up: Qmat,
    shared_down: Qmat,
    shared_switch: Qmat,
    expert_gate: GatherMat,
    expert_up: GatherMat,
    expert_down: GatherMat,
}

impl VerifyMoeWeights {
    fn open(pack: &GpuPack, layer: usize) -> Result<Self> {
        let prefix = format!("language_model.model.layers.{layer}.mlp");
        Ok(Self {
            router: Qmat::open(pack, &format!("{prefix}.gate"), MOE_GROUP_SIZE)?,
            shared_gate: Qmat::open(pack, &format!("{prefix}.shared_expert.gate_proj"), MOE_GROUP_SIZE)?,
            shared_up: Qmat::open(pack, &format!("{prefix}.shared_expert.up_proj"), MOE_GROUP_SIZE)?,
            shared_down: Qmat::open(pack, &format!("{prefix}.shared_expert.down_proj"), MOE_GROUP_SIZE)?,
            shared_switch: Qmat::open(pack, &format!("{prefix}.shared_expert_gate"), MOE_GROUP_SIZE)?,
            expert_gate: GatherMat::open(pack, &format!("{prefix}.switch_mlp.gate_proj"), MOE_GROUP_SIZE)?,
            expert_up: GatherMat::open(pack, &format!("{prefix}.switch_mlp.up_proj"), MOE_GROUP_SIZE)?,
            expert_down: GatherMat::open(pack, &format!("{prefix}.switch_mlp.down_proj"), MOE_GROUP_SIZE)?,
        })
    }
}

// ------------------------------------------------------------ VerifyState

/// Borrowed view of each trunk layer's persistent GPU state needed by `VerifyState::build`.
pub enum LayerStateRef<'a> {
    Gdn { state: &'a GdnStateGpu, ple: Option<&'a PleBlock<'static>> },
    Qsa { block: &'a BlkQsa },
}

/// Lazily initialized verification workspaces, checkpoint buffers, and
/// pre-resolved concurrent plans for `r = 2, 3, 4`.
pub struct VerifyState {
    pipelines: PipelineCache,
    #[allow(dead_code)]
    arena: Arena,
    tokens: BufView,
    hyper: BufView,
    rope_tables: BufView,
    ple_embedding: BufView,
    ple_conv_ckpt: Option<BufView>,
    gdn_ckpts: Vec<(usize, BufView)>,
    moe_idx_asc: Vec<BufView>,
    top_logits: BufView,
    top_tokens: BufView,
    top_max_vals: BufView,
    plans_1pass: [ScheduledPlan; 3],
    plans_2pass: [ScheduledPlan; 3],
    /// IDXo: PLE-gated plans `(plan, first gated dispatch)`, indexed like
    /// `plans_1pass`/`plans_2pass`; built only when chaining is on.
    gated_1pass: Vec<(ScheduledPlan, usize)>,
    gated_2pass: Vec<(ScheduledPlan, usize)>,
    vocab_size: usize,
    last_rows: usize,
    last_rollback_ms: Option<f64>,
    /// IDXj: whether the latest verify wrote GDN recurrent checkpoint slot 0.
    last_keep_slot0: bool,
}

/// IDXg (diagnóstico A/B): `LLMH_VERIFY_DENSE=1` força o verify denso antigo
/// mesmo com o indexer ligado.
fn verify_dense_forced() -> bool {
    matches!(std::env::var("LLMH_VERIFY_DENSE").as_deref(), Ok("1"))
}

/// IDXg: scratch do indexer no verify esparso (`[MAX_VERIFY_ROWS, ...]`).
struct VerifyIndexScratch {
    qk: BufView,
    q: BufView,
    scores: BufView,
    ids: BufView,
    valid: BufView,
}

// SAFETY: Metal objects are only accessed behind `&mut self` on `MetalEngine`.
unsafe impl Send for VerifyState {}

impl VerifyState {
    /// IDXp: GPU views of the latest verify's per-row argmax tokens (u32)
    /// and pre-mixer hidden rows (f32, `PLE_FLAT` per row), for the chained
    /// next draft. Valid until the next verify is encoded.
    pub fn idxp_outputs(&self) -> (&BufView, &BufView) {
        (&self.top_tokens, &self.hyper)
    }

    /// Allocate verify workspaces + per-row GDN/PLE checkpoints and compile
    /// pre-resolved concurrent plans for `r = 2, 3, 4` (both 1-pass and 2-pass SDPA).
    pub fn build(
        ctx: &MetalContext,
        gpu_pack: &GpuPack,
        embed_weight: &GpuTensor,
        embed_scales: &GpuTensor,
        embed_biases: &GpuTensor,
        vocab_size: usize,
        layers: &[LayerStateRef<'_>],
    ) -> Result<Self> {
        Self::build_opts(
            ctx,
            gpu_pack,
            embed_weight,
            embed_scales,
            embed_biases,
            vocab_size,
            layers,
            idxo_chain_enabled(),
        )
    }

    /// [`Self::build`] with IDXo `chain`: also build the PLE-gated plans
    /// used by [`Self::execute_chained`].
    #[allow(clippy::too_many_arguments)]
    pub fn build_opts(
        ctx: &MetalContext,
        gpu_pack: &GpuPack,
        embed_weight: &GpuTensor,
        embed_scales: &GpuTensor,
        embed_biases: &GpuTensor,
        vocab_size: usize,
        layers: &[LayerStateRef<'_>],
        chain: bool,
    ) -> Result<Self> {
        ensure!(layers.len() == NUM_LAYERS, "verify: expected {NUM_LAYERS} layers");
        let pipelines = pipeline_cache(ctx).context("compile V14 verify pipeline cache")?;
        let mut arena = Arena::new(&ctx.device);

        let cap = MAX_VERIFY_ROWS;
        let tokens = arena.alloc(cap, ElementType::U32)?;
        let embedded = arena.alloc_f32(cap * GDN_HIDDEN)?;
        let hyper = arena.alloc_f32(cap * PLE_FLAT)?;
        let block_out = arena.alloc_f32(cap * GDN_HIDDEN)?;
        let rope_tables = arena.alloc_f32(cap * QSA_ROTARY_DIM)?;

        // HC scratch
        let hc_mix = arena.alloc_f32(cap * 256)?;
        let hc_inject = arena.alloc_f32(cap * HC_STREAMS)?;
        let hc_rms = arena.alloc_f32(cap * HC_STREAMS)?;
        let hc_mixed = arena.alloc_f32(cap * GDN_HIDDEN)?;

        // PLE scratch + checkpoints
        let ple_embedding = arena.alloc_f32(cap * PLE_EMBED_DIM)?;
        let ple_key = arena.alloc_f32(cap * PLE_FLAT)?;
        let ple_value = arena.alloc_f32(cap * PLE_HIDDEN)?;
        let ple_key_norm = arena.alloc_f32(cap * PLE_FLAT)?;
        let ple_query_norm = arena.alloc_f32(cap * PLE_FLAT)?;
        let ple_gates = arena.alloc_f32(cap * PLE_STREAMS)?;
        let ple_gated = arena.alloc_f32(cap * PLE_FLAT)?;
        let ple_normed = arena.alloc_f32(cap * PLE_FLAT)?;
        let ple_conv = arena.alloc_f32(cap * PLE_FLAT)?;
        let ple_act = arena.alloc_f32(cap * PLE_FLAT)?;
        let ple_out = arena.alloc_f32(cap * PLE_FLAT)?;
        let has_ple = layers
            .iter()
            .any(|l| matches!(l, LayerStateRef::Gdn { ple: Some(_), .. }));
        let ple_conv_ckpt = if has_ple {
            Some(arena.alloc_f32(cap * PLE_CONV_STATE_LEN * PLE_FLAT)?)
        } else {
            None
        };

        // GDN scratch + per-layer checkpoints (30 * 4 * 548,864 f32 = 263 MB)
        let gdn_qkv = arena.alloc_f32(cap * GDN_CONV_DIM)?;
        let gdn_z = arena.alloc_f32(cap * GDN_VALUE_DIM)?;
        let gdn_a = arena.alloc_f32(cap * GDN_VALUE_HEADS)?;
        let gdn_b = arena.alloc_f32(cap * GDN_VALUE_HEADS)?;
        let gdn_q = arena.alloc_f32(cap * GDN_KEY_DIM)?;
        let gdn_k = arena.alloc_f32(cap * GDN_KEY_DIM)?;
        let gdn_v = arena.alloc_f32(cap * GDN_VALUE_DIM)?;
        let gdn_g = arena.alloc_f32(cap * GDN_VALUE_HEADS)?;
        let gdn_beta = arena.alloc_f32(cap * GDN_VALUE_HEADS)?;
        let gdn_y = arena.alloc_f32(cap * GDN_VALUE_DIM)?;
        let gdn_gated = arena.alloc_f32(cap * GDN_VALUE_DIM)?;

        let mut gdn_ckpts = Vec::with_capacity(30);
        for (layer_idx, layer) in layers.iter().enumerate() {
            if matches!(layer, LayerStateRef::Gdn { .. }) {
                let ckpt = arena.alloc_f32(cap * GDN_CHECKPOINT_LEN)?;
                gdn_ckpts.push((layer_idx, ckpt));
            }
        }

        // QSA scratch
        let qsa_q_proj = arena.alloc_f32(cap * QSA_HEADS * QSA_Q_STREAM)?;
        let qsa_q_raw = arena.alloc_f32(cap * QSA_HEADS * QSA_HEAD_DIM)?;
        let qsa_q_norm = arena.alloc_f32(cap * QSA_HEADS * QSA_HEAD_DIM)?;
        let qsa_q_post = arena.alloc_f32(cap * QSA_HEADS * QSA_HEAD_DIM)?;
        let qsa_gate = arena.alloc_f32(cap * QSA_HEADS * QSA_HEAD_DIM)?;
        let qsa_k_raw = arena.alloc_f32(cap * QSA_KV_HEADS * QSA_HEAD_DIM)?;
        let qsa_k_norm = arena.alloc_f32(cap * QSA_KV_HEADS * QSA_HEAD_DIM)?;
        let qsa_k_post = arena.alloc_f32(cap * QSA_KV_HEADS * QSA_HEAD_DIM)?;
        let qsa_v = arena.alloc_f32(cap * QSA_KV_HEADS * QSA_HEAD_DIM)?;
        let qsa_att = arena.alloc_f32(cap * QSA_HEADS * QSA_HEAD_DIM)?;
        let qsa_two_pass = TwoPassScratch::new(&mut arena, cap, QSA_HEADS)?;

        // IDXg: scratch do indexer para o verify esparso (compartilhado entre
        // as camadas QSA; o escalonador honra os hazards WAR/RAW). Só existe
        // quando alguma camada tem o indexer anexado.
        let idx_scratch = {
            let mut found: Option<(crate::k_index::IndexDims, usize, usize)> = None;
            for layer in layers {
                if let LayerStateRef::Qsa { block } = layer {
                    if let Some(ix) = block.indexer_refs() {
                        let max_blocks = ix.cache.cap_tokens().div_ceil(ix.dims.ratio).max(1);
                        found = Some(match found {
                            Some((d, mb, tk)) => (d, mb.max(max_blocks), tk.max(ix.top_k)),
                            None => (ix.dims, max_blocks, ix.top_k),
                        });
                    }
                }
            }
            match found {
                Some((dims, max_blocks, top_k)) => {
                    let width = (dims.n_heads + 1) * dims.head_dim;
                    Some(VerifyIndexScratch {
                        qk: arena.alloc_f32(cap * width)?,
                        q: arena.alloc_f32(cap * dims.n_heads * dims.head_dim)?,
                        scores: arena.alloc_f32(cap * max_blocks)?,
                        ids: arena.alloc(cap * top_k, ElementType::U32)?,
                        valid: arena.alloc(cap * top_k, ElementType::U32)?,
                    })
                }
                None => None,
            }
        };

        // MoE scratch (per-layer `idx_asc` for zero-overhead U(r) inspection)
        let moe_router_logits = arena.alloc_f32(cap * NUM_EXPERTS)?;
        let moe_idx_desc = arena.alloc(cap * TOP_K, ElementType::U32)?;
        let moe_uniq_table = arena.alloc(384, ElementType::U32)?;
        let moe_w_asc = arena.alloc_f32(cap * TOP_K)?;
        let moe_w_desc = arena.alloc_f32(cap * TOP_K)?;
        let moe_hidden = arena.alloc_f32(cap * TOP_K * MOE_INTERMEDIATE)?;
        let moe_experts_out = arena.alloc_f32(cap * TOP_K * MOE_HIDDEN)?;
        let moe_shared_hidden = arena.alloc_f32(cap * MOE_INTERMEDIATE)?;
        let moe_shared_gain = arena.alloc_f32(cap)?;
        let moe_shared_out = arena.alloc_f32(cap * MOE_HIDDEN)?;
        let mut moe_idx_asc = Vec::with_capacity(NUM_LAYERS);
        for _ in 0..NUM_LAYERS {
            moe_idx_asc.push(arena.alloc(cap * TOP_K, ElementType::U32)?);
        }

        // Top head scratch
        let top_mixed = arena.alloc_f32(cap * GDN_HIDDEN)?;
        let top_logits = arena.alloc_f32(cap * vocab_size)?;
        let top_tokens = arena.alloc(cap, ElementType::U32)?;
        let top_max_vals = arena.alloc_f32(cap)?;
        let top_argmax = ArgmaxScratch::new(&mut arena, cap, vocab_size)?;

        // Open weight views once for plan capture.
        let top_mixer_w = VerifyHcWeights::open(gpu_pack, MIXER_BASE, false)?;
        let lm_head_w = Qmat::open(gpu_pack, LM_HEAD_BASE, LM_HEAD_GROUP_SIZE)?;

        struct LayerWeights {
            attn_hc: VerifyHcWeights,
            mlp_hc: VerifyHcWeights,
            moe: VerifyMoeWeights,
            ple: Option<VerifyPleWeights>,
            gdn: Option<VerifyGdnWeights>,
            qsa: Option<VerifyQsaWeights>,
        }

        let mut layer_weights = Vec::with_capacity(NUM_LAYERS);
        for (layer_idx, layer) in layers.iter().enumerate() {
            let base = format!("language_model.model.layers.{layer_idx}");
            let attn_hc = VerifyHcWeights::open(gpu_pack, &format!("{base}.attn_hyper_connection"), true)?;
            let mlp_hc = VerifyHcWeights::open(gpu_pack, &format!("{base}.mlp_hyper_connection"), true)?;
            let moe = VerifyMoeWeights::open(gpu_pack, layer_idx)?;
            let (ple, gdn, qsa) = match layer {
                LayerStateRef::Gdn { ple, .. } => (
                    if ple.is_some() {
                        Some(VerifyPleWeights::open(gpu_pack, layer_idx)?)
                    } else {
                        None
                    },
                    Some(VerifyGdnWeights::open(gpu_pack, layer_idx)?),
                    None,
                ),
                LayerStateRef::Qsa { .. } => (None, None, Some(VerifyQsaWeights::open(gpu_pack, layer_idx)?)),
            };
            layer_weights.push(LayerWeights {
                attn_hc,
                mlp_hc,
                moe,
                ple,
                gdn,
                qsa,
            });
        }

        // Capture and schedule concurrent plans for r = 2, 3, 4 (both 1-pass and 2-pass).
        let mut plans_1pass_vec = Vec::with_capacity(3);
        let mut plans_2pass_vec = Vec::with_capacity(3);
        let mut gated_1pass = Vec::new();
        let mut gated_2pass = Vec::new();

        for rows in MIN_VERIFY_ROWS..=MAX_VERIFY_ROWS {
            let mut tok_view = tokens.clone();
            tok_view.rebind(tokens.offset(), rows, 4);
            let emb_view = sub_f32(&embedded, rows * GDN_HIDDEN)?;
            let hyper_view = sub_f32(&hyper, rows * PLE_FLAT)?;
            let block_out_view = sub_f32(&block_out, rows * GDN_HIDDEN)?;
            let rope_view = sub_f32(&rope_tables, rows * QSA_ROTARY_DIM)?;

            let hc_mix_v = sub_f32(&hc_mix, rows * 256)?;
            let hc_inj_v = sub_f32(&hc_inject, rows * HC_STREAMS)?;
            let hc_rms_v = sub_f32(&hc_rms, rows * HC_STREAMS)?;
            let hc_mixed_v = sub_f32(&hc_mixed, rows * GDN_HIDDEN)?;

            let ple_emb_v = sub_f32(&ple_embedding, rows * PLE_EMBED_DIM)?;
            let ple_key_v = sub_f32(&ple_key, rows * PLE_FLAT)?;
            let ple_val_v = sub_f32(&ple_value, rows * PLE_HIDDEN)?;
            let ple_kn_v = sub_f32(&ple_key_norm, rows * PLE_FLAT)?;
            let ple_qn_v = sub_f32(&ple_query_norm, rows * PLE_FLAT)?;
            let ple_gates_v = sub_f32(&ple_gates, rows * PLE_STREAMS)?;
            let ple_gated_v = sub_f32(&ple_gated, rows * PLE_FLAT)?;
            let ple_norm_v = sub_f32(&ple_normed, rows * PLE_FLAT)?;
            let ple_conv_v = sub_f32(&ple_conv, rows * PLE_FLAT)?;
            let ple_act_v = sub_f32(&ple_act, rows * PLE_FLAT)?;
            let ple_out_v = sub_f32(&ple_out, rows * PLE_FLAT)?;

            let gdn_qkv_v = sub_f32(&gdn_qkv, rows * GDN_CONV_DIM)?;
            let gdn_z_v = sub_f32(&gdn_z, rows * GDN_VALUE_DIM)?;
            let gdn_a_v = sub_f32(&gdn_a, rows * GDN_VALUE_HEADS)?;
            let gdn_b_v = sub_f32(&gdn_b, rows * GDN_VALUE_HEADS)?;
            let gdn_q_v = sub_f32(&gdn_q, rows * GDN_KEY_DIM)?;
            let gdn_k_v = sub_f32(&gdn_k, rows * GDN_KEY_DIM)?;
            let gdn_v_v = sub_f32(&gdn_v, rows * GDN_VALUE_DIM)?;
            let gdn_g_v = sub_f32(&gdn_g, rows * GDN_VALUE_HEADS)?;
            let gdn_beta_v = sub_f32(&gdn_beta, rows * GDN_VALUE_HEADS)?;
            let gdn_y_v = sub_f32(&gdn_y, rows * GDN_VALUE_DIM)?;
            let gdn_gated_v = sub_f32(&gdn_gated, rows * GDN_VALUE_DIM)?;

            let qsa_qp_v = sub_f32(&qsa_q_proj, rows * QSA_HEADS * QSA_Q_STREAM)?;
            let qsa_qr_v = sub_f32(&qsa_q_raw, rows * QSA_HEADS * QSA_HEAD_DIM)?;
            let qsa_qn_v = sub_f32(&qsa_q_norm, rows * QSA_HEADS * QSA_HEAD_DIM)?;
            let qsa_qpost_v = sub_f32(&qsa_q_post, rows * QSA_HEADS * QSA_HEAD_DIM)?;
            let qsa_gate_v = sub_f32(&qsa_gate, rows * QSA_HEADS * QSA_HEAD_DIM)?;
            let qsa_kr_v = sub_f32(&qsa_k_raw, rows * QSA_KV_HEADS * QSA_HEAD_DIM)?;
            let qsa_kn_v = sub_f32(&qsa_k_norm, rows * QSA_KV_HEADS * QSA_HEAD_DIM)?;
            let qsa_kpost_v = sub_f32(&qsa_k_post, rows * QSA_KV_HEADS * QSA_HEAD_DIM)?;
            let qsa_v_v = sub_f32(&qsa_v, rows * QSA_KV_HEADS * QSA_HEAD_DIM)?;
            let qsa_att_v = sub_f32(&qsa_att, rows * QSA_HEADS * QSA_HEAD_DIM)?;

            let pairs = rows * TOP_K;
            let moe_rlog_v = sub_f32(&moe_router_logits, rows * NUM_EXPERTS)?;
            let mut moe_id_v = moe_idx_desc.clone();
            moe_id_v.rebind(moe_idx_desc.offset(), pairs, 4);
            let moe_wa_v = sub_f32(&moe_w_asc, pairs)?;
            let moe_wd_v = sub_f32(&moe_w_desc, pairs)?;
            let moe_hid_v = sub_f32(&moe_hidden, pairs * MOE_INTERMEDIATE)?;
            let moe_eout_v = sub_f32(&moe_experts_out, pairs * MOE_HIDDEN)?;
            let moe_shid_v = sub_f32(&moe_shared_hidden, rows * MOE_INTERMEDIATE)?;
            let moe_sgain_v = sub_f32(&moe_shared_gain, rows)?;
            let moe_sout_v = sub_f32(&moe_shared_out, rows * MOE_HIDDEN)?;

            let top_mixed_v = sub_f32(&top_mixed, rows * GDN_HIDDEN)?;
            let top_logits_v = sub_f32(&top_logits, rows * vocab_size)?;
            let mut top_tok_v = top_tokens.clone();
            top_tok_v.rebind(top_tokens.offset(), rows, 4);
            let top_max_v = sub_f32(&top_max_vals, rows)?;

            let mut cap_rec = Recorder::new_capture(ctx, &pipelines);
            cap_rec.begin_step()?;
            k_elem::embed_rows(
                &mut cap_rec,
                embed_weight,
                embed_scales,
                embed_biases,
                &tok_view,
                &emb_view,
                GDN_HIDDEN,
            )?;
            k_elem::tile_embed(&mut cap_rec, &emb_view, &hyper_view, GDN_HIDDEN, HC_STREAMS)?;

            let mut two_pass_pairs: Vec<[CapturedDispatch; 2]> = Vec::with_capacity(10);
            let mut gdn_pos = 0usize;

            for (layer_idx, (layer_ref, lw)) in layers.iter().zip(&layer_weights).enumerate() {
                // 1. Optional PLE
                if let (LayerStateRef::Gdn { ple: Some(ple_blk), .. }, Some(ple_w)) =
                    (layer_ref, lw.ple.as_ref())
                {
                    let ple_ckpt = ple_conv_ckpt
                        .as_ref()
                        .context("PLE checkpoint buffer missing")?;
                    dispatch_dense_gemv_bn1(&mut cap_rec, &ple_w.key_proj, &ple_emb_v, &ple_key_v, rows)?;
                    dispatch_dense_gemv_bn1(&mut cap_rec, &ple_w.value_proj, &ple_emb_v, &ple_val_v, rows)?;
                    k_elem::grouped_rms_norm(
                        &mut cap_rec,
                        &ple_key_v,
                        &ple_w.norm_key,
                        &ple_kn_v,
                        PLE_HIDDEN,
                        blk_ple::RMS_EPS,
                    )?;
                    k_elem::grouped_rms_norm(
                        &mut cap_rec,
                        &hyper_view,
                        &ple_w.norm_query,
                        &ple_qn_v,
                        PLE_HIDDEN,
                        blk_ple::RMS_EPS,
                    )?;
                    blk_ple::gate(
                        &mut cap_rec,
                        &ple_kn_v,
                        &ple_qn_v,
                        &ple_val_v,
                        &ple_gated_v,
                        &ple_gates_v,
                    )?;
                    k_elem::grouped_rms_norm(
                        &mut cap_rec,
                        &ple_gated_v,
                        &ple_w.norm_conv,
                        &ple_norm_v,
                        PLE_HIDDEN,
                        blk_ple::RMS_EPS,
                    )?;
                    cap_rec.dispatch(
                        &PipelineKey::new(KERNEL_PLE_CONV1D_CKPT),
                        &[
                            (ple_norm_v.buffer(), ple_norm_v.offset()),
                            (ple_w.conv_weight.buffer(), ple_w.conv_weight.offset),
                            (ple_blk.conv_state().buffer(), ple_blk.conv_state().offset()),
                            (ple_conv_v.buffer(), ple_conv_v.offset()),
                            (ple_ckpt.buffer(), ple_ckpt.offset()),
                        ],
                        &[rows as u32],
                        5,
                        DispatchShape::linear(PLE_FLAT.div_ceil(256), 256),
                    )?;
                    k_elem::silu(&mut cap_rec, &ple_conv_v, &ple_act_v)?;
                    k_elem::add_rp(&mut cap_rec, &ple_gated_v, &ple_act_v, &ple_out_v)?;
                    k_elem::add_rp(&mut cap_rec, &hyper_view, &ple_out_v, &hyper_view)?;
                }

                // 2. Attention HC read
                dispatch_hc_read(
                    &mut cap_rec,
                    &lw.attn_hc.norm,
                    &lw.attn_hc.down,
                    &lw.attn_hc.up,
                    lw.attn_hc.inject.as_ref(),
                    &hyper_view,
                    &hc_mix_v,
                    &hc_inj_v,
                    &hc_rms_v,
                    &hc_mixed_v,
                    rows,
                )?;

                // 3. GDN or QSA
                match layer_ref {
                    LayerStateRef::Gdn { state, .. } => {
                        let gw = lw.gdn.as_ref().context("GDN weights missing")?;
                        let (_, ckpt_buf) = &gdn_ckpts[gdn_pos];
                        gdn_pos += 1;
                        dispatch_qmv_wide(&mut cap_rec, &gw.in_proj_qkv, &hc_mixed_v, &gdn_qkv_v, rows)?;
                        dispatch_qmv_wide(&mut cap_rec, &gw.in_proj_z, &hc_mixed_v, &gdn_z_v, rows)?;
                        dispatch_qmv_wide(&mut cap_rec, &gw.in_proj_b, &hc_mixed_v, &gdn_b_v, rows)?;
                        dispatch_qmv_wide(&mut cap_rec, &gw.in_proj_a, &hc_mixed_v, &gdn_a_v, rows)?;

                        cap_rec.dispatch(
                            &PipelineKey::new(KERNEL_GDN_PRE_CKPT),
                            &[
                                (gdn_qkv_v.buffer(), gdn_qkv_v.offset()),
                                (gw.conv_weight.buffer(), gw.conv_weight.offset),
                                (state.conv.buffer(), state.conv.offset()),
                                (gdn_a_v.buffer(), gdn_a_v.offset()),
                                (gdn_b_v.buffer(), gdn_b_v.offset()),
                                (gw.a_log.buffer(), gw.a_log.offset),
                                (gw.dt_bias.buffer(), gw.dt_bias.offset),
                                (gdn_q_v.buffer(), gdn_q_v.offset()),
                                (gdn_k_v.buffer(), gdn_k_v.offset()),
                                (gdn_v_v.buffer(), gdn_v_v.offset()),
                                (gdn_g_v.buffer(), gdn_g_v.offset()),
                                (gdn_beta_v.buffer(), gdn_beta_v.offset()),
                                (ckpt_buf.buffer(), ckpt_buf.offset()),
                            ],
                            &[
                                k_gdn::q_scale().to_bits(),
                                k_gdn::L2_EPS.to_bits(),
                                rows as u32,
                                GDN_CHECKPOINT_LEN as u32,
                            ],
                            13,
                            DispatchShape::linear(17, 32),
                        )?;

                        cap_rec.dispatch(
                            &PipelineKey::new(KERNEL_GDN_RECURRENCE_CKPT),
                            &[
                                (gdn_q_v.buffer(), gdn_q_v.offset()),
                                (gdn_k_v.buffer(), gdn_k_v.offset()),
                                (gdn_v_v.buffer(), gdn_v_v.offset()),
                                (gdn_g_v.buffer(), gdn_g_v.offset()),
                                (gdn_beta_v.buffer(), gdn_beta_v.offset()),
                                (state.rec.buffer(), state.rec.offset()),
                                (gdn_y_v.buffer(), gdn_y_v.offset()),
                                (ckpt_buf.buffer(), ckpt_buf.offset()),
                            ],
                            &[rows as u32, GDN_CHECKPOINT_LEN as u32, 1],
                            8,
                            DispatchShape::linear(GDN_VALUE_HEADS * GDN_HEAD_DIM, 32),
                        )?;

                        cap_rec.dispatch(
                            &PipelineKey::new(KERNEL_GDN_NORM_GATE),
                            &[
                                (gdn_y_v.buffer(), gdn_y_v.offset()),
                                (gdn_z_v.buffer(), gdn_z_v.offset()),
                                (gw.norm_weight.buffer(), gw.norm_weight.offset),
                                (gdn_gated_v.buffer(), gdn_gated_v.offset()),
                            ],
                            &[GDN_RMS_EPS.to_bits()],
                            4,
                            DispatchShape::linear(rows * GDN_VALUE_HEADS, 32),
                        )?;

                        dispatch_qmv_wide(&mut cap_rec, &gw.out_proj, &gdn_gated_v, &block_out_view, rows)?;
                    }
                    LayerStateRef::Qsa { block } => {
                        let qw = lw.qsa.as_ref().context("QSA weights missing")?;
                        let keys = block.cache().keys().clone();
                        let values = block.cache().values().clone();

                        dispatch_qmv_wide(&mut cap_rec, &qw.q_proj, &hc_mixed_v, &qsa_qp_v, rows)?;
                        dispatch_qmv_wide(&mut cap_rec, &qw.k_proj, &hc_mixed_v, &qsa_kr_v, rows)?;
                        dispatch_qmv_wide(&mut cap_rec, &qw.v_proj, &hc_mixed_v, &qsa_v_v, rows)?;

                        k_attn::split_q_gate(&mut cap_rec, &qsa_qp_v, &qsa_qr_v, &qsa_gate_v, QSA_HEADS)?;
                        k_elem::rms_norm_row(
                            &mut cap_rec,
                            &qsa_qr_v,
                            Some(&qw.q_norm),
                            &qsa_qn_v,
                            QSA_HEAD_DIM,
                            RMS_NORM_EPS,
                        )?;
                        k_attn::rope_partial(&mut cap_rec, &qsa_qn_v, &qsa_qpost_v, &rope_view, QSA_HEADS)?;
                        k_elem::rms_norm_row(
                            &mut cap_rec,
                            &qsa_kr_v,
                            Some(&qw.k_norm),
                            &qsa_kn_v,
                            QSA_HEAD_DIM,
                            RMS_NORM_EPS,
                        )?;
                        k_attn::rope_partial(&mut cap_rec, &qsa_kn_v, &qsa_kpost_v, &rope_view, QSA_KV_HEADS)?;

                        // KV append (token0 patched at runtime via ScheduledPlan::patch_position)
                        let kv_pairs = (rows * QSA_KV_HEADS * QSA_HEAD_DIM) / 2;
                        cap_rec.dispatch(
                            &PipelineKey::new(k_attn::KERNEL_KV_APPEND),
                            &[
                                (qsa_kpost_v.buffer(), qsa_kpost_v.offset()),
                                (qsa_v_v.buffer(), qsa_v_v.offset()),
                                (keys.buffer(), keys.offset),
                                (values.buffer(), values.offset),
                            ],
                            &[QSA_KV_HEADS as u32, 0u32, kv_pairs as u32],
                            4,
                            DispatchShape::linear(kv_pairs.div_ceil(256), 256),
                        )?;

                        let sparse_ix = if verify_dense_forced() { None } else { block.indexer_refs() };
                        if let Some(ix) = sparse_ix {
                            // IDXg: atenção esparsa multi-linha com o indexer
                            // da camada, gravando chaves cruas/blocos no MESMO
                            // cache do decode. Posições via `patch_position`:
                            // prep_pool_multi (Pos0), score_bf16 (IndexScore),
                            // topk (IndexTopk) e sparse 2-pass (Pos0Plus1).
                            let idx = idx_scratch
                                .as_ref()
                                .context("verify: scratch do indexer ausente")?;
                            let dims = ix.dims;
                            let width = (dims.n_heads + 1) * dims.head_dim;
                            let qk_v = sub_f32(&idx.qk, rows * width)?;
                            let q_v = sub_f32(&idx.q, rows * dims.n_heads * dims.head_dim)?;
                            dispatch_qmv_wide(&mut cap_rec, &ix.weights.proj, &hc_mixed_v, &qk_v, rows)?;
                            crate::k_index::prep_pool_multi(
                                &mut cap_rec,
                                &dims,
                                &qk_v,
                                &BufView::from_tensor(&ix.weights.q_norm),
                                &BufView::from_tensor(&ix.weights.k_norm),
                                &q_v,
                                ix.cache,
                                0,
                                rows,
                            )?;
                            crate::k_index::score_blocks_bf16(
                                &mut cap_rec,
                                &dims,
                                &q_v,
                                ix.cache.pooled_bf16(),
                                &idx.scores,
                                rows,
                                0,
                                0,
                            )?;
                            crate::k_index::topk_blocks_parallel(
                                &mut cap_rec,
                                &idx.scores,
                                &idx.ids,
                                &idx.valid,
                                rows,
                                1,
                                ix.top_k,
                            )?;
                            let sparse_args = k_attn::SparseArgs {
                                q: &qsa_qpost_v,
                                keys: &keys,
                                values: &values,
                                out: &qsa_att_v,
                                block_ids: &idx.ids,
                                block_valid: &idx.valid,
                                heads: QSA_HEADS,
                                kv_heads: QSA_KV_HEADS,
                                kv_len: rows,
                                rows,
                                top_k: ix.top_k,
                                ratio: dims.ratio,
                            };
                            k_attn::sdpa_sparse_2pass_opt(&mut cap_rec, &sparse_args, &qsa_two_pass)?;
                            k_attn::qsa_output_gate(&mut cap_rec, &qsa_att_v, &qsa_gate_v, &qsa_att_v)?;
                            dispatch_qmv_wide(&mut cap_rec, &qw.o_proj, &qsa_att_v, &block_out_view, rows)?;
                        } else {
                        // 1-pass SDPA (pos0 patched at runtime)
                        let sdpa_1pass_args = k_attn::SdpaArgs {
                            q: &qsa_qpost_v,
                            keys: &keys,
                            values: &values,
                            out: &qsa_att_v,
                            heads: QSA_HEADS,
                            kv_heads: QSA_KV_HEADS,
                            kv_len: rows,
                            pos0: 0,
                            rows,
                            scratch: &qsa_two_pass,
                        };
                        k_attn::sdpa_vector(&mut cap_rec, &sdpa_1pass_args)?;

                        // Capture 2-pass pair for the 2-pass plan (pos0 >= 1024 - rows)
                        let mut tp_cap = Recorder::new_capture(ctx, &pipelines);
                        let sdpa_2pass_args = k_attn::SdpaArgs {
                            q: &qsa_qpost_v,
                            keys: &keys,
                            values: &values,
                            out: &qsa_att_v,
                            heads: QSA_HEADS,
                            kv_heads: QSA_KV_HEADS,
                            kv_len: k_attn::SDPA_2PASS_MIN_KEYS,
                            pos0: k_attn::SDPA_2PASS_MIN_KEYS - rows,
                            rows,
                            scratch: &qsa_two_pass,
                        };
                        k_attn::sdpa_vector_2pass(&mut tp_cap, &sdpa_2pass_args)?;
                        let mut tp_items = tp_cap.take_captured();
                        ensure!(tp_items.len() == 2, "verify: expected 2 dispatches from sdpa_vector_2pass");
                        let pass2 = tp_items.pop().unwrap();
                        let pass1 = tp_items.pop().unwrap();
                        two_pass_pairs.push([pass1, pass2]);

                        k_attn::qsa_output_gate(&mut cap_rec, &qsa_att_v, &qsa_gate_v, &qsa_att_v)?;
                        dispatch_qmv_wide(&mut cap_rec, &qw.o_proj, &qsa_att_v, &block_out_view, rows)?;
                        }
                    }
                }

                // 4. Attention HC write
                crate::blk_hc::hc_write(
                    &mut cap_rec,
                    &hyper_view,
                    &block_out_view,
                    &hc_inj_v,
                    &hyper_view,
                    PLE_FLAT,
                    GDN_HIDDEN,
                    HC_STREAMS,
                )?;

                // 5. MLP HC read
                dispatch_hc_read(
                    &mut cap_rec,
                    &lw.mlp_hc.norm,
                    &lw.mlp_hc.down,
                    &lw.mlp_hc.up,
                    lw.mlp_hc.inject.as_ref(),
                    &hyper_view,
                    &hc_mix_v,
                    &hc_inj_v,
                    &hc_rms_v,
                    &hc_mixed_v,
                    rows,
                )?;

                // 6. MoE (router + routed experts + shared expert + combine)
                let mw = &lw.moe;
                let mut layer_ia = moe_idx_asc[layer_idx].clone();
                layer_ia.rebind(moe_idx_asc[layer_idx].offset(), pairs, 4);

                dispatch_qmv_wide(&mut cap_rec, &mw.router, &hc_mixed_v, &moe_rlog_v, rows)?;
                cap_rec.dispatch(
                    &PipelineKey::new(KERNEL_ROUTER_SELECT),
                    &[
                        (moe_rlog_v.buffer(), moe_rlog_v.offset()),
                        (moe_id_v.buffer(), moe_id_v.offset()),
                        (layer_ia.buffer(), layer_ia.offset()),
                        (moe_wa_v.buffer(), moe_wa_v.offset()),
                        (moe_wd_v.buffer(), moe_wd_v.offset()),
                        (moe_uniq_table.buffer(), moe_uniq_table.offset()),
                    ],
                    &[NUM_EXPERTS as u32, TOP_K as u32, rows as u32],
                    6,
                    DispatchShape::linear(1, rows * 64),
                )?;

                cap_rec.dispatch(
                    &PipelineKey::new(KERNEL_MOE_GATE_UP_SWIGLU),
                    &[
                        (hc_mixed_v.buffer(), hc_mixed_v.offset()),
                        (mw.expert_gate.weight.buffer(), mw.expert_gate.weight.offset),
                        (mw.expert_gate.scales.buffer(), mw.expert_gate.scales.offset),
                        (mw.expert_gate.biases.buffer(), mw.expert_gate.biases.offset),
                        (mw.expert_up.weight.buffer(), mw.expert_up.weight.offset),
                        (mw.expert_up.scales.buffer(), mw.expert_up.scales.offset),
                        (mw.expert_up.biases.buffer(), mw.expert_up.biases.offset),
                        (moe_uniq_table.buffer(), moe_uniq_table.offset()),
                        (moe_hid_v.buffer(), moe_hid_v.offset()),
                    ],
                    &[
                        MOE_HIDDEN as u32,
                        MOE_INTERMEDIATE as u32,
                        mw.expert_gate.group_size as u32,
                        TOP_K as u32,
                    ],
                    9,
                    DispatchShape {
                        threadgroups: MTLSize {
                            width: pairs,
                            height: MOE_INTERMEDIATE.div_ceil(4),
                            depth: 1,
                        },
                        threads_per_threadgroup: MTLSize {
                            width: 64,
                            height: 1,
                            depth: 1,
                        },
                    },
                )?;

                cap_rec.dispatch(
                    &PipelineKey::new(KERNEL_MOE_DOWN),
                    &[
                        (moe_hid_v.buffer(), moe_hid_v.offset()),
                        (mw.expert_down.weight.buffer(), mw.expert_down.weight.offset),
                        (mw.expert_down.scales.buffer(), mw.expert_down.scales.offset),
                        (mw.expert_down.biases.buffer(), mw.expert_down.biases.offset),
                        (moe_uniq_table.buffer(), moe_uniq_table.offset()),
                        (moe_eout_v.buffer(), moe_eout_v.offset()),
                    ],
                    &[
                        MOE_INTERMEDIATE as u32,
                        MOE_HIDDEN as u32,
                        mw.expert_down.group_size as u32,
                    ],
                    6,
                    DispatchShape {
                        threadgroups: MTLSize {
                            width: pairs,
                            height: MOE_HIDDEN.div_ceil(8),
                            depth: 1,
                        },
                        threads_per_threadgroup: MTLSize {
                            width: 64,
                            height: 1,
                            depth: 1,
                        },
                    },
                )?;

                let shared_kernel = match rows {
                    2 => KERNEL_SHARED_GATE_UP_M2,
                    3 => KERNEL_SHARED_GATE_UP_M3,
                    4 => KERNEL_SHARED_GATE_UP_M4,
                    _ => unreachable!(),
                };
                cap_rec.dispatch(
                    &PipelineKey::new(shared_kernel),
                    &[
                        (hc_mixed_v.buffer(), hc_mixed_v.offset()),
                        (mw.shared_gate.weight.buffer(), mw.shared_gate.weight.offset),
                        (mw.shared_gate.scales.buffer(), mw.shared_gate.scales.offset),
                        (mw.shared_gate.biases.buffer(), mw.shared_gate.biases.offset),
                        (mw.shared_up.weight.buffer(), mw.shared_up.weight.offset),
                        (mw.shared_up.scales.buffer(), mw.shared_up.scales.offset),
                        (mw.shared_up.biases.buffer(), mw.shared_up.biases.offset),
                        (mw.shared_switch.weight.buffer(), mw.shared_switch.weight.offset),
                        (mw.shared_switch.scales.buffer(), mw.shared_switch.scales.offset),
                        (mw.shared_switch.biases.buffer(), mw.shared_switch.biases.offset),
                        (moe_shid_v.buffer(), moe_shid_v.offset()),
                        (moe_sgain_v.buffer(), moe_sgain_v.offset()),
                    ],
                    &[
                        MOE_HIDDEN as u32,
                        MOE_INTERMEDIATE as u32,
                        mw.shared_gate.group_size as u32,
                    ],
                    12,
                    DispatchShape {
                        threadgroups: MTLSize {
                            width: 1,
                            height: MOE_INTERMEDIATE.div_ceil(4) + 1,
                            depth: 1,
                        },
                        threads_per_threadgroup: MTLSize {
                            width: 64,
                            height: 1,
                            depth: 1,
                        },
                    },
                )?;
                dispatch_qmv_wide(&mut cap_rec, &mw.shared_down, &moe_shid_v, &moe_sout_v, rows)?;

                cap_rec.dispatch(
                    &PipelineKey::new(KERNEL_MOE_COMBINE),
                    &[
                        (moe_eout_v.buffer(), moe_eout_v.offset()),
                        (moe_wa_v.buffer(), moe_wa_v.offset()),
                        (moe_sout_v.buffer(), moe_sout_v.offset()),
                        (moe_sgain_v.buffer(), moe_sgain_v.offset()),
                        (block_out_view.buffer(), block_out_view.offset()),
                    ],
                    &[TOP_K as u32, MOE_HIDDEN as u32],
                    5,
                    DispatchShape {
                        threadgroups: MTLSize {
                            width: MOE_HIDDEN.div_ceil(256),
                            height: rows,
                            depth: 1,
                        },
                        threads_per_threadgroup: MTLSize {
                            width: 256,
                            height: 1,
                            depth: 1,
                        },
                    },
                )?;

                // 7. MLP HC write
                crate::blk_hc::hc_write(
                    &mut cap_rec,
                    &hyper_view,
                    &block_out_view,
                    &hc_inj_v,
                    &hyper_view,
                    PLE_FLAT,
                    GDN_HIDDEN,
                    HC_STREAMS,
                )?;
            }

            // 8. Top head: mixer + wide lm_head + argmax
            dispatch_hc_read(
                &mut cap_rec,
                &top_mixer_w.norm,
                &top_mixer_w.down,
                &top_mixer_w.up,
                None,
                &hyper_view,
                &hc_mix_v,
                &hc_inj_v,
                &hc_rms_v,
                &top_mixed_v,
                rows,
            )?;
            dispatch_qmv_wide(&mut cap_rec, &lm_head_w, &top_mixed_v, &top_logits_v, rows)?;
            crate::blk_top::argmax(
                &mut cap_rec,
                &top_logits_v,
                &top_argmax,
                &top_tok_v,
                &top_max_v,
                vocab_size,
                rows,
            )?;

            let captured_1pass = cap_rec.take_captured();
            let captured_2pass = plan::splice_two_pass_sdpa(&captured_1pass, two_pass_pairs)?;
            if chain {
                let gate = (ple_embedding.buffer(), ple_embedding.offset());
                let g1 = plan::schedule_concurrent_gated(captured_1pass.clone(), gate);
                let g2 = plan::schedule_concurrent_gated(captured_2pass.clone(), gate);
                ensure!(
                    g1.1 < g1.0.dispatches.len() && g2.1 < g2.0.dispatches.len(),
                    "IDXo: verify r={rows} has no PLE-gated dispatch"
                );
                gated_1pass.push(g1);
                gated_2pass.push(g2);
            }
            let plan_1pass = plan::schedule_concurrent(captured_1pass);
            let plan_2pass = plan::schedule_concurrent(captured_2pass);
            ensure!(
                plan_1pass.unknown_kernels == 0 && plan_2pass.unknown_kernels == 0,
                "VerifyState r={rows} encountered unknown kernels ({} / {})",
                plan_1pass.unknown_kernels,
                plan_2pass.unknown_kernels
            );
            plans_1pass_vec.push(plan_1pass);
            plans_2pass_vec.push(plan_2pass);
        }

        let [p1_2, p1_3, p1_4] = plans_1pass_vec
            .try_into()
            .ok()
            .context("expected 3 1-pass verify plans")?;
        let [p2_2, p2_3, p2_4] = plans_2pass_vec
            .try_into()
            .ok()
            .context("expected 3 2-pass verify plans")?;

        Ok(Self {
            pipelines,
            arena,
            tokens,
            hyper,
            rope_tables,
            ple_embedding,
            ple_conv_ckpt,
            gdn_ckpts,
            moe_idx_asc,
            top_logits,
            top_tokens,
            top_max_vals,
            plans_1pass: [p1_2, p1_3, p1_4],
            plans_2pass: [p2_2, p2_3, p2_4],
            gated_1pass,
            gated_2pass,
            vocab_size,
            last_rows: 0,
            last_rollback_ms: None,
            last_keep_slot0: true,
        })
    }

    /// Plan summary `(dispatches_1pass, waves_1pass, barriers_1pass)` for width `r`.
    pub fn plan_stats(&self, rows: usize) -> Option<(usize, usize, usize)> {
        if !(MIN_VERIFY_ROWS..=MAX_VERIFY_ROWS).contains(&rows) {
            return None;
        }
        let p = &self.plans_1pass[rows - MIN_VERIFY_ROWS];
        Some((p.dispatches.len(), p.waves, p.barriers))
    }

    /// Execute one speculative verification pass for `tokens` (`r ∈ {2, 3, 4}`) at `pos0`.
    pub fn execute(
        &mut self,
        ctx: &MetalContext,
        tokens: &[u32],
        pos0: usize,
        rope_cache: &[[f32; QSA_ROTARY_DIM]],
        ple_embedding_values: Option<&[f32]>,
    ) -> Result<VerifyResult> {
        self.execute_with_logits_copy(ctx, tokens, pos0, rope_cache, ple_embedding_values, true)
    }

    /// Execute one speculative verification pass, optionally skipping the
    /// `[r * vocab]` host logits copy when the caller only needs GPU argmax
    /// tokens (V15 greedy fast path, bit-identical argmax).
    pub fn execute_with_logits_copy(
        &mut self,
        ctx: &MetalContext,
        tokens: &[u32],
        pos0: usize,
        rope_cache: &[[f32; QSA_ROTARY_DIM]],
        ple_embedding_values: Option<&[f32]>,
        copy_logits: bool,
    ) -> Result<VerifyResult> {
        let mut provide = || Ok((tokens.to_vec(), ple_embedding_values.map(<[f32]>::to_vec)));
        Ok(self
            .execute_encode_first(ctx, tokens.len(), pos0, rope_cache, copy_logits, &mut provide)?
            .0)
    }

    /// IDXi: encode the width-`rows` verify plan first, then ask `inputs` for
    /// the tokens and PLE rows, write them, and commit.
    ///
    /// Encoding never reads buffer contents, so the speculative loop uses this
    /// to encode verify while the MTP draft command buffer is still running
    /// (`inputs` waits for the draft). The executed command buffer and every
    /// input byte are the same as with [`Self::execute_with_logits_copy`].
    /// Returns the result and the tokens `inputs` produced.
    pub fn execute_encode_first(
        &mut self,
        ctx: &MetalContext,
        rows: usize,
        pos0: usize,
        rope_cache: &[[f32; QSA_ROTARY_DIM]],
        copy_logits: bool,
        inputs: &mut dyn FnMut() -> Result<(Vec<u32>, Option<Vec<f32>>)>,
    ) -> Result<(VerifyResult, Vec<u32>)> {
        self.execute_encode_first_opts(ctx, rows, pos0, rope_cache, copy_logits, true, inputs)
    }

    /// [`Self::execute_encode_first`] with IDXj `keep_slot0`: `false` skips
    /// the GDN recurrent checkpoint of slot 0 (pre-verify state), valid when
    /// the caller will commit at least one row. Every other byte is the same.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_encode_first_opts(
        &mut self,
        ctx: &MetalContext,
        rows: usize,
        pos0: usize,
        rope_cache: &[[f32; QSA_ROTARY_DIM]],
        copy_logits: bool,
        keep_slot0: bool,
        inputs: &mut dyn FnMut() -> Result<(Vec<u32>, Option<Vec<f32>>)>,
    ) -> Result<(VerifyResult, Vec<u32>)> {
        ensure!(
            (MIN_VERIFY_ROWS..=MAX_VERIFY_ROWS).contains(&rows),
            "verify requires r in {MIN_VERIFY_ROWS}..={MAX_VERIFY_ROWS}, got {rows}"
        );
        ensure!(
            pos0 + rows <= rope_cache.len(),
            "verify position {pos0} + {rows} exceeds RoPE table {}",
            rope_cache.len()
        );

        let plan_idx = rows - MIN_VERIFY_ROWS;
        let two_pass = pos0 + rows >= k_attn::SDPA_2PASS_MIN_KEYS;
        let plan = if two_pass {
            &mut self.plans_2pass[plan_idx]
        } else {
            &mut self.plans_1pass[plan_idx]
        };
        plan.patch_position(pos0);
        let keep = u32::from(keep_slot0);
        for (idx, name) in plan.kernel_names.iter().enumerate() {
            if name == KERNEL_GDN_RECURRENCE_CKPT {
                plan.dispatches[idx].params[2] = keep;
            }
        }
        self.last_keep_slot0 = keep_slot0;
        let plan = &*plan;
        let tokens_buf = &mut self.tokens;
        let rope_buf = &mut self.rope_tables;
        let ple_buf = &mut self.ple_embedding;
        let pipelines = &self.pipelines;

        let (stats, gpu_seconds, tokens) = autoreleasepool(|_| -> Result<_> {
            let encode_started = Instant::now();
            let mut rec = Recorder::new_concurrent(ctx, pipelines);
            rec.set_unretained_references(true);
            rec.begin_step()?;
            rec.replay_resolved(&plan.dispatches)?;
            host_prof::add_since(host_prof::VF_ENCODE, encode_started);

            let (tokens, ple_embedding_values) = inputs()?;
            let inputs_started = Instant::now();
            ensure!(
                tokens.len() == rows,
                "verify inputs produced {} tokens, expected {rows}",
                tokens.len()
            );
            // Write host inputs (tokens, RoPE tables, PLE gathered rows).
            {
                let dst = tokens_buf.as_bytes_mut();
                for (i, &tok) in tokens.iter().enumerate() {
                    dst[i * 4..(i + 1) * 4].copy_from_slice(&tok.to_le_bytes());
                }
            }
            {
                let dst = rope_buf.as_f32_mut();
                for r in 0..rows {
                    dst[r * QSA_ROTARY_DIM..(r + 1) * QSA_ROTARY_DIM]
                        .copy_from_slice(&rope_cache[pos0 + r]);
                }
            }
            if let Some(emb) = ple_embedding_values.as_deref() {
                ensure!(
                    emb.len() == rows * PLE_EMBED_DIM,
                    "verify PLE embedding has {} values, expected {}",
                    emb.len(),
                    rows * PLE_EMBED_DIM
                );
                ple_buf.as_f32_mut()[..emb.len()].copy_from_slice(emb);
            }
            host_prof::add_since(host_prof::VF_INPUTS, inputs_started);

            let wait_started = Instant::now();
            rec.commit_and_wait()?;
            host_prof::add_since(host_prof::VF_COMMIT_WAIT, wait_started);
            if let Some(gpu) = rec.gpu_seconds() {
                host_prof::add_ns(host_prof::VF_GPU, (gpu * 1e9) as u64);
            }
            let stats = rec.stats();
            ensure!(
                stats.command_buffers == 1,
                "verify used {} command buffers instead of one",
                stats.command_buffers
            );
            Ok((stats, rec.gpu_seconds(), tokens))
        })?;

        self.last_rows = rows;
        let readback_started = Instant::now();
        let logits = if copy_logits {
            self.top_logits.as_f32()[..rows * self.vocab_size].to_vec()
        } else {
            Vec::new()
        };
        let argmax_tokens: Vec<u32> = self.top_tokens.as_bytes()[..rows * 4]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let argmax_vals = self.top_max_vals.as_f32()[..rows].to_vec();
        let pre_mixer_hidden = self.hyper.as_f32()[..rows * PLE_FLAT].to_vec();
        host_prof::add_since(host_prof::VF_READBACK, readback_started);

        Ok((
            VerifyResult {
                logits,
                argmax_tokens,
                argmax_vals,
                pre_mixer_hidden,
                rows,
                gpu_seconds,
                stats,
            },
            tokens,
        ))
    }

    /// IDXo: whether chained plans exist (built unless `LLMH_IDXO_CHAIN=0`).
    pub fn has_chained_plans(&self) -> bool {
        !self.gated_1pass.is_empty()
    }

    /// IDXo: chained verify. Writes row 0 (`last`) and the RoPE rows, encodes
    /// a GPU copy of the `rows - 1` draft tokens (`draft_srcs`, one u32 each)
    /// into rows `1..`, the PLE-independent prefix of the plan, a wait for
    /// `event >= value` and the PLE-gated suffix, and commits at once, so the
    /// GPU starts the verify right after the draft without a host round
    /// trip. Then `inputs` (waits for the draft, gathers the PLE rows) runs,
    /// the PLE rows are written and `event` is signaled.
    ///
    /// Every kernel reads the same bytes as in [`Self::execute_encode_first_opts`],
    /// so the result is bit-identical. If `inputs` fails (or its tokens do not
    /// match), the event is still signaled (the command buffer must not hang)
    /// and an error is returned: the verify then ran with stale PLE rows and
    /// the engine state is invalid until the next prefill/reset.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_chained(
        &mut self,
        ctx: &MetalContext,
        rows: usize,
        pos0: usize,
        rope_cache: &[[f32; QSA_ROTARY_DIM]],
        keep_slot0: bool,
        last: u32,
        draft_srcs: &[(&objc2::runtime::ProtocolObject<dyn objc2_metal::MTLBuffer>, usize)],
        event: &backend::SharedEvent,
        value: u64,
        inputs: &mut dyn FnMut() -> Result<(Vec<u32>, Option<Vec<f32>>)>,
    ) -> Result<(VerifyResult, Vec<u32>)> {
        ensure!(
            (MIN_VERIFY_ROWS..=MAX_VERIFY_ROWS).contains(&rows),
            "verify requires r in {MIN_VERIFY_ROWS}..={MAX_VERIFY_ROWS}, got {rows}"
        );
        ensure!(
            pos0 + rows <= rope_cache.len(),
            "verify position {pos0} + {rows} exceeds RoPE table {}",
            rope_cache.len()
        );
        ensure!(self.has_chained_plans(), "IDXo chained verify plans were not built");
        ensure!(
            draft_srcs.len() == rows - 1,
            "chained verify needs {} draft token buffers, got {}",
            rows - 1,
            draft_srcs.len()
        );

        let plan_idx = rows - MIN_VERIFY_ROWS;
        let two_pass = pos0 + rows >= k_attn::SDPA_2PASS_MIN_KEYS;
        let (plan, split) = if two_pass {
            &mut self.gated_2pass[plan_idx]
        } else {
            &mut self.gated_1pass[plan_idx]
        };
        let split = *split;
        plan.patch_position(pos0);
        let keep = u32::from(keep_slot0);
        for (idx, name) in plan.kernel_names.iter().enumerate() {
            if name == KERNEL_GDN_RECURRENCE_CKPT {
                plan.dispatches[idx].params[2] = keep;
            }
        }
        self.last_keep_slot0 = keep_slot0;
        let plan = &*plan;

        // Host inputs known before the draft ends: row 0 and RoPE rows.
        self.tokens.as_bytes_mut()[..4].copy_from_slice(&last.to_le_bytes());
        {
            let dst = self.rope_tables.as_f32_mut();
            for r in 0..rows {
                dst[r * QSA_ROTARY_DIM..(r + 1) * QSA_ROTARY_DIM]
                    .copy_from_slice(&rope_cache[pos0 + r]);
            }
        }
        let tokens_buf = &self.tokens;
        let ple_buf = &mut self.ple_embedding;
        let pipelines = &self.pipelines;

        struct SignalOnDrop<'e>(&'e backend::SharedEvent, u64);
        impl Drop for SignalOnDrop<'_> {
            fn drop(&mut self) {
                if self.0.value() < self.1 {
                    self.0.signal(self.1);
                }
            }
        }

        let (stats, gpu_seconds, tokens) = autoreleasepool(|_| -> Result<_> {
            let encode_started = Instant::now();
            let mut rec = Recorder::new_concurrent(ctx, pipelines);
            rec.set_unretained_references(true);
            rec.begin_step()?;
            let d = |i: usize| draft_srcs[i.min(draft_srcs.len() - 1)];
            let (d1, d2, d3) = (d(0), d(1), d(2));
            rec.dispatch(
                &PipelineKey::new(KERNEL_IDXO_COPY_TOKENS),
                &[
                    (tokens_buf.buffer(), tokens_buf.offset()),
                    (d1.0, d1.1),
                    (d2.0, d2.1),
                    (d3.0, d3.1),
                ],
                &[(rows - 1) as u32],
                4,
                DispatchShape::linear(1, 32),
            )?;
            rec.memory_barrier()?;
            rec.replay_resolved(&plan.dispatches[..split])?;
            rec.encode_wait_event(event, value)?;
            rec.replay_resolved(&plan.dispatches[split..])?;
            // From here on the command buffer is on the GPU and waits for
            // `value`: every exit path must signal it.
            let guard = SignalOnDrop(event, value);
            rec.commit()?;
            host_prof::add_since(host_prof::VF_ENCODE, encode_started);

            let produced = inputs().and_then(|(tokens, values)| {
                ensure!(
                    tokens.len() == rows && tokens[0] == last,
                    "chained verify inputs produced {:?}, expected {rows} tokens starting with {last}",
                    tokens
                );
                Ok((tokens, values))
            });
            let (tokens, ple_embedding_values) = match produced {
                Ok(v) => v,
                Err(e) => {
                    drop(guard);
                    let _ = rec.wait_committed();
                    return Err(e.context(
                        "IDXo chained verify aborted after commit; engine state needs reset",
                    ));
                }
            };
            let inputs_started = Instant::now();
            if let Some(emb) = ple_embedding_values.as_deref() {
                if emb.len() != rows * PLE_EMBED_DIM {
                    drop(guard);
                    let _ = rec.wait_committed();
                    anyhow::bail!(
                        "verify PLE embedding has {} values, expected {} (chained verify aborted; engine state needs reset)",
                        emb.len(),
                        rows * PLE_EMBED_DIM
                    );
                }
                ple_buf.as_f32_mut()[..emb.len()].copy_from_slice(emb);
            }
            event.signal(value);
            drop(guard);
            host_prof::add_since(host_prof::VF_INPUTS, inputs_started);

            let wait_started = Instant::now();
            rec.wait_committed()?;
            host_prof::add_since(host_prof::VF_COMMIT_WAIT, wait_started);
            if let Some(gpu) = rec.gpu_seconds() {
                host_prof::add_ns(host_prof::VF_GPU, (gpu * 1e9) as u64);
            }
            let stats = rec.stats();
            ensure!(
                stats.command_buffers == 1,
                "verify used {} command buffers instead of one",
                stats.command_buffers
            );
            // The GPU-copied draft tokens must be the ones the host read.
            let gpu_tokens = &tokens_buf.as_bytes()[..rows * 4];
            for (i, &tok) in tokens.iter().enumerate() {
                ensure!(
                    gpu_tokens[i * 4..(i + 1) * 4] == tok.to_le_bytes(),
                    "IDXo chained verify: GPU token row {i} differs from host token {tok}"
                );
            }
            Ok((stats, rec.gpu_seconds(), tokens))
        })?;

        self.last_rows = rows;
        let readback_started = Instant::now();
        let argmax_tokens: Vec<u32> = self.top_tokens.as_bytes()[..rows * 4]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let argmax_vals = self.top_max_vals.as_f32()[..rows].to_vec();
        let pre_mixer_hidden = self.hyper.as_f32()[..rows * PLE_FLAT].to_vec();
        host_prof::add_since(host_prof::VF_READBACK, readback_started);

        Ok((
            VerifyResult {
                logits: Vec::new(),
                argmax_tokens,
                argmax_vals,
                pre_mixer_hidden,
                rows,
                gpu_seconds,
                stats,
            },
            tokens,
        ))
    }

    /// Restore all 30 GDN layers' `(conv, rec)` states from checkpoint slot `n_accept`
    /// (`0 <= n_accept < rows`) on the GPU in one concurrent command buffer.
    pub fn restore_gdn_and_ple(
        &mut self,
        ctx: &MetalContext,
        n_accept: usize,
        gdn_states: &[&GdnStateGpu],
        mut ple_conv_state: Option<&mut BufView>,
        defer: bool,
    ) -> Result<Option<backend::recorder::InFlightCommandBuffer>> {
        ensure!(
            n_accept < self.last_rows,
            "restore_gdn_and_ple called with n_accept={n_accept} >= rows={}",
            self.last_rows
        );
        ensure!(
            n_accept > 0 || self.last_keep_slot0,
            "restore to slot 0 after a verify that skipped the slot-0 checkpoint"
        );
        ensure!(
            gdn_states.len() == self.gdn_ckpts.len(),
            "GDN layer count mismatch: {} vs {}",
            gdn_states.len(),
            self.gdn_ckpts.len()
        );
        let started = Instant::now();
        let key = PipelineKey::new(KERNEL_GDN_RESTORE);
        let total4 = GDN_CHECKPOINT_LEN / 4;
        let shape = DispatchShape::linear(total4.div_ceil(256), 256);

        let in_flight = autoreleasepool(|_| -> Result<Option<backend::recorder::InFlightCommandBuffer>> {
            let mut rec = Recorder::new_concurrent(ctx, &self.pipelines);
            rec.set_unretained_references(true);
            rec.begin_step()?;
            for ((_, ckpt), state) in self.gdn_ckpts.iter().zip(gdn_states.iter()) {
                rec.dispatch(
                    &key,
                    &[
                        (ckpt.buffer(), ckpt.offset()),
                        (state.conv.buffer(), state.conv.offset()),
                        (state.rec.buffer(), state.rec.offset()),
                    ],
                    &[n_accept as u32, GDN_CHECKPOINT_LEN as u32],
                    3,
                    shape,
                )?;
            }
            // IDXk: `defer` leaves the buffer in flight; the single queue orders
            // it before the next trunk command buffer (caller settles host reads).
            if defer {
                return Ok(Some(rec.commit_in_flight()?));
            }
            rec.commit_and_wait()?;
            Ok(None)
        })?;

        if let (Some(dst), Some(ckpt)) = (ple_conv_state.as_deref_mut(), self.ple_conv_ckpt.as_ref())
        {
            let elems = PLE_CONV_STATE_LEN * PLE_FLAT;
            let src = &ckpt.as_f32()[n_accept * elems..(n_accept + 1) * elems];
            dst.as_f32_mut().copy_from_slice(src);
        }

        let elapsed_ms = started.elapsed().as_secs_f64() * 1e3;
        self.last_rollback_ms = Some(elapsed_ms);
        Ok(in_flight)
    }

    pub fn last_rollback_ms(&self) -> Option<f64> {
        self.last_rollback_ms
    }

    /// Read back the routed expert indices (`[rows * TOP_K]` per layer) from the
    /// latest `verify()` pass (used to measure `U(r)` with zero runtime overhead).
    pub fn last_routed_experts(&self) -> Result<Vec<Vec<u32>>> {
        ensure!(self.last_rows >= MIN_VERIFY_ROWS, "no verify pass recorded yet");
        let pairs = self.last_rows * TOP_K;
        let mut out = Vec::with_capacity(self.moe_idx_asc.len());
        for view in &self.moe_idx_asc {
            let ids: Vec<u32> = view.as_bytes()[..pairs * 4]
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            out.push(ids);
        }
        Ok(out)
    }

    /// IDXj diagnostic: critical-path ablation profile of the verify plan.
    pub fn ablation_profile(
        &mut self,
        ctx: &MetalContext,
        rows: usize,
        pos0: usize,
        reps: usize,
    ) -> Result<(f64, Vec<(String, usize, f64)>)> {
        ensure!((MIN_VERIFY_ROWS..=MAX_VERIFY_ROWS).contains(&rows), "bad rows {rows}");
        let plan_idx = rows - MIN_VERIFY_ROWS;
        let two_pass = pos0 + rows >= k_attn::SDPA_2PASS_MIN_KEYS;
        let plan = if two_pass {
            &mut self.plans_2pass[plan_idx]
        } else {
            &mut self.plans_1pass[plan_idx]
        };
        plan.patch_position(pos0);
        plan::ablation_profile(ctx, &self.pipelines, plan, reps)
    }

    /// Profile every kernel in the verify plan for `rows` at `pos0` using GPU timestamps.
    /// Returns `(kernel_name, dispatch_count, total_gpu_us)` sorted descending.
    pub fn profile_kernels(
        &mut self,
        ctx: &MetalContext,
        rows: usize,
        pos0: usize,
    ) -> Result<Vec<(String, usize, f64)>> {
        ensure!(
            (MIN_VERIFY_ROWS..=MAX_VERIFY_ROWS).contains(&rows),
            "verify profile requires r in {MIN_VERIFY_ROWS}..={MAX_VERIFY_ROWS}, got {rows}"
        );
        let plan_idx = rows - MIN_VERIFY_ROWS;
        let two_pass = pos0 + rows >= k_attn::SDPA_2PASS_MIN_KEYS;
        let plan = if two_pass {
            &mut self.plans_2pass[plan_idx]
        } else {
            &mut self.plans_1pass[plan_idx]
        };
        plan.patch_position(pos0);

        let mut grouped: std::collections::HashMap<String, Vec<usize>> =
            std::collections::HashMap::new();
        for (idx, name) in plan.kernel_names.iter().enumerate() {
            // IDXj: `LLMH_PROFILE_BY_SHAPE=1` splits each kernel by its params.
            let key = if plan::profile_by_shape() {
                format!("{name}{:?}", plan.dispatches[idx].params)
            } else {
                name.clone()
            };
            grouped.entry(key).or_default().push(idx);
        }

        let mut results = Vec::with_capacity(grouped.len());
        let mut rec = Recorder::new(ctx, &self.pipelines);
        for (name, indices) in grouped {
            let subset: Vec<backend::recorder::ResolvedDispatch> = indices
                .iter()
                .map(|&i| {
                    let mut d = plan.dispatches[i].clone();
                    d.barrier_before = false;
                    d
                })
                .collect();
            rec.begin_step()?;
            rec.replay_resolved(&subset)?;
            rec.commit_and_wait()?;
            let mut samples = [0.0f64; 3];
            for s in &mut samples {
                rec.begin_step()?;
                rec.replay_resolved(&subset)?;
                rec.commit_and_wait()?;
                *s = rec.gpu_seconds().unwrap_or(0.0) * 1e6;
            }
            samples.sort_by(|a, b| a.total_cmp(b));
            results.push((name, indices.len(), samples[1]));
        }
        results.sort_by(|a, b| b.2.total_cmp(&a.2));
        Ok(results)
    }
}

/// Compute all `r + 1` PLE n-gram histories for `tokens` starting from `initial`:
/// `out[0] = initial`, `out[k] = history after tokens[0..k]`.
pub fn ple_prefix_histories(
    initial: [i64; PLE_CONTEXT_LEN],
    tokens: &[u32],
) -> Vec<[i64; PLE_CONTEXT_LEN]> {
    let mut out = Vec::with_capacity(tokens.len() + 1);
    let mut cur = initial;
    out.push(cur);
    for &tok in tokens {
        cur = [cur[1], i64::from(tok)];
        out.push(cur);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_source_compiles_without_atomics() -> Result<()> {
        assert!(!WIDE_QMV_KERNEL_SOURCE.contains("atomic_"));
        assert!(!KERNEL_SOURCE.contains("atomic_"));
        let ctx = match MetalContext::new() {
            Ok(ctx) => ctx,
            Err(err) => {
                eprintln!("skip: no Metal device ({err})");
                return Ok(());
            }
        };
        let cache = pipeline_cache(&ctx)?;
        for name in [
            KERNEL_QMV_WIDE_Q4_M2,
            KERNEL_QMV_WIDE_Q4_M3,
            KERNEL_QMV_WIDE_Q4_M4,
            KERNEL_QMV_WIDE_Q8_M2,
            KERNEL_QMV_WIDE_Q8_M3,
            KERNEL_QMV_WIDE_Q8_M4,
            KERNEL_DENSE_GEMV_BN1_M3,
            KERNEL_HC_READ_DOWN_M3,
            KERNEL_HC_READ_UP_M3,
            KERNEL_GDN_PRE_CKPT,
            KERNEL_GDN_RECURRENCE_CKPT,
            KERNEL_GDN_NORM_GATE,
            KERNEL_GDN_RESTORE,
            KERNEL_PLE_CONV1D_CKPT,
            KERNEL_ROUTER_SELECT,
            KERNEL_MOE_GATE_UP_SWIGLU,
            KERNEL_MOE_DOWN,
            KERNEL_SHARED_GATE_UP_M3,
            KERNEL_MOE_COMBINE,
        ] {
            cache.get(&PipelineKey::new(name))?;
        }
        Ok(())
    }

    #[test]
    fn ple_prefix_histories_track_sliding_window() {
        let hist = ple_prefix_histories([10, 20], &[30, 40, 50]);
        assert_eq!(hist, vec![[10, 20], [20, 30], [30, 40], [40, 50]]);
    }

    #[test]
    fn unique_experts_counts_deduplicate_per_layer() {
        let per_layer = vec![
            vec![1, 2, 3, 1, 2, 4],
            vec![5, 5, 5, 5],
        ];
        assert_eq!(unique_experts_per_layer(&per_layer), vec![4, 1]);
    }
}
