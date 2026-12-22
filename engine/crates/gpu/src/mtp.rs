//! V13b — Qwen4 MTP draft head on Metal.
//!
//! The head follows `model::mtp::MtpHead` and MTPLX `mtp_forward`:
//! embed → full-width preparation → one QSA+MoE decoder layer → the head's
//! own mixer → the shared trunk lm_head. All weights remain views into the
//! aligned no-copy pack. A draft is encoded into one command buffer and the
//! host synchronizes only once, when it returns logits and the pre-mixer
//! hidden state.
//!
//! Most of the implementation is composition of V1/V2b/V3/V4a/V4b/V7. The
//! only new MSL is the full-width (8192) RMSNorm used by `pre_fc_norm_hidden`;
//! V3's single-row kernel is intentionally capped at 4096. The same kernel
//! handles `pre_fc_norm_embedding` and applies the documented `+1` to these
//! two zero-centred norm weights without copying them into another buffer.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use backend::{DispatchShape, MetalContext, PipelineCache, PipelineKey, Recorder, RecorderStats};
use loader::DType;
use model::mtp::{
    MTP_ATTN_PREFIX, MTP_DENSE_GROUP_SIZE, MTP_GROUP_SIZE, MTP_HIDDEN, MTP_LAYER_PREFIX,
    MTP_MIXER_PREFIX, MTP_MLP_PREFIX, MTP_RMS_NORM_EPS, MTP_STREAMS, MTP_WIDENED,
};
use model::qsa::{HEAD_DIM, HIDDEN_SIZE, NUM_HEADS, NUM_KV_HEADS};

use crate::arena::{Arena, BufView, ElementType};
use crate::blk_hc::{HcBlock, HcOutputs, HcWorkspace};
use crate::blk_moe::{MoeBlock, MoeWorkspace, TOP_K};
use crate::blk_qsa::{QsaWorkspace, project};
use crate::k_attn::{
    self, DEFAULT_KV_CAP, KvCacheGpu, QSA_ATTENTION_SCALE, QSA_HEAD_DIM, QSA_HEADS, QSA_KV_HEADS,
    QSA_Q_STREAM, SDPA_2PASS_MIN_KEYS, SDPA_PARALLEL_THREADS, SdpaArgs, rope_partial, sdpa,
    split_q_gate, sub_f32,
};
use crate::k_elem::{self, rms_norm_row};
use crate::k_qmv::{Qmat, qmv, qmv_shape};
use crate::pack::{GpuPack, GpuTensor};

const EMBED_BASE: &str = "language_model.model.embed_tokens";
const LM_HEAD_BASE: &str = "language_model.lm_head";
const LM_HEAD_GROUP_SIZE: usize = 64;
const LM_HEAD_BITS: u8 = 8;
const PREPARE_THREADS_MAX: usize = 1024;

pub const KERNEL_MTP_RMS_NORM: &str = "k_mtp_rms_norm_shifted";
pub const KERNEL_MTP_QMV_FAST_Q4: &str = "k_mtp_qmv_fast_q4";
pub const KERNEL_MTP_QMV_FAST_Q8: &str = "k_mtp_qmv_fast_q8";
pub const KERNEL_MTP_SDPA_VECTOR: &str = "k_mtp_sdpa_vector";
pub const KERNEL_MTP_OUTPUT_GATE: &str = "k_mtp_qsa_output_gate";

/// MSL helpers owned by V13b:
/// 1. `k_mtp_rms_norm_shifted`: full-width (8192/2048) RMSNorm with `+1` weight
///    shift for `pre_fc_norm_{hidden,embedding}`.
/// 2. `k_mtp_qmv_fast_q4`: exact `qmv_fast_q4` compiled under `#pragma METAL fp
///    contract(off)` (matching `k_gather.metal` and the CPU `qk32` oracle;
///    `k_qmv.metal` omits `fp contract(off)`, causing 1-ULP FMA flips on MTP's
///    g32 QSA projections).
/// 3. `k_mtp_sdpa_vector`: race-free single-pass `sdpa_vector` (`kv_len < 1024`)
///    with exact sequential `normalizer` and `P·V` reduction matching
///    `model::qsa::dense_attention_head`.
/// 4. `k_mtp_qsa_output_gate`: `round_bf16(attended * sigmoid_bf16(gate))`
///    using `metal::precise::exp` (matching `model::mlx_emu::emu::sigmoid_bf16`
///    and `blk_hc::hc_sigmoid`).
const MTP_KERNEL_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)
#pragma clang fp contract(off)

inline float mtp_bf16_element(device const uint32_t* packed, uint index) {
    const uint word = packed[index >> 1];
    return (index & 1u) != 0u ? as_type<float>(word & 0xFFFF0000u)
                              : as_type<float>(word << 16);
}

inline float mtp_round_bf16(float value) {
    if (isnan(value)) return value;
    const uint bits = as_type<uint>(value);
    const uint lsb = (bits >> 16) & 1u;
    const uint rounded = (bits + (0x7FFFu + lsb)) & 0xFFFF0000u;
    return as_type<float>(rounded);
}

inline uint mtp_word_half(const device uint32_t* wl, uint g) {
    const uint word = wl[g >> 1];
    return (g & 1u) != 0u ? (word >> 16) : (word & 0xFFFFu);
}

constant constexpr uint MTP_EXP_T_HI[64] = {
    0x3f800000u, 0x3f8164d2u, 0x3f82cd87u, 0x3f843a29u,
    0x3f85aac3u, 0x3f871f62u, 0x3f88980fu, 0x3f8a14d5u,
    0x3f8b95c2u, 0x3f8d1adfu, 0x3f8ea43au, 0x3f9031dcu,
    0x3f91c3d3u, 0x3f935a2bu, 0x3f94f4f0u, 0x3f96942du,
    0x3f9837f0u, 0x3f99e046u, 0x3f9b8d3au, 0x3f9d3edau,
    0x3f9ef532u, 0x3fa0b051u, 0x3fa27043u, 0x3fa43516u,
    0x3fa5fed7u, 0x3fa7cd94u, 0x3fa9a15bu, 0x3fab7a3au,
    0x3fad583fu, 0x3faf3b79u, 0x3fb123f6u, 0x3fb311c4u,
    0x3fb504f3u, 0x3fb6fd92u, 0x3fb8fbafu, 0x3fbaff5bu,
    0x3fbd08a4u, 0x3fbf179au, 0x3fc12c4du, 0x3fc346cdu,
    0x3fc5672au, 0x3fc78d75u, 0x3fc9b9beu, 0x3fcbec15u,
    0x3fce248cu, 0x3fd06334u, 0x3fd2a81eu, 0x3fd4f35bu,
    0x3fd744fdu, 0x3fd99d16u, 0x3fdbfbb8u, 0x3fde60f5u,
    0x3fe0ccdfu, 0x3fe33f89u, 0x3fe5b907u, 0x3fe8396au,
    0x3feac0c7u, 0x3fed4f30u, 0x3fefe4bau, 0x3ff28177u,
    0x3ff5257du, 0x3ff7d0dfu, 0x3ffa83b3u, 0x3ffd3e0cu,
};

constant constexpr uint MTP_EXP_T_LO[64] = {
    0x00000000u, 0xb1c43fd0u, 0xb34ea7a9u, 0xb2f14c87u,
    0x334f9891u, 0xb352c2e6u, 0xb37eda4bu, 0x336a92deu,
    0xb260aba1u, 0x3336fcb7u, 0xb3697465u, 0x330628cdu,
    0x33675624u, 0x32bc4f9cu, 0xb32e0212u, 0x32dc8061u,
    0x33231b71u, 0xb359be90u, 0xb30c5563u, 0xb331a601u,
    0x33412342u, 0x31fb9715u, 0x30c3125au, 0xb323ec33u,
    0xb32c9d5eu, 0xb3162d36u, 0xb3162b08u, 0xb314ad82u,
    0xb22deaf6u, 0xb3252decu, 0xb37c5aa8u, 0x32154889u,
    0x32cfe77au, 0xb266b974u, 0x330ec5f7u, 0xb31bd983u,
    0xb3414fe8u, 0xb3130b1au, 0xb2d6663eu, 0xb2976da2u,
    0x320aa837u, 0xb2dd5119u, 0xb37323a2u, 0xb006c6c0u,
    0x3228fc24u, 0xb2944353u, 0xb35c1daau, 0xb3286024u,
    0xb2d4a58au, 0xb2f61d41u, 0xb3504a1cu, 0xb37b43e3u,
    0xb21eab59u, 0x33657d15u, 0xb2441be6u, 0x33207898u,
    0xb24116deu, 0x3276cca1u, 0xb348464au, 0x32f167ffu,
    0x32292436u, 0x336615a2u, 0xb2923758u, 0x31cf486cu,
};

inline float mtp_expf_exact(float x) {
    if (x == 0.0f) return 1.0f;
    if (x < -104.0f) return 0.0f;
    if (x > 88.722839f) return INFINITY;
    const float nf = rint(x * as_type<float>(0x42b8aa3bu));
    const int n = int(nf);
    // 4-part exact Cody-Waite reduction for ln(2)/64 (pure FMA, fast-math safe).
    float r = fma(-nf, as_type<float>(0x3c314000u), x);
    r = fma(-nf, as_type<float>(0x37484000u), r);
    r = fma(-nf, as_type<float>(0x31fec000u), r);
    r = fma(-nf, as_type<float>(0x2ce8e7bcu), r);
    const uint j = uint(n) & 63u;
    const int k = n >> 6;
    const float t_hi = as_type<float>(MTP_EXP_T_HI[j]);
    const float t_lo = as_type<float>(MTP_EXP_T_LO[j]);
    const float q = fma(fma(as_type<float>(0x3d2aaaabu), r, as_type<float>(0x3e2aaaabu)), r, 0.5f);
    const float poly = fma(q, r * r, r);
    const float val = t_hi + fma(t_hi, poly, t_lo);
    return ldexp(val, k);
}

inline float mtp_sigmoid_bf16(float value) {
    const float exponential = mtp_round_bf16(mtp_expf_exact(abs(value)));
    const float denominator = mtp_round_bf16(1.0f + exponential);
    const float reciprocal = mtp_round_bf16(metal::precise::divide(1.0f, denominator));
    if (value < 0.0f) return reciprocal;
    return mtp_round_bf16(1.0f - reciprocal);
}

kernel void k_mtp_rms_norm_shifted(
    device const float*    x         [[buffer(0)]],
    device const uint32_t* weight    [[buffer(1)]],
    device float*          y         [[buffer(2)]],
    constant uint&         width     [[buffer(3)]],
    constant uint&         n_threads [[buffer(4)]],
    constant float&        eps       [[buffer(5)]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float tree[32];
    if (tid < 32u) tree[tid] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc = 0.0f;
    for (uint start = tid * 4u; start < width; start += n_threads * 4u) {
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint index = start + i;
            if (index < width) {
                const float value = x[index];
                acc = fma(value, value, acc);
            }
        }
    }
    const float partial = simd_sum(acc);
    if (lane == 0u) tree[sgid] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float value = tree[tid];
        #pragma unroll
        for (uint offset = 1u; offset < 32u; offset <<= 1) {
            value += simd_shuffle_xor(value, offset);
        }
        if (tid == 0u) tree[0] = value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inverse = 1.0f / sqrt(tree[0] / (float)width + eps);
    for (uint i = tid; i < width; i += n_threads) {
        const float scaled = mtp_round_bf16(x[i] * inverse);
        // attach_mtp applies +1 only to pre_fc_norm_{hidden,embedding}.
        const float shifted = mtp_round_bf16(mtp_bf16_element(weight, i) + 1.0f);
        y[i] = mtp_round_bf16(scaled * shifted);
    }
}

kernel void k_mtp_qmv_fast_q4(
    device const float* x [[buffer(0)]],
    device const uint32_t* w [[buffer(1)]],
    device const uint32_t* scales [[buffer(2)]],
    device const uint32_t* biases [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant uint32_t& in_vec_size [[buffer(5)]],
    constant uint32_t& out_vec_size [[buffer(6)]],
    constant uint32_t& group_size [[buffer(7)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]])
{
    constexpr uint MTP_SIMD = 32;
    constexpr uint MTP_RES_SG = 4;
    constexpr uint MTP_ROWS_TG = 8;
    constexpr uint PACKS_PER_THREAD = 2;
    constexpr uint VALUES_PER_THREAD = 16;
    constexpr uint BLOCK = VALUES_PER_THREAD * MTP_SIMD;
    constexpr uint BLOCK_WORDS = BLOCK / 8;

    const uint out_row = tid.y * MTP_ROWS_TG + simd_gid * MTP_RES_SG;
    const uint words_per_row = in_vec_size / 8;
    const uint groups_per_row = in_vec_size / group_size;
    const uint scale_step = group_size / VALUES_PER_THREAD;
    const uint lane_group = simd_lid / scale_step;

    device float* yv = y + size_t(tid.x) * out_vec_size + out_row;
    device const uint32_t* wl =
        w + size_t(out_row) * words_per_row + size_t(simd_lid) * PACKS_PER_THREAD;
    device const float* xv =
        x + size_t(tid.x) * in_vec_size + size_t(simd_lid) * VALUES_PER_THREAD;

    thread float x_thread[VALUES_PER_THREAD];
    float result[MTP_RES_SG] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint k = 0; k < in_vec_size; k += BLOCK) {
        #pragma unroll
        for (uint i = 0; i < VALUES_PER_THREAD; ++i) {
            x_thread[i] = mtp_round_bf16(xv[i]);
        }
        float sum = 0.0f;
        #pragma unroll
        for (uint i = 0; i < VALUES_PER_THREAD; i += 4u) {
            const float partial = mtp_round_bf16(mtp_round_bf16(mtp_round_bf16(
                x_thread[i] + x_thread[i + 1]) + x_thread[i + 2]) + x_thread[i + 3]);
            sum += partial;
            x_thread[i + 1] /= 16.0f;
            x_thread[i + 2] /= 256.0f;
            x_thread[i + 3] /= 4096.0f;
        }
        const uint g_pass = k / group_size;
        #pragma unroll
        for (uint row = 0; row < MTP_RES_SG; ++row) {
            const device uint32_t* wr = wl + size_t(row) * words_per_row;
            const float s = mtp_bf16_element(
                scales, size_t(out_row + row) * groups_per_row + g_pass + lane_group);
            const float b = mtp_bf16_element(
                biases, size_t(out_row + row) * groups_per_row + g_pass + lane_group);
            float accum = 0.0f;
            #pragma unroll
            for (uint g = 0; g < VALUES_PER_THREAD / 4u; ++g) {
                const uint packed = mtp_word_half(wr, g);
                const float p = x_thread[4 * g + 0] * float(packed & 0x000Fu)
                              + x_thread[4 * g + 1] * float(packed & 0x00F0u)
                              + x_thread[4 * g + 2] * float(packed & 0x0F00u)
                              + x_thread[4 * g + 3] * float(packed & 0xF000u);
                accum += p;
            }
            result[row] += fma(s, accum, sum * b);
        }
        xv += BLOCK;
        wl += BLOCK_WORDS;
    }

    #pragma unroll
    for (uint row = 0; row < MTP_RES_SG; ++row) {
        result[row] = simd_sum(result[row]);
        if (simd_lid == 0u) {
            yv[row] = mtp_round_bf16(result[row]);
        }
    }
}

kernel void k_mtp_qmv_fast_q8(
    device const float* x [[buffer(0)]],
    device const uint32_t* w [[buffer(1)]],
    device const uint32_t* scales [[buffer(2)]],
    device const uint32_t* biases [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant uint32_t& in_vec_size [[buffer(5)]],
    constant uint32_t& out_vec_size [[buffer(6)]],
    constant uint32_t& group_size [[buffer(7)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]])
{
    constexpr uint MTP_SIMD = 32;
    constexpr uint MTP_RES_SG = 4;
    constexpr uint MTP_ROWS_TG = 8;
    constexpr uint PACKS_PER_THREAD = 2;
    constexpr uint VALUES_PER_THREAD = 8;
    constexpr uint BLOCK = VALUES_PER_THREAD * MTP_SIMD;
    constexpr uint BLOCK_WORDS = BLOCK / 4;

    const uint out_row = tid.y * MTP_ROWS_TG + simd_gid * MTP_RES_SG;
    const uint words_per_row = in_vec_size / 4;
    const uint groups_per_row = in_vec_size / group_size;
    const uint scale_step = group_size / VALUES_PER_THREAD;
    const uint lane_group = simd_lid / scale_step;

    device float* yv = y + size_t(tid.x) * out_vec_size + out_row;
    device const uint32_t* wl =
        w + size_t(out_row) * words_per_row + size_t(simd_lid) * PACKS_PER_THREAD;
    device const float* xv =
        x + size_t(tid.x) * in_vec_size + size_t(simd_lid) * VALUES_PER_THREAD;

    thread float x_thread[VALUES_PER_THREAD];
    float result[MTP_RES_SG] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint k = 0; k < in_vec_size; k += BLOCK) {
        float sum = 0.0f;
        #pragma unroll
        for (uint i = 0; i < VALUES_PER_THREAD; ++i) {
            x_thread[i] = mtp_round_bf16(xv[i]);
            sum += x_thread[i];
        }
        const uint g_pass = k / group_size;
        #pragma unroll
        for (uint row = 0; row < MTP_RES_SG; ++row) {
            const device uint32_t* wr = wl + size_t(row) * words_per_row;
            const float s = mtp_bf16_element(
                scales, size_t(out_row + row) * groups_per_row + g_pass + lane_group);
            const float b = mtp_bf16_element(
                biases, size_t(out_row + row) * groups_per_row + g_pass + lane_group);
            float accum = 0.0f;
            #pragma unroll
            for (uint i = 0; i < VALUES_PER_THREAD; ++i) {
                const uint word = wr[i >> 2];
                const uint q = (word >> (8u * (i & 3u))) & 0xFFu;
                accum += x_thread[i] * float(q);
            }
            result[row] += fma(s, accum, sum * b);
        }
        xv += BLOCK;
        wl += BLOCK_WORDS;
    }

    #pragma unroll
    for (uint row = 0; row < MTP_RES_SG; ++row) {
        result[row] = simd_sum(result[row]);
        if (simd_lid == 0u) {
            yv[row] = mtp_round_bf16(result[row]);
        }
    }
}

kernel void k_mtp_sdpa_vector(
    device const float* q [[buffer(0)]],
    device const uint32_t* kcache [[buffer(1)]],
    device const uint32_t* vcache [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& heads [[buffer(4)]],
    constant uint& kv_heads [[buffer(5)]],
    constant uint& pos0 [[buffer(6)]],
    constant float& scale [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint MTP_HD = 256;
    constexpr uint MTP_SIMD = 32;
    constexpr uint MTP_SG = 8;
    constexpr uint MTP_MAX_K = 1024;

    const uint tid = sgid * MTP_SIMD + lane;
    const uint row = tgid / heads;
    const uint head = tgid - row * heads;
    const uint kv_head = (head * kv_heads) / heads;
    const uint visible = pos0 + row + 1u;
    const uint q_base = tgid * MTP_HD;
    const uint kv_offset_w = (kv_head * MTP_HD) >> 1;
    const uint kv_stride_w = (kv_heads * MTP_HD) >> 1;

    threadgroup float q_shared[MTP_HD];
    threadgroup float scores[MTP_MAX_K];
    threadgroup float sg_max[MTP_SG];
    threadgroup float tg_norm;

    q_shared[tid] = q[q_base + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = tid; t < visible; t += MTP_SG * MTP_SIMD) {
        device const uint4* kvec =
            reinterpret_cast<device const uint4*>(kcache + t * kv_stride_w + kv_offset_w);
        float acc = 0.0f;
        for (uint g = 0u; g < MTP_HD / 8u; ++g) {
            const uint4 w = kvec[g];
            const uint d = g * 8u;
            acc += q_shared[d + 0u] * as_type<float>(w.x << 16);
            acc += q_shared[d + 1u] * as_type<float>(w.x & 0xFFFF0000u);
            acc += q_shared[d + 2u] * as_type<float>(w.y << 16);
            acc += q_shared[d + 3u] * as_type<float>(w.y & 0xFFFF0000u);
            acc += q_shared[d + 4u] * as_type<float>(w.z << 16);
            acc += q_shared[d + 5u] * as_type<float>(w.z & 0xFFFF0000u);
            acc += q_shared[d + 6u] * as_type<float>(w.w << 16);
            acc += q_shared[d + 7u] * as_type<float>(w.w & 0xFFFF0000u);
        }
        scores[t] = acc * scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_max = -INFINITY;
    for (uint t = tid; t < visible; t += MTP_SG * MTP_SIMD) {
        local_max = max(local_max, scores[t]);
    }
    const float sg_m = simd_max(local_max);
    if (lane == 0u) sg_max[sgid] = sg_m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float maximum = simd_max(lane < MTP_SG ? sg_max[lane] : -INFINITY);

    for (uint t = tid; t < visible; t += MTP_SG * MTP_SIMD) {
        scores[t] = mtp_expf_exact(scores[t] - maximum);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float norm = 0.0f;
        for (uint t = 0u; t < visible; ++t) {
            norm += scores[t];
        }
        tg_norm = norm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float normalizer = tg_norm;

    if (tid < MTP_HD / 2u) {
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        uint v_word = kv_offset_w + tid;
        for (uint tok = 0u; tok < visible; ++tok) {
            const float p = scores[tok];
            const uint word = vcache[v_word];
            acc0 += p * as_type<float>(word << 16);
            acc1 += p * as_type<float>(word & 0xFFFF0000u);
            v_word += kv_stride_w;
        }
        out[q_base + 2u * tid] = mtp_round_bf16(metal::precise::divide(acc0, normalizer));
        out[q_base + 2u * tid + 1u] = mtp_round_bf16(metal::precise::divide(acc1, normalizer));
    }
}

kernel void k_mtp_qsa_output_gate(
    device const float* attended [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    const uint n4 = n >> 2;
    if (tid >= n4) return;
    const float4 a = reinterpret_cast<device const float4*>(attended)[tid];
    const float4 g = reinterpret_cast<device const float4*>(gate)[tid];
    reinterpret_cast<device float4*>(y)[tid] = float4(
        mtp_round_bf16(a.x * mtp_sigmoid_bf16(g.x)),
        mtp_round_bf16(a.y * mtp_sigmoid_bf16(g.y)),
        mtp_round_bf16(a.z * mtp_sigmoid_bf16(g.z)),
        mtp_round_bf16(a.w * mtp_sigmoid_bf16(g.w))
    );
}
"#;

fn mtp_rms_norm_key() -> PipelineKey {
    PipelineKey::new(KERNEL_MTP_RMS_NORM)
}

fn mtp_qmv_fast_q4_key() -> PipelineKey {
    PipelineKey::new(KERNEL_MTP_QMV_FAST_Q4)
}

fn mtp_qmv_fast_q8_key() -> PipelineKey {
    PipelineKey::new(KERNEL_MTP_QMV_FAST_Q8)
}

fn mtp_sdpa_vector_key() -> PipelineKey {
    PipelineKey::new(KERNEL_MTP_SDPA_VECTOR)
}

fn mtp_output_gate_key() -> PipelineKey {
    PipelineKey::new(KERNEL_MTP_OUTPUT_GATE)
}

fn mtp_project_qsa(rec: &mut Recorder<'_>, mat: &Qmat, x: &BufView, y: &BufView) -> Result<()> {
    if mat.bits == 4 && mat.is_fast() {
        ensure!(
            mat.input.is_multiple_of(mat.group_size) && mat.group_size.is_multiple_of(16),
            "{}: invalid q4 fast geometry K={} gs={}",
            mat.weight.name,
            mat.input,
            mat.group_size
        );
        ensure!(
            x.elements() >= mat.input && y.len_bytes() >= mat.out * 4,
            "{}: buffer too small for {}x{}",
            mat.weight.name,
            mat.out,
            mat.input
        );
        return rec.dispatch(
            &mtp_qmv_fast_q4_key(),
            &[
                (x.buffer(), x.offset()),
                (mat.weight.buffer(), mat.weight.offset),
                (mat.scales.buffer(), mat.scales.offset),
                (mat.biases.buffer(), mat.biases.offset),
                (y.buffer(), y.offset()),
            ],
            &[mat.input as u32, mat.out as u32, mat.group_size as u32],
            5,
            qmv_shape(mat.out),
        );
    }
    project(rec, mat, x, y, 1)
}

fn mtp_qmv_q8(rec: &mut Recorder<'_>, mat: &Qmat, x: &BufView, y: &BufView) -> Result<()> {
    if mat.bits == 8 && mat.is_fast() {
        ensure!(
            mat.input.is_multiple_of(mat.group_size) && mat.group_size.is_multiple_of(8),
            "{}: invalid q8 fast geometry K={} gs={}",
            mat.weight.name,
            mat.input,
            mat.group_size
        );
        ensure!(
            x.elements() >= mat.input && y.len_bytes() >= mat.out * 4,
            "{}: buffer too small for {}x{}",
            mat.weight.name,
            mat.out,
            mat.input
        );
        return rec.dispatch(
            &mtp_qmv_fast_q8_key(),
            &[
                (x.buffer(), x.offset()),
                (mat.weight.buffer(), mat.weight.offset),
                (mat.scales.buffer(), mat.scales.offset),
                (mat.biases.buffer(), mat.biases.offset),
                (y.buffer(), y.offset()),
            ],
            &[mat.input as u32, mat.out as u32, mat.group_size as u32],
            5,
            qmv_shape(mat.out),
        );
    }
    qmv(rec, mat, x, y)
}

fn mtp_sdpa(rec: &mut Recorder<'_>, args: &SdpaArgs<'_>) -> Result<()> {
    if args.kv_len < SDPA_2PASS_MIN_KEYS && args.rows == 1 {
        return rec.dispatch(
            &mtp_sdpa_vector_key(),
            &[
                (args.q.buffer(), args.q.offset()),
                (args.keys.buffer(), args.keys.offset),
                (args.values.buffer(), args.values.offset),
                (args.out.buffer(), args.out.offset()),
            ],
            &[
                args.heads as u32,
                args.kv_heads as u32,
                args.pos0 as u32,
                QSA_ATTENTION_SCALE.to_bits(),
            ],
            4,
            DispatchShape::linear(args.rows * args.heads, SDPA_PARALLEL_THREADS),
        );
    }
    sdpa(rec, args)
}

fn mtp_output_gate(
    rec: &mut Recorder<'_>,
    attended: &BufView,
    gate: &BufView,
    y: &BufView,
) -> Result<()> {
    let n = attended.elements();
    ensure!(
        n.is_multiple_of(4) && gate.elements() == n && y.elements() == n,
        "mtp_output_gate: mismatched lengths ({}, {}, {})",
        n,
        gate.elements(),
        y.elements()
    );
    rec.dispatch(
        &mtp_output_gate_key(),
        &[
            (attended.buffer(), attended.offset()),
            (gate.buffer(), gate.offset()),
            (y.buffer(), y.offset()),
        ],
        &[n as u32],
        3,
        DispatchShape::linear((n / 4).div_ceil(256), 256),
    )
}

/// Combined source used only by the MTP head. V9 already performs all the
/// file-scope helper renames needed by V1/V2a/V3/V4a/V4b/V7/V8a.
pub fn kernel_source() -> String {
    let mut source = crate::kernel_source::combined();
    source.push('\n');
    source.push_str(MTP_KERNEL_SOURCE);
    source
}

pub fn pipeline_cache(ctx: &MetalContext) -> Result<PipelineCache> {
    PipelineCache::new(ctx, &kernel_source())
}

fn tensor(pack: &GpuPack, name: &str) -> Result<GpuTensor> {
    pack.tensor(name)
        .cloned()
        .with_context(|| format!("missing tensor {name}"))
}

fn norm_tensor(pack: &GpuPack, name: &str, width: usize) -> Result<GpuTensor> {
    let value = tensor(pack, name)?;
    ensure!(
        value.dtype == DType::BF16 && value.shape == vec![width],
        "{name}: expected BF16 [{width}], got {:?} {:?}",
        value.dtype,
        value.shape
    );
    ensure!(
        value.offset % 4 == 0,
        "{name}: offset {} is not 4-byte aligned",
        value.offset
    );
    Ok(value)
}

fn dense_tensor(pack: &GpuPack, base: &str) -> Result<GpuTensor> {
    let name = format!("{base}.weight");
    let value = tensor(pack, &name)?;
    ensure!(
        value.dtype == DType::BF16 && value.shape == vec![MTP_HIDDEN, MTP_HIDDEN],
        "{name}: expected BF16 [{MTP_HIDDEN}, {MTP_HIDDEN}], got {:?} {:?}",
        value.dtype,
        value.shape
    );
    ensure!(
        value.offset % 8 == 0,
        "{name}: offset {} is not 8-byte aligned",
        value.offset
    );
    Ok(value)
}

fn prepare_threads(width: usize) -> Result<usize> {
    ensure!(
        width > 0 && width.is_multiple_of(4),
        "norm width {width} is not a multiple of four"
    );
    let threads = (width / 4).min(PREPARE_THREADS_MAX).next_multiple_of(32);
    ensure!(
        threads <= PREPARE_THREADS_MAX,
        "norm width {width} requires {threads} threads"
    );
    Ok(threads)
}

fn shifted_rms_norm(
    rec: &mut Recorder<'_>,
    x: &BufView,
    weight: &GpuTensor,
    y: &BufView,
    width: usize,
) -> Result<()> {
    ensure!(
        x.elements() == width && y.elements() == width,
        "{}: preparation norm expects {width} elements",
        weight.name
    );
    let threads = prepare_threads(width)?;
    rec.dispatch(
        &mtp_rms_norm_key(),
        &[
            (x.buffer(), x.offset()),
            (weight.buffer(), weight.offset),
            (y.buffer(), y.offset()),
        ],
        &[width as u32, threads as u32, MTP_RMS_NORM_EPS.to_bits()],
        3,
        DispatchShape::linear(1, threads),
    )
}

/// QSA with MTP tensor names and group-32 projections. It reuses V7's cache,
/// workspace, dispatch helper and attention kernels; only construction and
/// composition live here because `BlkQsa::open` is deliberately trunk-specific.
#[derive(Debug, Clone)]
struct MtpQsa {
    q_proj: Qmat,
    k_proj: Qmat,
    v_proj: Qmat,
    o_proj: Qmat,
    q_norm: GpuTensor,
    k_norm: GpuTensor,
    cache: KvCacheGpu,
}

impl MtpQsa {
    fn open(ctx: &MetalContext, pack: &GpuPack, kv_cap: usize) -> Result<Self> {
        let prefix = MTP_ATTN_PREFIX;
        let q_proj = Qmat::open(pack, &format!("{prefix}.q_proj"), MTP_GROUP_SIZE)?;
        let k_proj = Qmat::open(pack, &format!("{prefix}.k_proj"), MTP_GROUP_SIZE)?;
        let v_proj = Qmat::open(pack, &format!("{prefix}.v_proj"), MTP_GROUP_SIZE)?;
        let o_proj = Qmat::open(pack, &format!("{prefix}.o_proj"), MTP_GROUP_SIZE)?;
        for (actual, expected, label) in [
            (q_proj.out, NUM_HEADS * 2 * HEAD_DIM, "q_proj out"),
            (q_proj.input, HIDDEN_SIZE, "q_proj in"),
            (k_proj.out, NUM_KV_HEADS * HEAD_DIM, "k_proj out"),
            (k_proj.input, HIDDEN_SIZE, "k_proj in"),
            (v_proj.out, NUM_KV_HEADS * HEAD_DIM, "v_proj out"),
            (v_proj.input, HIDDEN_SIZE, "v_proj in"),
            (o_proj.out, HIDDEN_SIZE, "o_proj out"),
            (o_proj.input, NUM_HEADS * HEAD_DIM, "o_proj in"),
        ] {
            ensure!(
                actual == expected,
                "{prefix} {label}: got {actual}, expected {expected}"
            );
        }
        for (name, mat) in [
            ("q_proj", &q_proj),
            ("k_proj", &k_proj),
            ("v_proj", &v_proj),
            ("o_proj", &o_proj),
        ] {
            ensure!(
                mat.group_size == MTP_GROUP_SIZE,
                "{prefix}.{name}: expected group {MTP_GROUP_SIZE}, got {}",
                mat.group_size
            );
        }
        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm: norm_tensor(pack, &format!("{prefix}.q_norm.weight"), HEAD_DIM)?,
            k_norm: norm_tensor(pack, &format!("{prefix}.k_norm.weight"), HEAD_DIM)?,
            cache: KvCacheGpu::new(ctx, NUM_KV_HEADS, HEAD_DIM, kv_cap)?,
        })
    }

    fn forward(
        &mut self,
        rec: &mut Recorder<'_>,
        x: &BufView,
        out: &BufView,
        ws: &QsaWorkspace,
    ) -> Result<()> {
        ensure!(x.elements() == HIDDEN_SIZE && out.elements() == HIDDEN_SIZE);
        let pos0 = self.cache.len();
        ensure!(
            pos0 < self.cache.cap(),
            "MTP KV cache is full ({} tokens)",
            self.cache.cap()
        );
        let tables = k_attn::rope_tables_rows(&[pos0]);
        let mut table_view = sub_f32(&ws.rope_tables, k_attn::QSA_ROTARY_DIM)?;
        table_view.fill_f32(&tables);

        let q_projected = sub_f32(&ws.q_projected, QSA_HEADS * QSA_Q_STREAM)?;
        let q_raw = sub_f32(&ws.q_raw, QSA_HEADS * QSA_HEAD_DIM)?;
        let q_normed = sub_f32(&ws.q_normed, QSA_HEADS * QSA_HEAD_DIM)?;
        let q_post = sub_f32(&ws.q_post, QSA_HEADS * QSA_HEAD_DIM)?;
        let gate = sub_f32(&ws.gate, QSA_HEADS * QSA_HEAD_DIM)?;
        let k_raw = sub_f32(&ws.k_raw, QSA_KV_HEADS * QSA_HEAD_DIM)?;
        let k_normed = sub_f32(&ws.k_normed, QSA_KV_HEADS * QSA_HEAD_DIM)?;
        let k_post = sub_f32(&ws.k_post, QSA_KV_HEADS * QSA_HEAD_DIM)?;
        let v = sub_f32(&ws.v, QSA_KV_HEADS * QSA_HEAD_DIM)?;
        let attended = sub_f32(&ws.attended, QSA_HEADS * QSA_HEAD_DIM)?;

        mtp_project_qsa(rec, &self.q_proj, x, &q_projected)?;
        mtp_project_qsa(rec, &self.k_proj, x, &k_raw)?;
        mtp_project_qsa(rec, &self.v_proj, x, &v)?;
        split_q_gate(rec, &q_projected, &q_raw, &gate, QSA_HEADS)?;
        rms_norm_row(
            rec,
            &q_raw,
            Some(&self.q_norm),
            &q_normed,
            HEAD_DIM,
            MTP_RMS_NORM_EPS,
        )?;
        rope_partial(rec, &q_normed, &q_post, &table_view, QSA_HEADS)?;
        rms_norm_row(
            rec,
            &k_raw,
            Some(&self.k_norm),
            &k_normed,
            HEAD_DIM,
            MTP_RMS_NORM_EPS,
        )?;
        rope_partial(rec, &k_normed, &k_post, &table_view, QSA_KV_HEADS)?;
        self.cache.append(rec, &k_post, &v, 1)?;

        let keys = self.cache.keys().clone();
        let values = self.cache.values().clone();
        mtp_sdpa(
            rec,
            &SdpaArgs {
                q: &q_post,
                keys: &keys,
                values: &values,
                out: &attended,
                heads: QSA_HEADS,
                kv_heads: QSA_KV_HEADS,
                kv_len: self.cache.len(),
                pos0,
                rows: 1,
                scratch: &ws.two_pass,
            },
        )?;
        mtp_output_gate(rec, &attended, &gate, &attended)?;
        mtp_project_qsa(rec, &self.o_proj, &attended, out)?;
        Ok(())
    }
}

struct MtpLayerGpu {
    attn_hc: Option<HcBlock>,
    qsa: MtpQsa,
    mlp_hc: Option<HcBlock>,
    moe: MoeBlock,
}

impl MtpLayerGpu {
    #[allow(clippy::too_many_arguments)]
    fn encode(
        &mut self,
        rec: &mut Recorder<'_>,
        hyper: &BufView,
        block_out: &BufView,
        hc_workspace: &HcWorkspace,
        hc_outputs: &HcOutputs,
        qsa_workspace: &QsaWorkspace,
        moe_workspace: &mut MoeWorkspace,
    ) -> Result<()> {
        let attn_in = if let Some(attn_hc) = self.attn_hc.as_ref() {
            attn_hc.read(rec, hyper, hc_workspace, hc_outputs, 1)?;
            hc_outputs.mixed.clone()
        } else {
            hyper.clone()
        };
        self.qsa.forward(rec, &attn_in, block_out, qsa_workspace)?;
        if let Some(attn_hc) = self.attn_hc.as_ref() {
            attn_hc.write(rec, hyper, block_out, &hc_outputs.inject, hyper, 1)?;
        } else {
            k_elem::add_rp(rec, hyper, block_out, hyper)?;
        }
        let mlp_in = if let Some(mlp_hc) = self.mlp_hc.as_ref() {
            mlp_hc.read(rec, hyper, hc_workspace, hc_outputs, 1)?;
            hc_outputs.mixed.clone()
        } else {
            hyper.clone()
        };
        self.moe.decode(rec, moe_workspace, &mlp_in, block_out)?;
        if let Some(mlp_hc) = self.mlp_hc.as_ref() {
            mlp_hc.write(rec, hyper, block_out, &hc_outputs.inject, hyper, 1)?;
        } else {
            k_elem::add_rp(rec, hyper, block_out, hyper)?;
        }
        Ok(())
    }
}

/// Values returned by a single draft call.
#[derive(Debug, Clone)]
pub struct MtpDraft {
    pub logits: Vec<f32>,
    pub h_pre_mixer: Vec<f32>,
}

/// Preparation intermediates, exposed for block-level parity diagnostics.
#[derive(Debug, Clone)]
pub struct MtpPrepareOutput {
    pub hidden_norm: Vec<f32>,
    pub embedding_norm: Vec<f32>,
    pub hidden_proj: Vec<f32>,
    pub embedding_proj: Vec<f32>,
    pub prepared: Vec<f32>,
}

/// Complete GPU MTP head with its own KV history.
pub struct MtpHead {
    #[allow(dead_code)]
    gpu_pack: GpuPack,
    ctx: MetalContext,
    pipelines: PipelineCache,

    #[allow(dead_code)]
    arena: Arena,
    token: BufView,
    widened: BufView,
    embedded: BufView,
    hidden_norm: BufView,
    embedding_norm: BufView,
    hidden_proj: BufView,
    embedding_proj: BufView,
    embedding_tile: BufView,
    hyper: BufView,
    block_out: BufView,
    logits: BufView,
    hc_workspace: HcWorkspace,
    hc_outputs: HcOutputs,
    qsa_workspace: QsaWorkspace,
    moe_workspace: MoeWorkspace,

    pre_fc_norm_hidden: GpuTensor,
    pre_fc_norm_embedding: GpuTensor,
    fc_hidden: GpuTensor,
    fc_embedding: GpuTensor,
    embed_weight: GpuTensor,
    embed_scales: GpuTensor,
    embed_biases: GpuTensor,

    layer: MtpLayerGpu,
    mixer: Option<HcBlock>,
    lm_head: Qmat,
    vocab: usize,
    last_stats: RecorderStats,
    last_gpu_seconds: Option<f64>,
}

// MTL objects are moved, never shared: every operation requires `&mut self`
// and each command buffer is complete before the head can be used again.
unsafe impl Send for MtpHead {}

impl MtpHead {
    pub fn open(pack: impl AsRef<Path>) -> Result<Self> {
        let ctx = MetalContext::new().context("create Metal context for MTP")?;
        let gpu_pack = GpuPack::open(&ctx, pack).context("open aligned MTP GPU pack")?;
        let mut arena = Arena::new(&ctx.device);
        let token = arena.alloc(1, ElementType::U32)?;
        let widened = arena.alloc_f32(MTP_WIDENED)?;
        let embedded = arena.alloc_f32(MTP_HIDDEN)?;
        let hidden_norm = arena.alloc_f32(MTP_WIDENED)?;
        let embedding_norm = arena.alloc_f32(MTP_HIDDEN)?;
        let hidden_proj = arena.alloc_f32(MTP_WIDENED)?;
        let embedding_proj = arena.alloc_f32(MTP_HIDDEN)?;
        let embedding_tile = arena.alloc_f32(MTP_WIDENED)?;
        let hyper = arena.alloc_f32(MTP_WIDENED)?;
        let block_out = arena.alloc_f32(MTP_HIDDEN)?;
        let hc_workspace = HcWorkspace::new(&mut arena, 1, MTP_HIDDEN, MTP_STREAMS, 256)?;
        let hc_outputs = HcOutputs::new(&mut arena, 1, MTP_HIDDEN, MTP_STREAMS)?;
        let qsa_workspace = QsaWorkspace::new(&mut arena, 1)?;

        let qsa = MtpQsa::open(&ctx, &gpu_pack, DEFAULT_KV_CAP).context("open MTP QSA")?;
        let attn_base = format!("{MTP_LAYER_PREFIX}.attn_hyper_connection");
        let attn_hc = if gpu_pack
            .tensor(&format!("{attn_base}.hc_norm.weight"))
            .is_some()
        {
            Some(HcBlock::open(&gpu_pack, &attn_base, true)?)
        } else {
            None
        };
        let mlp_base = format!("{MTP_LAYER_PREFIX}.mlp_hyper_connection");
        let mlp_hc = if gpu_pack
            .tensor(&format!("{mlp_base}.hc_norm.weight"))
            .is_some()
        {
            Some(HcBlock::open(&gpu_pack, &mlp_base, true)?)
        } else {
            None
        };
        let moe = MoeBlock::open_with_prefix(
            &gpu_pack,
            MTP_MLP_PREFIX,
            MTP_GROUP_SIZE,
            MTP_DENSE_GROUP_SIZE,
        )?;
        let moe_workspace = moe.workspace(&mut arena, TOP_K)?;
        let mixer = if gpu_pack
            .tensor(&format!("{MTP_MIXER_PREFIX}.hc_norm.weight"))
            .is_some()
        {
            Some(HcBlock::open(&gpu_pack, MTP_MIXER_PREFIX, false)?)
        } else {
            None
        };
        let lm_head = Qmat::open(&gpu_pack, LM_HEAD_BASE, LM_HEAD_GROUP_SIZE)?;
        ensure!(
            lm_head.bits == LM_HEAD_BITS && lm_head.input == MTP_HIDDEN,
            "{LM_HEAD_BASE}: expected q{LM_HEAD_BITS} with input {MTP_HIDDEN}"
        );
        let vocab = lm_head.out;
        let logits = arena.alloc_f32(vocab)?;

        let embed_weight = tensor(&gpu_pack, &format!("{EMBED_BASE}.weight"))?;
        let embed_scales = tensor(&gpu_pack, &format!("{EMBED_BASE}.scales"))?;
        let embed_biases = tensor(&gpu_pack, &format!("{EMBED_BASE}.biases"))?;
        ensure!(
            embed_weight.shape.first().copied() == Some(vocab),
            "embedding/lm_head vocabulary mismatch"
        );
        let pre_fc_norm_hidden =
            norm_tensor(&gpu_pack, "mtp.pre_fc_norm_hidden.weight", MTP_WIDENED)?;
        let pre_fc_norm_embedding =
            norm_tensor(&gpu_pack, "mtp.pre_fc_norm_embedding.weight", MTP_HIDDEN)?;
        let fc_hidden = dense_tensor(&gpu_pack, "mtp.fc_hidden")?;
        let fc_embedding = dense_tensor(&gpu_pack, "mtp.fc_embedding")?;
        let pipelines = pipeline_cache(&ctx).context("compile MTP Metal library")?;

        Ok(Self {
            gpu_pack,
            ctx,
            pipelines,
            arena,
            token,
            widened,
            embedded,
            hidden_norm,
            embedding_norm,
            hidden_proj,
            embedding_proj,
            embedding_tile,
            hyper,
            block_out,
            logits,
            hc_workspace,
            hc_outputs,
            qsa_workspace,
            moe_workspace,
            pre_fc_norm_hidden,
            pre_fc_norm_embedding,
            fc_hidden,
            fc_embedding,
            embed_weight,
            embed_scales,
            embed_biases,
            layer: MtpLayerGpu {
                attn_hc,
                qsa,
                mlp_hc,
                moe,
            },
            mixer,
            lm_head,
            vocab,
            last_stats: RecorderStats::default(),
            last_gpu_seconds: None,
        })
    }

    pub fn vocab(&self) -> usize {
        self.vocab
    }

    pub fn cache_len(&self) -> usize {
        self.layer.qsa.cache.len()
    }

    pub fn cache_cap(&self) -> usize {
        self.layer.qsa.cache.cap()
    }

    pub fn last_stats(&self) -> RecorderStats {
        self.last_stats
    }

    pub fn last_gpu_seconds(&self) -> Option<f64> {
        self.last_gpu_seconds
    }

    pub fn reset(&mut self) {
        self.layer.qsa.cache.clear();
        self.last_stats = RecorderStats::default();
        self.last_gpu_seconds = None;
    }

    pub fn truncate_history(&mut self, len: usize) -> Result<()> {
        self.layer.qsa.cache.truncate(len)
    }

    fn validate_input(&self, widened: &[f32], token: u32) -> Result<()> {
        ensure!(
            widened.len() == MTP_WIDENED,
            "MTP draft expects {MTP_WIDENED} widened values, got {}",
            widened.len()
        );
        ensure!(
            widened.iter().all(|value| value.is_finite()),
            "MTP widened input contains NaN or infinity"
        );
        ensure!(
            (token as usize) < self.vocab,
            "token {token} is outside vocabulary {}",
            self.vocab
        );
        ensure!(self.cache_len() < self.cache_cap(), "MTP KV cache is full");
        Ok(())
    }

    fn load_input(&mut self, widened: &[f32], token: u32) {
        self.widened.fill_f32(widened);
        self.token.as_bytes_mut()[..4].copy_from_slice(&token.to_le_bytes());
    }

    fn encode_prepare(&self, rec: &mut Recorder<'_>) -> Result<()> {
        k_elem::embed_rows(
            rec,
            &self.embed_weight,
            &self.embed_scales,
            &self.embed_biases,
            &self.token,
            &self.embedded,
            MTP_HIDDEN,
        )?;
        shifted_rms_norm(
            rec,
            &self.widened,
            &self.pre_fc_norm_hidden,
            &self.hidden_norm,
            MTP_WIDENED,
        )?;
        shifted_rms_norm(
            rec,
            &self.embedded,
            &self.pre_fc_norm_embedding,
            &self.embedding_norm,
            MTP_HIDDEN,
        )?;
        crate::k_dense::matmul(
            rec,
            &self.hidden_norm,
            &self.fc_hidden,
            &self.hidden_proj,
            MTP_STREAMS,
        )?;
        crate::k_dense::matmul(
            rec,
            &self.embedding_norm,
            &self.fc_embedding,
            &self.embedding_proj,
            1,
        )?;
        k_elem::tile_embed(
            rec,
            &self.embedding_proj,
            &self.embedding_tile,
            MTP_HIDDEN,
            MTP_STREAMS,
        )?;
        k_elem::add_rp(rec, &self.hidden_proj, &self.embedding_tile, &self.hyper)?;
        Ok(())
    }

    /// Run only `_prepare_inputs_eager`, for parity diagnostics. This does not
    /// advance the MTP KV cache.
    pub fn prepare(&mut self, widened: &[f32], token: u32) -> Result<MtpPrepareOutput> {
        self.validate_input(widened, token)?;
        self.load_input(widened, token);
        let mut rec = Recorder::new(&self.ctx, &self.pipelines);
        rec.begin_step()?;
        self.encode_prepare(&mut rec)?;
        let (stats, gpu_seconds) = finish_recorder(rec)?;
        self.last_stats = stats;
        self.last_gpu_seconds = gpu_seconds;
        Ok(MtpPrepareOutput {
            hidden_norm: self.hidden_norm.as_f32().to_vec(),
            embedding_norm: self.embedding_norm.as_f32().to_vec(),
            hidden_proj: self.hidden_proj.as_f32().to_vec(),
            embedding_proj: self.embedding_proj.as_f32().to_vec(),
            prepared: self.hyper.as_f32().to_vec(),
        })
    }

    /// Equivalent to `mtp_forward(..., return_hidden=True)` for one row.
    pub fn draft(&mut self, widened: &[f32], token: u32) -> Result<MtpDraft> {
        self.validate_input(widened, token)?;
        self.load_input(widened, token);
        let mut rec = Recorder::new(&self.ctx, &self.pipelines);
        rec.begin_step()?;
        self.encode_prepare(&mut rec)?;
        self.layer.encode(
            &mut rec,
            &self.hyper,
            &self.block_out,
            &self.hc_workspace,
            &self.hc_outputs,
            &self.qsa_workspace,
            &mut self.moe_workspace,
        )?;
        let lm_in = if let Some(mixer) = self.mixer.as_ref() {
            mixer.read_mixed_only(
                &mut rec,
                &self.hyper,
                &self.hc_workspace,
                &self.hc_outputs.mixed,
                1,
            )?;
            &self.hc_outputs.mixed
        } else {
            &self.hyper
        };
        mtp_qmv_q8(&mut rec, &self.lm_head, lm_in, &self.logits)?;
        let (stats, gpu_seconds) = finish_recorder(rec)?;
        self.last_stats = stats;
        self.last_gpu_seconds = gpu_seconds;
        Ok(MtpDraft {
            logits: self.logits.as_f32().to_vec(),
            h_pre_mixer: self.hyper.as_f32().to_vec(),
        })
    }

    /// Equivalent to `mtp_update_cache`: run preparation and the complete layer
    /// for each committed row, but never run the mixer or lm_head. Rows are
    /// processed in order and share the persistent MTP cache. The flattened
    /// pre-mixer outputs are returned for parity/rollback diagnostics.
    pub fn update_history(&mut self, widened_rows: &[f32], tokens: &[u32]) -> Result<Vec<f32>> {
        ensure!(
            !tokens.is_empty(),
            "MTP history update requires at least one token"
        );
        ensure!(
            widened_rows.len() == tokens.len() * MTP_WIDENED,
            "MTP history expects {} widened values, got {}",
            tokens.len() * MTP_WIDENED,
            widened_rows.len()
        );
        ensure!(
            self.cache_len() + tokens.len() <= self.cache_cap(),
            "MTP history update exceeds KV cache capacity"
        );
        let mut output = Vec::with_capacity(widened_rows.len());
        for (row, &token) in tokens.iter().enumerate() {
            let input = &widened_rows[row * MTP_WIDENED..(row + 1) * MTP_WIDENED];
            self.validate_input(input, token)?;
            self.load_input(input, token);
            let mut rec = Recorder::new(&self.ctx, &self.pipelines);
            rec.begin_step()?;
            self.encode_prepare(&mut rec)?;
            self.layer.encode(
                &mut rec,
                &self.hyper,
                &self.block_out,
                &self.hc_workspace,
                &self.hc_outputs,
                &self.qsa_workspace,
                &mut self.moe_workspace,
            )?;
            let (stats, gpu_seconds) = finish_recorder(rec)?;
            self.last_stats = stats;
            self.last_gpu_seconds = gpu_seconds;
            output.extend_from_slice(self.hyper.as_f32());
        }
        Ok(output)
    }
}

fn finish_recorder(mut rec: Recorder<'_>) -> Result<(RecorderStats, Option<f64>)> {
    rec.commit_and_wait()?;
    let stats = rec.stats();
    ensure!(
        stats.command_buffers == 1,
        "MTP step used {} command buffers",
        stats.command_buffers
    );
    Ok((stats, rec.gpu_seconds()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preparation_thread_geometry_is_valid() {
        assert_eq!(prepare_threads(MTP_HIDDEN).unwrap(), 512);
        assert_eq!(prepare_threads(MTP_WIDENED).unwrap(), 1024);
        assert!(prepare_threads(0).is_err());
        assert!(prepare_threads(2047).is_err());
    }

    #[test]
    fn combined_source_has_mtp_kernels_once() {
        let source = kernel_source();
        for name in [
            KERNEL_MTP_RMS_NORM,
            KERNEL_MTP_QMV_FAST_Q4,
            KERNEL_MTP_QMV_FAST_Q8,
            KERNEL_MTP_SDPA_VECTOR,
            KERNEL_MTP_OUTPUT_GATE,
            "k_qmv_fast_q4",
        ] {
            assert_eq!(
                source.matches(&format!("kernel void {name}(")).count(),
                1,
                "kernel {name} must appear exactly once"
            );
        }
        assert_eq!(source.matches("kernel void k_sdpa_vector(").count(), 1);
    }
}
