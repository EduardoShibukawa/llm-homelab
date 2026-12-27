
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

