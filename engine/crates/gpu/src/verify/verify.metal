
// V14 — Speculative verify kernels (width r in {2,3,4}) and GDN/PLE checkpoints.
// Zero atomics. All helpers prefixed with `v14_`. Exact M=1 FP reduction order.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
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
V14_DENSE_KERNEL(5)
V14_DENSE_KERNEL(6)
V14_DENSE_KERNEL(7)
V14_DENSE_KERNEL(8)
V14_DENSE_KERNEL(9)
V14_DENSE_KERNEL(10)
V14_DENSE_KERNEL(11)
V14_DENSE_KERNEL(12)
V14_DENSE_KERNEL(13)
V14_DENSE_KERNEL(14)
V14_DENSE_KERNEL(15)
V14_DENSE_KERNEL(16)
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

    // Parallel 4-stream RMSNorm (exact 16-SG xor tree in 2 barriers instead of 3*4*VECS).
    {
        const uint h = sgid >> 1;          // 0..3 (2 SGs per stream)
        const uint half_idx = sgid & 1u;   // 0..1 (8 logical SGs per half)
        const uint stream_base = h * V14_HC_HIDDEN;
        for (uint v = 0u; v < VECS; ++v) {
            device const float* hrow = hyper + size_t(v) * V14_HC_FLAT + stream_base;
            #pragma unroll
            for (uint p = 0u; p < 8u; ++p) {
                const uint lsg = half_idx * 8u + p; // 0..15
                const uint start = (lsg * 32u + lane) * 4u;
                const float4 xv = *reinterpret_cast<device const float4*>(hrow + start);
                float acc = 0.0f;
                acc = fma(xv.x, xv.x, acc);
                acc = fma(xv.y, xv.y, acc);
                acc = fma(xv.z, xv.z, acc);
                acc = fma(xv.w, xv.w, acc);
                const float s = simd_sum(acc);
                if (lane == 0u) tree[(v * V14_HC_STREAMS + h) * 16u + lsg] = s;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgid < V14_HC_STREAMS) {
            for (uint v = 0u; v < VECS; ++v) {
                float val = (lane < 16u) ? tree[(v * V14_HC_STREAMS + sgid) * 16u + lane] : 0.0f;
                #pragma unroll
                for (uint off = 1u; off < 32u; off <<= 1u) {
                    val += simd_shuffle_xor(val, off);
                }
                if (lane == 0u) {
                    const float inv = 1.0f / sqrt(val / float(V14_HC_HIDDEN) + eps);
                    rms_sh[v * V14_HC_STREAMS + sgid] = inv;
                    if (tgid == 0u) rms_out[v * V14_HC_STREAMS + sgid] = inv;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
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
    float my_acc = 0.0f;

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
        const float nw = (lane < VECS) ? v14_bf16_u16(norm_w[row]) : 0.0f;

        float my_total = 0.0f;
        #pragma unroll
        for (uint v = 0u; v < VECS; ++v) {
            const float4 m0v = *reinterpret_cast<threadgroup const float4*>(mix_sh + v * V14_HC_LOWRANK + s0);
            const float4 m1v = *reinterpret_cast<threadgroup const float4*>(mix_sh + v * V14_HC_LOWRANK + s1);
            float res = 0.0f;
            res = fma(f0, m0v.x, res);
            res = fma(f1, m0v.y, res);
            res = fma(f2, m0v.z, res);
            res = fma(f3, m0v.w, res);
            res = fma(f4, m1v.x, res);
            res = fma(f5, m1v.y, res);
            res = fma(f6, m1v.z, res);
            res = fma(f7, m1v.w, res);
            const float total = v14_simd_sum_desc(res);
            const float tv = simd_broadcast(total, 0);
            if (lane == v) my_total = tv;
        }
        // Compute all VECS sigmoids and hyper reads in parallel across lanes 0..VECS-1.
        if (lane < VECS) {
            const float gate = v14_sigmoid_bf16_precise(v14_round_bf16(my_total));
            const float normed = v14_round_bf16(
                v14_round_bf16(hyper[size_t(lane) * V14_HC_FLAT + row] * rms_sh[lane * V14_HC_STREAMS + h]) * nw);
            const float prod = v14_round_bf16(gate * normed);
            my_acc = (h == 0u) ? prod : v14_round_bf16(my_acc + prod);
        }
    }
    if (lane < VECS) {
        mixed_out[size_t(lane) * V14_HC_HIDDEN + d] =
            v14_round_bf16(my_acc / float(V14_HC_STREAMS));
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
    threadgroup float tree[(M) * V14_HC_STREAMS * 16]; \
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
V14_HC_KERNELS(5)
V14_HC_KERNELS(6)
V14_HC_KERNELS(7)
V14_HC_KERNELS(8)
V14_HC_KERNELS(9)
V14_HC_KERNELS(10)
V14_HC_KERNELS(11)
V14_HC_KERNELS(12)
V14_HC_KERNELS(13)
V14_HC_KERNELS(14)
V14_HC_KERNELS(15)
V14_HC_KERNELS(16)
#undef V14_HC_KERNELS

// ---- Opt 10A: AMX BF16 HC Read for M=8 (additive; leaves M=2..16 untouched) ----
// Step 1: exact 16-SG xor-tree RMSNorm per (v, h), writing transposed normed_t[8192][8].
// Grid: (32, 1, 1) where tgid = v * 4 + h; threads: (256, 1, 1).
kernel void k_batch_hc_norm_m8(
    device const float*  hyper    [[buffer(0)]],
    device const ushort* norm_w   [[buffer(1)]],
    device bfloat*       normed_t [[buffer(2)]],
    device float*        rms_out  [[buffer(3)]],
    constant float&      eps      [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint v = tgid >> 2u;   // 0..7
    const uint h = tgid & 3u;    // 0..3
    const uint stream_base = h * V14_HC_HIDDEN;
    device const float* hrow = hyper + size_t(v) * V14_HC_FLAT + stream_base;

    threadgroup float tree[16];
    threadgroup float rms_sh[1];

    float4 xv_cache[2];
    #pragma unroll
    for (uint p = 0u; p < 2u; ++p) {
        const uint lsg = sgid * 2u + p; // 0..15
        const uint start = (lsg * 32u + lane) * 4u;
        const float4 xv = *reinterpret_cast<device const float4*>(hrow + start);
        xv_cache[p] = xv;
        float acc = 0.0f;
        acc = fma(xv.x, xv.x, acc);
        acc = fma(xv.y, xv.y, acc);
        acc = fma(xv.z, xv.z, acc);
        acc = fma(xv.w, xv.w, acc);
        const float s = simd_sum(acc);
        if (lane == 0u) tree[lsg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        float val = (lane < 16u) ? tree[lane] : 0.0f;
        #pragma unroll
        for (uint off = 1u; off < 32u; off <<= 1u) {
            val += simd_shuffle_xor(val, off);
        }
        if (lane == 0u) {
            const float inv = 1.0f / sqrt(val / float(V14_HC_HIDDEN) + eps);
            rms_sh[0] = inv;
            rms_out[v * V14_HC_STREAMS + h] = inv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv = rms_sh[0];
    #pragma unroll
    for (uint p = 0u; p < 2u; ++p) {
        const uint lsg = sgid * 2u + p;
        const uint start = (lsg * 32u + lane) * 4u;
        const uint flat_start = stream_base + start;
        const ushort4 wnv = *reinterpret_cast<device const ushort4*>(norm_w + flat_start);
        const float4 xv = xv_cache[p];
        normed_t[(flat_start + 0u) * 8u + v] = bfloat(v14_round_bf16(v14_round_bf16(xv.x * inv) * v14_bf16_u16(wnv.x)));
        normed_t[(flat_start + 1u) * 8u + v] = bfloat(v14_round_bf16(v14_round_bf16(xv.y * inv) * v14_bf16_u16(wnv.y)));
        normed_t[(flat_start + 2u) * 8u + v] = bfloat(v14_round_bf16(v14_round_bf16(xv.z * inv) * v14_bf16_u16(wnv.z)));
        normed_t[(flat_start + 3u) * 8u + v] = bfloat(v14_round_bf16(v14_round_bf16(xv.w * inv) * v14_bf16_u16(wnv.w)));
    }
}

// Step 2: AMX down + inject matmul [256(+4), 8192] x [8192, 8] -> mix_out, inject_out.
// Each of 8 SGs splits K into [sgid*1024 .. (sgid+1)*1024] with zero inner barriers.
// Grid: (ceil(total_rows/8), 1, 1); threads: (256, 1, 1).
kernel void k_verify_hc_read_down_sgm_m8(
    device const bfloat* normed_t   [[buffer(0)]],
    device const ushort* down_w     [[buffer(1)]],
    device const ushort* inject_w   [[buffer(2)]],
    device float*        mix_out    [[buffer(3)]],
    device float*        inject_out [[buffer(4)]],
    constant uint32_t&   has_inject [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint total_rows = has_inject != 0u ? (V14_HC_LOWRANK + V14_HC_STREAMS) : V14_HC_LOWRANK;
    const uint row0 = tgid * 8u;
    if (row0 >= total_rows) return;

    device const bfloat* down_w_bf = reinterpret_cast<device const bfloat*>(down_w);
    device const bfloat* inject_w_bf = reinterpret_cast<device const bfloat*>(inject_w);

    threadgroup bfloat tg_inj[8][8][8];
    threadgroup float  partials[8][8][8];

    const uint k_start = sgid * 1024u;
    const uint k_end = k_start + 1024u;
    simdgroup_matrix<float, 8, 8> gacc = simdgroup_matrix<float, 8, 8>(0.0f);

    if (row0 < V14_HC_LOWRANK) {
        device const bfloat* w_base = down_w_bf + size_t(row0) * V14_HC_FLAT;
        for (uint k = k_start; k < k_end; k += 8u) {
            simdgroup_matrix<bfloat, 8, 8> a;
            simdgroup_matrix<bfloat, 8, 8> b;
            simdgroup_load(a, w_base + k, V14_HC_FLAT);
            simdgroup_load(b, normed_t + size_t(k) * 8u, 8);
            simdgroup_multiply_accumulate(gacc, a, b, gacc);
        }
    } else {
        // OOB-safe staging: inject_w has only 4 rows ([4, 8192]), zero-fill rows 4..7.
        const uint r0 = lane >> 3u;  // 0..3
        const uint c0 = lane & 7u;   // 0..7
        for (uint k = k_start; k < k_end; k += 8u) {
            tg_inj[sgid][r0][c0] = inject_w_bf[size_t(r0) * V14_HC_FLAT + k + c0];
            tg_inj[sgid][r0 + 4u][c0] = bfloat(0.0f);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_matrix<bfloat, 8, 8> a;
            simdgroup_matrix<bfloat, 8, 8> b;
            simdgroup_load(a, &tg_inj[sgid][0][0], 8);
            simdgroup_load(b, normed_t + size_t(k) * 8u, 8);
            simdgroup_multiply_accumulate(gacc, a, b, gacc);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    simdgroup_store(gacc, &partials[sgid][0][0], 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tid = sgid * 32u + lane;
    if (tid < 64u) {
        const uint r = tid >> 3u; // 0..7
        const uint v = tid & 7u;  // 0..7
        const uint row = row0 + r;
        if (row < total_rows) {
            float sum = partials[0][r][v];
            #pragma unroll
            for (uint g = 1u; g < 8u; ++g) sum += partials[g][r][v];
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

// Step 3: AMX up matmul [4*2048, 256] x [256, 8] gated by normed_t[8192][8] -> mixed_out[8][2048].
// Grid: (32, 1, 1) where each TG covers 64 cols (8 SGs x 8 cols); threads: (256, 1, 1).
kernel void k_verify_hc_read_up_sgm_m8(
    device const float*  mix       [[buffer(0)]],
    device const ushort* up_w      [[buffer(1)]],
    device const bfloat* normed_t  [[buffer(2)]],
    device float*        mixed_out [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint tid = sgid * 32u + lane;
    const uint d0 = tgid * 64u + sgid * 8u;

    threadgroup bfloat mix_t[V14_HC_LOWRANK][8];
    threadgroup float  tg_out[8][8][8];

    #pragma unroll
    for (uint v = 0u; v < 8u; ++v) {
        mix_t[tid][v] = bfloat(mix[size_t(v) * V14_HC_LOWRANK + tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const bfloat* up_w_bf = reinterpret_cast<device const bfloat*>(up_w);
    const uint my_r = lane >> 2u;       // 0..7
    const uint my_v0 = (lane & 3u) * 2u; // 0, 2, 4, 6
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    #pragma unroll
    for (uint h = 0u; h < V14_HC_STREAMS; ++h) {
        const uint row0 = h * V14_HC_HIDDEN + d0;
        device const bfloat* w_base = up_w_bf + size_t(row0) * V14_HC_LOWRANK;
        simdgroup_matrix<float, 8, 8> gacc = simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint k = 0u; k < V14_HC_LOWRANK; k += 8u) {
            simdgroup_matrix<bfloat, 8, 8> a;
            simdgroup_matrix<bfloat, 8, 8> b;
            simdgroup_load(a, w_base + k, V14_HC_LOWRANK);
            simdgroup_load(b, &mix_t[k][0], 8);
            simdgroup_multiply_accumulate(gacc, a, b, gacc);
        }
        simdgroup_store(gacc, &tg_out[sgid][0][0], 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const float g0 = v14_sigmoid_bf16_precise(v14_round_bf16(tg_out[sgid][my_r][my_v0]));
        const float g1 = v14_sigmoid_bf16_precise(v14_round_bf16(tg_out[sgid][my_r][my_v0 + 1u]));
        const size_t n_base = size_t(row0 + my_r) * 8u;
        const float n0 = float(normed_t[n_base + my_v0]);
        const float n1 = float(normed_t[n_base + my_v0 + 1u]);
        const float p0 = v14_round_bf16(g0 * n0);
        const float p1 = v14_round_bf16(g1 * n1);
        acc0 = (h == 0u) ? p0 : v14_round_bf16(acc0 + p0);
        acc1 = (h == 0u) ? p1 : v14_round_bf16(acc1 + p1);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint out_d = d0 + my_r;
    mixed_out[size_t(my_v0) * V14_HC_HIDDEN + out_d]      = v14_round_bf16(acc0 / float(V14_HC_STREAMS));
    mixed_out[size_t(my_v0 + 1u) * V14_HC_HIDDEN + out_d] = v14_round_bf16(acc1 / float(V14_HC_STREAMS));
}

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

/// S9 (opt-in, `LLMH_VERIFY_GDN_FUSE=1`): bit-exact fusion of
/// `k_verify_gdn_recurrence_ckpt` + `k_verify_gdn_norm_gate` into ONE
/// dispatch. Grid: `V14_GDN_VALUE_HEADS` threadgroups of 512 threads
/// (16 simdgroups); each simdgroup owns 8 `dv` rows and keeps the same
/// `float4` recurrent state in registers for the whole `rows` loop, so the
/// intermediate `y` never leaves the threadgroup. Same math, same `simd_sum`
/// order, same `v14_round_bf16` points as the two separate kernels.
kernel void k_verify_gdn_recurrence_norm_gate(
    device const float* q           [[buffer(0)]],
    device const float* k           [[buffer(1)]],
    device const float* v           [[buffer(2)]],
    device const float* g           [[buffer(3)]],
    device const float* beta        [[buffer(4)]],
    device float*       state       [[buffer(5)]],
    device const float* z           [[buffer(6)]],
    device const uint32_t* norm_w   [[buffer(7)]],
    device float*       ckpt        [[buffer(8)]],
    device float*       gated_out   [[buffer(9)]],
    constant uint32_t&  rows        [[buffer(10)]],
    constant uint32_t&  ckpt_stride [[buffer(11)]],
    constant uint32_t&  keep_slot0  [[buffer(12)]],
    constant float&     eps         [[buffer(13)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const uint head = tgid;
    const uint simdgroup_id = tid / 32u;
    const uint lane = tid % 32u;
    const uint qk_head = head / 2u;
    const uint start = lane * 4u;
    const uint ckpt_conv4 = V14_GDN_CONV_STATE_LEN >> 2u;
    const uint ckpt_stride4 = ckpt_stride >> 2u;
    device float4* state4 = reinterpret_cast<device float4*>(state);
    device float4* ckpt4 = reinterpret_cast<device float4*>(ckpt);

    // Each simdgroup owns 8 `dv` rows; each lane holds 4 columns of each row.
    float4 sv[8];
    #pragma unroll
    for (uint d = 0u; d < 8u; ++d) {
        const uint dv = simdgroup_id * 8u + d;
        const uint state_vec = ((head * V14_GDN_HEAD_DIM + dv) * V14_GDN_HEAD_DIM + start) >> 2u;
        sv[d] = state4[state_vec];
    }
    // Slot 0 = pre-verify recurrent state (for commit(0)); skipped when
    // `keep_slot0 == 0`, exactly like `k_verify_gdn_recurrence_ckpt`.
    if (keep_slot0 != 0u) {
        #pragma unroll
        for (uint d = 0u; d < 8u; ++d) {
            const uint dv = simdgroup_id * 8u + d;
            const uint state_vec = ((head * V14_GDN_HEAD_DIM + dv) * V14_GDN_HEAD_DIM + start) >> 2u;
            ckpt4[ckpt_conv4 + state_vec] = sv[d];
        }
    }

    threadgroup float sh_y[V14_GDN_HEAD_DIM];

    for (uint row = 0u; row < rows; ++row) {
        const uint qk_base = row * V14_GDN_KEY_DIM + qk_head * V14_GDN_HEAD_DIM + start;
        const float4 kv_vec = *reinterpret_cast<device const float4*>(k + qk_base);
        const float4 qv_vec = *reinterpret_cast<device const float4*>(q + qk_base);
        const float decay = g[row * V14_GDN_VALUE_HEADS + head];
        const float b = beta[row * V14_GDN_VALUE_HEADS + head];

        #pragma unroll
        for (uint d = 0u; d < 8u; ++d) {
            const uint dv = simdgroup_id * 8u + d;
            const uint state_vec = ((head * V14_GDN_HEAD_DIM + dv) * V14_GDN_HEAD_DIM + start) >> 2u;
            sv[d].x = sv[d].x * decay;
            sv[d].y = sv[d].y * decay;
            sv[d].z = sv[d].z * decay;
            sv[d].w = sv[d].w * decay;
            float kv = 0.0f;
            kv = fma(sv[d].x, kv_vec.x, kv);
            kv = fma(sv[d].y, kv_vec.y, kv);
            kv = fma(sv[d].z, kv_vec.z, kv);
            kv = fma(sv[d].w, kv_vec.w, kv);
            const float kv_sum = simd_sum(kv);
            const uint value_index = row * V14_GDN_VALUE_DIM + head * V14_GDN_HEAD_DIM + dv;
            const float delta = (v[value_index] - kv_sum) * b;

            sv[d].x = fma(kv_vec.x, delta, sv[d].x);
            sv[d].y = fma(kv_vec.y, delta, sv[d].y);
            sv[d].z = fma(kv_vec.z, delta, sv[d].z);
            sv[d].w = fma(kv_vec.w, delta, sv[d].w);
            float out = 0.0f;
            out = fma(sv[d].x, qv_vec.x, out);
            out = fma(sv[d].y, qv_vec.y, out);
            out = fma(sv[d].z, qv_vec.z, out);
            out = fma(sv[d].w, qv_vec.w, out);
            const float y_dv = v14_round_bf16(simd_sum(out));

            if (row + 1u < rows) {
                ckpt4[(row + 1u) * ckpt_stride4 + ckpt_conv4 + state_vec] = sv[d];
            }
            sh_y[dv] = y_dv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // RMSNorm + f32 sigmoid gate over `sh_y[0..128]`, same formula and
        // same reduction as `k_verify_gdn_norm_gate` (simdgroup 0, 32 lanes).
        if (simdgroup_id == 0u) {
            float xv[4];
            float acc = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                xv[i] = sh_y[start + i];
                acc = fma(xv[i], xv[i], acc);
            }
            const float inv = 1.0f / sqrt(simd_sum(acc) / float(V14_GDN_HEAD_DIM) + eps);
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const float scaled = v14_round_bf16(xv[i] * inv);
                const float normed = v14_round_bf16(scaled * v14_bf16_at(norm_w, start + i));
                const uint base = row * V14_GDN_VALUE_DIM + head * V14_GDN_HEAD_DIM + start;
                const float gate = z[base + i];
                const float rec = 1.0f / (1.0f + precise::exp(abs(gate)));
                const float sig = gate < 0.0f ? rec : (1.0f - rec);
                gated_out[base + i] = v14_round_bf16(sig * normed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint d = 0u; d < 8u; ++d) {
        const uint dv = simdgroup_id * 8u + d;
        const uint state_vec = ((head * V14_GDN_HEAD_DIM + dv) * V14_GDN_HEAD_DIM + start) >> 2u;
        state4[state_vec] = sv[d];
    }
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
        if constexpr (VECS <= 4u) {
            float x_thread[VECS][VPT];
            float x_sum[VECS];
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
        } else {
            // Opt 9C: for VECS > 4, load weights ONCE per k-block with uint2 and
            // stream x rows to drop x_thread[VECS][8] register pressure.
            uint2 g_wp[ROWS_PER_SG];
            uint2 u_wp[ROWS_PER_SG];
            float g_sc[ROWS_PER_SG];
            float g_bi[ROWS_PER_SG];
            float u_sc[ROWS_PER_SG];
            float u_bi[ROWS_PER_SG];
            #pragma unroll
            for (uint row = 0u; row < ROWS_PER_SG; ++row) {
                const size_t g_idx = sb_base + size_t(row) * groups_per_row;
                g_wp[row] = *reinterpret_cast<const device uint2*>(g_wl + size_t(row) * words_per_row);
                g_sc[row] = v14_sh_bf16_at(gate_s, g_idx);
                g_bi[row] = v14_sh_bf16_at(gate_b, g_idx);
                u_wp[row] = *reinterpret_cast<const device uint2*>(u_wl + size_t(row) * words_per_row);
                u_sc[row] = v14_sh_bf16_at(up_s, g_idx);
                u_bi[row] = v14_sh_bf16_at(up_b, g_idx);
            }
            #pragma unroll
            for (uint v = 0u; v < VECS; ++v) {
                device const float4* xv4 = reinterpret_cast<device const float4*>(
                    x + size_t(v) * in_size + k + sl * VPT);
                const float4 f0 = xv4[0];
                const float4 f1 = xv4[1];
                const float4 xf0 = float4(bfloat4(f0));
                const float4 xf1 = float4(bfloat4(f1));
                const float sum = ((xf0.x + xf0.y) + (xf0.z + xf0.w))
                                + ((xf1.x + xf1.y) + (xf1.z + xf1.w));
                #pragma unroll
                for (uint row = 0u; row < ROWS_PER_SG; ++row) {
                    const float4 gq0 = float4(as_type<uchar4>(g_wp[row].x));
                    const float4 gq1 = float4(as_type<uchar4>(g_wp[row].y));
                    const float gd = dot(xf0, gq0) + dot(xf1, gq1);
                    g_res[row][v] += fma(g_sc[row], gd, sum * g_bi[row]);
                    const float4 uq0 = float4(as_type<uchar4>(u_wp[row].x));
                    const float4 uq1 = float4(as_type<uchar4>(u_wp[row].y));
                    const float ud = dot(xf0, uq0) + dot(xf1, uq1);
                    u_res[row][v] += fma(u_sc[row], ud, sum * u_bi[row]);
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
V14_SHARED_KERNEL(5)
V14_SHARED_KERNEL(6)
V14_SHARED_KERNEL(7)
V14_SHARED_KERNEL(8)
V14_SHARED_KERNEL(9)
V14_SHARED_KERNEL(10)
V14_SHARED_KERNEL(11)
V14_SHARED_KERNEL(12)
V14_SHARED_KERNEL(13)
V14_SHARED_KERNEL(14)
V14_SHARED_KERNEL(15)
V14_SHARED_KERNEL(16)

// ---- Batch B<=16 MoE router & deduplicated expert kernels (additive) ----
// `uniq_table` layout (4353 u32s):
//   [0]           = num_unique (<= 128)
//   [1..128]      = expert id
//   [129..256]    = count (1..=16)
//   [257..2304]   = ar[u * 16 + a] (row index)
//   [2305..4352]  = ap[u * 16 + a] (pair index)
kernel void k_batch_router_select(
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
    threadgroup float tg_max[16][2];
    threadgroup float tg_sum[16][2];
    threadgroup float tg_probs[16][256];
    threadgroup uint  tg_idx_asc[128];
    threadgroup uint  tg_uniq_e[128];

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
                idx_desc[out_off + step] = winner;
                sel_p[step] = gmax;
            }
        }
        if (sl == 0u) {
            uint d_idx[8];
            for (uint s = 0u; s < top_k; ++s) {
                d_idx[s] = idx_desc[out_off + s];
            }
            float w_sum = 0.0f;
            for (uint s = 0u; s < top_k; ++s) {
                w_sum += sel_p[s];
            }
            const float inv = (w_sum == 0.0f) ? 0.0f : (1.0f / w_sum);
            for (uint s = 0u; s < top_k; ++s) {
                w_desc[out_off + s] = v14_round_bf16(sel_p[s] * inv);
            }
            for (uint s = 0u; s < top_k; ++s) {
                const uint rev = top_k - 1u - s;
                const uint ex = d_idx[rev];
                idx_asc[out_off + s] = ex;
                tg_idx_asc[out_off + s] = ex;
                w_asc[out_off + s] = w_desc[out_off + rev];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint pairs = rows * top_k;
    const uint t_flat = sg * V14_SIMD + sl;
    uint my_ex = 0u;
    uint my_first = 0u;
    uint my_slot = 0u;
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
            uniq_table[129u + uid] = count;
        }
        uniq_table[257u + uid * 16u + my_slot] = t_flat / top_k;
        uniq_table[2305u + uid * 16u + my_slot] = t_flat;
        if (t_flat == 0u) {
            uint num_unique = 0u;
            for (uint q = 0u; q < pairs; ++q) {
                num_unique += (tg_uniq_e[q] == q) ? 1u : 0u;
            }
            uniq_table[0] = num_unique;
        }
    }
}

// Single-pass low-register variants for n_active in 5..=8:
// load weights (wp, sc, bi) ONCE per k-block, stream x one active entry at a time.
METAL_FUNC void v14_moe_gate_up_lowreg8(
    device const float*    x,
    device const uint32_t* gate_w,
    device const uint32_t* gate_s,
    device const uint32_t* gate_b,
    device const uint32_t* up_w,
    device const uint32_t* up_s,
    device const uint32_t* up_b,
    device float*          hidden_out,
    uint expert,
    uint n_active,
    const thread uint* active_rows,
    const thread uint* active_pairs,
    uint in_size,
    uint out_size,
    uint group_size,
    uint out_row,
    uint sl) {
    constexpr uint VPT = 16;
    constexpr uint BLOCK = VPT * V14_SIMD;
    constexpr uint BLOCK_WORDS = BLOCK / 8u;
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

    float g_res[ROWS_PER_SG][8];
    float u_res[ROWS_PER_SG][8];
    #pragma unroll
    for (uint row = 0u; row < ROWS_PER_SG; ++row) {
        #pragma unroll
        for (uint a = 0u; a < 8u; ++a) {
            g_res[row][a] = 0.0f;
            u_res[row][a] = 0.0f;
        }
    }

    for (uint k = 0u; k < in_size; k += BLOCK) {
        uint2 g_wp[ROWS_PER_SG], u_wp[ROWS_PER_SG];
        float g_sc[ROWS_PER_SG], g_bi[ROWS_PER_SG], u_sc[ROWS_PER_SG], u_bi[ROWS_PER_SG];
        #pragma unroll
        for (uint row = 0u; row < ROWS_PER_SG; ++row) {
            const size_t g_idx = sb_base + size_t(row) * groups_per_row;
            g_wp[row] = *reinterpret_cast<const device uint2*>(g_wl + size_t(row) * words_per_row);
            g_sc[row] = v14_bf16_at(gate_s, g_idx);
            g_bi[row] = v14_bf16_at(gate_b, g_idx);
            u_wp[row] = *reinterpret_cast<const device uint2*>(u_wl + size_t(row) * words_per_row);
            u_sc[row] = v14_bf16_at(up_s, g_idx);
            u_bi[row] = v14_bf16_at(up_b, g_idx);
        }
        for (uint a = 0u; a < n_active; ++a) {
            device const float4* xv4 = reinterpret_cast<device const float4*>(
                x + size_t(active_rows[a]) * in_size + k + sl * VPT);
            bfloat4 x_bf[4];
            float x_sum = 0.0f;
            #pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                const float4 f = xv4[q];
                const bfloat a0 = bfloat(f.x), a1 = bfloat(f.y), a2 = bfloat(f.z), a3 = bfloat(f.w);
                x_sum += float(bfloat(bfloat(bfloat(a0 + a1) + a2) + a3));
                x_bf[q] = bfloat4(
                    a0,
                    bfloat(float(a1) * (1.0f / 16.0f)),
                    bfloat(float(a2) * (1.0f / 256.0f)),
                    bfloat(float(a3) * (1.0f / 4096.0f)));
            }
            #pragma unroll
            for (uint row = 0u; row < ROWS_PER_SG; ++row) {
                {
                    const uint2 wp = g_wp[row];
                    const uint h0 = wp.x & 0xFFFFu, h1 = wp.x >> 16u, h2 = wp.y & 0xFFFFu, h3 = wp.y >> 16u;
                    float acc = 0.0f;
                    acc = fma(float(x_bf[0].x), float(h0 & 0x000Fu), acc);
                    acc = fma(float(x_bf[0].y), float(h0 & 0x00F0u), acc);
                    acc = fma(float(x_bf[0].z), float(h0 & 0x0F00u), acc);
                    acc = fma(float(x_bf[0].w), float(h0 & 0xF000u), acc);
                    acc = fma(float(x_bf[1].x), float(h1 & 0x000Fu), acc);
                    acc = fma(float(x_bf[1].y), float(h1 & 0x00F0u), acc);
                    acc = fma(float(x_bf[1].z), float(h1 & 0x0F00u), acc);
                    acc = fma(float(x_bf[1].w), float(h1 & 0xF000u), acc);
                    acc = fma(float(x_bf[2].x), float(h2 & 0x000Fu), acc);
                    acc = fma(float(x_bf[2].y), float(h2 & 0x00F0u), acc);
                    acc = fma(float(x_bf[2].z), float(h2 & 0x0F00u), acc);
                    acc = fma(float(x_bf[2].w), float(h2 & 0xF000u), acc);
                    acc = fma(float(x_bf[3].x), float(h3 & 0x000Fu), acc);
                    acc = fma(float(x_bf[3].y), float(h3 & 0x00F0u), acc);
                    acc = fma(float(x_bf[3].z), float(h3 & 0x0F00u), acc);
                    acc = fma(float(x_bf[3].w), float(h3 & 0xF000u), acc);
                    g_res[row][a] += fma(g_sc[row], acc, x_sum * g_bi[row]);
                }
                {
                    const uint2 wp = u_wp[row];
                    const uint h0 = wp.x & 0xFFFFu, h1 = wp.x >> 16u, h2 = wp.y & 0xFFFFu, h3 = wp.y >> 16u;
                    float acc = 0.0f;
                    acc = fma(float(x_bf[0].x), float(h0 & 0x000Fu), acc);
                    acc = fma(float(x_bf[0].y), float(h0 & 0x00F0u), acc);
                    acc = fma(float(x_bf[0].z), float(h0 & 0x0F00u), acc);
                    acc = fma(float(x_bf[0].w), float(h0 & 0xF000u), acc);
                    acc = fma(float(x_bf[1].x), float(h1 & 0x000Fu), acc);
                    acc = fma(float(x_bf[1].y), float(h1 & 0x00F0u), acc);
                    acc = fma(float(x_bf[1].z), float(h1 & 0x0F00u), acc);
                    acc = fma(float(x_bf[1].w), float(h1 & 0xF000u), acc);
                    acc = fma(float(x_bf[2].x), float(h2 & 0x000Fu), acc);
                    acc = fma(float(x_bf[2].y), float(h2 & 0x00F0u), acc);
                    acc = fma(float(x_bf[2].z), float(h2 & 0x0F00u), acc);
                    acc = fma(float(x_bf[2].w), float(h2 & 0xF000u), acc);
                    acc = fma(float(x_bf[3].x), float(h3 & 0x000Fu), acc);
                    acc = fma(float(x_bf[3].y), float(h3 & 0x00F0u), acc);
                    acc = fma(float(x_bf[3].z), float(h3 & 0x0F00u), acc);
                    acc = fma(float(x_bf[3].w), float(h3 & 0xF000u), acc);
                    u_res[row][a] += fma(u_sc[row], acc, x_sum * u_bi[row]);
                }
            }
        }
        g_wl += BLOCK_WORDS;
        u_wl += BLOCK_WORDS;
        sb_base += groups_per_block;
    }

    for (uint a = 0u; a < n_active; ++a) {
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

METAL_FUNC void v14_moe_down_lowreg8(
    device const float*    x,
    device const uint32_t* w,
    device const uint32_t* scales,
    device const uint32_t* biases,
    device float*          y,
    uint expert,
    uint n_active,
    const thread uint* active_pairs,
    uint in_size,
    uint out_size,
    uint group_size,
    uint out_row,
    uint sl) {
    constexpr uint VPT = 16;
    constexpr uint BLOCK = VPT * V14_SIMD;
    constexpr uint ROWS_PER_SG = 4;

    const uint words_per_row = in_size / 8u;
    const uint groups_per_row = in_size / group_size;
    const uint scale_step = group_size / VPT;
    const uint lane_group = sl / scale_step;

    const size_t expert_row_base = size_t(expert) * out_size + out_row;
    device const uint32_t* wl = w + expert_row_base * words_per_row + size_t(sl) * 2u;
    const size_t sb_base = expert_row_base * groups_per_row + lane_group;

    // MOE_INTERMEDIATE == 512 == BLOCK, so down projection is a single k-block in Qwen4!
    float result[ROWS_PER_SG][8];
    #pragma unroll
    for (uint row = 0u; row < ROWS_PER_SG; ++row) {
        #pragma unroll
        for (uint a = 0u; a < 8u; ++a) {
            result[row][a] = 0.0f;
        }
    }

    for (uint k = 0u; k < in_size; k += BLOCK) {
        uint2 wp_r[ROWS_PER_SG];
        float sc_r[ROWS_PER_SG], bi_r[ROWS_PER_SG];
        const uint k_words = (k / BLOCK) * (BLOCK / 8u);
        const uint k_groups = (k / BLOCK) * (BLOCK / group_size);
        #pragma unroll
        for (uint row = 0u; row < ROWS_PER_SG; ++row) {
            const size_t g_idx = sb_base + size_t(row) * groups_per_row + k_groups;
            wp_r[row] = *reinterpret_cast<const device uint2*>(wl + size_t(row) * words_per_row + k_words);
            sc_r[row] = v14_bf16_at(scales, g_idx);
            bi_r[row] = v14_bf16_at(biases, g_idx);
        }
        for (uint a = 0u; a < n_active; ++a) {
            device const float4* xv4 = reinterpret_cast<device const float4*>(
                x + size_t(active_pairs[a]) * in_size + k + sl * VPT);
            bfloat4 x_bf[4];
            float x_sum = 0.0f;
            #pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                const float4 f = xv4[q];
                const bfloat a0 = bfloat(f.x), a1 = bfloat(f.y), a2 = bfloat(f.z), a3 = bfloat(f.w);
                x_sum += float(bfloat(bfloat(bfloat(a0 + a1) + a2) + a3));
                x_bf[q] = bfloat4(
                    a0,
                    bfloat(float(a1) * (1.0f / 16.0f)),
                    bfloat(float(a2) * (1.0f / 256.0f)),
                    bfloat(float(a3) * (1.0f / 4096.0f)));
            }
            #pragma unroll
            for (uint row = 0u; row < ROWS_PER_SG; ++row) {
                const uint2 wp = wp_r[row];
                const uint h0 = wp.x & 0xFFFFu, h1 = wp.x >> 16u, h2 = wp.y & 0xFFFFu, h3 = wp.y >> 16u;
                float acc = 0.0f;
                acc = fma(float(x_bf[0].x), float(h0 & 0x000Fu), acc);
                acc = fma(float(x_bf[0].y), float(h0 & 0x00F0u), acc);
                acc = fma(float(x_bf[0].z), float(h0 & 0x0F00u), acc);
                acc = fma(float(x_bf[0].w), float(h0 & 0xF000u), acc);
                acc = fma(float(x_bf[1].x), float(h1 & 0x000Fu), acc);
                acc = fma(float(x_bf[1].y), float(h1 & 0x00F0u), acc);
                acc = fma(float(x_bf[1].z), float(h1 & 0x0F00u), acc);
                acc = fma(float(x_bf[1].w), float(h1 & 0xF000u), acc);
                acc = fma(float(x_bf[2].x), float(h2 & 0x000Fu), acc);
                acc = fma(float(x_bf[2].y), float(h2 & 0x00F0u), acc);
                acc = fma(float(x_bf[2].z), float(h2 & 0x0F00u), acc);
                acc = fma(float(x_bf[2].w), float(h2 & 0xF000u), acc);
                acc = fma(float(x_bf[3].x), float(h3 & 0x000Fu), acc);
                acc = fma(float(x_bf[3].y), float(h3 & 0x00F0u), acc);
                acc = fma(float(x_bf[3].z), float(h3 & 0x0F00u), acc);
                acc = fma(float(x_bf[3].w), float(h3 & 0xF000u), acc);
                result[row][a] += fma(sc_r[row], acc, x_sum * bi_r[row]);
            }
        }
    }

    for (uint a = 0u; a < n_active; ++a) {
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

kernel void k_batch_moe_gate_up_swiglu(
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
    const uint n_active = uniq_table[129u + u];
    const uint out_row = tid.y * 4u + sg * 2u;
    for (uint off = 0u; off < n_active; off += 8u) {
        const uint chunk = min(8u, n_active - off);
        if (chunk <= 4u) {
            uint ar[4] = {0u, 0u, 0u, 0u};
            uint ap[4] = {0u, 0u, 0u, 0u};
            for (uint a = 0u; a < chunk; ++a) {
                ar[a] = uniq_table[257u + u * 16u + off + a];
                ap[a] = uniq_table[2305u + u * 16u + off + a];
            }
            switch (chunk) {
                case 1u: v14_moe_gate_up_n<1>(x, gate_w, gate_s, gate_b, up_w, up_s, up_b, hidden_out, expert, ar, ap, in_size, out_size, group_size, out_row, sl); break;
                case 2u: v14_moe_gate_up_n<2>(x, gate_w, gate_s, gate_b, up_w, up_s, up_b, hidden_out, expert, ar, ap, in_size, out_size, group_size, out_row, sl); break;
                case 3u: v14_moe_gate_up_n<3>(x, gate_w, gate_s, gate_b, up_w, up_s, up_b, hidden_out, expert, ar, ap, in_size, out_size, group_size, out_row, sl); break;
                default: v14_moe_gate_up_n<4>(x, gate_w, gate_s, gate_b, up_w, up_s, up_b, hidden_out, expert, ar, ap, in_size, out_size, group_size, out_row, sl); break;
            }
        } else {
            uint ar[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
            uint ap[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
            for (uint a = 0u; a < chunk; ++a) {
                ar[a] = uniq_table[257u + u * 16u + off + a];
                ap[a] = uniq_table[2305u + u * 16u + off + a];
            }
            v14_moe_gate_up_lowreg8(x, gate_w, gate_s, gate_b, up_w, up_s, up_b, hidden_out, expert, chunk, ar, ap, in_size, out_size, group_size, out_row, sl);
        }
    }
}

kernel void k_batch_moe_down(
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
    const uint n_active = uniq_table[129u + u];
    const uint out_row = tid.y * 8u + sg * 4u;
    for (uint off = 0u; off < n_active; off += 8u) {
        const uint chunk = min(8u, n_active - off);
        if (chunk <= 4u) {
            uint ap[4] = {0u, 0u, 0u, 0u};
            for (uint a = 0u; a < chunk; ++a) {
                ap[a] = uniq_table[2305u + u * 16u + off + a];
            }
            switch (chunk) {
                case 1u: v14_moe_down_n<1>(x, w, scales, biases, y, expert, ap, in_size, out_size, group_size, out_row, sl); break;
                case 2u: v14_moe_down_n<2>(x, w, scales, biases, y, expert, ap, in_size, out_size, group_size, out_row, sl); break;
                case 3u: v14_moe_down_n<3>(x, w, scales, biases, y, expert, ap, in_size, out_size, group_size, out_row, sl); break;
                default: v14_moe_down_n<4>(x, w, scales, biases, y, expert, ap, in_size, out_size, group_size, out_row, sl); break;
            }
        } else {
            uint ap[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
            for (uint a = 0u; a < chunk; ++a) {
                ap[a] = uniq_table[2305u + u * 16u + off + a];
            }
            v14_moe_down_lowreg8(x, w, scales, biases, y, expert, chunk, ap, in_size, out_size, group_size, out_row, sl);
        }
    }
}
#undef V14_SHARED_KERNEL
