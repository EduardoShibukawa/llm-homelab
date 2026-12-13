// V11b / Emenda E3 — `qmv_wide` and `qmv_fast` consuming native BF16
// activations (`device const bfloat* x`), plus f32 <-> bf16 conversion helpers.
// Owner: V11b (Emenda E3).
//
// With BF16 activations (half the activation bytes, L1-cache resident, zero
// per-load rounding or threadgroup staging barriers), `k_fused_qmv_wide_bf16_q4_m3`
// directly ports MLX 0.32.2's `qmv_wide_impl` (`quantized.h:988-1080`) with
// native `bfloat` x and `bfloat` output. Zero atomics. All helpers are prefixed
// with `fe3_`.

#include <metal_stdlib>
using namespace metal;

constant constexpr uint FE3_SIMD = 32;
constant constexpr uint FE3_K_LANES = 8;
constant constexpr uint FE3_WIDE_SG = 2;
constant constexpr uint FE3_WIDE_ROWS_PER_SG = FE3_SIMD / FE3_K_LANES; // 4
constant constexpr uint FE3_WIDE_ROWS_PER_TG = FE3_WIDE_SG * FE3_WIDE_ROWS_PER_SG; // 8

inline float fe3_round_bf16(float value) {
    if (isnan(value)) return value;
    const uint bits = as_type<uint>(value);
    const uint lsb = (bits >> 16) & 1u;
    return as_type<float>((bits + (0x7FFFu + lsb)) & 0xFFFF0000u);
}

inline ushort fe3_f32_to_bf16_bits(float value) {
    return ushort(as_type<uint>(fe3_round_bf16(value)) >> 16);
}

inline float fe3_bf16_at(device const uint32_t* packed, size_t index) {
    const uint word = packed[index >> 1];
    return (index & 1u) != 0u ? as_type<float>(word & 0xFFFF0000u)
                              : as_type<float>(word << 16);
}

kernel void k_fused_f32_to_bf16(
    device const float* x [[buffer(0)]],
    device ushort*      y [[buffer(1)]],
    constant uint32_t&  n [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid < n) {
        y[tid] = fe3_f32_to_bf16_bits(x[tid]);
    }
}

kernel void k_fused_bf16_to_f32(
    device const ushort* x [[buffer(0)]],
    device float*        y [[buffer(1)]],
    constant uint32_t&   n [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid < n) {
        y[tid] = as_type<float>(uint(x[tid]) << 16);
    }
}

/// Faithful port of MLX 0.32.2 `qmv_wide_impl<bfloat, group_size, 4, VECS, 8>`
/// (`quantized.h:988-1080`) with native BF16 activations `x` and output `y`.
/// No threadgroup staging, no barriers, no per-group exactness branch.
template <uint VECS>
METAL_FUNC void fe3_qmv_wide_bf16_q4_impl(
    device const bfloat*   x,
    device const uint32_t* w,
    device const bfloat*   scales,
    device const bfloat*   biases,
    device bfloat*         y,
    constant uint32_t&     in_vec_size,
    constant uint32_t&     out_vec_size,
    constant uint32_t&     rows,
    constant uint32_t&     group_size,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
    const uint k_lane = simd_lid % FE3_K_LANES;
    const uint sg_row = simd_lid / FE3_K_LANES;
    const uint out_row = tid.y * FE3_WIDE_ROWS_PER_TG + simd_gid * FE3_WIDE_ROWS_PER_SG + sg_row;
    const uint row = min(out_row, out_vec_size - 1u);

    const uint in_words = in_vec_size / 8u;
    const uint in_groups = in_vec_size / group_size;
    const uint sub_per_group = group_size / 8u;

    device const uint32_t* wrow = w + size_t(row) * in_words;
    device const bfloat* srow = scales + size_t(row) * in_groups;
    device const bfloat* brow = biases + size_t(row) * in_groups;

    device const bfloat* xv[VECS];
    #pragma unroll
    for (uint v = 0u; v < VECS; ++v) {
        xv[v] = x + size_t(min(v, rows - 1u)) * in_vec_size;
    }

    float result[VECS];
    #pragma unroll
    for (uint v = 0u; v < VECS; ++v) result[v] = 0.0f;

    for (uint g = k_lane; g < in_groups; g += FE3_K_LANES) {
        const float s0 = float(srow[g]);
        const float b = float(brow[g]);
        const float s1 = s0 * (1.0f / 16.0f);
        const float s2 = s0 * (1.0f / 256.0f);
        const float s3 = s0 * (1.0f / 4096.0f);
        const float s4 = s0 * (1.0f / 65536.0f);
        const float s5 = s0 * (1.0f / 1048576.0f);
        const float s6 = s0 * (1.0f / 16777216.0f);
        const float s7 = s0 * (1.0f / 268435456.0f);
        const uint k_group = g * group_size;
        device const uint32_t* wg = wrow + g * sub_per_group;

        for (uint sc = 0u; sc < sub_per_group; ++sc) {
            const uint packed = wg[sc];
            const float w0 = fma(s0, float(packed & 0x0000000Fu), b);
            const float w1 = fma(s1, float(packed & 0x000000F0u), b);
            const float w2 = fma(s2, float(packed & 0x00000F00u), b);
            const float w3 = fma(s3, float(packed & 0x0000F000u), b);
            const float w4 = fma(s4, float(packed & 0x000F0000u), b);
            const float w5 = fma(s5, float(packed & 0x00F00000u), b);
            const float w6 = fma(s6, float(packed & 0x0F000000u), b);
            const float w7 = fma(s7, float(packed & 0xF0000000u), b);
            const uint k0 = k_group + sc * 8u;
            #pragma unroll
            for (uint v = 0u; v < VECS; ++v) {
                const bfloat4 xa = *reinterpret_cast<device const bfloat4*>(xv[v] + k0);
                const bfloat4 xb = *reinterpret_cast<device const bfloat4*>(xv[v] + k0 + 4u);
                float acc = float(xa.x) * w0;
                acc = fma(float(xa.y), w1, acc);
                acc = fma(float(xa.z), w2, acc);
                acc = fma(float(xa.w), w3, acc);
                acc = fma(float(xb.x), w4, acc);
                acc = fma(float(xb.y), w5, acc);
                acc = fma(float(xb.z), w6, acc);
                acc = fma(float(xb.w), w7, acc);
                result[v] += acc;
            }
        }
    }

    #pragma unroll
    for (uint v = 0u; v < VECS; ++v) {
        result[v] += simd_shuffle_down(result[v], 4);
        result[v] += simd_shuffle_down(result[v], 2);
        result[v] += simd_shuffle_down(result[v], 1);
    }

    if (k_lane == 0u && out_row < out_vec_size) {
        #pragma unroll
        for (uint v = 0u; v < VECS; ++v) {
            if (v < rows) {
                y[size_t(v) * out_vec_size + out_row] = bfloat(result[v]);
            }
        }
    }
}

/// High-throughput qdot-based `qmv_wide` for native BF16 activations (q4, M=2..4):
/// avoids per-weight `fma(scale, q, bias)` dequantization by pre-scaling `x`
/// once per K-block of 512 and computing `fma(scale, sum(x*q), sum(x)*bias)` —
/// the exact same ALU budget per weight as `qmv_fast_q4`, shared across all M vectors!
template <uint VECS>
METAL_FUNC void fe3_qmv_wide_qdot_bf16_q4_impl(
    device const bfloat*   x,
    device const uint32_t* w,
    device const bfloat*   scales,
    device const bfloat*   biases,
    device bfloat*         y,
    uint                   in_vec_size,
    uint                   out_vec_size,
    uint                   rows,
    uint                   group_size,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
    constexpr uint VPT = 16;
    constexpr uint BLOCK = VPT * FE3_SIMD; // 512
    constexpr uint BLOCK_WORDS = BLOCK / 8u; // 64
    constexpr uint ROWS_PER_SG = 4;
    constexpr uint ROWS_PER_TG = 8;

    const uint out_row = tid.y * ROWS_PER_TG + simd_gid * ROWS_PER_SG;
    const uint words_per_row = in_vec_size / 8u;
    const uint groups_per_row = in_vec_size / group_size;
    const uint scale_step = group_size / VPT;
    const uint lane_group = simd_lid / scale_step;

    device const uint32_t* wl = w + size_t(out_row) * words_per_row + size_t(simd_lid) * 2u;

    float result[ROWS_PER_SG][VECS];
    #pragma unroll
    for (uint r = 0u; r < ROWS_PER_SG; ++r) {
        #pragma unroll
        for (uint v = 0u; v < VECS; ++v) result[r][v] = 0.0f;
    }

    float x_thread[VECS][VPT];
    float x_sum[VECS];

    for (uint k = 0u; k < in_vec_size; k += BLOCK) {
        #pragma unroll
        for (uint v = 0u; v < VECS; ++v) {
            device const bfloat* xv = x + size_t(min(v, rows - 1u)) * in_vec_size + k + simd_lid * VPT;
            float s = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < VPT; i += 4u) {
                const bfloat4 b4 = *reinterpret_cast<device const bfloat4*>(xv + i);
                const float x0 = float(b4.x);
                const float x1 = float(b4.y);
                const float x2 = float(b4.z);
                const float x3 = float(b4.w);
                s += float(bfloat(bfloat(bfloat(b4.x + b4.y) + b4.z) + b4.w));
                x_thread[v][i + 0u] = x0;
                x_thread[v][i + 1u] = x1 * (1.0f / 16.0f);
                x_thread[v][i + 2u] = x2 * (1.0f / 256.0f);
                x_thread[v][i + 3u] = x3 * (1.0f / 4096.0f);
            }
            x_sum[v] = s;
        }

        const uint g_pass = k / group_size;
        #pragma unroll
        for (uint r = 0u; r < ROWS_PER_SG; ++r) {
            const uint row_n = out_row + r;
            if (row_n < out_vec_size) {
                const device uint32_t* wr = wl + size_t(r) * words_per_row;
                const uint w0 = wr[0];
                const uint w1 = wr[1];
                const size_t g_idx = size_t(row_n) * groups_per_row + g_pass + lane_group;
                const float sc = float(scales[g_idx]);
                const float bi = float(biases[g_idx]);
                const uint h0 = w0 & 0xFFFFu;
                const uint h1 = w0 >> 16u;
                const uint h2 = w1 & 0xFFFFu;
                const uint h3 = w1 >> 16u;
                const float q0 = float(h0 & 0x000Fu);
                const float q1 = float(h0 & 0x00F0u);
                const float q2 = float(h0 & 0x0F00u);
                const float q3 = float(h0 & 0xF000u);
                const float q4 = float(h1 & 0x000Fu);
                const float q5 = float(h1 & 0x00F0u);
                const float q6 = float(h1 & 0x0F00u);
                const float q7 = float(h1 & 0xF000u);
                const float q8 = float(h2 & 0x000Fu);
                const float q9 = float(h2 & 0x00F0u);
                const float q10 = float(h2 & 0x0F00u);
                const float q11 = float(h2 & 0xF000u);
                const float q12 = float(h3 & 0x000Fu);
                const float q13 = float(h3 & 0x00F0u);
                const float q14 = float(h3 & 0x0F00u);
                const float q15 = float(h3 & 0xF000u);
                #pragma unroll
                for (uint v = 0u; v < VECS; ++v) {
                    float acc = x_thread[v][0] * q0 + x_thread[v][1] * q1
                              + x_thread[v][2] * q2 + x_thread[v][3] * q3;
                    acc += x_thread[v][4] * q4 + x_thread[v][5] * q5
                         + x_thread[v][6] * q6 + x_thread[v][7] * q7;
                    acc += x_thread[v][8] * q8 + x_thread[v][9] * q9
                         + x_thread[v][10] * q10 + x_thread[v][11] * q11;
                    acc += x_thread[v][12] * q12 + x_thread[v][13] * q13
                         + x_thread[v][14] * q14 + x_thread[v][15] * q15;
                    result[r][v] += fma(sc, acc, x_sum[v] * bi);
                }
            }
        }
        wl += BLOCK_WORDS;
    }

    #pragma unroll
    for (uint r = 0u; r < ROWS_PER_SG; ++r) {
        const uint row_n = out_row + r;
        #pragma unroll
        for (uint v = 0u; v < VECS; ++v) {
            const float total = simd_sum(result[r][v]);
            if (simd_lid == 0u && row_n < out_vec_size && v < rows) {
                y[size_t(v) * out_vec_size + row_n] = bfloat(total);
            }
        }
    }
}

#define FE3_WIDE_KERNEL(M) \
kernel void k_fused_qmv_wide_bf16_q4_m##M( \
    device const bfloat*   x            [[buffer(0)]], \
    device const uint32_t* w            [[buffer(1)]], \
    device const bfloat*   scales       [[buffer(2)]], \
    device const bfloat*   biases       [[buffer(3)]], \
    device bfloat*         y            [[buffer(4)]], \
    constant uint32_t&     in_vec_size  [[buffer(5)]], \
    constant uint32_t&     out_vec_size [[buffer(6)]], \
    constant uint32_t&     rows         [[buffer(7)]], \
    constant uint32_t&     group_size   [[buffer(8)]], \
    uint3 tid [[threadgroup_position_in_grid]], \
    uint simd_gid [[simdgroup_index_in_threadgroup]], \
    uint simd_lid [[thread_index_in_simdgroup]]) { \
    fe3_qmv_wide_bf16_q4_impl<M>( \
        x, w, scales, biases, y, in_vec_size, out_vec_size, rows, group_size, \
        tid, simd_gid, simd_lid); \
} \
kernel void k_fused_qmv_wide_qdot_bf16_q4_m##M( \
    device const bfloat*   x            [[buffer(0)]], \
    device const uint32_t* w            [[buffer(1)]], \
    device const bfloat*   scales       [[buffer(2)]], \
    device const bfloat*   biases       [[buffer(3)]], \
    device bfloat*         y            [[buffer(4)]], \
    constant uint32_t&     in_vec_size  [[buffer(5)]], \
    constant uint32_t&     out_vec_size [[buffer(6)]], \
    constant uint32_t&     rows         [[buffer(7)]], \
    constant uint32_t&     group_size   [[buffer(8)]], \
    uint3 tid [[threadgroup_position_in_grid]], \
    uint simd_gid [[simdgroup_index_in_threadgroup]], \
    uint simd_lid [[thread_index_in_simdgroup]]) { \
    fe3_qmv_wide_qdot_bf16_q4_impl<M>( \
        x, w, scales, biases, y, in_vec_size, out_vec_size, rows, group_size, \
        tid, simd_gid, simd_lid); \
}

FE3_WIDE_KERNEL(2)
FE3_WIDE_KERNEL(3)
FE3_WIDE_KERNEL(4)
#undef FE3_WIDE_KERNEL

/// M=1 qmv_fast_q4 consuming native BF16 activations (for apples-to-apples E3
/// comparison alongside V8a's f32 base).
kernel void k_fused_qmv_fast_bf16_q4(
    device const bfloat*   x            [[buffer(0)]],
    device const uint32_t* w            [[buffer(1)]],
    device const bfloat*   scales       [[buffer(2)]],
    device const bfloat*   biases       [[buffer(3)]],
    device bfloat*         y            [[buffer(4)]],
    constant uint32_t&     in_vec_size  [[buffer(5)]],
    constant uint32_t&     out_vec_size [[buffer(6)]],
    constant uint32_t&     group_size   [[buffer(7)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
    uint rows = 1u;
    fe3_qmv_wide_qdot_bf16_q4_impl<1>(
        x, w, scales, biases, y, in_vec_size, out_vec_size, rows, group_size,
        tid, simd_gid, simd_lid);
}
