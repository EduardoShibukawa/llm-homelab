
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant constexpr uint V14_QMV_SIMD = 32;

inline float v14_qmv_qdot_q8(
    uint w0,
    uint w1,
    const thread float* x_arr,
    float scale,
    float bias,
    float sum) {
    const uchar4 b0 = as_type<uchar4>(w0);
    const uchar4 b1 = as_type<uchar4>(w1);
    const float4 xf0 = float4(x_arr[0], x_arr[1], x_arr[2], x_arr[3]);
    const float4 xf1 = float4(x_arr[4], x_arr[5], x_arr[6], x_arr[7]);
    const float accum = dot(xf0, float4(b0)) + dot(xf1, float4(b1));
    return fma(scale, accum, sum * bias);
}

inline float v14_qmv_qdot_q8_vec(
    uint w0,
    uint w1,
    float4 xf0,
    float4 xf1,
    float scale,
    float bias,
    float sum) {
    const float4 q0 = float4(as_type<uchar4>(w0));
    const float4 q1 = float4(as_type<uchar4>(w1));
    return fma(scale, dot(xf0, q0) + dot(xf1, q1), sum * bias);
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
        if constexpr (VECS <= 4u) {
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
        } else {
            uint2 wp_r[ROWS_PER_SG];
            float sc_r[ROWS_PER_SG];
            float bi_r[ROWS_PER_SG];
            #pragma unroll
            for (uint r = 0u; r < ROWS_PER_SG; ++r) {
                if (out_row + r < out_vec_size) {
                    wp_r[r] = *reinterpret_cast<const device uint2*>(wl + size_t(r) * words_per_row);
                    const size_t sb_idx = sb_base + size_t(r) * groups_per_row;
                    sc_r[r] = v14_qmv_bf16_at(scales, sb_idx);
                    bi_r[r] = v14_qmv_bf16_at(biases, sb_idx);
                } else {
                    wp_r[r] = uint2(0u, 0u);
                    sc_r[r] = 0.0f;
                    bi_r[r] = 0.0f;
                }
            }
            #pragma unroll
            for (uint v = 0u; v < VECS; ++v) {
                device const float4* xv4 = reinterpret_cast<device const float4*>(
                    x + size_t(v) * in_vec_size + k + sl * VPT);
                bfloat4 x_bf[4];
                float x_sum = 0.0f;
                #pragma unroll
                for (uint q = 0u; q < 4u; ++q) {
                    const float4 f = xv4[q];
                    const bfloat a0 = bfloat(f.x);
                    const bfloat a1 = bfloat(f.y);
                    const bfloat a2 = bfloat(f.z);
                    const bfloat a3 = bfloat(f.w);
                    x_sum += float(bfloat(bfloat(bfloat(a0 + a1) + a2) + a3));
                    x_bf[q] = bfloat4(
                        a0,
                        bfloat(float(a1) * (1.0f / 16.0f)),
                        bfloat(float(a2) * (1.0f / 256.0f)),
                        bfloat(float(a3) * (1.0f / 4096.0f)));
                }
                #pragma unroll
                for (uint r = 0u; r < ROWS_PER_SG; ++r) {
                    const uint2 wp = wp_r[r];
                    const uint h0 = wp.x & 0xFFFFu;
                    const uint h1 = wp.x >> 16u;
                    const uint h2 = wp.y & 0xFFFFu;
                    const uint h3 = wp.y >> 16u;
                    float accum = 0.0f;
                    accum = fma(float(x_bf[0].x), float(h0 & 0x000Fu), accum);
                    accum = fma(float(x_bf[0].y), float(h0 & 0x00F0u), accum);
                    accum = fma(float(x_bf[0].z), float(h0 & 0x0F00u), accum);
                    accum = fma(float(x_bf[0].w), float(h0 & 0xF000u), accum);
                    accum = fma(float(x_bf[1].x), float(h1 & 0x000Fu), accum);
                    accum = fma(float(x_bf[1].y), float(h1 & 0x00F0u), accum);
                    accum = fma(float(x_bf[1].z), float(h1 & 0x0F00u), accum);
                    accum = fma(float(x_bf[1].w), float(h1 & 0xF000u), accum);
                    accum = fma(float(x_bf[2].x), float(h2 & 0x000Fu), accum);
                    accum = fma(float(x_bf[2].y), float(h2 & 0x00F0u), accum);
                    accum = fma(float(x_bf[2].z), float(h2 & 0x0F00u), accum);
                    accum = fma(float(x_bf[2].w), float(h2 & 0xF000u), accum);
                    accum = fma(float(x_bf[3].x), float(h3 & 0x000Fu), accum);
                    accum = fma(float(x_bf[3].y), float(h3 & 0x00F0u), accum);
                    accum = fma(float(x_bf[3].z), float(h3 & 0x0F00u), accum);
                    accum = fma(float(x_bf[3].w), float(h3 & 0xF000u), accum);
                    result[r][v] += fma(sc_r[r], accum, x_sum * bi_r[r]);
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
        if constexpr (VECS <= 4u) {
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
        } else {
            uint2 wp_r[ROWS_PER_SG];
            float sc_r[ROWS_PER_SG];
            float bi_r[ROWS_PER_SG];
            #pragma unroll
            for (uint r = 0u; r < ROWS_PER_SG; ++r) {
                if (out_row + r < out_vec_size) {
                    wp_r[r] = *reinterpret_cast<const device uint2*>(wl + size_t(r) * words_per_row);
                    const size_t sb_idx = sb_base + size_t(r) * groups_per_row;
                    sc_r[r] = v14_qmv_bf16_at(scales, sb_idx);
                    bi_r[r] = v14_qmv_bf16_at(biases, sb_idx);
                } else {
                    wp_r[r] = uint2(0u, 0u);
                    sc_r[r] = 0.0f;
                    bi_r[r] = 0.0f;
                }
            }
            #pragma unroll
            for (uint v = 0u; v < VECS; ++v) {
                device const float4* xv4 = reinterpret_cast<device const float4*>(
                    x + size_t(v) * in_vec_size + k + sl * VPT);
                const float4 f0 = xv4[0];
                const float4 f1 = xv4[1];
                const float4 xf0 = float4(bfloat4(f0));
                const float4 xf1 = float4(bfloat4(f1));
                const float sum = ((xf0.x + xf0.y) + (xf0.z + xf0.w))
                                + ((xf1.x + xf1.y) + (xf1.z + xf1.w));
                #pragma unroll
                for (uint r = 0u; r < ROWS_PER_SG; ++r) {
                    result[r][v] += v14_qmv_qdot_q8_vec(wp_r[r].x, wp_r[r].y, xf0, xf1, sc_r[r], bi_r[r], sum);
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
V14_QMV_KERNELS(5)
V14_QMV_KERNELS(6)
V14_QMV_KERNELS(7)
V14_QMV_KERNELS(8)
V14_QMV_KERNELS(9)
V14_QMV_KERNELS(10)
V14_QMV_KERNELS(11)
V14_QMV_KERNELS(12)
V14_QMV_KERNELS(13)
V14_QMV_KERNELS(14)
V14_QMV_KERNELS(15)
V14_QMV_KERNELS(16)
#undef V14_QMV_KERNELS
#undef V14_QMV_KERNEL_RPS

// Hardware simdgroup_matrix (8x8x8 BF16->FP32 AMX) kernel for q8 group_size=64, M=8.
// Double-buffers tg_x / tg_xsum_sg so each k0 step needs only 1 threadgroup_barrier.
// Grid: (1, ceil(out/16), 1), threads_per_threadgroup: (64, 1, 1).
kernel void k_verify_qmv_q8_sgm_m8(
    device const float*    x            [[buffer(0)]],
    device const uint32_t* w            [[buffer(1)]],
    device const uint32_t* scales       [[buffer(2)]],
    device const uint32_t* biases       [[buffer(3)]],
    device float*          y            [[buffer(4)]],
    constant uint32_t&     in_vec_size  [[buffer(5)]],
    constant uint32_t&     out_vec_size [[buffer(6)]],
    constant uint32_t&     group_size   [[buffer(7)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint sl   [[thread_index_in_simdgroup]]) {
    const uint out_row = tid.y * 16u + sg * 8u;
    const uint groups_per_row = in_vec_size / 64u;
    const uint t = sg * 32u + sl;

    threadgroup bfloat tg_x[2][64][8];
    threadgroup float  tg_xsum_sg[2][2][8];
    threadgroup bfloat tg_w[2][8][64];
    threadgroup float  tg_gout[2][8][8];

    float acc[2];
    const uint my_r0 = sl >> 2u;       // 0..7
    const uint my_v0 = (sl & 3u) * 2u; // 0, 2, 4, 6
    acc[0] = 0.0f;
    acc[1] = 0.0f;

    device const uint8_t* w_bytes = reinterpret_cast<device const uint8_t*>(w);
    const uint wr = sl >> 2u;           // 0..7
    const uint wc = (sl & 3u) * 16u;    // 0, 16, 32, 48
    const uint row_g = out_row + wr;
    const bool valid_row = row_g < out_vec_size;

    for (uint k0 = 0u; k0 < in_vec_size; k0 += 64u) {
        const uint grp = k0 >> 6u;
        const uint buf = grp & 1u;
        // 1. Cooperative load of X[0..8, k0..k0+64] into double-buffered tg_x[buf]
        #pragma unroll
        for (uint v = 0u; v < 8u; ++v) {
            const bfloat xv = bfloat(x[size_t(v) * in_vec_size + k0 + t]);
            tg_x[buf][t][v] = xv;
            const float ps = simd_sum(float(xv));
            if (sl == 0u) tg_xsum_sg[buf][sg][v] = ps;
        }
        // 2. Coalesced 16-byte uint4 load of all 8x64 weights (1 load per lane!)
        if (valid_row) {
            const uint4 wq = *reinterpret_cast<device const uint4*>(
                w_bytes + size_t(row_g) * in_vec_size + k0 + wc);
            const uchar4 b0 = as_type<uchar4>(wq.x);
            const uchar4 b1 = as_type<uchar4>(wq.y);
            const uchar4 b2 = as_type<uchar4>(wq.z);
            const uchar4 b3 = as_type<uchar4>(wq.w);
            tg_w[sg][wr][wc + 0u]  = bfloat(float(b0.x));
            tg_w[sg][wr][wc + 1u]  = bfloat(float(b0.y));
            tg_w[sg][wr][wc + 2u]  = bfloat(float(b0.z));
            tg_w[sg][wr][wc + 3u]  = bfloat(float(b0.w));
            tg_w[sg][wr][wc + 4u]  = bfloat(float(b1.x));
            tg_w[sg][wr][wc + 5u]  = bfloat(float(b1.y));
            tg_w[sg][wr][wc + 6u]  = bfloat(float(b1.z));
            tg_w[sg][wr][wc + 7u]  = bfloat(float(b1.w));
            tg_w[sg][wr][wc + 8u]  = bfloat(float(b2.x));
            tg_w[sg][wr][wc + 9u]  = bfloat(float(b2.y));
            tg_w[sg][wr][wc + 10u] = bfloat(float(b2.z));
            tg_w[sg][wr][wc + 11u] = bfloat(float(b2.w));
            tg_w[sg][wr][wc + 12u] = bfloat(float(b3.x));
            tg_w[sg][wr][wc + 13u] = bfloat(float(b3.y));
            tg_w[sg][wr][wc + 14u] = bfloat(float(b3.z));
            tg_w[sg][wr][wc + 15u] = bfloat(float(b3.w));
        } else {
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                tg_w[sg][wr][wc + i] = bfloat(0.0f);
            }
        }
        // Single threadgroup barrier per k0: also protects buf=(grp-2)&1 before reuse.
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Accumulate 8x8 BF16->FP32 matrix products back-to-back (zero inner barriers!)
        simdgroup_matrix<float, 8, 8> gacc = simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint ks = 0u; ks < 64u; ks += 8u) {
            simdgroup_matrix<bfloat, 8, 8> a;
            simdgroup_matrix<bfloat, 8, 8> b;
            simdgroup_load(a, &tg_w[sg][0][ks], 64);
            simdgroup_load(b, &tg_x[buf][ks][0], 8);
            simdgroup_multiply_accumulate(gacc, a, b, gacc);
        }

        // 4. Apply per-row group scale and bias
        simdgroup_store(gacc, &tg_gout[sg][0][0], 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint out_r = out_row + my_r0;
        if (out_r < out_vec_size) {
            const size_t sb_idx = size_t(out_r) * groups_per_row + grp;
            const float sc = v14_qmv_bf16_at(scales, sb_idx);
            const float bi = v14_qmv_bf16_at(biases, sb_idx);
            const float xs0 = tg_xsum_sg[buf][0][my_v0] + tg_xsum_sg[buf][1][my_v0];
            const float xs1 = tg_xsum_sg[buf][0][my_v0 + 1u] + tg_xsum_sg[buf][1][my_v0 + 1u];
            acc[0] += fma(sc, tg_gout[sg][my_r0][my_v0], xs0 * bi);
            acc[1] += fma(sc, tg_gout[sg][my_r0][my_v0 + 1u], xs1 * bi);
        }
    }

    const uint out_r = out_row + my_r0;
    if (out_r < out_vec_size) {
        y[size_t(my_v0) * out_vec_size + out_r]      = v14_qmv_round_bf16_barrier(acc[0]);
        y[size_t(my_v0 + 1u) * out_vec_size + out_r] = v14_qmv_round_bf16_barrier(acc[1]);
    }
}

// Hardware simdgroup_matrix (8x8x8 BF16->FP32 AMX) kernel for q4 group_size=64, M=8.
// Integers 0..15 are exact in bfloat16. Double-buffers tg_x / tg_xsum_sg for
// 1 threadgroup_barrier per k0. Grid: (1, ceil(out/16), 1), threads: (64, 1, 1).
kernel void k_verify_qmv_q4_sgm_m8(
    device const float*    x            [[buffer(0)]],
    device const uint32_t* w            [[buffer(1)]],
    device const uint32_t* scales       [[buffer(2)]],
    device const uint32_t* biases       [[buffer(3)]],
    device float*          y            [[buffer(4)]],
    constant uint32_t&     in_vec_size  [[buffer(5)]],
    constant uint32_t&     out_vec_size [[buffer(6)]],
    constant uint32_t&     group_size   [[buffer(7)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint sl   [[thread_index_in_simdgroup]]) {
    const uint out_row = tid.y * 16u + sg * 8u;
    const uint words_per_row = in_vec_size / 8u;
    const uint groups_per_row = in_vec_size / 64u;
    const uint t = sg * 32u + sl;

    threadgroup bfloat tg_x[2][64][8];
    threadgroup float  tg_xsum_sg[2][2][8];
    threadgroup bfloat tg_w[2][8][64];
    threadgroup float  tg_gout[2][8][8];

    float acc[2];
    const uint my_r0 = sl >> 2u;       // 0..7
    const uint my_v0 = (sl & 3u) * 2u; // 0, 2, 4, 6
    acc[0] = 0.0f;
    acc[1] = 0.0f;

    const uint wr = sl >> 2u;          // 0..7
    const uint wc_g = sl & 3u;         // 0..3
    const uint wc = wc_g * 16u;        // 0, 16, 32, 48
    const uint row_g = out_row + wr;
    const bool valid_row = row_g < out_vec_size;
    const size_t w_row_base = size_t(row_g) * words_per_row + wc_g * 2u;

    for (uint k0 = 0u; k0 < in_vec_size; k0 += 64u) {
        const uint grp = k0 >> 6u;
        const uint buf = grp & 1u;
        // 1. Cooperative load of X[0..8, k0..k0+64] into double-buffered tg_x[buf]
        #pragma unroll
        for (uint v = 0u; v < 8u; ++v) {
            const bfloat xv = bfloat(x[size_t(v) * in_vec_size + k0 + t]);
            tg_x[buf][t][v] = xv;
            const float ps = simd_sum(float(xv));
            if (sl == 0u) tg_xsum_sg[buf][sg][v] = ps;
        }
        // 2. Coalesced 8-byte uint2 load of 16 Q4 nibbles per lane
        if (valid_row) {
            const uint2 wp = *reinterpret_cast<device const uint2*>(w + w_row_base + (k0 >> 3u));
            const uint w0 = wp.x;
            const uint w1 = wp.y;
            tg_w[sg][wr][wc + 0u]  = bfloat(float(w0 & 0xFu));
            tg_w[sg][wr][wc + 1u]  = bfloat(float((w0 >> 4u)  & 0xFu));
            tg_w[sg][wr][wc + 2u]  = bfloat(float((w0 >> 8u)  & 0xFu));
            tg_w[sg][wr][wc + 3u]  = bfloat(float((w0 >> 12u) & 0xFu));
            tg_w[sg][wr][wc + 4u]  = bfloat(float((w0 >> 16u) & 0xFu));
            tg_w[sg][wr][wc + 5u]  = bfloat(float((w0 >> 20u) & 0xFu));
            tg_w[sg][wr][wc + 6u]  = bfloat(float((w0 >> 24u) & 0xFu));
            tg_w[sg][wr][wc + 7u]  = bfloat(float((w0 >> 28u) & 0xFu));
            tg_w[sg][wr][wc + 8u]  = bfloat(float(w1 & 0xFu));
            tg_w[sg][wr][wc + 9u]  = bfloat(float((w1 >> 4u)  & 0xFu));
            tg_w[sg][wr][wc + 10u] = bfloat(float((w1 >> 8u)  & 0xFu));
            tg_w[sg][wr][wc + 11u] = bfloat(float((w1 >> 12u) & 0xFu));
            tg_w[sg][wr][wc + 12u] = bfloat(float((w1 >> 16u) & 0xFu));
            tg_w[sg][wr][wc + 13u] = bfloat(float((w1 >> 20u) & 0xFu));
            tg_w[sg][wr][wc + 14u] = bfloat(float((w1 >> 24u) & 0xFu));
            tg_w[sg][wr][wc + 15u] = bfloat(float((w1 >> 28u) & 0xFu));
        } else {
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                tg_w[sg][wr][wc + i] = bfloat(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Accumulate 8x8 BF16->FP32 matrix products back-to-back (zero inner barriers!)
        simdgroup_matrix<float, 8, 8> gacc = simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint ks = 0u; ks < 64u; ks += 8u) {
            simdgroup_matrix<bfloat, 8, 8> a;
            simdgroup_matrix<bfloat, 8, 8> b;
            simdgroup_load(a, &tg_w[sg][0][ks], 64);
            simdgroup_load(b, &tg_x[buf][ks][0], 8);
            simdgroup_multiply_accumulate(gacc, a, b, gacc);
        }

        // 4. Apply per-row group scale and bias
        simdgroup_store(gacc, &tg_gout[sg][0][0], 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint out_r = out_row + my_r0;
        if (out_r < out_vec_size) {
            const size_t sb_idx = size_t(out_r) * groups_per_row + grp;
            const float sc = v14_qmv_bf16_at(scales, sb_idx);
            const float bi = v14_qmv_bf16_at(biases, sb_idx);
            const float xs0 = tg_xsum_sg[buf][0][my_v0] + tg_xsum_sg[buf][1][my_v0];
            const float xs1 = tg_xsum_sg[buf][0][my_v0 + 1u] + tg_xsum_sg[buf][1][my_v0 + 1u];
            acc[0] += fma(sc, tg_gout[sg][my_r0][my_v0], xs0 * bi);
            acc[1] += fma(sc, tg_gout[sg][my_r0][my_v0 + 1u], xs1 * bi);
        }
    }

    const uint out_r = out_row + my_r0;
    if (out_r < out_vec_size) {
        y[size_t(my_v0) * out_vec_size + out_r]      = v14_qmv_round_bf16_barrier(acc[0]);
        y[size_t(my_v0 + 1u) * out_vec_size + out_r] = v14_qmv_round_bf16_barrier(acc[1]);
    }
}
