// Batch-only V14 verify kernels (M=5..16, AMX SGM M=8, Opt 9C shared, lowreg8 MoE).
// Kept out of `verify.metal` / `VerifyState`'s `PipelineCache` so `M=2..4` `v14_verify`
// translation-unit codegen is isolated from batch-only kernels.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#pragma METAL fp contract(off)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)

#define V14_BATCH_DENSE_KERNEL(M) \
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

V14_BATCH_DENSE_KERNEL(5)
V14_BATCH_DENSE_KERNEL(6)
V14_BATCH_DENSE_KERNEL(7)
V14_BATCH_DENSE_KERNEL(8)
V14_BATCH_DENSE_KERNEL(9)
V14_BATCH_DENSE_KERNEL(10)
V14_BATCH_DENSE_KERNEL(11)
V14_BATCH_DENSE_KERNEL(12)
V14_BATCH_DENSE_KERNEL(13)
V14_BATCH_DENSE_KERNEL(14)
V14_BATCH_DENSE_KERNEL(15)
V14_BATCH_DENSE_KERNEL(16)
#undef V14_BATCH_DENSE_KERNEL

#define V14_BATCH_HC_KERNELS(M) \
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

V14_BATCH_HC_KERNELS(5)
V14_BATCH_HC_KERNELS(6)
V14_BATCH_HC_KERNELS(7)
V14_BATCH_HC_KERNELS(8)
V14_BATCH_HC_KERNELS(9)
V14_BATCH_HC_KERNELS(10)
V14_BATCH_HC_KERNELS(11)
V14_BATCH_HC_KERNELS(12)
V14_BATCH_HC_KERNELS(13)
V14_BATCH_HC_KERNELS(14)
V14_BATCH_HC_KERNELS(15)
V14_BATCH_HC_KERNELS(16)
#undef V14_BATCH_HC_KERNELS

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


#pragma METAL fp contract(fast)
#pragma clang fp reassociate(on)

template <uint VECS>
METAL_FUNC void v14_shared_gate_up_batch_impl(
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

#define V14_BATCH_SHARED_KERNEL(M) \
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
    v14_shared_gate_up_batch_impl<M>(x, gate_w, gate_s, gate_b, up_w, up_s, up_b, sw_w, sw_s, sw_b, hidden_out, gain_out, in_size, out_size, group_size, tid, sg, sl); \
}

V14_BATCH_SHARED_KERNEL(5)
V14_BATCH_SHARED_KERNEL(6)
V14_BATCH_SHARED_KERNEL(7)
V14_BATCH_SHARED_KERNEL(8)
V14_BATCH_SHARED_KERNEL(9)
V14_BATCH_SHARED_KERNEL(10)
V14_BATCH_SHARED_KERNEL(11)
V14_BATCH_SHARED_KERNEL(12)
V14_BATCH_SHARED_KERNEL(13)
V14_BATCH_SHARED_KERNEL(14)
V14_BATCH_SHARED_KERNEL(15)
V14_BATCH_SHARED_KERNEL(16)
#undef V14_BATCH_SHARED_KERNEL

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
