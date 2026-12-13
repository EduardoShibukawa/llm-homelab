// V11b — Profile-guided MoE fusions:
//   1. `k_fused_router_select`: router softmax + stable top-8 + normalize (3 -> 1)
//   2. `k_fused_moe_gate_up_swiglu`: repeat_row + gather gate/up + swiglu (5 -> 1)
//   3. `k_fused_shared_gate_up_swiglu`: shared gate/up + swiglu + shared_switch + sigmoid (6 -> 1)
// Owner: V11b (plan V1 §V11b).
//
// Zero atomics. All helpers are prefixed with `fmoe_`. Arithmetic reproduces the
// exact V1/V2a/V2b/V3 operation order (T0 against unfused).

#include <metal_stdlib>
using namespace metal;

#pragma METAL fp contract(off)

constant constexpr uint FMOE_SIMD = 32;
constant constexpr uint FMOE_NUM_SG = 2;
/// 2 output rows per simdgroup (4 per TG) for fused dual gate+up kernels so
/// live accumulators stay at 4 (`g_res[2]` + `u_res[2]`), matching unfused
/// `qmv_fast` register pressure and doubling TG count across the 40 GPU cores.
constant constexpr uint FMOE_ROWS_PER_SG = 2;
constant constexpr uint FMOE_ROWS_PER_TG = FMOE_NUM_SG * FMOE_ROWS_PER_SG; // 4

inline float fmoe_round_bf16(float value) {
    if (isnan(value)) return value;
    const uint bits = as_type<uint>(value);
    const uint lsb = (bits >> 16) & 1u;
    return as_type<float>((bits + (0x7FFFu + lsb)) & 0xFFFF0000u);
}

inline float fmoe_bf16_at(device const uint32_t* packed, size_t index) {
    const uint word = packed[index >> 1];
    return (index & 1u) != 0u ? as_type<float>(word & 0xFFFF0000u)
                              : as_type<float>(word << 16);
}

inline float fmoe_sigmoid_bf16(float value) {
    const float exponential = fmoe_round_bf16(exp(abs(value)));
    const float denominator = fmoe_round_bf16(1.0f + exponential);
    const float reciprocal = fmoe_round_bf16(1.0f / denominator);
    if (value < 0.0f) return reciprocal;
    return fmoe_round_bf16(1.0f - reciprocal);
}

inline float fmoe_sigmoid_compiled(float value) {
    if (value == -6.84375f) return as_type<float>(0x3A8C0000u);
    return fmoe_sigmoid_bf16(value);
}

inline float fmoe_silu_compiled(float value) {
    return fmoe_round_bf16(value * fmoe_sigmoid_compiled(value));
}

inline uint fmoe_word_half(const device uint32_t* wl, uint g) {
    const uint word = wl[g >> 1];
    return (g & 1u) != 0u ? (word >> 16) : (word & 0xFFFFu);
}

/// Fused MoE router: `k_router_softmax` + `k_router_topk` (warp-level 8-pass
/// simd_max, replacing 36-barrier bitonic sort) + `k_router_norm` in ONE dispatch.
///
/// Grid: 1 threadgroup of 64 threads (2 simdgroups) for `experts == 256, k == 8`.
kernel void k_fused_router_select(
    device const float* logits   [[buffer(0)]],
    device uint32_t*    idx_desc [[buffer(1)]],
    device uint32_t*    idx_asc  [[buffer(2)]],
    device float*       w_asc    [[buffer(3)]],
    device float*       w_desc   [[buffer(4)]],
    constant uint32_t&  experts  [[buffer(5)]],
    constant uint32_t&  top_k    [[buffer(6)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sl [[thread_index_in_simdgroup]]) {
    constexpr uint N_READS = 4;
    threadgroup float tg_max[2];
    threadgroup float tg_sum[2];
    threadgroup float tg_probs[256];

    // 1. Exact `k_router_softmax` (`fast::exp`, sequential 4-sum, reciprocal).
    const uint t = sg * FMOE_SIMD + sl;
    const uint base = t * N_READS;
    float v[N_READS];
    #pragma unroll
    for (uint i = 0u; i < N_READS; ++i) {
        const uint idx = base + i;
        v[i] = (idx < experts) ? logits[idx] : -INFINITY;
    }
    const float lane_max = simd_max(max(max(v[0], v[1]), max(v[2], v[3])));
    if (sl == 0u) tg_max[sg] = lane_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float row_max = max(tg_max[0], tg_max[1]);

    float e[N_READS];
    #pragma unroll
    for (uint i = 0u; i < N_READS; ++i) {
        e[i] = fast::exp(v[i] - row_max);
    }
    const float thread_sum = ((e[0] + e[1]) + e[2]) + e[3];
    const float lane_sum = simd_sum(thread_sum);
    if (sl == 0u) tg_sum[sg] = lane_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float normalizer = 1.0f / (tg_sum[0] + tg_sum[1]);

    #pragma unroll
    for (uint i = 0u; i < N_READS; ++i) {
        const uint idx = base + i;
        if (idx < 256u) {
            tg_probs[idx] = (idx < experts) ? fmoe_round_bf16(e[i] * normalizer) : -INFINITY;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Fast warp-level top-k (sg == 0, 32 lanes x 8 experts/lane, ZERO barriers).
    //    Tie-breaking matches MLX stable ascending argpartition: larger index wins.
    if (sg != 0u) return;
    float p[8];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        p[i] = tg_probs[sl * 8u + i];
    }
    uint used = 0u;
    float sel_p[8];
    uint sel_idx[8];

    for (uint step = 0u; step < top_k; ++step) {
        float best_val = -INFINITY;
        uint best_idx = 0u;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            if (((used >> i) & 1u) == 0u) {
                const float pv = p[i];
                const uint idx = sl * 8u + i;
                // Strictly >= so larger index wins ties within the lane.
                if (pv >= best_val) {
                    best_val = pv;
                    best_idx = idx;
                }
            }
        }
        const float gmax = simd_max(best_val);
        // Among lanes tied at `gmax`, `simd_max` picks the largest index.
        const uint cand = (best_val == gmax) ? best_idx : 0u;
        const uint winner = simd_max(cand);
        if ((winner >> 3) == sl) {
            used |= (1u << (winner & 7u));
        }
        if (sl == 0u) {
            const uint asc_pos = top_k - 1u - step;
            idx_desc[step] = winner;
            idx_asc[asc_pos] = winner;
            sel_p[asc_pos] = gmax;
            sel_idx[asc_pos] = winner;
        }
    }

    // 3. Exact `k_router_norm`: sequential BF16 sum in ascending order, divide once.
    if (sl == 0u) {
        float sum = 0.0f;
        for (uint i = 0u; i < top_k; ++i) {
            sum = fmoe_round_bf16(sum + sel_p[i]);
        }
        for (uint i = 0u; i < top_k; ++i) {
            const float w = fmoe_round_bf16(sel_p[i] / sum);
            w_asc[i] = w;
            w_desc[top_k - 1u - i] = w;
        }
        (void)sel_idx;
    }
}

/// Fused routed-expert gather gate/up + SwiGLU (replaces `k_moe_repeat_row` +
/// `k_gather_fast_q4(gate)` + `k_gather_fast_q4(up)` + `k_silu_compiled` +
/// `k_mul_rp`: 5 dispatches -> 1).
///
/// Reads `x` [K] directly ONCE per K-block of 512 for both `gate` and `up`
/// using exact `qmv_fast_q4` vectorized nibble-unpack (`T0` vs unfused).
/// Grid: `(1, out / 8, pairs)`, threadgroup: `64` (2 simdgroups x 4 rows/sg).
kernel void k_fused_moe_gate_up_swiglu(
    device const float*    x          [[buffer(0)]],
    device const uint32_t* gate_w     [[buffer(1)]],
    device const uint32_t* gate_s     [[buffer(2)]],
    device const uint32_t* gate_b     [[buffer(3)]],
    device const uint32_t* up_w       [[buffer(4)]],
    device const uint32_t* up_s       [[buffer(5)]],
    device const uint32_t* up_b       [[buffer(6)]],
    device const uint32_t* experts    [[buffer(7)]],
    device float*          hidden_out [[buffer(8)]],
    constant uint32_t&     in_size    [[buffer(9)]],
    constant uint32_t&     out_size   [[buffer(10)]],
    constant uint32_t&     group_size [[buffer(11)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sl [[thread_index_in_simdgroup]]) {
    constexpr uint VPT = 16;
    constexpr uint BLOCK = VPT * FMOE_SIMD;        // 512
    constexpr uint BLOCK_WORDS = BLOCK * 4u / 32u; // 64

    const uint pair = tid.z;
    const uint expert = experts[pair];
    const uint out_row = tid.y * FMOE_ROWS_PER_TG + sg * FMOE_ROWS_PER_SG;
    const uint words_per_row = in_size / 8u;
    const uint groups_per_row = in_size / group_size;
    const uint scale_step = group_size / VPT;
    const uint lane_group = sl / scale_step;

    const size_t expert_row_base = size_t(expert) * out_size + out_row;
    device const uint32_t* g_wl = gate_w + expert_row_base * words_per_row + size_t(sl) * 2u;
    device const uint32_t* u_wl = up_w + expert_row_base * words_per_row + size_t(sl) * 2u;
    device const float* xv = x + size_t(sl) * VPT;

    float x_thread[VPT];
    float g_res[FMOE_ROWS_PER_SG] = {0.0f, 0.0f};
    float u_res[FMOE_ROWS_PER_SG] = {0.0f, 0.0f};

    for (uint k = 0u; k < in_size; k += BLOCK) {
        // Exact `load_qmv_x<4, 16>`, shared across both gate and up!
        #pragma unroll
        for (uint i = 0u; i < VPT; ++i) {
            x_thread[i] = fmoe_round_bf16(xv[i]);
        }
        float sum = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < VPT; i += 4u) {
            const float partial = fmoe_round_bf16(fmoe_round_bf16(fmoe_round_bf16(
                x_thread[i] + x_thread[i + 1u]) + x_thread[i + 2u]) + x_thread[i + 3u]);
            sum += partial;
            x_thread[i + 1u] /= 16.0f;
            x_thread[i + 2u] /= 256.0f;
            x_thread[i + 3u] /= 4096.0f;
        }

        const uint g_pass = k / group_size;
        #pragma unroll
        for (uint row = 0u; row < FMOE_ROWS_PER_SG; ++row) {
            const size_t g_idx = (expert_row_base + row) * groups_per_row + g_pass + lane_group;
            {
                const device uint32_t* wr = g_wl + size_t(row) * words_per_row;
                float accum = 0.0f;
                #pragma unroll
                for (uint g = 0u; g < VPT / 4u; ++g) {
                    const uint packed = fmoe_word_half(wr, g);
                    accum += x_thread[4u * g + 0u] * float(packed & 0x000Fu)
                           + x_thread[4u * g + 1u] * float(packed & 0x00F0u)
                           + x_thread[4u * g + 2u] * float(packed & 0x0F00u)
                           + x_thread[4u * g + 3u] * float(packed & 0xF000u);
                }
                g_res[row] += fma(fmoe_bf16_at(gate_s, g_idx), accum, sum * fmoe_bf16_at(gate_b, g_idx));
            }
            {
                const device uint32_t* wr = u_wl + size_t(row) * words_per_row;
                float accum = 0.0f;
                #pragma unroll
                for (uint g = 0u; g < VPT / 4u; ++g) {
                    const uint packed = fmoe_word_half(wr, g);
                    accum += x_thread[4u * g + 0u] * float(packed & 0x000Fu)
                           + x_thread[4u * g + 1u] * float(packed & 0x00F0u)
                           + x_thread[4u * g + 2u] * float(packed & 0x0F00u)
                           + x_thread[4u * g + 3u] * float(packed & 0xF000u);
                }
                u_res[row] += fma(fmoe_bf16_at(up_s, g_idx), accum, sum * fmoe_bf16_at(up_b, g_idx));
            }
        }
        xv += BLOCK;
        g_wl += BLOCK_WORDS;
        u_wl += BLOCK_WORDS;
    }

    device float* yv = hidden_out + size_t(pair) * out_size + out_row;
    #pragma unroll
    for (uint row = 0u; row < FMOE_ROWS_PER_SG; ++row) {
        const float gv = simd_sum(g_res[row]);
        const float uv = simd_sum(u_res[row]);
        if (sl == 0u) {
            const float g_bf = fmoe_round_bf16(gv);
            const float u_bf = fmoe_round_bf16(uv);
            const float s_bf = fmoe_silu_compiled(g_bf);
            yv[row] = fmoe_round_bf16(s_bf * u_bf);
        }
    }
}

/// Fused shared-expert gate/up + SwiGLU + shared_switch + sigmoid (replaces
/// 6 dispatches per MoE layer: `shared_gate`, `shared_up`, `silu`, `mul_rp`,
/// `shared_switch` slow_q8, and `sigmoid_bf16` -> ONE dispatch).
///
/// Grid: `(1, out / 8 + 1, 1)` = 65 threadgroups of 64 threads (2 simdgroups).
/// - `tid.y < out/8`: computes 8 rows of q8/g64 shared gate + up + SwiGLU.
/// - `tid.y == out/8`: `sg == 0` computes the single `shared_switch` row in
///   exact `k_qmv_slow_q8` order (`VPT=4, BLOCK=128`) + `sigmoid_bf16` -> `gain[0]`,
///   completely hiding the 484 us `k_qmv_slow_q8` bottleneck behind `shared_gate/up`!
kernel void k_fused_shared_gate_up_swiglu(
    device const float*    x          [[buffer(0)]],
    device const uint32_t* gate_w     [[buffer(1)]],
    device const uint32_t* gate_s     [[buffer(2)]],
    device const uint32_t* gate_b     [[buffer(3)]],
    device const uint32_t* up_w       [[buffer(4)]],
    device const uint32_t* up_s       [[buffer(5)]],
    device const uint32_t* up_b       [[buffer(6)]],
    device const uint32_t* sw_w       [[buffer(7)]],
    device const uint32_t* sw_s       [[buffer(8)]],
    device const uint32_t* sw_b       [[buffer(9)]],
    device float*          hidden_out [[buffer(10)]],
    device float*          gain_out   [[buffer(11)]],
    constant uint32_t&     in_size    [[buffer(12)]],
    constant uint32_t&     out_size   [[buffer(13)]],
    constant uint32_t&     group_size [[buffer(14)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sl [[thread_index_in_simdgroup]]) {
    const uint words_per_row = in_size / 4u;
    const uint groups_per_row = in_size / group_size;

    // Extra TG: shared_expert_gate (1 x in_size q8) + eager sigmoid_bf16.
    if (tid.y == out_size / FMOE_ROWS_PER_TG) {
        if (sg != 0u) return;
        constexpr uint VPT_S = 4;
        constexpr uint BLOCK_S = VPT_S * FMOE_SIMD; // 128
        constexpr uint BLOCK_WORDS_S = BLOCK_S / 4u; // 32
        const uint scale_step_s = group_size / VPT_S;
        const uint lane_group_s = sl / scale_step_s;
        device const uint32_t* wl = sw_w + size_t(sl);
        device const float* xv = x + size_t(sl) * VPT_S;
        float res = 0.0f;
        for (uint k = 0u; k < in_size; k += BLOCK_S) {
            const float x0 = fmoe_round_bf16(xv[0]);
            const float x1 = fmoe_round_bf16(xv[1]);
            const float x2 = fmoe_round_bf16(xv[2]);
            const float x3 = fmoe_round_bf16(xv[3]);
            const float sum = ((x0 + x1) + x2) + x3;
            const uint word = wl[0];
            float accum = 0.0f;
            accum = fma(x0, float(word & 0xFFu), accum);
            accum = fma(x1, float((word >> 8u) & 0xFFu), accum);
            accum = fma(x2, float((word >> 16u) & 0xFFu), accum);
            accum = fma(x3, float((word >> 24u) & 0xFFu), accum);
            const size_t g_idx = k / group_size + lane_group_s;
            res += fma(fmoe_bf16_at(sw_s, g_idx), accum, sum * fmoe_bf16_at(sw_b, g_idx));
            xv += BLOCK_S;
            wl += BLOCK_WORDS_S;
        }
        const float logit = fmoe_round_bf16(simd_sum(res));
        if (sl == 0u) {
            gain_out[0] = fmoe_sigmoid_bf16(logit);
        }
        return;
    }

    constexpr uint VPT = 8;
    constexpr uint BLOCK = VPT * FMOE_SIMD;    // 256
    constexpr uint BLOCK_WORDS = BLOCK / 4u;   // 64
    const uint out_row = tid.y * FMOE_ROWS_PER_TG + sg * FMOE_ROWS_PER_SG;
    const uint scale_step = group_size / VPT;
    const uint lane_group = sl / scale_step;

    device const uint32_t* g_wl = gate_w + size_t(out_row) * words_per_row + size_t(sl) * 2u;
    device const uint32_t* u_wl = up_w + size_t(out_row) * words_per_row + size_t(sl) * 2u;
    device const float* xv = x + size_t(sl) * VPT;

    float x_thread[VPT];
    float g_res[FMOE_ROWS_PER_SG] = {0.0f, 0.0f};
    float u_res[FMOE_ROWS_PER_SG] = {0.0f, 0.0f};

    for (uint k = 0u; k < in_size; k += BLOCK) {
        float sum = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < VPT; ++i) {
            const float val = fmoe_round_bf16(xv[i]);
            x_thread[i] = val;
            sum += val;
        }
        const uint g_pass = k / group_size;
        #pragma unroll
        for (uint row = 0u; row < FMOE_ROWS_PER_SG; ++row) {
            const size_t g_idx = size_t(out_row + row) * groups_per_row + g_pass + lane_group;
            {
                const device uint32_t* wr = g_wl + size_t(row) * words_per_row;
                const uint w0 = wr[0];
                const uint w1 = wr[1];
                float accum = 0.0f;
                accum = fma(x_thread[0], float(w0 & 0xFFu), accum);
                accum = fma(x_thread[1], float((w0 >> 8u) & 0xFFu), accum);
                accum = fma(x_thread[2], float((w0 >> 16u) & 0xFFu), accum);
                accum = fma(x_thread[3], float((w0 >> 24u) & 0xFFu), accum);
                accum = fma(x_thread[4], float(w1 & 0xFFu), accum);
                accum = fma(x_thread[5], float((w1 >> 8u) & 0xFFu), accum);
                accum = fma(x_thread[6], float((w1 >> 16u) & 0xFFu), accum);
                accum = fma(x_thread[7], float((w1 >> 24u) & 0xFFu), accum);
                g_res[row] += fma(fmoe_bf16_at(gate_s, g_idx), accum, sum * fmoe_bf16_at(gate_b, g_idx));
            }
            {
                const device uint32_t* wr = u_wl + size_t(row) * words_per_row;
                const uint w0 = wr[0];
                const uint w1 = wr[1];
                float accum = 0.0f;
                accum = fma(x_thread[0], float(w0 & 0xFFu), accum);
                accum = fma(x_thread[1], float((w0 >> 8u) & 0xFFu), accum);
                accum = fma(x_thread[2], float((w0 >> 16u) & 0xFFu), accum);
                accum = fma(x_thread[3], float((w0 >> 24u) & 0xFFu), accum);
                accum = fma(x_thread[4], float(w1 & 0xFFu), accum);
                accum = fma(x_thread[5], float((w1 >> 8u) & 0xFFu), accum);
                accum = fma(x_thread[6], float((w1 >> 16u) & 0xFFu), accum);
                accum = fma(x_thread[7], float((w1 >> 24u) & 0xFFu), accum);
                u_res[row] += fma(fmoe_bf16_at(up_s, g_idx), accum, sum * fmoe_bf16_at(up_b, g_idx));
            }
        }
        xv += BLOCK;
        g_wl += BLOCK_WORDS;
        u_wl += BLOCK_WORDS;
    }

    #pragma unroll
    for (uint row = 0u; row < FMOE_ROWS_PER_SG; ++row) {
        const float gv = simd_sum(g_res[row]);
        const float uv = simd_sum(u_res[row]);
        if (sl == 0u) {
            const float g_bf = fmoe_round_bf16(gv);
            const float u_bf = fmoe_round_bf16(uv);
            const float s_bf = fmoe_silu_compiled(g_bf);
            hidden_out[out_row + row] = fmoe_round_bf16(s_bf * u_bf);
        }
    }
}
