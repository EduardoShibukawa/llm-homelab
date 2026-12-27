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

// Match V1 `k_qmv.metal` and V11b `fused_moe_shared.metal` strict explicit-FMA mode.
#pragma METAL fp contract(off)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)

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
                accum = fma(x0, float(word & 0xFFu), accum);
                accum = fma(x1, float((word >> 8u) & 0xFFu), accum);
                accum = fma(x2, float((word >> 16u) & 0xFFu), accum);
                accum = fma(x3, float((word >> 24u) & 0xFFu), accum);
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
                        accum = fma(x_thread[v][i], float(q), accum);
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
                        accum = fma(x_thread[v][i], float(q), accum);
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
