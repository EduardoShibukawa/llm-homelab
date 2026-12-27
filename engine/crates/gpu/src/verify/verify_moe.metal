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

