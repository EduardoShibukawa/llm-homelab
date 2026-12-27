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

