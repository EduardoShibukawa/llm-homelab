
inline float frspec_round_bf16(float v) {
    return float(bfloat(v));
}

inline float frspec_round_bf16_barrier(float v) {
    const uint bits = as_type<uint>(v);
    const uint lsb = (bits >> 16) & 1u;
    return as_type<float>(((bits + 0x7FFFu + lsb) >> 16) << 16);
}

inline float frspec_bf16_at(device const uint32_t* packed, size_t index) {
    const uint word = packed[index >> 1];
    return (index & 1u) != 0u ? as_type<float>(word & 0xFFFF0000u)
                              : as_type<float>(word << 16u);
}

kernel void k_frspec_lm_head_argmax_q8(
    device const float*    x         [[buffer(0)]],
    device const uint32_t* w         [[buffer(1)]],
    device const uint32_t* scales    [[buffer(2)]],
    device const uint32_t* biases    [[buffer(3)]],
    device const uint32_t* row_ids   [[buffer(4)]],
    device float*          cand_vals   [[buffer(5)]],
    device uint32_t*       cand_ids    [[buffer(6)]],
    device float*          row_logits  [[buffer(7)]],
    constant uint32_t&     in_vec_size [[buffer(8)]],
    constant uint32_t&     short_vocab [[buffer(9)]],
    constant uint32_t&     group_size  [[buffer(10)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint sl   [[thread_index_in_simdgroup]]) {
    constexpr uint VPT = 8u;
    constexpr uint BLOCK = VPT * 32u;       // 256
    constexpr uint ROWS_PER_SG = 4u;
    constexpr uint ROWS_PER_TG = 8u;

    const uint short_base = tid.x * ROWS_PER_TG + sg * ROWS_PER_SG;
    const uint words_per_row = in_vec_size / 4u;
    const uint groups_per_row = in_vec_size / group_size;
    const uint scale_step = group_size / VPT;
    const uint lane_group = sl / scale_step;

    uint rids[ROWS_PER_SG];
    bool valid[ROWS_PER_SG];
    float acc[ROWS_PER_SG];
    #pragma unroll
    for (uint r = 0u; r < ROWS_PER_SG; ++r) {
        const uint si = short_base + r;
        valid[r] = (si < short_vocab);
        rids[r] = valid[r] ? row_ids[si] : 0u;
        acc[r] = 0.0f;
    }

    const size_t w_lane = size_t(sl) * 2u;
    for (uint k = 0u; k < in_vec_size; k += BLOCK) {
        device const float4* xv4 = reinterpret_cast<device const float4*>(x + k + sl * VPT);
        const float4 f0 = xv4[0];
        const float4 f1 = xv4[1];
        const float x0 = frspec_round_bf16(f0.x);
        const float x1 = frspec_round_bf16(f0.y);
        const float x2 = frspec_round_bf16(f0.z);
        const float x3 = frspec_round_bf16(f0.w);
        const float x4 = frspec_round_bf16(f1.x);
        const float x5 = frspec_round_bf16(f1.y);
        const float x6 = frspec_round_bf16(f1.z);
        const float x7 = frspec_round_bf16(f1.w);
        const float x_sum = (((x0 + x1) + x2) + x3) + (((x4 + x5) + x6) + x7);
        const size_t k_words = size_t(k / 4u) + w_lane;
        const size_t k_groups = size_t(k / group_size) + lane_group;

        #pragma unroll
        for (uint r = 0u; r < ROWS_PER_SG; ++r) {
            if (valid[r]) {
                const size_t row = size_t(rids[r]);
                const uint2 wp = *reinterpret_cast<const device uint2*>(
                    w + row * words_per_row + k_words);
                const size_t sb_idx = row * groups_per_row + k_groups;
                const float sc = frspec_bf16_at(scales, sb_idx);
                const float bi = frspec_bf16_at(biases, sb_idx);
                const uchar4 c0 = as_type<uchar4>(wp.x);
                const uchar4 c1 = as_type<uchar4>(wp.y);
                float dot = x0 * float(c0.x);
                dot = fma(x1, float(c0.y), dot);
                dot = fma(x2, float(c0.z), dot);
                dot = fma(x3, float(c0.w), dot);
                dot = fma(x4, float(c1.x), dot);
                dot = fma(x5, float(c1.y), dot);
                dot = fma(x6, float(c1.z), dot);
                dot = fma(x7, float(c1.w), dot);
                acc[r] += fma(sc, dot, x_sum * bi);
            }
        }
    }

    threadgroup float sg_best_val[2];
    threadgroup uint  sg_best_id[2];

    float my_best_v = -INFINITY;
    uint  my_best_id = 0xFFFFFFFFu;
    #pragma unroll
    for (uint r = 0u; r < ROWS_PER_SG; ++r) {
        const float total = simd_sum(acc[r]);
        if (sl == 0u && valid[r]) {
            const float val = frspec_round_bf16_barrier(total);
            const uint id = rids[r];
            row_logits[short_base + r] = val;
            if (val > my_best_v || (val == my_best_v && id < my_best_id)) {
                my_best_v = val;
                my_best_id = id;
            }
        }
    }
    if (sl == 0u) {
        sg_best_val[sg] = my_best_v;
        sg_best_id[sg] = my_best_id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && sl == 0u) {
        float bv = sg_best_val[0];
        uint  bi_id = sg_best_id[0];
        if (sg_best_val[1] > bv || (sg_best_val[1] == bv && sg_best_id[1] < bi_id)) {
            bv = sg_best_val[1];
            bi_id = sg_best_id[1];
        }
        cand_vals[tid.x] = bv;
        cand_ids[tid.x] = bi_id;
    }
}

kernel void k_frspec_argmax_final(
    device const float*    cand_vals [[buffer(0)]],
    device const uint32_t* cand_ids  [[buffer(1)]],
    device uint32_t*       out_token  [[buffer(2)]],
    device float*          out_max    [[buffer(3)]],
    constant uint32_t&     num_blocks [[buffer(4)]],
    uint lid [[thread_index_in_threadgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint sl  [[thread_index_in_simdgroup]]) {
    float bv = -INFINITY;
    uint  bid = 0xFFFFFFFFu;
    for (uint i = lid; i < num_blocks; i += 256u) {
        const float v = cand_vals[i];
        const uint  id = cand_ids[i];
        if (v > bv || (v == bv && id < bid)) {
            bv = v;
            bid = id;
        }
    }
    #pragma unroll
    for (uint off = 16u; off > 0u; off >>= 1u) {
        const float ov = simd_shuffle_down(bv, off);
        const uint  oid = simd_shuffle_down(bid, off);
        if (ov > bv || (ov == bv && oid < bid)) {
            bv = ov;
            bid = oid;
        }
    }
    threadgroup float sg_v[8];
    threadgroup uint  sg_id[8];
    if (sl == 0u) {
        sg_v[sg] = bv;
        sg_id[sg] = bid;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
        float fv = sg_v[0];
        uint  fid = sg_id[0];
        for (uint i = 1u; i < 8u; ++i) {
            if (sg_v[i] > fv || (sg_v[i] == fv && sg_id[i] < fid)) {
                fv = sg_v[i];
                fid = sg_id[i];
            }
        }
        out_token[0] = fid;
        out_max[0] = fv;
    }
}
