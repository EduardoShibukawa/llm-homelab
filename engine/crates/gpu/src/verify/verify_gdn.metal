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

