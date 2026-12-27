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

