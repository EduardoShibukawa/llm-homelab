// V5b — GDN delta-rule recurrence, per-row checkpoints and output gate.
// Owner: V5b. Concatenated after k_gdn_pre.metal by blk_gdn::kernel_source;
// its GDN constants and gdn_* BF16 helpers are deliberately reused.
//
// CPU oracle: model::gdn::emu_stages::{recurrence,sigmoid_gate}. The recurrent
// state is always f32 [32,128,128]. One simdgroup owns one (value head,dv)
// row for the whole call and loops over time. Execution stays sequential in
// time and needs no global barrier. Each lane owns four contiguous dk.

#pragma clang fp contract(off)
#pragma clang fp reassociate(off)

constant constexpr uint GDN_REC_CONV_STATE_LEN = (GDN_CONV_KERNEL - 1u) * GDN_CONV_DIM;

// Double-single arithmetic (~48 significand bits) for the few scalar gates.
// Explicit FMA is used only for the exact product residual; the file-wide
// no-contract pragma keeps every other operation discrete.
struct GdnDf { float hi; float lo; };

inline GdnDf gdn_df_two_sum(float a, float b) {
    const float s = a + b;
    const float bb = s - a;
    const float err = (a - (s - bb)) + (b - bb);
    return {s, err};
}

inline GdnDf gdn_df_normalize(float hi, float lo) {
    const GdnDf sum = gdn_df_two_sum(hi, lo);
    return {sum.hi + sum.lo, sum.hi - (sum.hi + sum.lo) + sum.lo};
}

inline GdnDf gdn_df_add(GdnDf a, GdnDf b) {
    const GdnDf sum = gdn_df_two_sum(a.hi, b.hi);
    return gdn_df_normalize(sum.hi, sum.lo + a.lo + b.lo);
}

inline GdnDf gdn_df_neg(GdnDf a) {
    return {-a.hi, -a.lo};
}

inline GdnDf gdn_df_mul(GdnDf a, GdnDf b) {
    const float hi = a.hi * b.hi;
    const float residual = fma(a.hi, b.hi, -hi)
        + a.hi * b.lo + a.lo * b.hi + a.lo * b.lo;
    return gdn_df_normalize(hi, residual);
}

inline GdnDf gdn_df_mul_float(GdnDf a, float b) {
    return gdn_df_mul(a, {b, 0.0f});
}

/// exp(x) evaluated in double-single precision and rounded once to f32.
/// The gate arguments are ordinary finite floats; the power-of-two scale also
/// covers gradual underflow through Metal's exp2 of an integral exponent.
inline float gdn_exp_df(float x) {
    const float nf = round(x * 1.4426950216293335f);
    const GdnDf ln2 = {0.6931471824645996f, -1.9046542121259336e-9f};
    const GdnDf reduced = gdn_df_add({x, 0.0f}, gdn_df_neg(gdn_df_mul_float(ln2, nf)));
    GdnDf sum = {1.0f, 0.0f};
    GdnDf term = {1.0f, 0.0f};
    #pragma unroll
    for (uint i = 1u; i <= 14u; ++i) {
        term = gdn_df_mul_float(gdn_df_mul(term, reduced), 1.0f / (float)i);
        sum = gdn_df_add(sum, term);
    }
    if (nf < -126.0f) {
        // Subnormal f32 values are integer multiples of 2^-149. Compute in
        // that unit, round to nearest-even, and construct the bits directly;
        // this avoids Metal flushing a subnormal multiplication to zero.
        const GdnDf units_df = gdn_df_mul_float(sum, exp2(nf + 149.0f));
        const float units = units_df.hi + units_df.lo;
        return as_type<float>((uint)rint(units));
    }
    return gdn_df_mul_float(sum, exp2(nf)).hi;
}

/// Split q/k/v and normalize q/k with the correctly rounded precise rsqrt.
/// The reduction layout is identical to V5a (32 lanes, four contiguous values,
/// simd_sum), and each key-head group copies its two associated value heads.
kernel void k_gdn_l2norm_precise(
    device const float* x     [[buffer(0)]],
    device float*       q_l2  [[buffer(1)]],
    device float*       q     [[buffer(2)]],
    device float*       k     [[buffer(3)]],
    device float*       v     [[buffer(4)]],
    constant float&     q_scale [[buffer(5)]],
    constant float&     eps   [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row = tgid / GDN_KEY_HEADS;
    const uint head = tgid % GDN_KEY_HEADS;
    const uint q_base = row * GDN_CONV_DIM + head * GDN_HEAD_DIM;
    const uint k_base = row * GDN_CONV_DIM + GDN_KEY_DIM + head * GDN_HEAD_DIM;
    const uint start = lane * 4u;
    float q_acc = 0.0f;
    float k_acc = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const float q_value = x[q_base + start + i];
        const float k_value = x[k_base + start + i];
        q_acc += q_value * q_value;
        k_acc += k_value * k_value;
    }
    const float q_inverse = precise::rsqrt(simd_sum(q_acc) + eps);
    const float k_inverse = precise::rsqrt(simd_sum(k_acc) + eps);
    const uint out_base = row * GDN_KEY_DIM + head * GDN_HEAD_DIM + start;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const float q_normalized = gdn_round_bf16(x[q_base + start + i] * q_inverse);
        q_l2[out_base + i] = q_normalized;
        q[out_base + i] = gdn_round_bf16(q_scale * q_normalized);
        k[out_base + i] = gdn_round_bf16(x[k_base + start + i] * k_inverse);
    }

    // GDN has two value heads per key head. v is an unmodified BF16 slice.
    #pragma unroll
    for (uint pair = 0u; pair < 2u; ++pair) {
        const uint value_head = 2u * head + pair;
        const uint value_base = row * GDN_VALUE_DIM + value_head * GDN_HEAD_DIM + start;
        const uint input_base = row * GDN_CONV_DIM + 2u * GDN_KEY_DIM
            + value_head * GDN_HEAD_DIM + start;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            v[value_base + i] = x[input_base + i];
        }
    }
}

/// Recompute compute_g with the precise f32 transcendental used by the CPU
/// oracle. V5a's BF16 materializations (a+dt_bias and softplus) are reused;
/// this only removes f32 exp drift before the long recurrent chain.
kernel void k_gdn_compute_g_precise(
    device const float*    softplus [[buffer(0)]],
    device const uint32_t* a_log    [[buffer(1)]],
    device float*          g        [[buffer(2)]],
    constant uint&         n        [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= n) return;
    const uint head = tid % GDN_VALUE_HEADS;
    const float log_decay = gdn_bf16_element(a_log, head);
    const float sp = softplus[tid];
    g[tid] = gdn_exp_df((-gdn_exp_df(log_decay)) * sp);
}

/// Optional checkpoint layout, in f32 elements, per input row:
///   [conv: 3*8192 | recurrent: 32*128*128].
/// This kernel writes the recurrent part after each row. The convolution part
/// is emitted by k_gdn_conv_checkpoints before the V5a conv updates its state.
kernel void k_gdn_recurrence(
    device const float* q       [[buffer(0)]],
    device const float* k       [[buffer(1)]],
    device const float* v       [[buffer(2)]],
    device const float* g       [[buffer(3)]],
    device const float* beta    [[buffer(4)]],
    device float*       state   [[buffer(5)]],
    device float*       y       [[buffer(6)]],
    device float*       ckpt    [[buffer(7)]],
    constant uint&      rows    [[buffer(8)]],
    constant uint&      ckpt_stride [[buffer(9)]],
    constant uint&      has_ckpt [[buffer(10)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint head = tgid / GDN_HEAD_DIM;
    const uint dv = tgid % GDN_HEAD_DIM;
    const uint qk_head = head / 2u;
    const uint start = lane * 4u;
    const uint state_base = (head * GDN_HEAD_DIM + dv) * GDN_HEAD_DIM + start;

    for (uint row = 0u; row < rows; ++row) {
        const uint qk_base = row * GDN_KEY_DIM + qk_head * GDN_HEAD_DIM + start;
        const float decay = g[row * GDN_VALUE_HEADS + head];
        const float b = beta[row * GDN_VALUE_HEADS + head];

        // S *= g, then kv = S.k. Four contiguous values per lane, explicit
        // FMA in the same order as emu_stages::recurrence, then simd_sum xor.
        float kv = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint index = state_base + i;
            const float decayed = state[index] * decay;
            state[index] = decayed;
            kv = fma(decayed, k[qk_base + i], kv);
        }
        const float kv_sum = simd_sum(kv);
        const uint value_index = row * GDN_VALUE_DIM + head * GDN_HEAD_DIM + dv;
        const float delta = (v[value_index] - kv_sum) * b;

        // S += delta ⊗ k, then y = S.q. The state update and output product
        // are separate explicit FMAs, exactly as in the approved CPU oracle.
        float out = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint index = state_base + i;
            const float updated = fma(k[qk_base + i], delta, state[index]);
            state[index] = updated;
            out = fma(updated, q[qk_base + i], out);
        }
        y[value_index] = gdn_round_bf16(simd_sum(out));

        if (has_ckpt != 0u) {
            const uint destination = row * ckpt_stride + GDN_REC_CONV_STATE_LEN + state_base;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                ckpt[destination + i] = state[state_base + i];
            }
        }
    }
}

/// Reconstruct the convolution tail after every prefix row without mutating
/// the live state. Dispatch before k_gdn_conv1d. For prefix length row+1, the
/// tail is the final three rows of concat(initial_conv, qkv[0..=row]).
kernel void k_gdn_conv_checkpoints(
    device const float* qkv          [[buffer(0)]],
    device const float* initial_conv [[buffer(1)]],
    device float*       ckpt         [[buffer(2)]],
    constant uint&      rows         [[buffer(3)]],
    constant uint&      ckpt_stride  [[buffer(4)]],
    uint channel [[thread_position_in_grid]])
{
    if (channel >= GDN_CONV_DIM) return;
    for (uint row = 0u; row < rows; ++row) {
        #pragma unroll
        for (uint target = 0u; target < GDN_CONV_KERNEL - 1u; ++target) {
            const uint source = row + 1u + target;
            const float value = source < GDN_CONV_KERNEL - 1u
                ? initial_conv[source * GDN_CONV_DIM + channel]
                : qkv[(source - (GDN_CONV_KERNEL - 1u)) * GDN_CONV_DIM + channel];
            ckpt[row * ckpt_stride + target * GDN_CONV_DIM + channel] = value;
        }
    }
}

/// `(sigmoid(z.astype(f32)) * normed.astype(f32)).astype(bf16)`.
/// Unlike the scalar beta gate, this sigmoid is the eager f32 path: no BF16
/// rounding of exp/denominator/reciprocal; only the final product is rounded.
kernel void k_gdn_sigmoid_gate(
    device const float* normed [[buffer(0)]],
    device const float* z      [[buffer(1)]],
    device float*       out    [[buffer(2)]],
    constant uint&      n      [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= n) return;
    const float gate = z[tid];
    const float reciprocal = 1.0f / (1.0f + precise::exp(abs(gate)));
    const float sigmoid = gate < 0.0f ? reciprocal : 1.0f - reciprocal;
    out[tid] = gdn_round_bf16(sigmoid * normed[tid]);
}
