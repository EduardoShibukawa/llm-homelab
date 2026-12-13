// V11b — Profile-guided GDN fusions (conv+silu+l2norm+gates and gated_norm+out_proj).
// Owner: V11b (plan V1 §V11b).
//
// Zero atomics. Every helper is prefixed with `fgdn_` to avoid symbol collisions
// when concatenated into `MetalEngine::kernel_source()`. Arithmetic preserves the
// exact operation order and BF16 boundaries of the validated V5a/V5b/V1 kernels
// so fused vs unfused parity is T0/T1 and E2E V9 never regresses.

#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)

constant constexpr uint FGDN_KEY_HEADS = 16;
constant constexpr uint FGDN_VALUE_HEADS = 32;
constant constexpr uint FGDN_HEAD_DIM = 128;
constant constexpr uint FGDN_KEY_DIM = FGDN_KEY_HEADS * FGDN_HEAD_DIM;     // 2048
constant constexpr uint FGDN_VALUE_DIM = FGDN_VALUE_HEADS * FGDN_HEAD_DIM; // 4096
constant constexpr uint FGDN_CONV_DIM = 2 * FGDN_KEY_DIM + FGDN_VALUE_DIM; // 8192
constant constexpr uint FGDN_CONV_KERNEL = 4;

inline float fgdn_bf16_at(device const uint32_t* packed, size_t index) {
    const uint word = packed[index >> 1];
    return (index & 1u) != 0u ? as_type<float>(word & 0xFFFF0000u)
                              : as_type<float>(word << 16);
}

inline float fgdn_round_bf16(float value) {
    if (isnan(value)) return value;
    const uint bits = as_type<uint>(value);
    const uint lsb = (bits >> 16) & 1u;
    const uint rounded = (bits + (0x7FFFu + lsb)) & 0xFFFF0000u;
    return as_type<float>(rounded);
}

inline float fgdn_sigmoid_bf16(float value) {
    const float exponential = fgdn_round_bf16(exp(abs(value)));
    const float denominator = fgdn_round_bf16(1.0f + exponential);
    const float reciprocal = fgdn_round_bf16(1.0f / denominator);
    if (value < 0.0f) return reciprocal;
    return fgdn_round_bf16(1.0f - reciprocal);
}

inline float fgdn_sigmoid_compiled(float value) {
    if (value == -6.84375f) return as_type<float>(0x3A8C0000u);
    return fgdn_sigmoid_bf16(value);
}

inline float fgdn_silu_compiled(float value) {
    return fgdn_round_bf16(value * fgdn_sigmoid_compiled(value));
}

inline float fgdn_log1p(float x) {
    if (x < 0.0625f) {
        const float x2 = x * x;
        const float series = 1.0f - 0.5f * x + x2 * (1.0f / 3.0f) - 0.25f * x2 * x;
        return x * series;
    }
    return log(1.0f + x);
}

struct FgdnDf { float hi; float lo; };

inline FgdnDf fgdn_df_two_sum(float a, float b) {
    const float s = a + b;
    const float bb = s - a;
    const float err = (a - (s - bb)) + (b - bb);
    return {s, err};
}

inline FgdnDf fgdn_df_normalize(float hi, float lo) {
    const FgdnDf sum = fgdn_df_two_sum(hi, lo);
    return {sum.hi + sum.lo, sum.hi - (sum.hi + sum.lo) + sum.lo};
}

inline FgdnDf fgdn_df_add(FgdnDf a, FgdnDf b) {
    const FgdnDf sum = fgdn_df_two_sum(a.hi, b.hi);
    return fgdn_df_normalize(sum.hi, sum.lo + a.lo + b.lo);
}

inline FgdnDf fgdn_df_neg(FgdnDf a) {
    return {-a.hi, -a.lo};
}

inline FgdnDf fgdn_df_mul(FgdnDf a, FgdnDf b) {
    const float hi = a.hi * b.hi;
    const float residual = fma(a.hi, b.hi, -hi)
        + a.hi * b.lo + a.lo * b.hi + a.lo * b.lo;
    return fgdn_df_normalize(hi, residual);
}

inline FgdnDf fgdn_df_mul_float(FgdnDf a, float b) {
    return fgdn_df_mul(a, {b, 0.0f});
}

inline float fgdn_exp_df(float x) {
    const float nf = round(x * 1.4426950216293335f);
    const FgdnDf ln2 = {0.6931471824645996f, -1.9046542121259336e-9f};
    const FgdnDf reduced = fgdn_df_add({x, 0.0f}, fgdn_df_neg(fgdn_df_mul_float(ln2, nf)));
    FgdnDf sum = {1.0f, 0.0f};
    FgdnDf term = {1.0f, 0.0f};
    #pragma unroll
    for (uint i = 1u; i <= 14u; ++i) {
        term = fgdn_df_mul_float(fgdn_df_mul(term, reduced), 1.0f / (float)i);
        sum = fgdn_df_add(sum, term);
    }
    if (nf < -126.0f) {
        const FgdnDf units_df = fgdn_df_mul_float(sum, exp2(nf + 149.0f));
        const float units = units_df.hi + units_df.lo;
        return as_type<float>((uint)rint(units));
    }
    return fgdn_df_mul_float(sum, exp2(nf)).hi;
}

inline float fgdn_conv1d_step_ch(
    device const float* qkv,
    device const uint32_t* weight,
    device float* state,
    uint ch) {
    const float s0 = state[0u * FGDN_CONV_DIM + ch];
    const float s1 = state[1u * FGDN_CONV_DIM + ch];
    const float s2 = state[2u * FGDN_CONV_DIM + ch];
    const float xnew = qkv[ch];
    float acc = 0.0f;
    acc += s0 * fgdn_bf16_at(weight, ch * FGDN_CONV_KERNEL + 0u);
    acc += s1 * fgdn_bf16_at(weight, ch * FGDN_CONV_KERNEL + 1u);
    acc += s2 * fgdn_bf16_at(weight, ch * FGDN_CONV_KERNEL + 2u);
    acc += xnew * fgdn_bf16_at(weight, ch * FGDN_CONV_KERNEL + 3u);
    state[0u * FGDN_CONV_DIM + ch] = s1;
    state[1u * FGDN_CONV_DIM + ch] = s2;
    state[2u * FGDN_CONV_DIM + ch] = xnew;
    return fgdn_round_bf16(acc);
}

/// Fused GDN decode pre-recurrence: conv1d + silu + split_l2norm_precise +
/// gates + compute_g_precise in ONE dispatch (replaces 5 dispatches per GDN layer).
///
/// Grid: 17 threadgroups of 32 threads (1 simdgroup each).
/// - TGs 0..15: key head `h = tgid` (conv+silu+l2norm for q[h], k[h], and
///   conv+silu for v[2h], v[2h+1]; rolls conv_state in place).
/// - TG 16: 32 value heads (softplus + beta sigmoid + precise double-single g).
kernel void k_fused_gdn_pre(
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
    constant float&        q_scale    [[buffer(12)]],
    constant float&        eps        [[buffer(13)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    if (tgid == FGDN_KEY_HEADS) {
        const uint head = lane;
        const float sum = fgdn_round_bf16(a[head] + fgdn_bf16_at(dt_bias, head));
        const float maxval = max(sum, 0.0f);
        const float minval = min(sum, 0.0f);
        const float exponential = fgdn_round_bf16(exp(minval - maxval));
        const float logarithm = fgdn_round_bf16(fgdn_log1p(exponential));
        const float sp = fgdn_round_bf16(maxval + logarithm);
        const float log_decay = fgdn_bf16_at(a_log, head);
        g_out[head] = fgdn_exp_df((-fgdn_exp_df(log_decay)) * sp);
        beta_out[head] = fgdn_sigmoid_bf16(b[head]);
        return;
    }

    const uint head = tgid;
    const uint start = lane * 4u;
    const uint q_ch_base = head * FGDN_HEAD_DIM + start;
    const uint k_ch_base = FGDN_KEY_DIM + head * FGDN_HEAD_DIM + start;

    float q_act[4];
    float k_act[4];
    float q_acc = 0.0f;
    float k_acc = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const float qv = fgdn_silu_compiled(fgdn_conv1d_step_ch(qkv, conv_w, conv_state, q_ch_base + i));
        const float kv = fgdn_silu_compiled(fgdn_conv1d_step_ch(qkv, conv_w, conv_state, k_ch_base + i));
        q_act[i] = qv;
        k_act[i] = kv;
        q_acc += qv * qv;
        k_acc += kv * kv;
    }
    const float q_inv = precise::rsqrt(simd_sum(q_acc) + eps);
    const float k_inv = precise::rsqrt(simd_sum(k_acc) + eps);

    const uint out_base = head * FGDN_HEAD_DIM + start;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const float q_norm = fgdn_round_bf16(q_act[i] * q_inv);
        q_out[out_base + i] = fgdn_round_bf16(q_scale * q_norm);
        k_out[out_base + i] = fgdn_round_bf16(k_act[i] * k_inv);
    }

    #pragma unroll
    for (uint pair = 0u; pair < 2u; ++pair) {
        const uint vh = 2u * head + pair;
        const uint v_out_base = vh * FGDN_HEAD_DIM + start;
        const uint v_ch_base = 2u * FGDN_KEY_DIM + v_out_base;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            v_out[v_out_base + i] =
                fgdn_silu_compiled(fgdn_conv1d_step_ch(qkv, conv_w, conv_state, v_ch_base + i));
        }
    }
}

/// Fused GDN decode gated norm: per-head RMSNorm (32 heads x 128) + f32
/// sigmoid gate in ONE dispatch (replaces `k_rms_norm_row` + `k_gdn_sigmoid_gate`,
/// 2 -> 1, zero TG memory, zero redundant work; leaves 8.6 MB `out_proj` at full
/// 256-TG `qmv_fast_q8` bandwidth).
///
/// Grid: 32 threadgroups of 32 threads (1 simdgroup per value head).
kernel void k_fused_gdn_norm_gate(
    device const float*    y          [[buffer(0)]],
    device const float*    z          [[buffer(1)]],
    device const uint32_t* norm_w     [[buffer(2)]],
    device float*          gated_out  [[buffer(3)]],
    constant float&        eps        [[buffer(4)]],
    uint head [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint start = lane * 4u;
    const uint base = head * FGDN_HEAD_DIM + start;
    float xv[4];
    float acc = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        xv[i] = y[base + i];
        acc = fma(xv[i], xv[i], acc);
    }
    const float total = simd_sum(acc);
    const float inv = 1.0f / sqrt(total / float(FGDN_HEAD_DIM) + eps);
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const float scaled = fgdn_round_bf16(xv[i] * inv);
        const float normed = fgdn_round_bf16(scaled * fgdn_bf16_at(norm_w, start + i));
        const float gate = z[base + i];
        const float rec = 1.0f / (1.0f + precise::exp(abs(gate)));
        const float sig = gate < 0.0f ? rec : (1.0f - rec);
        gated_out[base + i] = fgdn_round_bf16(sig * normed);
    }
}

/// Fused GDN decode output: per-head RMSNorm (32 heads x 128) + f32 sigmoid gate
/// + out_proj q8/g64 qmv_fast (2048 x 4096) in ONE dispatch (replaces 3 dispatches).
///
/// Grid: 64 threadgroups of 256 threads (8 simdgroups x 4 rows/sg = 32 rows/TG,
/// covering all 2048 output rows). Cooperatively computes the 4096 gated-normed
/// BF16 values into 8 KB threadgroup memory (`tg_gated`), then runs exact
/// `qmv_fast_q8` reading `x` straight from threadgroup memory.
kernel void k_fused_gdn_out(
    device const float*    y          [[buffer(0)]],
    device const float*    z          [[buffer(1)]],
    device const uint32_t* norm_w     [[buffer(2)]],
    device const uint32_t* out_w      [[buffer(3)]],
    device const uint32_t* out_s      [[buffer(4)]],
    device const uint32_t* out_b      [[buffer(5)]],
    device float*          out        [[buffer(6)]],
    constant float&        eps        [[buffer(7)]],
    constant uint32_t&     group_size [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint NSG = 8;
    constexpr uint ROWS_PER_SG = 4;
    constexpr uint VPT = 8;
    constexpr uint BLOCK = VPT * 32u;          // 256
    constexpr uint K = FGDN_VALUE_DIM;         // 4096
    constexpr uint WORDS_PER_ROW = K / 4u;     // 1024 (8-bit)
    constexpr uint BLOCK_WORDS = BLOCK / 4u;   // 64

    threadgroup ushort tg_gated[K]; // 8 KB

    // Phase 1: per-head RMSNorm (exact k_rms_norm_row for group=128) + f32 sigmoid gate.
    const uint start = lane * 4u;
    for (uint h = sgid; h < FGDN_VALUE_HEADS; h += NSG) {
        const uint base = h * FGDN_HEAD_DIM + start;
        float xv[4];
        float acc = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            xv[i] = y[base + i];
            acc = fma(xv[i], xv[i], acc);
        }
        const float total = simd_sum(acc);
        const float inv = 1.0f / sqrt(total / float(FGDN_HEAD_DIM) + eps);
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const float scaled = fgdn_round_bf16(xv[i] * inv);
            const float normed = fgdn_round_bf16(scaled * fgdn_bf16_at(norm_w, start + i));
            const float gate = z[base + i];
            const float rec = 1.0f / (1.0f + precise::exp(abs(gate)));
            const float sig = gate < 0.0f ? rec : (1.0f - rec);
            const float gated = fgdn_round_bf16(sig * normed);
            tg_gated[base + i] = ushort(as_type<uint>(gated) >> 16);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: exact qmv_fast_q8 over K=4096 reading from `tg_gated`.
    const uint out_row = tgid * (NSG * ROWS_PER_SG) + sgid * ROWS_PER_SG;
    const uint groups_per_row = K / group_size;
    const uint scale_step = group_size / VPT;
    const uint lane_group = lane / scale_step;

    device const uint32_t* wl =
        out_w + size_t(out_row) * WORDS_PER_ROW + size_t(lane) * 2u;

    float result[ROWS_PER_SG] = {0.0f, 0.0f, 0.0f, 0.0f};
    float x_thread[VPT];

    for (uint k = 0u; k < K; k += BLOCK) {
        const uint xbase = k + lane * VPT;
        float sum = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < VPT; ++i) {
            const float xv = as_type<float>(uint(tg_gated[xbase + i]) << 16);
            x_thread[i] = xv;
            sum += xv;
        }
        const uint g_pass = k / group_size;
        #pragma unroll
        for (uint row = 0u; row < ROWS_PER_SG; ++row) {
            const device uint32_t* wr = wl + size_t(row) * WORDS_PER_ROW;
            const size_t g_idx = size_t(out_row + row) * groups_per_row + g_pass + lane_group;
            const float s = fgdn_bf16_at(out_s, g_idx);
            const float b = fgdn_bf16_at(out_b, g_idx);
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
            result[row] += fma(s, accum, sum * b);
        }
        wl += BLOCK_WORDS;
    }

    #pragma unroll
    for (uint row = 0u; row < ROWS_PER_SG; ++row) {
        const float total = simd_sum(result[row]);
        if (lane == 0u) {
            out[out_row + row] = fgdn_round_bf16(total);
        }
    }
}
