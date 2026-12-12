// V5a — GDN causal conv1d, split + L2 norm and scalar gates.
// Owner: V5a. The recurrent scan intentionally lives in k_gdn_rec.metal (V5b).
//
// CPU oracle: model::gdn::emu_stages::{conv1d,split_l2norm,gates}.
// Every activation buffer stores f32 values; tensors that are BF16 in MLX are
// rounded explicitly and therefore have zero low 16 bits. Pack weights remain
// no-copy BF16 and are read through their packed u32 representation.

#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)

constant constexpr uint GDN_KEY_HEADS = 16;
constant constexpr uint GDN_VALUE_HEADS = 32;
constant constexpr uint GDN_HEAD_DIM = 128;
constant constexpr uint GDN_KEY_DIM = GDN_KEY_HEADS * GDN_HEAD_DIM;
constant constexpr uint GDN_VALUE_DIM = GDN_VALUE_HEADS * GDN_HEAD_DIM;
constant constexpr uint GDN_CONV_DIM = 2 * GDN_KEY_DIM + GDN_VALUE_DIM;
constant constexpr uint GDN_CONV_KERNEL = 4;
constant constexpr uint GDN_PRE_ELEM_THREADS = 256;

inline float gdn_bf16_element(device const uint32_t* packed, uint index) {
    const uint word = packed[index >> 1];
    return (index & 1u) != 0u ? as_type<float>(word & 0xFFFF0000u)
                              : as_type<float>(word << 16);
}

inline float gdn_round_bf16(float value) {
    if (isnan(value)) return value;
    const uint bits = as_type<uint>(value);
    const uint lsb = (bits >> 16) & 1u;
    const uint rounded = (bits + (0x7FFFu + lsb)) & 0xFFFF0000u;
    return as_type<float>(rounded);
}

// MSL has no log1p entry point. For small x, avoid the catastrophic
// cancellation of log(1+x) (and of x/((1+x)-1)) with a short Taylor series.
// At x<1/16 the next term is below 3.1e-5 relative, far inside BF16 precision;
// the extra terms still matter at exact BF16 rounding ties. Elsewhere 1+x is
// accurate and the hardware log is sufficient for the f32 gate computation.
inline float gdn_log1p(float x) {
    if (x < 0.0625f) {
        const float x2 = x * x;
        const float series = 1.0f - 0.5f * x + x2 * (1.0f / 3.0f)
            - 0.25f * x2 * x;
        return x * series;
    }
    return log(1.0f + x);
}

inline float gdn_sigmoid_bf16(float value) {
    const float exponential = gdn_round_bf16(exp(abs(value)));
    const float denominator = gdn_round_bf16(1.0f + exponential);
    const float reciprocal = gdn_round_bf16(1.0f / denominator);
    if (value < 0.0f) return reciprocal;
    return gdn_round_bf16(1.0f - reciprocal);
}

/// Depthwise causal convolution over one to four rows.
///
/// One thread owns one channel for the whole call. It first emits every row,
/// accumulating taps 0,1,2,3 in order, then shifts the pre-convolution tail.
/// Keeping both phases in the same thread avoids races between state reads and
/// writes and preserves the exact four-tap order of emu_stages::conv1d.
kernel void k_gdn_conv1d(
    device const float*    qkv    [[buffer(0)]],
    device const uint32_t* weight [[buffer(1)]],
    device float*          state  [[buffer(2)]],
    device float*          out    [[buffer(3)]],
    constant uint&         rows   [[buffer(4)]],
    uint channel [[thread_position_in_grid]])
{
    if (channel >= GDN_CONV_DIM) return;

    for (uint row = 0u; row < rows; ++row) {
        float acc = 0.0f;
        #pragma unroll
        for (uint tap = 0u; tap < GDN_CONV_KERNEL; ++tap) {
            const uint source = row + tap;
            const float input = source < GDN_CONV_KERNEL - 1u
                ? state[source * GDN_CONV_DIM + channel]
                : qkv[(source - (GDN_CONV_KERNEL - 1u)) * GDN_CONV_DIM + channel];
            const float w = gdn_bf16_element(weight, channel * GDN_CONV_KERNEL + tap);
            acc += input * w;
        }
        out[row * GDN_CONV_DIM + channel] = gdn_round_bf16(acc);
    }

    // Final three rows of concat(old_state, qkv), before SiLU.
    #pragma unroll
    for (uint target = 0u; target < GDN_CONV_KERNEL - 1u; ++target) {
        const uint source = rows + target;
        state[target * GDN_CONV_DIM + channel] = source < GDN_CONV_KERNEL - 1u
            ? state[source * GDN_CONV_DIM + channel]
            : qkv[(source - (GDN_CONV_KERNEL - 1u)) * GDN_CONV_DIM + channel];
    }
}

/// Split the SiLU convolution output into q/k/v and apply the reference L2 norm.
///
/// One simdgroup handles one (row, key head): four contiguous values per lane,
/// sequential f32 sums, then the same simd_sum xor butterfly as the CPU oracle.
/// Each key-head group also copies its two associated value heads, so this one
/// dispatch writes the complete v output without a second kernel.
kernel void k_gdn_split_l2norm(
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
    const uint qk_base = row * GDN_CONV_DIM + head * GDN_HEAD_DIM;
    const uint k_base = row * GDN_CONV_DIM + GDN_KEY_DIM + head * GDN_HEAD_DIM;
    const uint start = lane * 4u;

    float q_acc = 0.0f;
    float k_acc = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const float q_value = x[qk_base + start + i];
        const float k_value = x[k_base + start + i];
        q_acc += q_value * q_value;
        k_acc += k_value * k_value;
    }
    const float q_inverse = 1.0f / sqrt(simd_sum(q_acc) + eps);
    const float k_inverse = 1.0f / sqrt(simd_sum(k_acc) + eps);

    const uint out_base = row * GDN_KEY_DIM + head * GDN_HEAD_DIM + start;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const float q_value = x[qk_base + start + i];
        const float k_value = x[k_base + start + i];
        const float q_normalized = gdn_round_bf16(q_value * q_inverse);
        q_l2[out_base + i] = q_normalized;
        q[out_base + i] = gdn_round_bf16(q_scale * q_normalized);
        k[out_base + i] = gdn_round_bf16(k_value * k_inverse);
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

/// Scalar gates of gated_delta_update.
///
/// a_plus and softplus materialize BF16 at every eager MLX boundary. compute_g
/// itself is f32: exp(A_log), its product with softplus and the outer exp are
/// deliberately not rounded to BF16. beta follows the eager BF16 sigmoid.
kernel void k_gdn_gates(
    device const float*    a       [[buffer(0)]],
    device const float*    b       [[buffer(1)]],
    device const uint32_t* a_log   [[buffer(2)]],
    device const uint32_t* dt_bias [[buffer(3)]],
    device float*          g       [[buffer(4)]],
    device float*          beta    [[buffer(5)]],
    device float*          a_plus  [[buffer(6)]],
    device float*          softplus [[buffer(7)]],
    constant uint&         n       [[buffer(8)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= n) return;
    const uint head = tid % GDN_VALUE_HEADS;

    const float sum = gdn_round_bf16(a[tid] + gdn_bf16_element(dt_bias, head));
    const float maxval = max(sum, 0.0f);
    const float minval = min(sum, 0.0f);
    const float exponential = gdn_round_bf16(exp(minval - maxval));
    const float logarithm = gdn_round_bf16(gdn_log1p(exponential));
    const float sp = gdn_round_bf16(maxval + logarithm);

    const float log_decay = gdn_bf16_element(a_log, head);
    g[tid] = exp((-exp(log_decay)) * sp);
    beta[tid] = gdn_sigmoid_bf16(b[tid]);
    a_plus[tid] = sum;
    softplus[tid] = sp;
}
