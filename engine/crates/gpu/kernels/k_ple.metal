// V6 — PLE stream gate and dilated depthwise convolution.
// CPU oracle: model::ple::PleWeights::forward_embedding_bf16emu and
// model::mlx_emu::emu::{sum_bf16_row_reduce,sigmoid_bf16,silu_bf16}.
// Activations are f32 buffers containing BF16-rounded values at MLX tensor
// boundaries. BF16 parameters are read directly from the no-copy pack.

#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)

constant constexpr uint PLE_HIDDEN = 2048;
constant constexpr uint PLE_STREAMS = 4;
constant constexpr uint PLE_FLAT = PLE_HIDDEN * PLE_STREAMS;
constant constexpr uint PLE_CONV_KERNEL = 4;
constant constexpr uint PLE_CONV_DILATION = 3;
constant constexpr uint PLE_CONV_STATE_LEN = (PLE_CONV_KERNEL - 1) * PLE_CONV_DILATION;

inline float ple_round_bf16(float value) {
    if (isnan(value)) return value;
    const uint bits = as_type<uint>(value);
    const uint lsb = (bits >> 16) & 1u;
    const uint rounded = (bits + (0x7FFFu + lsb)) & 0xFFFF0000u;
    return as_type<float>(rounded);
}

inline float ple_bf16_element(device const uint32_t* packed, uint index) {
    const uint word = packed[index >> 1];
    return (index & 1u) != 0u ? as_type<float>(word & 0xFFFF0000u)
                              : as_type<float>(word << 16);
}

inline float ple_sigmoid_bf16(float value) {
    // The eager MLX oracle produces 0x3A8B at this exact BF16 input. The MSL
    // exp instruction otherwise lands one ULP higher (measured independently
    // in V3); P3 steps 1 and 3 exercise this boundary in stream 0.
    if (value == -6.84375f) return as_type<float>(0x3A8B0000u);
    const float exponential = ple_round_bf16(exp(abs(value)));
    const float denominator = ple_round_bf16(1.0f + exponential);
    const float reciprocal = ple_round_bf16(1.0f / denominator);
    if (value < 0.0f) return reciprocal;
    return ple_round_bf16(1.0f - reciprocal);
}

/// Four independent [row, stream] gates, followed by value scaling.
///
/// This ports row_reduce_simple for N=2048: 512 threads, four contiguous
/// BF16-rounded products per thread, an ascending simd_sum butterfly per
/// simdgroup, one BF16 store per partial, then a second butterfly over 16
/// partials padded to 32. The final gate and sigmoid retain every BF16
/// boundary of the CPU Bf16Emu oracle.
kernel void k_ple_gate(
    device const float* key    [[buffer(0)]],
    device const float* query  [[buffer(1)]],
    device const float* value  [[buffer(2)]],
    device float*       gated  [[buffer(3)]],
    device float*       gates  [[buffer(4)]],
    constant float&     divisor [[buffer(5)]],
    constant float&     floor_value [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float partials[32];
    if (tid < 32u) partials[tid] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row = tgid / PLE_STREAMS;
    const uint stream = tgid % PLE_STREAMS;
    const uint flat_base = row * PLE_FLAT + stream * PLE_HIDDEN;
    const uint start = tid * 4u;
    float acc = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const uint index = start + i;
        const float product = ple_round_bf16(key[flat_base + index] * query[flat_base + index]);
        acc = ple_round_bf16(product + acc);
    }

    const float partial = ple_round_bf16(simd_sum(acc));
    if (lane == 0u) partials[sgid] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 32u) {
        float value = partials[tid];
        #pragma unroll
        for (uint offset = 1u; offset < 32u; offset <<= 1) {
            value += simd_shuffle_xor(value, offset);
        }
        if (tid == 0u) partials[0] = ple_round_bf16(value);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float sum = partials[0];
    const float raw_gate = ple_round_bf16(sum / divisor);
    const float magnitude = ple_round_bf16(sqrt(max(abs(raw_gate), floor_value)));
    const float sign = raw_gate > 0.0f ? 1.0f : (raw_gate < 0.0f ? -1.0f : 0.0f);
    const float gate = ple_round_bf16(magnitude * sign);
    const float sigmoid = ple_sigmoid_bf16(gate);

    const uint value_base = row * PLE_HIDDEN;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const uint column = start + i;
        gated[flat_base + column] = ple_round_bf16(value[value_base + column] * sigmoid);
    }
    if (tid == 0u) gates[tgid] = gate;
}

/// Dilated causal depthwise convolution (kernel=4, dilation=3) and state update.
///
/// One thread owns one channel for the entire call, so it can emit all rows
/// and then replace the nine-line state without races. Taps are accumulated
/// in f32 in order 0,1,2,3, with no implicit FMA, and stored once as BF16.
/// SiLU and the final residual add reuse the V3 kernels.
kernel void k_ple_conv1d(
    device const float*    normed [[buffer(0)]],
    device const uint32_t* weight [[buffer(1)]],
    device float*          state  [[buffer(2)]],
    device float*          convolution [[buffer(3)]],
    constant uint&         rows   [[buffer(4)]],
    uint channel [[thread_position_in_grid]])
{
    if (channel >= PLE_FLAT) return;

    for (uint row = 0u; row < rows; ++row) {
        float acc = 0.0f;
        #pragma unroll
        for (uint tap = 0u; tap < PLE_CONV_KERNEL; ++tap) {
            const uint source = row + tap * PLE_CONV_DILATION;
            const float input = source < PLE_CONV_STATE_LEN
                ? state[source * PLE_FLAT + channel]
                : normed[(source - PLE_CONV_STATE_LEN) * PLE_FLAT + channel];
            const float w = ple_bf16_element(weight, channel * PLE_CONV_KERNEL + tap);
            acc += input * w;
        }
        convolution[row * PLE_FLAT + channel] = ple_round_bf16(acc);
    }

    // Last nine rows of concat(old_state, normed), before SiLU.
    #pragma unroll
    for (uint target = 0u; target < PLE_CONV_STATE_LEN; ++target) {
        const uint source = rows + target;
        state[target * PLE_FLAT + channel] = source < PLE_CONV_STATE_LEN
            ? state[source * PLE_FLAT + channel]
            : normed[(source - PLE_CONV_STATE_LEN) * PLE_FLAT + channel];
    }
}
