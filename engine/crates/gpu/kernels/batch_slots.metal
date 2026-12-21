// Row-batched continuous batching kernels (slot_id[row] + pos[row]).
//
// Each row in a batched decode step belongs to a distinct active sequence slot
// `slot = slot_ids[row]`. Because slots are disjoint, all rows execute in
// parallel across the Metal grid with zero cross-row barriers or race conditions.
//
// Rounding, accumulation order, and BF16 packing match k_gdn_pre.metal,
// k_gdn_rec.metal, k_ple.metal, and k_attn.metal bit-for-bit.

#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)
#pragma clang fp reassociate(off)

constant constexpr uint BS_GDN_KEY_HEADS = 16;
constant constexpr uint BS_GDN_VALUE_HEADS = 32;
constant constexpr uint BS_GDN_HEAD_DIM = 128;
constant constexpr uint BS_GDN_KEY_DIM = BS_GDN_KEY_HEADS * BS_GDN_HEAD_DIM;
constant constexpr uint BS_GDN_VALUE_DIM = BS_GDN_VALUE_HEADS * BS_GDN_HEAD_DIM;
constant constexpr uint BS_GDN_CONV_DIM = 2 * BS_GDN_KEY_DIM + BS_GDN_VALUE_DIM;
constant constexpr uint BS_GDN_CONV_KERNEL = 4;
constant constexpr uint BS_GDN_CONV_STATE_LEN = (BS_GDN_CONV_KERNEL - 1u) * BS_GDN_CONV_DIM;
constant constexpr uint BS_GDN_REC_STATE_LEN = BS_GDN_VALUE_HEADS * BS_GDN_HEAD_DIM * BS_GDN_HEAD_DIM;

constant constexpr uint BS_PLE_HIDDEN = 2048;
constant constexpr uint BS_PLE_STREAMS = 4;
constant constexpr uint BS_PLE_FLAT = BS_PLE_HIDDEN * BS_PLE_STREAMS;
constant constexpr uint BS_PLE_CONV_KERNEL = 4;
constant constexpr uint BS_PLE_CONV_DILATION = 3;
constant constexpr uint BS_PLE_CONV_STATE_LEN = (BS_PLE_CONV_KERNEL - 1u) * BS_PLE_CONV_DILATION;
constant constexpr uint BS_PLE_CONV_BUFFER_LEN = BS_PLE_CONV_STATE_LEN * BS_PLE_FLAT;

constant constexpr uint BS_QSA_HEAD_DIM = 256;
constant constexpr uint BS_QSA_SIMD = 32;
constant constexpr uint BS_QSA_ATTN_SG = 8;
constant constexpr uint BS_QSA_MAX_KEYS = 2048;

inline float bs_round_bf16(float value) {
    if (isnan(value)) return value;
    const uint bits = as_type<uint>(value);
    const uint lsb = (bits >> 16) & 1u;
    const uint rounded = (bits + (0x7FFFu + lsb)) & 0xFFFF0000u;
    return as_type<float>(rounded);
}

inline float bs_bf16_element(device const uint32_t* packed, uint index) {
    const uint word = packed[index >> 1];
    return (index & 1u) != 0u ? as_type<float>(word & 0xFFFF0000u)
                              : as_type<float>(word << 16);
}

inline uint bs_pack_bf16_pair(float lo, float hi) {
    const uint lo_bits = as_type<uint>(bs_round_bf16(lo)) >> 16;
    const uint hi_bits = as_type<uint>(bs_round_bf16(hi)) & 0xFFFF0000u;
    return hi_bits | lo_bits;
}

/// Slot-indexed 1-token GDN causal conv1d.
/// Grid: `(BS_GDN_CONV_DIM, rows, 1)`.
kernel void k_batch_gdn_conv1d(
    device const float*    qkv      [[buffer(0)]],
    device const uint32_t* weight   [[buffer(1)]],
    device float*          states   [[buffer(2)]],
    device float*          out      [[buffer(3)]],
    device const uint32_t* slot_ids [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint channel = gid.x;
    const uint row = gid.y;
    if (channel >= BS_GDN_CONV_DIM) return;

    const uint slot = slot_ids[row];
    device float* state = states + slot * BS_GDN_CONV_STATE_LEN;
    const float qkv_val = qkv[row * BS_GDN_CONV_DIM + channel];

    float acc = 0.0f;
    #pragma unroll
    for (uint tap = 0u; tap < BS_GDN_CONV_KERNEL; ++tap) {
        const float input = tap < BS_GDN_CONV_KERNEL - 1u
            ? state[tap * BS_GDN_CONV_DIM + channel]
            : qkv_val;
        const float w = bs_bf16_element(weight, channel * BS_GDN_CONV_KERNEL + tap);
        acc += input * w;
    }
    out[row * BS_GDN_CONV_DIM + channel] = bs_round_bf16(acc);

    // Slide the 3-row conv tail by 1 token.
    #pragma unroll
    for (uint target = 0u; target < BS_GDN_CONV_KERNEL - 2u; ++target) {
        state[target * BS_GDN_CONV_DIM + channel] =
            state[(target + 1u) * BS_GDN_CONV_DIM + channel];
    }
    state[(BS_GDN_CONV_KERNEL - 2u) * BS_GDN_CONV_DIM + channel] = qkv_val;
}

/// Slot-indexed 1-token GDN delta-rule recurrence.
/// Threadgroups: `(BS_GDN_VALUE_HEADS * BS_GDN_HEAD_DIM, rows, 1)`, 32 threads/tg.
kernel void k_batch_gdn_recurrence(
    device const float*    q        [[buffer(0)]],
    device const float*    k        [[buffer(1)]],
    device const float*    v        [[buffer(2)]],
    device const float*    g        [[buffer(3)]],
    device const float*    beta     [[buffer(4)]],
    device float*          states   [[buffer(5)]],
    device float*          y        [[buffer(6)]],
    device const uint32_t* slot_ids [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint head = tgid.x / BS_GDN_HEAD_DIM;
    const uint dv = tgid.x % BS_GDN_HEAD_DIM;
    const uint row = tgid.y;
    const uint slot = slot_ids[row];
    const uint qk_head = head / 2u;
    const uint start = lane * 4u;

    device float* state = states + slot * BS_GDN_REC_STATE_LEN;
    const uint state_base = (head * BS_GDN_HEAD_DIM + dv) * BS_GDN_HEAD_DIM + start;
    const uint qk_base = row * BS_GDN_KEY_DIM + qk_head * BS_GDN_HEAD_DIM + start;
    const float decay = g[row * BS_GDN_VALUE_HEADS + head];
    const float b = beta[row * BS_GDN_VALUE_HEADS + head];

    float kv = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const uint index = state_base + i;
        const float decayed = state[index] * decay;
        state[index] = decayed;
        kv = fma(decayed, k[qk_base + i], kv);
    }
    const float kv_sum = simd_sum(kv);
    const uint value_index = row * BS_GDN_VALUE_DIM + head * BS_GDN_HEAD_DIM + dv;
    const float delta = (v[value_index] - kv_sum) * b;

    float out = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const uint index = state_base + i;
        const float updated = fma(k[qk_base + i], delta, state[index]);
        state[index] = updated;
        out = fma(updated, q[qk_base + i], out);
    }
    y[value_index] = bs_round_bf16(simd_sum(out));
}

/// Slot-indexed 1-token PLE dilated depthwise conv1d.
/// Grid: `(BS_PLE_FLAT, rows, 1)`.
kernel void k_batch_ple_conv1d(
    device const float*    normed      [[buffer(0)]],
    device const uint32_t* weight      [[buffer(1)]],
    device float*          states      [[buffer(2)]],
    device float*          convolution [[buffer(3)]],
    device const uint32_t* slot_ids    [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint channel = gid.x;
    const uint row = gid.y;
    if (channel >= BS_PLE_FLAT) return;

    const uint slot = slot_ids[row];
    device float* state = states + slot * BS_PLE_CONV_BUFFER_LEN;
    const float x = normed[row * BS_PLE_FLAT + channel];

    float acc = 0.0f;
    #pragma unroll
    for (uint tap = 0u; tap < BS_PLE_CONV_KERNEL; ++tap) {
        const uint source = tap * BS_PLE_CONV_DILATION;
        const float input = source < BS_PLE_CONV_STATE_LEN
            ? state[source * BS_PLE_FLAT + channel]
            : x;
        const float w = bs_bf16_element(weight, channel * BS_PLE_CONV_KERNEL + tap);
        acc += input * w;
    }
    convolution[row * BS_PLE_FLAT + channel] = bs_round_bf16(acc);

    #pragma unroll
    for (uint target = 0u; target < BS_PLE_CONV_STATE_LEN - 1u; ++target) {
        state[target * BS_PLE_FLAT + channel] =
            state[(target + 1u) * BS_PLE_FLAT + channel];
    }
    state[(BS_PLE_CONV_STATE_LEN - 1u) * BS_PLE_FLAT + channel] = x;
}

/// Slot-indexed 1-token BF16 KV append.
/// Each row writes `[kv_heads, head_dim]` into `kcache`/`vcache` at `(slot_ids[row], pos[row])`.
/// `slot_stride_w` is `cap_tokens * (kv_heads * head_dim / 2)` in u32 words.
/// Grid: `(kv_heads * head_dim / 2, rows, 1)`.
kernel void k_batch_kv_append(
    device const float*    k             [[buffer(0)]],
    device const float*    v             [[buffer(1)]],
    device uint32_t*       kcache        [[buffer(2)]],
    device uint32_t*       vcache        [[buffer(3)]],
    device const uint32_t* slot_ids      [[buffer(4)]],
    device const uint32_t* positions     [[buffer(5)]],
    constant uint&         kv_heads      [[buffer(6)]],
    constant uint&         slot_stride_w [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint pair_idx = gid.x;
    const uint row = gid.y;
    const uint per_token = kv_heads * BS_QSA_HEAD_DIM;
    const uint per_token_w = per_token >> 1;
    if (pair_idx >= per_token_w) return;

    const uint slot = slot_ids[row];
    const uint pos = positions[row];
    const uint src = row * per_token + (pair_idx << 1);
    const uint dst_w = slot * slot_stride_w + pos * per_token_w + pair_idx;
    const float2 kf = *reinterpret_cast<device const float2*>(k + src);
    const float2 vf = *reinterpret_cast<device const float2*>(v + src);
    kcache[dst_w] = bs_pack_bf16_pair(kf.x, kf.y);
    vcache[dst_w] = bs_pack_bf16_pair(vf.x, vf.y);
}

/// Slot-indexed 1-token dense SDPA vector kernel (<= 2048 tokens/slot).
/// Threadgroups: `(heads, rows, 1)`, 256 threads/tg.
kernel void k_batch_sdpa_vector(
    device const float*    q             [[buffer(0)]],
    device const uint32_t* kcache        [[buffer(1)]],
    device const uint32_t* vcache        [[buffer(2)]],
    device float*          out           [[buffer(3)]],
    device const uint32_t* slot_ids      [[buffer(4)]],
    device const uint32_t* positions     [[buffer(5)]],
    constant uint&         heads         [[buffer(6)]],
    constant uint&         kv_heads      [[buffer(7)]],
    constant uint&         slot_stride_w [[buffer(8)]],
    constant float&        scale         [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sgid [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint head = tgid.x;
    const uint row = tgid.y;
    const uint tid = sgid * BS_QSA_SIMD + lane;
    const uint slot = slot_ids[row];
    const uint visible = positions[row] + 1u;
    const uint kv_head = (head * kv_heads) / heads;

    const uint q_base = (row * heads + head) * BS_QSA_HEAD_DIM;
    const uint kv_stride_w = (kv_heads * BS_QSA_HEAD_DIM) >> 1;
    const uint kv_offset_w = (kv_head * BS_QSA_HEAD_DIM) >> 1;
    device const uint32_t* slot_k = kcache + slot * slot_stride_w;
    device const uint32_t* slot_v = vcache + slot * slot_stride_w;

    threadgroup float q_shared[BS_QSA_HEAD_DIM];
    threadgroup float scores[BS_QSA_MAX_KEYS];
    threadgroup float sg_max[BS_QSA_ATTN_SG];
    threadgroup float sg_sum[BS_QSA_ATTN_SG];

    q_shared[tid] = q[q_base + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = tid; t < visible; t += BS_QSA_ATTN_SG * BS_QSA_SIMD) {
        device const uint4* kvec =
            reinterpret_cast<device const uint4*>(slot_k + t * kv_stride_w + kv_offset_w);
        float acc = 0.0f;
        for (uint g = 0u; g < BS_QSA_HEAD_DIM / 8u; ++g) {
            const uint4 w = kvec[g];
            const uint d = g * 8u;
            acc += q_shared[d + 0u] * as_type<float>(w.x << 16);
            acc += q_shared[d + 1u] * as_type<float>(w.x & 0xFFFF0000u);
            acc += q_shared[d + 2u] * as_type<float>(w.y << 16);
            acc += q_shared[d + 3u] * as_type<float>(w.y & 0xFFFF0000u);
            acc += q_shared[d + 4u] * as_type<float>(w.z << 16);
            acc += q_shared[d + 5u] * as_type<float>(w.z & 0xFFFF0000u);
            acc += q_shared[d + 6u] * as_type<float>(w.w << 16);
            acc += q_shared[d + 7u] * as_type<float>(w.w & 0xFFFF0000u);
        }
        scores[t] = acc * scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_max = -INFINITY;
    for (uint t = tid; t < visible; t += BS_QSA_ATTN_SG * BS_QSA_SIMD) {
        local_max = max(local_max, scores[t]);
    }
    local_max = simd_max(local_max);
    if (lane == 0u) sg_max[sgid] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float row_max = -INFINITY;
    for (uint s = 0u; s < BS_QSA_ATTN_SG; ++s) {
        row_max = max(row_max, sg_max[s]);
    }

    float local_sum = 0.0f;
    for (uint t = tid; t < visible; t += BS_QSA_ATTN_SG * BS_QSA_SIMD) {
        const float e = exp(scores[t] - row_max);
        scores[t] = e;
        local_sum += e;
    }
    local_sum = simd_sum(local_sum);
    if (lane == 0u) sg_sum[sgid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float denom = 0.0f;
    for (uint s = 0u; s < BS_QSA_ATTN_SG; ++s) {
        denom += sg_sum[s];
    }
    const float inv_denom = 1.0f / denom;

    float out_acc = 0.0f;
    for (uint t = 0u; t < visible; ++t) {
        const uint w = slot_v[t * kv_stride_w + kv_offset_w + (tid >> 1)];
        const float val = (tid & 1u) != 0u ? as_type<float>(w & 0xFFFF0000u)
                                           : as_type<float>(w << 16);
        out_acc += (scores[t] * inv_denom) * val;
    }
    out[q_base + tid] = bs_round_bf16(out_acc);
}

// ---------------------------------------------------------------------------
// Packed variants: K consecutive tokens of one slot share a single dispatch.
//
// `gid.y` / `tgid.y` is the active slot index `s` in `0..num_active_slots`.
// Each thread loops sequentially over that slot's packed row range
// `[row_starts[s], row_starts[s] + row_lens[s])`, so the recurrent state
// evolves in exact token order with no cross-row races. The per-row formula,
// accumulation order, and BF16 rounding are identical to the 1-token kernels
// above, so a packed dispatch matches sequential 1-token dispatches
// bit-for-bit on outputs and on mutated slot states.
// ---------------------------------------------------------------------------

/// Packed multi-token GDN causal conv1d.
/// Grid: `(BS_GDN_CONV_DIM, num_active_slots, 1)`.
kernel void k_batch_gdn_conv1d_packed(
    device const float*    qkv        [[buffer(0)]],
    device const uint32_t* weight     [[buffer(1)]],
    device float*          states     [[buffer(2)]],
    device float*          out        [[buffer(3)]],
    device const uint32_t* slot_ids   [[buffer(4)]],
    device const uint32_t* row_starts [[buffer(5)]],
    device const uint32_t* row_lens   [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint channel = gid.x;
    const uint s = gid.y;
    if (channel >= BS_GDN_CONV_DIM) return;

    const uint slot = slot_ids[s];
    device float* state = states + slot * BS_GDN_CONV_STATE_LEN;
    const uint row_start = row_starts[s];
    const uint row_len = row_lens[s];

    for (uint k = 0u; k < row_len; ++k) {
        const uint row = row_start + k;
        const float qkv_val = qkv[row * BS_GDN_CONV_DIM + channel];

        float acc = 0.0f;
        #pragma unroll
        for (uint tap = 0u; tap < BS_GDN_CONV_KERNEL; ++tap) {
            const float input = tap < BS_GDN_CONV_KERNEL - 1u
                ? state[tap * BS_GDN_CONV_DIM + channel]
                : qkv_val;
            const float w = bs_bf16_element(weight, channel * BS_GDN_CONV_KERNEL + tap);
            acc += input * w;
        }
        out[row * BS_GDN_CONV_DIM + channel] = bs_round_bf16(acc);

        // Slide the 3-row conv tail by 1 token.
        #pragma unroll
        for (uint target = 0u; target < BS_GDN_CONV_KERNEL - 2u; ++target) {
            state[target * BS_GDN_CONV_DIM + channel] =
                state[(target + 1u) * BS_GDN_CONV_DIM + channel];
        }
        state[(BS_GDN_CONV_KERNEL - 2u) * BS_GDN_CONV_DIM + channel] = qkv_val;
    }
}

/// Packed multi-token GDN delta-rule recurrence.
/// Threadgroups: `(BS_GDN_VALUE_HEADS * BS_GDN_HEAD_DIM, num_active_slots, 1)`,
/// 32 threads/tg. All lanes of a threadgroup share `tgid.y`, so the sequential
/// loop bound is uniform and every `simd_sum` stays coherent.
kernel void k_batch_gdn_recurrence_packed(
    device const float*    q          [[buffer(0)]],
    device const float*    k          [[buffer(1)]],
    device const float*    v          [[buffer(2)]],
    device const float*    g          [[buffer(3)]],
    device const float*    beta       [[buffer(4)]],
    device float*          states     [[buffer(5)]],
    device float*          y          [[buffer(6)]],
    device const uint32_t* slot_ids   [[buffer(7)]],
    device const uint32_t* row_starts [[buffer(8)]],
    device const uint32_t* row_lens   [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint head = tgid.x / BS_GDN_HEAD_DIM;
    const uint dv = tgid.x % BS_GDN_HEAD_DIM;
    const uint s = tgid.y;
    const uint slot = slot_ids[s];
    const uint qk_head = head / 2u;
    const uint start = lane * 4u;

    device float* state = states + slot * BS_GDN_REC_STATE_LEN;
    const uint state_base = (head * BS_GDN_HEAD_DIM + dv) * BS_GDN_HEAD_DIM + start;
    const uint row_start = row_starts[s];
    const uint row_len = row_lens[s];

    for (uint step = 0u; step < row_len; ++step) {
        const uint row = row_start + step;
        const uint qk_base = row * BS_GDN_KEY_DIM + qk_head * BS_GDN_HEAD_DIM + start;
        const float decay = g[row * BS_GDN_VALUE_HEADS + head];
        const float b = beta[row * BS_GDN_VALUE_HEADS + head];

        float kv = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint index = state_base + i;
            const float decayed = state[index] * decay;
            state[index] = decayed;
            kv = fma(decayed, k[qk_base + i], kv);
        }
        const float kv_sum = simd_sum(kv);
        const uint value_index = row * BS_GDN_VALUE_DIM + head * BS_GDN_HEAD_DIM + dv;
        const float delta = (v[value_index] - kv_sum) * b;

        float out = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint index = state_base + i;
            const float updated = fma(k[qk_base + i], delta, state[index]);
            state[index] = updated;
            out = fma(updated, q[qk_base + i], out);
        }
        y[value_index] = bs_round_bf16(simd_sum(out));
    }
}

/// Packed multi-token PLE dilated depthwise conv1d.
/// Grid: `(BS_PLE_FLAT, num_active_slots, 1)`.
kernel void k_batch_ple_conv1d_packed(
    device const float*    normed      [[buffer(0)]],
    device const uint32_t* weight      [[buffer(1)]],
    device float*          states      [[buffer(2)]],
    device float*          convolution [[buffer(3)]],
    device const uint32_t* slot_ids    [[buffer(4)]],
    device const uint32_t* row_starts  [[buffer(5)]],
    device const uint32_t* row_lens    [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint channel = gid.x;
    const uint s = gid.y;
    if (channel >= BS_PLE_FLAT) return;

    const uint slot = slot_ids[s];
    device float* state = states + slot * BS_PLE_CONV_BUFFER_LEN;
    const uint row_start = row_starts[s];
    const uint row_len = row_lens[s];

    for (uint k = 0u; k < row_len; ++k) {
        const uint row = row_start + k;
        const float x = normed[row * BS_PLE_FLAT + channel];

        float acc = 0.0f;
        #pragma unroll
        for (uint tap = 0u; tap < BS_PLE_CONV_KERNEL; ++tap) {
            const uint source = tap * BS_PLE_CONV_DILATION;
            const float input = source < BS_PLE_CONV_STATE_LEN
                ? state[source * BS_PLE_FLAT + channel]
                : x;
            const float w = bs_bf16_element(weight, channel * BS_PLE_CONV_KERNEL + tap);
            acc += input * w;
        }
        convolution[row * BS_PLE_FLAT + channel] = bs_round_bf16(acc);

        #pragma unroll
        for (uint target = 0u; target < BS_PLE_CONV_STATE_LEN - 1u; ++target) {
            state[target * BS_PLE_FLAT + channel] =
                state[(target + 1u) * BS_PLE_FLAT + channel];
        }
        state[(BS_PLE_CONV_STATE_LEN - 1u) * BS_PLE_FLAT + channel] = x;
    }
}
