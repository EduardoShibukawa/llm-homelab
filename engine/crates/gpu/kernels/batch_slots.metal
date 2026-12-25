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

constant constexpr uint BS_QSA_SPLIT_CHUNK = 256;     // 1 key/thread
constant constexpr uint BS_QSA_SPLIT_MAX_CHUNKS = 256; // 65536 / 256

/// Split-K pass 1: grid (heads, rows, n_chunks), 256 thr/TG.
/// Each TG runs the original k_batch_sdpa_vector algorithm over one chunk of
/// 256 keys: exact sequential dot, simd_max/simd_sum reductions, 1 exp/key,
/// sequential P*V over <=256. Writes unnormalized O and (m,l).
kernel void k_batch_sdpa_split_1(
    device const float*    q             [[buffer(0)]],
    device const uint32_t* kcache        [[buffer(1)]],
    device const uint32_t* vcache        [[buffer(2)]],
    device float*          part_o        [[buffer(3)]],   // [rows*heads*max_chunks*256]
    device float*          part_ml       [[buffer(4)]],   // [rows*heads*max_chunks*2]
    device const uint32_t* slot_ids      [[buffer(5)]],
    device const uint32_t* positions     [[buffer(6)]],
    constant uint&         heads         [[buffer(7)]],
    constant uint&         kv_heads      [[buffer(8)]],
    constant uint&         slot_stride_w [[buffer(9)]],
    constant float&        scale         [[buffer(10)]],
    constant uint&         max_chunks    [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  sgid [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint head = tgid.x;
    const uint row = tgid.y;
    const uint chunk = tgid.z;
    const uint visible = positions[row] + 1u;
    const uint start = chunk * BS_QSA_SPLIT_CHUNK;
    if (start >= visible) return;
    const uint len = min(BS_QSA_SPLIT_CHUNK, visible - start);

    const uint tid = sgid * BS_QSA_SIMD + lane;
    const uint slot = slot_ids[row];
    const uint kv_head = (head * kv_heads) / heads;
    const uint q_base = (row * heads + head) * BS_QSA_HEAD_DIM;
    const uint kv_stride_w = (kv_heads * BS_QSA_HEAD_DIM) >> 1;
    const uint kv_offset_w = (kv_head * BS_QSA_HEAD_DIM) >> 1;
    device const uint32_t* slot_k = kcache + slot * slot_stride_w;
    device const uint32_t* slot_v = vcache + slot * slot_stride_w;

    threadgroup float q_shared[BS_QSA_HEAD_DIM];
    threadgroup float probs[BS_QSA_SPLIT_CHUNK];
    threadgroup float sg_max[BS_QSA_ATTN_SG];
    threadgroup float sg_sum[BS_QSA_ATTN_SG];

    q_shared[tid] = q[q_base + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float s = -INFINITY;
    if (tid < len) {
        device const uint4* kvec = reinterpret_cast<device const uint4*>(
            slot_k + (start + tid) * kv_stride_w + kv_offset_w);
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
        s = acc * scale;
    }

    const float sm = simd_max(s);
    if (lane == 0u) sg_max[sgid] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m = -INFINITY;
    for (uint i = 0u; i < BS_QSA_ATTN_SG; ++i) m = max(m, sg_max[i]);

    const float e = (tid < len) ? exp(s - m) : 0.0f;
    probs[tid] = e;
    const float ss = simd_sum(e);
    if (lane == 0u) sg_sum[sgid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float l = 0.0f;
    for (uint i = 0u; i < BS_QSA_ATTN_SG; ++i) l += sg_sum[i];

    float o = 0.0f;
    uint vw_idx = start * kv_stride_w + kv_offset_w + (tid >> 1);
    const bool hi = (tid & 1u) != 0u;
    for (uint t = 0u; t < len; ++t) {
        const uint w = slot_v[vw_idx];
        o += probs[t] * (hi ? as_type<float>(w & 0xFFFF0000u) : as_type<float>(w << 16));
        vw_idx += kv_stride_w;
    }

    const uint p = (row * heads + head) * max_chunks + chunk;
    part_o[p * BS_QSA_HEAD_DIM + tid] = o;
    if (tid == 0u) {
        part_ml[2u * p + 0u] = m;
        part_ml[2u * p + 1u] = l;
    }
}

/// GQA query heads per KV head handled by one `k_batch_sdpa_split_1_gqa` TG
/// (Qwen4 QSA: 16 q heads / 2 kv heads). Host enforces heads == kv_heads * 8.
constant constexpr uint BS_QSA_SPLIT_GQA = 8;

/// Split-K pass 1, GQA-fused: grid (kv_heads, rows, n_chunks), 256 thr/TG.
/// Same algorithm and per-head accumulation order as `k_batch_sdpa_split_1`
/// (outputs are bit-identical), but one TG serves all BS_QSA_SPLIT_GQA query
/// heads sharing a KV head, so each K row / V row of the chunk is loaded once
/// instead of once per query head (8x less K/V traffic). Writes the same
/// partial layout, so `k_batch_sdpa_split_2` combines it unchanged.
kernel void k_batch_sdpa_split_1_gqa(
    device const float*    q             [[buffer(0)]],
    device const uint32_t* kcache        [[buffer(1)]],
    device const uint32_t* vcache        [[buffer(2)]],
    device float*          part_o        [[buffer(3)]],   // [rows*heads*max_chunks*256]
    device float*          part_ml       [[buffer(4)]],   // [rows*heads*max_chunks*2]
    device const uint32_t* slot_ids      [[buffer(5)]],
    device const uint32_t* positions     [[buffer(6)]],
    constant uint&         heads         [[buffer(7)]],
    constant uint&         kv_heads      [[buffer(8)]],
    constant uint&         slot_stride_w [[buffer(9)]],
    constant float&        scale         [[buffer(10)]],
    constant uint&         max_chunks    [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  sgid [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint kv_head = tgid.x;
    const uint row = tgid.y;
    const uint chunk = tgid.z;
    const uint visible = positions[row] + 1u;
    const uint start = chunk * BS_QSA_SPLIT_CHUNK;
    if (start >= visible) return;   // uniform per TG: safe before barriers
    const uint len = min(BS_QSA_SPLIT_CHUNK, visible - start);

    const uint tid = sgid * BS_QSA_SIMD + lane;
    const uint slot = slot_ids[row];
    const uint head0 = kv_head * BS_QSA_SPLIT_GQA;
    const uint kv_stride_w = (kv_heads * BS_QSA_HEAD_DIM) >> 1;
    const uint kv_offset_w = (kv_head * BS_QSA_HEAD_DIM) >> 1;
    device const uint32_t* slot_k = kcache + slot * slot_stride_w;
    device const uint32_t* slot_v = vcache + slot * slot_stride_w;

    threadgroup float q_shared[BS_QSA_SPLIT_GQA * BS_QSA_HEAD_DIM];   // 8 KB
    threadgroup float probs[BS_QSA_SPLIT_GQA * BS_QSA_SPLIT_CHUNK];  // 8 KB
    threadgroup float sg_max[BS_QSA_SPLIT_GQA * BS_QSA_ATTN_SG];
    threadgroup float sg_sum[BS_QSA_SPLIT_GQA * BS_QSA_ATTN_SG];

    for (uint h = 0u; h < BS_QSA_SPLIT_GQA; ++h) {
        q_shared[h * BS_QSA_HEAD_DIM + tid] = q[(row * heads + head0 + h) * BS_QSA_HEAD_DIM + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase A: 1 key per thread, K row loaded once, 8 exact sequential dots.
    float s[BS_QSA_SPLIT_GQA];
    for (uint h = 0u; h < BS_QSA_SPLIT_GQA; ++h) s[h] = -INFINITY;
    if (tid < len) {
        device const uint4* kvec = reinterpret_cast<device const uint4*>(
            slot_k + (start + tid) * kv_stride_w + kv_offset_w);
        float acc[BS_QSA_SPLIT_GQA];
        for (uint h = 0u; h < BS_QSA_SPLIT_GQA; ++h) acc[h] = 0.0f;
        for (uint g = 0u; g < BS_QSA_HEAD_DIM / 8u; ++g) {
            const uint4 w = kvec[g];
            const float k0 = as_type<float>(w.x << 16);
            const float k1 = as_type<float>(w.x & 0xFFFF0000u);
            const float k2 = as_type<float>(w.y << 16);
            const float k3 = as_type<float>(w.y & 0xFFFF0000u);
            const float k4 = as_type<float>(w.z << 16);
            const float k5 = as_type<float>(w.z & 0xFFFF0000u);
            const float k6 = as_type<float>(w.w << 16);
            const float k7 = as_type<float>(w.w & 0xFFFF0000u);
            const uint d = g * 8u;
            for (uint h = 0u; h < BS_QSA_SPLIT_GQA; ++h) {
                threadgroup const float* qh = q_shared + h * BS_QSA_HEAD_DIM + d;
                float a = acc[h];
                a += qh[0] * k0;
                a += qh[1] * k1;
                a += qh[2] * k2;
                a += qh[3] * k3;
                a += qh[4] * k4;
                a += qh[5] * k5;
                a += qh[6] * k6;
                a += qh[7] * k7;
                acc[h] = a;
            }
        }
        for (uint h = 0u; h < BS_QSA_SPLIT_GQA; ++h) s[h] = acc[h] * scale;
    }

    // Phase B: per-head chunk max/sum (1 exp per key per head).
    for (uint h = 0u; h < BS_QSA_SPLIT_GQA; ++h) {
        const float sm = simd_max(s[h]);
        if (lane == 0u) sg_max[h * BS_QSA_ATTN_SG + sgid] = sm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m[BS_QSA_SPLIT_GQA];
    for (uint h = 0u; h < BS_QSA_SPLIT_GQA; ++h) {
        float mh = -INFINITY;
        for (uint i = 0u; i < BS_QSA_ATTN_SG; ++i) mh = max(mh, sg_max[h * BS_QSA_ATTN_SG + i]);
        m[h] = mh;
        const float e = (tid < len) ? exp(s[h] - mh) : 0.0f;
        probs[h * BS_QSA_SPLIT_CHUNK + tid] = e;
        const float ss = simd_sum(e);
        if (lane == 0u) sg_sum[h * BS_QSA_ATTN_SG + sgid] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);   // covers probs[] and sg_sum[]

    // Phase C: P*V, V row loaded once per key for all 8 heads.
    float o[BS_QSA_SPLIT_GQA];
    for (uint h = 0u; h < BS_QSA_SPLIT_GQA; ++h) o[h] = 0.0f;
    uint vw_idx = start * kv_stride_w + kv_offset_w + (tid >> 1);
    const bool hi = (tid & 1u) != 0u;
    for (uint t = 0u; t < len; ++t) {
        const uint w = slot_v[vw_idx];
        const float val = hi ? as_type<float>(w & 0xFFFF0000u) : as_type<float>(w << 16);
        for (uint h = 0u; h < BS_QSA_SPLIT_GQA; ++h) {
            o[h] += probs[h * BS_QSA_SPLIT_CHUNK + t] * val;
        }
        vw_idx += kv_stride_w;
    }

    for (uint h = 0u; h < BS_QSA_SPLIT_GQA; ++h) {
        const uint p = (row * heads + head0 + h) * max_chunks + chunk;
        part_o[p * BS_QSA_HEAD_DIM + tid] = o[h];
        if (tid == 0u) {
            float l = 0.0f;
            for (uint i = 0u; i < BS_QSA_ATTN_SG; ++i) l += sg_sum[h * BS_QSA_ATTN_SG + i];
            part_ml[2u * p + 0u] = m[h];
            part_ml[2u * p + 1u] = l;
        }
    }
}

/// Split-K pass 2 (combine): grid (heads, rows), 256 thr/TG.
kernel void k_batch_sdpa_split_2(
    device const float*    part_o     [[buffer(0)]],
    device const float*    part_ml    [[buffer(1)]],
    device float*          out        [[buffer(2)]],
    device const uint32_t* positions  [[buffer(3)]],
    constant uint&         heads      [[buffer(4)]],
    constant uint&         max_chunks [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sgid [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint head = tgid.x;
    const uint row = tgid.y;
    const uint tid = sgid * BS_QSA_SIMD + lane;
    const uint visible = positions[row] + 1u;
    const uint n = (visible + BS_QSA_SPLIT_CHUNK - 1u) / BS_QSA_SPLIT_CHUNK;
    const uint base = (row * heads + head) * max_chunks;

    threadgroup float wts[BS_QSA_SPLIT_MAX_CHUNKS];
    threadgroup float sg_max[BS_QSA_ATTN_SG];
    threadgroup float sg_sum[BS_QSA_ATTN_SG];

    const float mc = (tid < n) ? part_ml[2u * (base + tid)] : -INFINITY;
    const float sm = simd_max(mc);
    if (lane == 0u) sg_max[sgid] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float M = -INFINITY;
    for (uint i = 0u; i < BS_QSA_ATTN_SG; ++i) M = max(M, sg_max[i]);

    const float w = (tid < n) ? exp(mc - M) : 0.0f;
    if (tid < n) wts[tid] = w;
    const float lw = (tid < n) ? part_ml[2u * (base + tid) + 1u] * w : 0.0f;
    const float ss = simd_sum(lw);
    if (lane == 0u) sg_sum[sgid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float L = 0.0f;
    for (uint i = 0u; i < BS_QSA_ATTN_SG; ++i) L += sg_sum[i];

    float acc = 0.0f;
    device const float* po = part_o + base * BS_QSA_HEAD_DIM + tid;
    for (uint c = 0u; c < n; ++c) {
        acc += po[c * BS_QSA_HEAD_DIM] * wts[c];
    }
    out[(row * heads + head) * BS_QSA_HEAD_DIM + tid] = bs_round_bf16(acc / L);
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

    device float4* state4 = reinterpret_cast<device float4*>(states + slot * BS_GDN_REC_STATE_LEN);
    const uint state_vec = ((head * BS_GDN_HEAD_DIM + dv) * BS_GDN_HEAD_DIM + start) >> 2u;
    const uint row_start = row_starts[s];
    const uint row_len = row_lens[s];

    float4 sv = state4[state_vec];
    for (uint step = 0u; step < row_len; ++step) {
        const uint row = row_start + step;
        const uint qk_base = row * BS_GDN_KEY_DIM + qk_head * BS_GDN_HEAD_DIM + start;
        const float4 kv_vec = *reinterpret_cast<device const float4*>(k + qk_base);
        const float4 qv_vec = *reinterpret_cast<device const float4*>(q + qk_base);
        const float decay = g[row * BS_GDN_VALUE_HEADS + head];
        const float b = beta[row * BS_GDN_VALUE_HEADS + head];

        sv.x *= decay;
        sv.y *= decay;
        sv.z *= decay;
        sv.w *= decay;
        float kv = 0.0f;
        kv = fma(sv.x, kv_vec.x, kv);
        kv = fma(sv.y, kv_vec.y, kv);
        kv = fma(sv.z, kv_vec.z, kv);
        kv = fma(sv.w, kv_vec.w, kv);
        const float kv_sum = simd_sum(kv);
        const uint value_index = row * BS_GDN_VALUE_DIM + head * BS_GDN_HEAD_DIM + dv;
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
        y[value_index] = bs_round_bf16(simd_sum(out));
    }
    state4[state_vec] = sv;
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

// ---------------------------------------------------------------------------
// Checkpoint-writing packed variants (zero-replay speculative verify).
//
// Each active slot `s` writes post-token checkpoints for `k = 0..row_len-2`
// (i.e. post-`last`, post-`draft[0]`, ..., excluding the final row which
// needs no rollback checkpoint) into flat checkpoint slot `ckpt_base + k`
// where `ckpt_base = row_start - s`. Across a wave of `total_rows <= 16` and
// `num_active_slots >= 2`, the total checkpoints written is
// `total_rows - num_active_slots <= 14 = MAX_SPEC_CKPTS`.
// ---------------------------------------------------------------------------

/// Packed multi-token GDN causal conv1d writing per-token rollback checkpoints.
kernel void k_batch_gdn_conv1d_packed_ckpt(
    device const float*    qkv        [[buffer(0)]],
    device const uint32_t* weight     [[buffer(1)]],
    device float*          states     [[buffer(2)]],
    device float*          out        [[buffer(3)]],
    device const uint32_t* slot_ids   [[buffer(4)]],
    device const uint32_t* row_starts [[buffer(5)]],
    device const uint32_t* row_lens   [[buffer(6)]],
    device float*          ckpt       [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint channel = gid.x;
    const uint s = gid.y;
    if (channel >= BS_GDN_CONV_DIM) return;

    const uint slot = slot_ids[s];
    device float* state = states + slot * BS_GDN_CONV_STATE_LEN;
    const uint row_start = row_starts[s];
    const uint row_len = row_lens[s];
    const uint ckpt_base = row_start - s;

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

        #pragma unroll
        for (uint target = 0u; target < BS_GDN_CONV_KERNEL - 2u; ++target) {
            state[target * BS_GDN_CONV_DIM + channel] =
                state[(target + 1u) * BS_GDN_CONV_DIM + channel];
        }
        state[(BS_GDN_CONV_KERNEL - 2u) * BS_GDN_CONV_DIM + channel] = qkv_val;

        if (k + 1u < row_len) {
            device float* dst = ckpt + size_t(ckpt_base + k) * BS_GDN_CONV_STATE_LEN;
            #pragma unroll
            for (uint tap = 0u; tap < BS_GDN_CONV_KERNEL - 1u; ++tap) {
                dst[tap * BS_GDN_CONV_DIM + channel] = state[tap * BS_GDN_CONV_DIM + channel];
            }
        }
    }
}

/// Packed multi-token GDN delta-rule recurrence writing per-token rollback checkpoints.
kernel void k_batch_gdn_recurrence_packed_ckpt(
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
    device float*          ckpt       [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint head = tgid.x / BS_GDN_HEAD_DIM;
    const uint dv = tgid.x % BS_GDN_HEAD_DIM;
    const uint s = tgid.y;
    const uint slot = slot_ids[s];
    const uint qk_head = head / 2u;
    const uint start = lane * 4u;

    device float4* state4 = reinterpret_cast<device float4*>(states + slot * BS_GDN_REC_STATE_LEN);
    device float4* ckpt4 = reinterpret_cast<device float4*>(ckpt);
    const uint state_base = (head * BS_GDN_HEAD_DIM + dv) * BS_GDN_HEAD_DIM + start;
    const uint state_vec = state_base >> 2u;
    const uint row_start = row_starts[s];
    const uint row_len = row_lens[s];
    const uint ckpt_base = row_start - s;
    const size_t ckpt_stride4 = size_t(BS_GDN_REC_STATE_LEN >> 2u);

    float4 sv = state4[state_vec];
    for (uint step = 0u; step < row_len; ++step) {
        const uint row = row_start + step;
        const uint qk_base = row * BS_GDN_KEY_DIM + qk_head * BS_GDN_HEAD_DIM + start;
        const float4 kv_vec = *reinterpret_cast<device const float4*>(k + qk_base);
        const float4 qv_vec = *reinterpret_cast<device const float4*>(q + qk_base);
        const float decay = g[row * BS_GDN_VALUE_HEADS + head];
        const float b = beta[row * BS_GDN_VALUE_HEADS + head];

        sv.x *= decay;
        sv.y *= decay;
        sv.z *= decay;
        sv.w *= decay;
        float kv = 0.0f;
        kv = fma(sv.x, kv_vec.x, kv);
        kv = fma(sv.y, kv_vec.y, kv);
        kv = fma(sv.z, kv_vec.z, kv);
        kv = fma(sv.w, kv_vec.w, kv);
        const float kv_sum = simd_sum(kv);
        const uint value_index = row * BS_GDN_VALUE_DIM + head * BS_GDN_HEAD_DIM + dv;
        const float delta = (v[value_index] - kv_sum) * b;

        sv.x = fma(kv_vec.x, delta, sv.x);
        sv.y = fma(kv_vec.y, delta, sv.y);
        sv.z = fma(kv_vec.z, delta, sv.z);
        sv.w = fma(kv_vec.w, delta, sv.w);
        if (step + 1u < row_len) {
            ckpt4[size_t(ckpt_base + step) * ckpt_stride4 + state_vec] = sv;
        }
        float out = 0.0f;
        out = fma(sv.x, qv_vec.x, out);
        out = fma(sv.y, qv_vec.y, out);
        out = fma(sv.z, qv_vec.z, out);
        out = fma(sv.w, qv_vec.w, out);
        y[value_index] = bs_round_bf16(simd_sum(out));
    }
    state4[state_vec] = sv;
}

/// Packed multi-token PLE dilated depthwise conv1d writing per-token rollback checkpoints.
kernel void k_batch_ple_conv1d_packed_ckpt(
    device const float*    normed      [[buffer(0)]],
    device const uint32_t* weight      [[buffer(1)]],
    device float*          states      [[buffer(2)]],
    device float*          convolution [[buffer(3)]],
    device const uint32_t* slot_ids    [[buffer(4)]],
    device const uint32_t* row_starts  [[buffer(5)]],
    device const uint32_t* row_lens    [[buffer(6)]],
    device float*          ckpt        [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint channel = gid.x;
    const uint s = gid.y;
    if (channel >= BS_PLE_FLAT) return;

    const uint slot = slot_ids[s];
    device float* state = states + slot * BS_PLE_CONV_BUFFER_LEN;
    const uint row_start = row_starts[s];
    const uint row_len = row_lens[s];
    const uint ckpt_base = row_start - s;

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

        if (k + 1u < row_len) {
            device float* dst = ckpt + size_t(ckpt_base + k) * BS_PLE_CONV_BUFFER_LEN;
            #pragma unroll
            for (uint t = 0u; t < BS_PLE_CONV_STATE_LEN; ++t) {
                dst[t * BS_PLE_FLAT + channel] = state[t * BS_PLE_FLAT + channel];
            }
        }
    }
}
