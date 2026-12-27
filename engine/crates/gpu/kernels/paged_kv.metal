// Paged KV Cache Metal kernels (PAGE_TOKENS = 64).
//
// Physical layout: `[max_pages, PAGE_TOKENS, kv_heads, head_dim / 2]` packed BF16 pairs (`u32`).
// Page lookup: `phys_page = page_table[pos / page_tokens]`, `in_page = pos % page_tokens`.

#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)
#pragma clang fp reassociate(off)

constant constexpr uint PKV_HEAD_DIM = 256;
constant constexpr uint PKV_DIMS_PER_LANE = 8;

inline float pkv_round_bf16(float value) {
    if (isnan(value)) return value;
    const uint bits = as_type<uint>(value);
    const uint lsb = (bits >> 16) & 1u;
    const uint rounded = (bits + (0x7FFFu + lsb)) & 0xFFFF0000u;
    return as_type<float>(rounded);
}

inline uint pkv_pack_bf16_pair(float lo, float hi) {
    const uint lo_bits = as_type<uint>(pkv_round_bf16(lo)) >> 16;
    const uint hi_bits = as_type<uint>(pkv_round_bf16(hi)) & 0xFFFF0000u;
    return hi_bits | lo_bits;
}

/// Copy one physical page for copy-on-write prefix isolation.
kernel void k_paged_copy_page(
    device uint32_t*   k_pages        [[buffer(0)]],
    device uint32_t*   v_pages        [[buffer(1)]],
    constant uint32_t& src_page       [[buffer(2)]],
    constant uint32_t& dst_page       [[buffer(3)]],
    constant uint32_t& words_per_page [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= words_per_page) return;
    const size_t src = size_t(src_page) * words_per_page + gid;
    const size_t dst = size_t(dst_page) * words_per_page + gid;
    k_pages[dst] = k_pages[src];
    v_pages[dst] = v_pages[src];
}

/// Append `rows` new K/V vectors (F32) into BF16 paged storage starting at `pos0`.
kernel void k_paged_kv_append(
    device const float*    k_in        [[buffer(0)]],
    device const float*    v_in        [[buffer(1)]],
    device uint32_t*       k_pages     [[buffer(2)]],
    device uint32_t*       v_pages     [[buffer(3)]],
    device const uint32_t* page_table  [[buffer(4)]],
    constant uint32_t&     pos0        [[buffer(5)]],
    constant uint32_t&     rows        [[buffer(6)]],
    constant uint32_t&     kv_heads    [[buffer(7)]],
    constant uint32_t&     head_dim    [[buffer(8)]],
    constant uint32_t&     page_tokens [[buffer(9)]],
    uint gid [[thread_position_in_grid]])
{
    const uint width_pairs = kv_heads * (head_dim >> 1);
    const uint total = rows * width_pairs;
    if (gid >= total) return;

    const uint row = gid / width_pairs;
    const uint pair_idx = gid - row * width_pairs;
    const uint pos = pos0 + row;
    const uint logical_page = pos / page_tokens;
    const uint in_page = pos - logical_page * page_tokens;
    const uint phys_page = page_table[logical_page];

    const size_t src = size_t(row) * (kv_heads * head_dim) + size_t(pair_idx) * 2u;
    const size_t dst = (size_t(phys_page) * page_tokens + in_page) * width_pairs + pair_idx;

    k_pages[dst] = pkv_pack_bf16_pair(k_in[src], k_in[src + 1u]);
    v_pages[dst] = pkv_pack_bf16_pair(v_in[src], v_in[src + 1u]);
}

/// Batched paged KV append: appends 1 new K/V row per entry in `slot_ids`/`positions`
/// in a single dispatch per QSA layer. `page_tables` has flat layout `[num_slots * pages_per]`.
kernel void k_paged_kv_append_batched(
    device const float*    k_in        [[buffer(0)]],
    device const float*    v_in        [[buffer(1)]],
    device uint32_t*       k_pages     [[buffer(2)]],
    device uint32_t*       v_pages     [[buffer(3)]],
    device const uint32_t* page_tables [[buffer(4)]],
    device const uint32_t* slot_ids    [[buffer(5)]],
    device const uint32_t* positions   [[buffer(6)]],
    constant uint32_t&     rows        [[buffer(7)]],
    constant uint32_t&     kv_heads    [[buffer(8)]],
    constant uint32_t&     head_dim    [[buffer(9)]],
    constant uint32_t&     page_tokens [[buffer(10)]],
    constant uint32_t&     pages_per   [[buffer(11)]],
    uint gid [[thread_position_in_grid]])
{
    const uint width_pairs = kv_heads * (head_dim >> 1);
    const uint total = rows * width_pairs;
    if (gid >= total) return;

    const uint row = gid / width_pairs;
    const uint pair_idx = gid - row * width_pairs;
    const uint slot = slot_ids[row];
    const uint pos = positions[row];
    const uint logical_page = pos / page_tokens;
    const uint in_page = pos - logical_page * page_tokens;
    const uint phys_page = page_tables[size_t(slot) * pages_per + logical_page];

    const size_t src = size_t(row) * (kv_heads * head_dim) + size_t(pair_idx) * 2u;
    const size_t dst = (size_t(phys_page) * page_tokens + in_page) * width_pairs + pair_idx;

    k_pages[dst] = pkv_pack_bf16_pair(k_in[src], k_in[src + 1u]);
    v_pages[dst] = pkv_pack_bf16_pair(v_in[src], v_in[src + 1u]);
}

/// Single-token paged SDPA vector attention (`head_dim = 256`, 1 simdgroup per query head).
kernel void k_paged_sdpa_vector(
    device const float*    q           [[buffer(0)]],
    device const uint32_t* k_pages     [[buffer(1)]],
    device const uint32_t* v_pages     [[buffer(2)]],
    device const uint32_t* page_table  [[buffer(3)]],
    device float*          out         [[buffer(4)]],
    constant uint32_t&     heads       [[buffer(5)]],
    constant uint32_t&     kv_heads    [[buffer(6)]],
    constant uint32_t&     kv_len      [[buffer(7)]],
    constant uint32_t&     page_tokens [[buffer(8)]],
    constant float&        scale       [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (tgid >= heads) return;
    const uint gqa = heads / kv_heads;
    const uint kv_head = tgid / gqa;
    const uint dim0 = lane * PKV_DIMS_PER_LANE;
    const uint q_base = tgid * PKV_HEAD_DIM;
    const uint kv_offset_w = (kv_head * PKV_HEAD_DIM) >> 1;
    const uint kv_stride_w = (kv_heads * PKV_HEAD_DIM) >> 1;
    const uint lane_w = dim0 >> 1;

    const float4 q0 = *reinterpret_cast<device const float4*>(q + q_base + dim0);
    const float4 q1 = *reinterpret_cast<device const float4*>(q + q_base + dim0 + 4u);
    const float q_lane[PKV_DIMS_PER_LANE] = {
        scale * q0.x, scale * q0.y, scale * q0.z, scale * q0.w,
        scale * q1.x, scale * q1.y, scale * q1.z, scale * q1.w,
    };

    float acc[PKV_DIMS_PER_LANE] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float running_max = -INFINITY;
    float running_sum = 0.0f;

    const uint n_pages = (kv_len + page_tokens - 1u) / page_tokens;
    for (uint lp = 0u; lp < n_pages; ++lp) {
        const uint phys_page = page_table[lp];
        const uint start_t = lp * page_tokens;
        const uint page_end = min(page_tokens, kv_len - start_t);
        const size_t page_base = size_t(phys_page) * page_tokens * kv_stride_w + kv_offset_w + lane_w;

        for (uint t = 0u; t < page_end; ++t) {
            const size_t addr = page_base + size_t(t) * kv_stride_w;
            const uint4 kw = *reinterpret_cast<device const uint4*>(k_pages + addr);
            float p = 0.0f;
            p += q_lane[0] * as_type<float>(kw.x << 16);
            p += q_lane[1] * as_type<float>(kw.x & 0xFFFF0000u);
            p += q_lane[2] * as_type<float>(kw.y << 16);
            p += q_lane[3] * as_type<float>(kw.y & 0xFFFF0000u);
            p += q_lane[4] * as_type<float>(kw.z << 16);
            p += q_lane[5] * as_type<float>(kw.z & 0xFFFF0000u);
            p += q_lane[6] * as_type<float>(kw.w << 16);
            p += q_lane[7] * as_type<float>(kw.w & 0xFFFF0000u);
            const float score = simd_sum(p);

            float weight;
            if (score > running_max) {
                const float factor = (running_max > -INFINITY)
                    ? metal::precise::exp(running_max - score)
                    : 0.0f;
                running_sum *= factor;
                #pragma unroll
                for (uint j = 0u; j < PKV_DIMS_PER_LANE; ++j) acc[j] *= factor;
                running_max = score;
                weight = 1.0f;
            } else {
                weight = metal::precise::exp(score - running_max);
            }
            running_sum += weight;
            const uint4 vw = *reinterpret_cast<device const uint4*>(v_pages + addr);
            acc[0] += weight * as_type<float>(vw.x << 16);
            acc[1] += weight * as_type<float>(vw.x & 0xFFFF0000u);
            acc[2] += weight * as_type<float>(vw.y << 16);
            acc[3] += weight * as_type<float>(vw.y & 0xFFFF0000u);
            acc[4] += weight * as_type<float>(vw.z << 16);
            acc[5] += weight * as_type<float>(vw.z & 0xFFFF0000u);
            acc[6] += weight * as_type<float>(vw.w << 16);
            acc[7] += weight * as_type<float>(vw.w & 0xFFFF0000u);
        }
    }

    const float inv_sum = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
    device float* dst = out + q_base + dim0;
    #pragma unroll
    for (uint j = 0u; j < PKV_DIMS_PER_LANE; ++j) {
        dst[j] = pkv_round_bf16(acc[j] * inv_sum);
    }
}
