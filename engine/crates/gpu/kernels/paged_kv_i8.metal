// Paged KV Cache — armazenamento int8 por grupo de 32 (`PAGE_TOKENS = 64`).
//
// Layout físico (idêntico ao BF16, só que 1 byte por valor):
//   k_pages / v_pages  : int8_t [max_pages, PAGE_TOKENS, kv_heads, head_dim]
//   k_scales / v_scales: int8_t [max_pages, PAGE_TOKENS, kv_heads, head_dim / 32]
// A escala é um expoente com sinal `e` guardado em `int8`; o valor real é
// `q * exp2((float)e)`. Potência de dois mantém CPU e GPU reproduzindo o mesmo
// valor sem depender da biblioteca math de cada lado.
//
// Page lookup: `phys_page = page_table[pos / page_tokens]`, `in_page = pos % page_tokens`.

#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)
#pragma clang fp reassociate(off)

constant constexpr uint PKVI8_GROUP = 32u;
constant constexpr uint PKVI8_HEAD_DIM = 256u;
constant constexpr uint PKVI8_DIMS_PER_LANE = 8u;

inline float pkvi8_round_bf16(float value) {
    if (isnan(value)) return value;
    const uint bits = as_type<uint>(value);
    const uint lsb = (bits >> 16) & 1u;
    const uint rounded = (bits + (0x7FFFu + lsb)) & 0xFFFF0000u;
    return as_type<float>(rounded);
}

/// Quantiza um grupo de 32 floats: grava 32 `int8` em `dst` e o expoente em `scale_out`.
///
/// Espelha `gpu::kv_quant::quantize_i8_group32`: escala `2^ceil(log2(max_abs / 127))`,
/// limitada a `-126..=126`, e `0` (escala unitária) quando `max_abs <= 0` ou é NaN.
inline void pkvi8_quantize_group(device const float* src, device int8_t* dst, device int8_t* scale_out) {
    float max_abs = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < PKVI8_GROUP; ++j) {
        max_abs = fmax(max_abs, fabs(src[j]));
    }

    int exponent = 0;
    if (max_abs > 0.0f && max_abs < INFINITY) {
        // NaN falha na comparação acima e também cai em escala unitária.
        const int e = (int)ceil(log2(max_abs / 127.0f));
        exponent = clamp(e, -126, 126);
    }

    const float inv_scale = exp2((float)(-exponent));
    *scale_out = (int8_t)exponent;

    #pragma unroll
    for (uint j = 0u; j < PKVI8_GROUP; ++j) {
        const float scaled = round(src[j] * inv_scale);
        dst[j] = (int8_t)clamp(scaled, -127.0f, 127.0f);
    }
}

/// Anexa `rows` novos vetores K/V (F32) no armazenamento paginado int8 a partir de `pos0`.
///
/// 1 thread por `(row, kv_head, group_idx)`: lê 32 floats, calcula `max_abs`, grava o
/// expoente do grupo e os 32 valores quantizados.
kernel void k_paged_kv_append_i8(
    device const float*   k_in        [[buffer(0)]],
    device const float*   v_in        [[buffer(1)]],
    device int8_t*        k_pages     [[buffer(2)]],
    device int8_t*        v_pages     [[buffer(3)]],
    device int8_t*        k_scales    [[buffer(4)]],
    device int8_t*        v_scales    [[buffer(5)]],
    device const uint32_t* page_table [[buffer(6)]],
    constant uint32_t&    pos0        [[buffer(7)]],
    constant uint32_t&    rows        [[buffer(8)]],
    constant uint32_t&    kv_heads    [[buffer(9)]],
    constant uint32_t&    head_dim    [[buffer(10)]],
    constant uint32_t&    groups      [[buffer(11)]],
    constant uint32_t&    page_tokens [[buffer(12)]],
    uint gid [[thread_position_in_grid]])
{
    const uint width_groups = kv_heads * groups;
    const uint total = rows * width_groups;
    if (gid >= total) return;

    const uint row = gid / width_groups;
    const uint rem = gid - row * width_groups;
    const uint kv_head = rem / groups;
    const uint group_idx = rem - kv_head * groups;

    const uint pos = pos0 + row;
    const uint logical_page = pos / page_tokens;
    const uint in_page = pos - logical_page * page_tokens;
    const uint phys_page = page_table[logical_page];

    const size_t src = size_t(row) * (kv_heads * head_dim)
                     + size_t(kv_head) * head_dim
                     + size_t(group_idx) * PKVI8_GROUP;
    const size_t dst = (size_t(phys_page) * page_tokens + in_page) * (size_t(kv_heads) * head_dim)
                     + size_t(kv_head) * head_dim
                     + size_t(group_idx) * PKVI8_GROUP;
    const size_t scale_dst = ((size_t(phys_page) * page_tokens + in_page) * kv_heads + kv_head) * groups
                           + group_idx;

    pkvi8_quantize_group(k_in + src, k_pages + dst, k_scales + scale_dst);
    pkvi8_quantize_group(v_in + src, v_pages + dst, v_scales + scale_dst);
}

/// SDPA paginado int8 de token único (`head_dim = 256`, 1 simdgroup por query head).
///
/// Cada lane cobre 8 dims (`head_dim / 32 = 8` grupos, logo 4 lanes por grupo de 32):
/// lê seus 8 `int8` de K, multiplica por `exp2((float)k_scales[...])`, faz o dot com
/// `q_lane` via `simd_sum`, aplica softmax online e acumula os 8 `int8` de V com
/// `exp2((float)v_scales[...])`. A saída é F32 arredondado para BF16, igual a
/// `k_paged_sdpa_vector`.
kernel void k_paged_sdpa_vector_i8(
    device const float*   q           [[buffer(0)]],
    device const int8_t*  k_pages     [[buffer(1)]],
    device const int8_t*  v_pages     [[buffer(2)]],
    device const int8_t*  k_scales    [[buffer(3)]],
    device const int8_t*  v_scales    [[buffer(4)]],
    device const uint32_t* page_table [[buffer(5)]],
    device float*         out         [[buffer(6)]],
    constant uint32_t&    heads       [[buffer(7)]],
    constant uint32_t&    kv_heads    [[buffer(8)]],
    constant uint32_t&    kv_len      [[buffer(9)]],
    constant uint32_t&    page_tokens [[buffer(10)]],
    constant uint32_t&    head_dim    [[buffer(11)]],
    constant uint32_t&    groups      [[buffer(12)]],
    constant float&       scale       [[buffer(13)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (tgid >= heads) return;
    const uint gqa = heads / kv_heads;
    const uint kv_head = tgid / gqa;
    const uint dim0 = lane * PKVI8_DIMS_PER_LANE;
    // 8 dims por lane caem dentro de um único grupo de 32: uma escala por lane por token.
    const uint group_idx = dim0 / PKVI8_GROUP;
    const uint q_base = tgid * PKVI8_HEAD_DIM;
    const uint kv_offset = kv_head * PKVI8_HEAD_DIM + dim0;
    const uint kv_stride = kv_heads * PKVI8_HEAD_DIM;
    const uint scale_offset = kv_head * groups + group_idx;
    const uint scale_stride = kv_heads * groups;

    const float4 q0 = *reinterpret_cast<device const float4*>(q + q_base + dim0);
    const float4 q1 = *reinterpret_cast<device const float4*>(q + q_base + dim0 + 4u);
    const float q_lane[PKVI8_DIMS_PER_LANE] = {
        scale * q0.x, scale * q0.y, scale * q0.z, scale * q0.w,
        scale * q1.x, scale * q1.y, scale * q1.z, scale * q1.w,
    };

    float acc[PKVI8_DIMS_PER_LANE] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float running_max = -INFINITY;
    float running_sum = 0.0f;

    const uint n_pages = (kv_len + page_tokens - 1u) / page_tokens;
    for (uint lp = 0u; lp < n_pages; ++lp) {
        const uint phys_page = page_table[lp];
        const uint start_t = lp * page_tokens;
        const uint page_end = min(page_tokens, kv_len - start_t);
        const size_t page_base = size_t(phys_page) * page_tokens * kv_stride + kv_offset;
        const size_t scale_page_base = size_t(phys_page) * page_tokens * scale_stride + scale_offset;

        for (uint t = 0u; t < page_end; ++t) {
            const size_t addr = page_base + size_t(t) * kv_stride;
            const size_t scale_addr = scale_page_base + size_t(t) * scale_stride;

            const float k_scale = exp2((float)k_scales[scale_addr]);
            const char4 k0 = *reinterpret_cast<device const char4*>(k_pages + addr);
            const char4 k1 = *reinterpret_cast<device const char4*>(k_pages + addr + 4u);
            float p = 0.0f;
            p += q_lane[0] * ((float)k0.x * k_scale);
            p += q_lane[1] * ((float)k0.y * k_scale);
            p += q_lane[2] * ((float)k0.z * k_scale);
            p += q_lane[3] * ((float)k0.w * k_scale);
            p += q_lane[4] * ((float)k1.x * k_scale);
            p += q_lane[5] * ((float)k1.y * k_scale);
            p += q_lane[6] * ((float)k1.z * k_scale);
            p += q_lane[7] * ((float)k1.w * k_scale);
            const float score = simd_sum(p);

            float weight;
            if (score > running_max) {
                const float factor = (running_max > -INFINITY)
                    ? metal::precise::exp(running_max - score)
                    : 0.0f;
                running_sum *= factor;
                #pragma unroll
                for (uint j = 0u; j < PKVI8_DIMS_PER_LANE; ++j) acc[j] *= factor;
                running_max = score;
                weight = 1.0f;
            } else {
                weight = metal::precise::exp(score - running_max);
            }
            running_sum += weight;

            const float v_scale = exp2((float)v_scales[scale_addr]);
            const char4 v0 = *reinterpret_cast<device const char4*>(v_pages + addr);
            const char4 v1 = *reinterpret_cast<device const char4*>(v_pages + addr + 4u);
            acc[0] += weight * ((float)v0.x * v_scale);
            acc[1] += weight * ((float)v0.y * v_scale);
            acc[2] += weight * ((float)v0.z * v_scale);
            acc[3] += weight * ((float)v0.w * v_scale);
            acc[4] += weight * ((float)v1.x * v_scale);
            acc[5] += weight * ((float)v1.y * v_scale);
            acc[6] += weight * ((float)v1.z * v_scale);
            acc[7] += weight * ((float)v1.w * v_scale);
        }
    }

    const float inv_sum = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
    device float* dst = out + q_base + dim0;
    #pragma unroll
    for (uint j = 0u; j < PKVI8_DIMS_PER_LANE; ++j) {
        dst[j] = pkvi8_round_bf16(acc[j] * inv_sum);
    }
}
