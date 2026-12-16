// IDXb/IDXd (T-IDX) — indexer QSA na GPU: pooling de blocos, pontuação, top-k e preparação.
//
// Oráculo: `model::qsa_indexer` (CPU, em f32), provado contra `qwen4_exp.py`
// com as capturas de `engine/scripts/capture_idxa_indexer.py`.
//
// Versão otimizada (SIMD + radix select + fusão prep/pool):
// - `k_index_pool` e `k_index_prepare`: 1 simdgroup (32 lanes) por bloco/cabeça,
//   cada lane segura 4 dims `(l, l+32, l+64, l+96)` em registradores (pares de RoPE
//   na mesma lane, zero shuffles, 1 `pow`/`sin`/`cos` paralelo por lane, 1 escrita).
// - `k_index_prep_pool`: funde `split_qk + prepare + pool` em M=1 (5 SGs em paralelo).
// - `k_index_score`: 4 SGs/TG (32 blocos/TG), `q` em registradores por lane (zero
//   memória compartilhada, zero barreiras), leitura coalescente `float4` de `pooled`
//   uma única vez para as 4 cabeças.
// - `k_index_topk_parallel`: fast path para `finite <= top_k`, radix select 8-bit MSB
//   em 4 passagens (chaves em registradores até 2048 blocos) e coleta paralela por
//   prefix sum em blocos contíguos (saída já em ordem cronológica, zero ordenação,
//   zero fallback serial em empates).

#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)

/// Arredonda para bf16 e volta para f32 (round-to-nearest-even), como o oráculo.
inline float index_round_bf16(float value) {
    if (!isfinite(value)) {
        return value;
    }
    const uint bits = as_type<uint>(value);
    const uint lsb = (bits >> 16) & 1u;
    const uint rounded = (bits + 0x7fffu + lsb) & 0xffff0000u;
    return as_type<float>(rounded);
}

/// bf16 (bits) para f32, como o `astype(float32)` da referência.
inline float index_bf16(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

/// Chave monotônica do valor f32 finito (`0u` para não-finitos).
/// Todo f32 finito tem chave >= 0x00800000u (`-FLT_MAX`), logo `0u` é sentinela exata.
inline uint index_finite_key(float value) {
    if (!isfinite(value)) {
        return 0u;
    }
    const uint bits = as_type<uint>(value);
    return (bits & 0x80000000u) != 0u ? ~bits : (bits | 0x80000000u);
}

/// Blocos pontuados por threadgroup em `k_index_score` (4 SGs × 8 blocos).
constant constexpr uint INDEX_SCORE_BLOCKS_PER_TG = 32;
/// Threads por linha do top-k paralelo (8 SGs × 32 lanes).
constant constexpr uint TOPK_THREADS = 256;

/// Pooling de blocos completos: média em f32, arredonda para bf16, RMSNorm,
/// RoPE parcial na posição do início do bloco, arredonda de novo.
///
/// 1 simdgroup (32 lanes) por bloco. Para `head_dim == 128, rotary_dim == 64`
/// cada lane processa `(l, l+32, l+64, l+96)` inteiramente em registradores.
kernel void k_index_pool(
    device const float*  raw_keys     [[buffer(0)]],
    device const ushort* norm_weight  [[buffer(1)]],
    device float*        pooled       [[buffer(2)]],
    constant uint&       n_blocks     [[buffer(3)]],
    constant uint&       ratio        [[buffer(4)]],
    constant uint&       head_dim     [[buffer(5)]],
    constant uint&       rotary_dim   [[buffer(6)]],
    constant float&      rope_theta   [[buffer(7)]],
    constant float&      eps          [[buffer(8)]],
    constant uint&       block_offset [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (tgid >= n_blocks) {
        return;
    }
    const uint blk = block_offset + tgid;
    device float* out = pooled + blk * head_dim;
    const uint base = blk * ratio * head_dim;

    if (head_dim == 128u && rotary_dim == 64u) {
        const uint d0 = lane;
        const uint d1 = lane + 32u;
        const uint d2 = lane + 64u;
        const uint d3 = lane + 96u;

        float s0 = 0.0f;
        float s1 = 0.0f;
        float s2 = 0.0f;
        float s3 = 0.0f;
        for (uint t = 0u; t < ratio; ++t) {
            const uint row_base = base + t * 128u;
            s0 += raw_keys[row_base + d0];
            s1 += raw_keys[row_base + d1];
            s2 += raw_keys[row_base + d2];
            s3 += raw_keys[row_base + d3];
        }
        const float inv_ratio = 1.0f / float(ratio);
        float v0 = index_round_bf16(s0 * inv_ratio);
        float v1 = index_round_bf16(s1 * inv_ratio);
        float v2 = index_round_bf16(s2 * inv_ratio);
        float v3 = index_round_bf16(s3 * inv_ratio);

        const float sq = ((v0 * v0 + v1 * v1) + v2 * v2) + v3 * v3;
        const float scale = rsqrt(simd_sum(sq) / 128.0f + eps);

        v0 = v0 * scale * index_bf16(norm_weight[d0]);
        v1 = v1 * scale * index_bf16(norm_weight[d1]);
        v2 = v2 * scale * index_bf16(norm_weight[d2]);
        v3 = v3 * scale * index_bf16(norm_weight[d3]);

        const float exponent = (2.0f * float(lane)) / 64.0f;
        const float angle = float(blk * ratio) * pow(rope_theta, -exponent);
        const float s = sin(angle);
        const float c = cos(angle);
        const float r0 = v0 * c - v1 * s;
        const float r1 = v0 * s + v1 * c;

        out[d0] = index_round_bf16(r0);
        out[d1] = index_round_bf16(r1);
        out[d2] = index_round_bf16(v2);
        out[d3] = index_round_bf16(v3);
        return;
    }

    // Fallback genérico para geometrias de teste fora de (128, 64).
    if (lane != 0u) {
        return;
    }
    for (uint d = 0u; d < head_dim; ++d) {
        float sum = 0.0f;
        for (uint t = 0u; t < ratio; ++t) {
            sum += raw_keys[base + t * head_dim + d];
        }
        out[d] = index_round_bf16(sum / float(ratio));
    }
    float squares = 0.0f;
    for (uint d = 0u; d < head_dim; ++d) {
        squares += out[d] * out[d];
    }
    const float scale = rsqrt(squares / float(head_dim) + eps);
    for (uint d = 0u; d < head_dim; ++d) {
        out[d] = out[d] * scale * index_bf16(norm_weight[d]);
    }
    const uint rot_half = rotary_dim / 2u;
    const uint blk_start = blk * ratio;
    for (uint i = 0u; i < rot_half; ++i) {
        const float exponent = (2.0f * float(i)) / float(rotary_dim);
        const float angle = float(blk_start) * pow(rope_theta, -exponent);
        const float s = sin(angle);
        const float c = cos(angle);
        const float x1 = out[i];
        const float x2 = out[i + rot_half];
        out[i] = x1 * c - x2 * s;
        out[i + rot_half] = x1 * s + x2 * c;
    }
    for (uint d = 0u; d < head_dim; ++d) {
        out[d] = index_round_bf16(out[d]);
    }
}

/// Pontuação de cada bloco para uma consulta.
///
/// 4 simdgroups (128 threads) por TG, cobrindo `INDEX_SCORE_BLOCKS_PER_TG = 32`
/// blocos por TG (8 blocos/SG). No caminho rápido (`head_dim == 128, n_heads == 4`),
/// cada lane guarda `float4` das 4 cabeças de `q` em registradores (zero shared,
/// zero barreiras) e lê `pooled` uma única vez de forma coalescente (`float4`/lane).
kernel void k_index_score(
    device const float* q         [[buffer(0)]],
    device const float* pooled    [[buffer(1)]],
    device float*       scores    [[buffer(2)]],
    constant uint&      rows      [[buffer(3)]],
    constant uint&      n_heads   [[buffer(4)]],
    constant uint&      head_dim  [[buffer(5)]],
    constant uint&      n_blocks  [[buffer(6)]],
    constant uint&      ratio     [[buffer(7)]],
    constant uint&      pos_start [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (n_blocks == 0u || rows == 0u) {
        return;
    }
    const uint tg_per_row = (n_blocks + INDEX_SCORE_BLOCKS_PER_TG - 1u) / INDEX_SCORE_BLOCKS_PER_TG;
    const uint row = tgid / tg_per_row;
    if (row >= rows) {
        return;
    }
    const uint blk_base = (tgid - row * tg_per_row) * INDEX_SCORE_BLOCKS_PER_TG;
    const uint query_pos = pos_start + row;
    const uint visible = (query_pos + 1u) / ratio;
    const float inv_sqrt_d = rsqrt(float(head_dim));
    device float* row_scores = scores + row * n_blocks;

    if (head_dim == 128u && n_heads == 4u) {
        device const float4* q4 = reinterpret_cast<device const float4*>(q + row * 512u);
        const float4 q0 = q4[0u * 32u + lane];
        const float4 q1 = q4[1u * 32u + lane];
        const float4 q2 = q4[2u * 32u + lane];
        const float4 q3 = q4[3u * 32u + lane];
        device const float4* pooled4 = reinterpret_cast<device const float4*>(pooled);

        // Cada SG pontua 8 blocos contíguos em pares de 2 (ILP nas cargas de `pooled`
        // + escritas contíguas em `scores`, 100% bit-idêntico ao caminho anterior).
        const uint sg_blk0 = blk_base + sgid * 8u;
        const uint full_end = min(n_blocks, visible);
        if (sg_blk0 + 8u <= full_end) {
            #pragma unroll
            for (uint pair = 0u; pair < 8u; pair += 2u) {
                const uint b0 = sg_blk0 + pair;
                const uint b1 = b0 + 1u;
                const float4 kv0 = pooled4[b0 * 32u + lane];
                const float4 kv1 = pooled4[b1 * 32u + lane];

                const float p00 = ((q0.x * kv0.x + q0.y * kv0.y) + q0.z * kv0.z) + q0.w * kv0.w;
                const float p01 = ((q1.x * kv0.x + q1.y * kv0.y) + q1.z * kv0.z) + q1.w * kv0.w;
                const float p02 = ((q2.x * kv0.x + q2.y * kv0.y) + q2.z * kv0.z) + q2.w * kv0.w;
                const float p03 = ((q3.x * kv0.x + q3.y * kv0.y) + q3.z * kv0.z) + q3.w * kv0.w;

                const float p10 = ((q0.x * kv1.x + q0.y * kv1.y) + q0.z * kv1.z) + q0.w * kv1.w;
                const float p11 = ((q1.x * kv1.x + q1.y * kv1.y) + q1.z * kv1.z) + q1.w * kv1.w;
                const float p12 = ((q2.x * kv1.x + q2.y * kv1.y) + q2.z * kv1.z) + q2.w * kv1.w;
                const float p13 = ((q3.x * kv1.x + q3.y * kv1.y) + q3.z * kv1.z) + q3.w * kv1.w;

                const float d00 = simd_sum(p00);
                const float d01 = simd_sum(p01);
                const float d02 = simd_sum(p02);
                const float d03 = simd_sum(p03);

                const float d10 = simd_sum(p10);
                const float d11 = simd_sum(p11);
                const float d12 = simd_sum(p12);
                const float d13 = simd_sum(p13);

                if (lane == 0u) {
                    const float t0 = ((max(d00, 0.0f) + max(d01, 0.0f)) + max(d02, 0.0f)) + max(d03, 0.0f);
                    const float t1 = ((max(d10, 0.0f) + max(d11, 0.0f)) + max(d12, 0.0f)) + max(d13, 0.0f);
                    row_scores[b0] = t0 * inv_sqrt_d - float(b0) * 1e-12f;
                    row_scores[b1] = t1 * inv_sqrt_d - float(b1) * 1e-12f;
                }
            }
        } else {
            for (uint off = 0u; off < 8u; ++off) {
                const uint blk = sg_blk0 + off;
                if (blk >= n_blocks) {
                    break;
                }
                if (blk >= visible) {
                    if (lane == 0u) {
                        row_scores[blk] = -INFINITY;
                    }
                    continue;
                }
                const float4 kv = pooled4[blk * 32u + lane];
                const float d0 = simd_sum(((q0.x * kv.x + q0.y * kv.y) + q0.z * kv.z) + q0.w * kv.w);
                const float d1 = simd_sum(((q1.x * kv.x + q1.y * kv.y) + q1.z * kv.z) + q1.w * kv.w);
                const float d2 = simd_sum(((q2.x * kv.x + q2.y * kv.y) + q2.z * kv.z) + q2.w * kv.w);
                const float d3 = simd_sum(((q3.x * kv.x + q3.y * kv.y) + q3.z * kv.z) + q3.w * kv.w);
                if (lane == 0u) {
                    const float total =
                        ((max(d0, 0.0f) + max(d1, 0.0f)) + max(d2, 0.0f)) + max(d3, 0.0f);
                    row_scores[blk] = total * inv_sqrt_d - float(blk) * 1e-12f;
                }
            }
        }
        return;
    }

    // Fallback genérico para geometrias fora de (4, 128).
    const uint tid = sgid * 32u + lane;
    if (tid < INDEX_SCORE_BLOCKS_PER_TG) {
        const uint blk = blk_base + tid;
        if (blk < n_blocks) {
            float score = -INFINITY;
            if (blk < visible) {
                float total = 0.0f;
                for (uint head = 0u; head < n_heads; ++head) {
                    const uint q_base = (row * n_heads + head) * head_dim;
                    const uint k_base = blk * head_dim;
                    float dot = 0.0f;
                    for (uint d = 0u; d < head_dim; ++d) {
                        dot += q[q_base + d] * pooled[k_base + d];
                    }
                    total += max(dot, 0.0f);
                }
                score = total / sqrt(float(head_dim));
                score -= float(blk) * 1e-12f;
            }
            row_scores[blk] = score;
        }
    }
}

/// Top-k por consulta, com ids em ordem cronológica.
///
/// Um threadgroup (`TOPK_THREADS = 256`) por linha:
/// 1. Fast path quando `finite <= top_k` (sem radix select nem ordenação).
/// 2. Radix select 8-bit MSB em 4 passagens (chaves em registradores quando
///    `n_blocks <= 2048` = todo o contexto 8K).
/// 3. Coleta paralela por prefix sum sobre fatias contíguas de `blk`: todos os
///    blocos com `key > threshold` mais os primeiros `tie_quota` com
///    `key == threshold`, já escritos em ordem cronológica estrita.
///    Zero ordenação, zero fallback serial em empates, 100% determinístico.
kernel void k_index_topk_parallel(
    device const float* scores   [[buffer(0)]],
    device uint*        ids      [[buffer(1)]],
    device uint*        valid    [[buffer(2)]],
    constant uint&      rows     [[buffer(3)]],
    constant uint&      n_blocks [[buffer(4)]],
    constant uint&      top_k    [[buffer(5)]],
    uint row  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]])
{
    constexpr uint MAX_TOP_K = 512u;
    constexpr uint SIMD_GROUPS = TOPK_THREADS / 32u;
    // T-IDX (IDXf): cobre 8192 blocos (32K de contexto, chunk = 8192/256 = 32)
    // no caminho em registradores. Antes (8) o top-k em 32K caía no caminho que
    // relê `scores` da memória global a cada passada do radix select (6 leituras).
    // O resultado é idêntico bit a bit; só evita o re-read.
    constexpr uint REG_CAP = 32u;

    if (row >= rows || top_k == 0u || top_k > MAX_TOP_K) {
        return;
    }
    device uint* out_ids = ids + row * top_k;
    device uint* out_valid = valid + row * top_k;
    if (n_blocks == 0u) {
        for (uint slot = tid; slot < top_k; slot += TOPK_THREADS) {
            out_ids[slot] = 0u;
            out_valid[slot] = 0u;
        }
        return;
    }

    threadgroup atomic_uint hist[256];
    threadgroup uint sg_sums[SIMD_GROUPS];
    threadgroup uint state[2];

    const device float* row_scores = scores + row * n_blocks;
    const uint chunk = (n_blocks + TOPK_THREADS - 1u) / TOPK_THREADS;
    const uint blk_start = tid * chunk;
    const uint blk_end = min(blk_start + chunk, n_blocks);
    const uint my_len = (blk_end > blk_start) ? (blk_end - blk_start) : 0u;
    const bool cached = (chunk <= REG_CAP);

    uint reg_keys[REG_CAP];
    uint local_finite = 0u;
    if (cached) {
        for (uint i = 0u; i < my_len; ++i) {
            const uint k = index_finite_key(row_scores[blk_start + i]);
            reg_keys[i] = k;
            if (k != 0u) {
                ++local_finite;
            }
        }
    } else {
        for (uint blk = blk_start; blk < blk_end; ++blk) {
            if (isfinite(row_scores[blk])) {
                ++local_finite;
            }
        }
    }

    const uint finite_sg = simd_sum(local_finite);
    if (lane == 0u) {
        sg_sums[sgid] = finite_sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint total_finite = 0u;
    #pragma unroll
    for (uint g = 0u; g < SIMD_GROUPS; ++g) {
        total_finite += sg_sums[g];
    }

    // Fast path 0: nenhum bloco finito.
    if (total_finite == 0u) {
        for (uint slot = tid; slot < top_k; slot += TOPK_THREADS) {
            out_ids[slot] = 0u;
            out_valid[slot] = 0u;
        }
        return;
    }

    // Fast path 1: todos os blocos são finitos e cabem no top_k (todo pos0 < 2048 em M=1).
    if (total_finite == n_blocks && n_blocks <= top_k) {
        for (uint slot = tid; slot < top_k; slot += TOPK_THREADS) {
            if (slot < n_blocks) {
                out_ids[slot] = slot;
                out_valid[slot] = 1u;
            } else {
                out_ids[slot] = 0u;
                out_valid[slot] = 0u;
            }
        }
        return;
    }

    // Fast path 2: poucos blocos finitos (<= top_k), emite todos em ordem via prefix sum.
    if (total_finite <= top_k) {
        const uint in_sg = simd_prefix_exclusive_sum(local_finite);
        uint sg_base = 0u;
        for (uint g = 0u; g < sgid; ++g) {
            sg_base += sg_sums[g];
        }
        uint out_pos = sg_base + in_sg;
        if (cached) {
            for (uint i = 0u; i < my_len; ++i) {
                if (reg_keys[i] != 0u) {
                    out_ids[out_pos] = blk_start + i;
                    out_valid[out_pos] = 1u;
                    ++out_pos;
                }
            }
        } else {
            for (uint blk = blk_start; blk < blk_end; ++blk) {
                if (isfinite(row_scores[blk])) {
                    out_ids[out_pos] = blk;
                    out_valid[out_pos] = 1u;
                    ++out_pos;
                }
            }
        }
        for (uint slot = total_finite + tid; slot < top_k; slot += TOPK_THREADS) {
            out_ids[slot] = 0u;
            out_valid[slot] = 0u;
        }
        return;
    }

    // Caminho geral (`total_finite > top_k`): radix select 8-bit MSB em 4 passagens.
    uint prefix = 0u;
    uint rem = top_k;
    for (uint pass = 0u; pass < 4u; ++pass) {
        const uint shift = 24u - pass * 8u;
        const uint mask = (pass == 0u) ? 0u : (0xffffffffu << (shift + 8u));
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (cached) {
            for (uint i = 0u; i < my_len; ++i) {
                const uint k = reg_keys[i];
                if (k != 0u && (k & mask) == prefix) {
                    const uint bucket = (k >> shift) & 0xffu;
                    atomic_fetch_add_explicit(&hist[bucket], 1u, memory_order_relaxed);
                }
            }
        } else {
            for (uint blk = blk_start; blk < blk_end; ++blk) {
                const uint k = index_finite_key(row_scores[blk]);
                if (k != 0u && (k & mask) == prefix) {
                    const uint bucket = (k >> shift) & 0xffu;
                    atomic_fetch_add_explicit(&hist[bucket], 1u, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Redução hierárquica de 256 bins (8 SGs × 32 bins) de cima para baixo.
        const uint c = atomic_load_explicit(&hist[tid], memory_order_relaxed);
        const uint sg_c = simd_sum(c);
        if (lane == 0u) {
            sg_sums[sgid] = sg_c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint above = 0u;
            uint chosen_sg = 0u;
            for (int g = int(SIMD_GROUPS) - 1; g >= 0; --g) {
                const uint s = sg_sums[uint(g)];
                if (above + s >= rem) {
                    chosen_sg = uint(g);
                    break;
                }
                above += s;
            }
            uint chosen_b = chosen_sg * 32u;
            for (int l = 31; l >= 0; --l) {
                const uint b = chosen_sg * 32u + uint(l);
                const uint bc = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (above + bc >= rem) {
                    chosen_b = b;
                    break;
                }
                above += bc;
            }
            state[0] = prefix | (chosen_b << shift);
            state[1] = rem - above;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = state[0];
        rem = state[1];
    }

    const uint threshold = prefix;
    const uint tie_quota = rem;

    // Coleta paralela determinística em ordem cronológica (sem ordenação nem fallback serial).
    uint my_strict = 0u;
    uint my_tie = 0u;
    if (cached) {
        for (uint i = 0u; i < my_len; ++i) {
            const uint k = reg_keys[i];
            if (k > threshold) {
                ++my_strict;
            } else if (k == threshold) {
                ++my_tie;
            }
        }
    } else {
        for (uint blk = blk_start; blk < blk_end; ++blk) {
            const uint k = index_finite_key(row_scores[blk]);
            if (k > threshold) {
                ++my_strict;
            } else if (k == threshold) {
                ++my_tie;
            }
        }
    }

    const uint tie_in_sg = simd_prefix_exclusive_sum(my_tie);
    const uint tie_sg_tot = simd_sum(my_tie);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) {
        sg_sums[sgid] = tie_sg_tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tie_sg_base = 0u;
    for (uint g = 0u; g < sgid; ++g) {
        tie_sg_base += sg_sums[g];
    }
    const uint tie_base = tie_sg_base + tie_in_sg;
    const uint my_taken_ties = (tie_base < tie_quota) ? min(my_tie, tie_quota - tie_base) : 0u;
    const uint my_total = my_strict + my_taken_ties;

    const uint out_in_sg = simd_prefix_exclusive_sum(my_total);
    const uint out_sg_tot = simd_sum(my_total);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) {
        sg_sums[sgid] = out_sg_tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint out_sg_base = 0u;
    for (uint g = 0u; g < sgid; ++g) {
        out_sg_base += sg_sums[g];
    }
    uint out_pos = out_sg_base + out_in_sg;
    uint taken = 0u;

    if (cached) {
        for (uint i = 0u; i < my_len; ++i) {
            const uint k = reg_keys[i];
            if (k > threshold) {
                out_ids[out_pos] = blk_start + i;
                out_valid[out_pos] = 1u;
                ++out_pos;
            } else if (k == threshold && taken < my_taken_ties) {
                out_ids[out_pos] = blk_start + i;
                out_valid[out_pos] = 1u;
                ++out_pos;
                ++taken;
            }
        }
    } else {
        for (uint blk = blk_start; blk < blk_end; ++blk) {
            const uint k = index_finite_key(row_scores[blk]);
            if (k > threshold) {
                out_ids[out_pos] = blk;
                out_valid[out_pos] = 1u;
                ++out_pos;
            } else if (k == threshold && taken < my_taken_ties) {
                out_ids[out_pos] = blk;
                out_valid[out_pos] = 1u;
                ++out_pos;
                ++taken;
            }
        }
    }
}

/// Separa a saída de `index_qk_proj` (`[rows, (n_heads+1) * head_dim]`) em
/// consultas (`[rows, n_heads * head_dim]`) e chaves cruas (`[rows, head_dim]`).
kernel void k_index_split_qk(
    device const float* qk       [[buffer(0)]],
    device float*       q        [[buffer(1)]],
    device float*       k        [[buffer(2)]],
    constant uint&      rows     [[buffer(3)]],
    constant uint&      n_heads  [[buffer(4)]],
    constant uint&      head_dim [[buffer(5)]],
    constant uint&      k_offset [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    const uint q_width = n_heads * head_dim;
    const uint width = q_width + head_dim;
    const uint row = gid / width;
    const uint col = gid % width;
    if (row >= rows) {
        return;
    }
    const float value = qk[row * width + col];
    if (col < q_width) {
        q[row * q_width + col] = value;
    } else {
        k[(k_offset + row) * head_dim + (col - q_width)] = value;
    }
}

/// Prepara as consultas do indexer: RMSNorm por cabeça e RoPE parcial na
/// posição `pos_start + row`. 1 simdgroup (32 lanes) por `(linha, cabeça)`.
kernel void k_index_prepare(
    device const float*  raw         [[buffer(0)]],
    device const ushort* norm_weight [[buffer(1)]],
    device float*        out         [[buffer(2)]],
    constant uint&       rows        [[buffer(3)]],
    constant uint&       n_heads     [[buffer(4)]],
    constant uint&       head_dim    [[buffer(5)]],
    constant uint&       rotary_dim  [[buffer(6)]],
    constant uint&       pos_start   [[buffer(7)]],
    constant float&      rope_theta  [[buffer(8)]],
    constant float&      eps         [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint total = rows * n_heads;
    if (tgid >= total) {
        return;
    }
    const uint row = tgid / n_heads;
    const uint base = tgid * head_dim;
    const uint query_pos = pos_start + row;

    if (head_dim == 128u && rotary_dim == 64u) {
        const uint d0 = lane;
        const uint d1 = lane + 32u;
        const uint d2 = lane + 64u;
        const uint d3 = lane + 96u;

        float v0 = raw[base + d0];
        float v1 = raw[base + d1];
        float v2 = raw[base + d2];
        float v3 = raw[base + d3];

        const float sq = ((v0 * v0 + v1 * v1) + v2 * v2) + v3 * v3;
        const float scale = rsqrt(simd_sum(sq) / 128.0f + eps);

        v0 = v0 * scale * index_bf16(norm_weight[d0]);
        v1 = v1 * scale * index_bf16(norm_weight[d1]);
        v2 = v2 * scale * index_bf16(norm_weight[d2]);
        v3 = v3 * scale * index_bf16(norm_weight[d3]);

        const float exponent = (2.0f * float(lane)) / 64.0f;
        const float angle = float(query_pos) * pow(rope_theta, -exponent);
        const float s = sin(angle);
        const float c = cos(angle);

        device float* line = out + base;
        line[d0] = v0 * c - v1 * s;
        line[d1] = v0 * s + v1 * c;
        line[d2] = v2;
        line[d3] = v3;
        return;
    }

    // Fallback genérico para geometrias fora de (128, 64).
    if (lane != 0u) {
        return;
    }
    device float* line = out + base;
    for (uint d = 0u; d < head_dim; ++d) {
        line[d] = raw[base + d];
    }
    float squares = 0.0f;
    for (uint d = 0u; d < head_dim; ++d) {
        squares += line[d] * line[d];
    }
    const float scale = rsqrt(squares / float(head_dim) + eps);
    for (uint d = 0u; d < head_dim; ++d) {
        line[d] = line[d] * scale * index_bf16(norm_weight[d]);
    }
    const uint rot_half = rotary_dim / 2u;
    for (uint i = 0u; i < rot_half; ++i) {
        const float exponent = (2.0f * float(i)) / float(rotary_dim);
        const float angle = float(query_pos) * pow(rope_theta, -exponent);
        const float s = sin(angle);
        const float c = cos(angle);
        const float x1 = line[i];
        const float x2 = line[i + rot_half];
        line[i] = x1 * c - x2 * s;
        line[i + rot_half] = x1 * s + x2 * c;
    }
}

/// Fusão M=1 de `k_index_split_qk + k_index_prepare + k_index_pool` (`DecodePlan`):
/// 5 simdgroups em paralelo (4 cabeças Q + 1 chave K/pooling).
/// - `tgid < n_heads` (0..3): lê `qk` direto, aplica RMSNorm + RoPE e grava `q_out`
///   (elimina ida e volta em `q_raw`).
/// - `tgid == n_heads` (4): grava `k_cur` em `raw_keys[pos0]` e, quando
///   `(pos0 + 1) % ratio == 0`, já pooleia o bloco recém-fechado usando `k_cur`
///   em registradores + os `ratio - 1` tokens anteriores de `raw_keys`.
kernel void k_index_prep_pool(
    device const float*  qk         [[buffer(0)]],
    device const ushort* q_norm_w   [[buffer(1)]],
    device const ushort* k_norm_w   [[buffer(2)]],
    device float*        q_out      [[buffer(3)]],
    device float*        raw_keys   [[buffer(4)]],
    device float*        pooled     [[buffer(5)]],
    constant uint&       pos0       [[buffer(6)]],
    constant uint&       n_heads    [[buffer(7)]],
    constant uint&       head_dim   [[buffer(8)]],
    constant uint&       rotary_dim [[buffer(9)]],
    constant uint&       ratio      [[buffer(10)]],
    constant float&      rope_theta [[buffer(11)]],
    constant float&      eps        [[buffer(12)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (head_dim != 128u || rotary_dim != 64u) {
        return;
    }
    const uint d0 = lane;
    const uint d1 = lane + 32u;
    const uint d2 = lane + 64u;
    const uint d3 = lane + 96u;
    const float exponent = (2.0f * float(lane)) / 64.0f;

    if (tgid < n_heads) {
        const uint base = tgid * 128u;
        float v0 = qk[base + d0];
        float v1 = qk[base + d1];
        float v2 = qk[base + d2];
        float v3 = qk[base + d3];

        const float sq = ((v0 * v0 + v1 * v1) + v2 * v2) + v3 * v3;
        const float scale = rsqrt(simd_sum(sq) / 128.0f + eps);

        v0 = v0 * scale * index_bf16(q_norm_w[d0]);
        v1 = v1 * scale * index_bf16(q_norm_w[d1]);
        v2 = v2 * scale * index_bf16(q_norm_w[d2]);
        v3 = v3 * scale * index_bf16(q_norm_w[d3]);

        const float angle = float(pos0) * pow(rope_theta, -exponent);
        const float s = sin(angle);
        const float c = cos(angle);

        device float* out = q_out + base;
        out[d0] = v0 * c - v1 * s;
        out[d1] = v0 * s + v1 * c;
        out[d2] = v2;
        out[d3] = v3;
        return;
    }

    if (tgid == n_heads) {
        const uint k_src = n_heads * 128u;
        const float k0 = qk[k_src + d0];
        const float k1 = qk[k_src + d1];
        const float k2 = qk[k_src + d2];
        const float k3 = qk[k_src + d3];

        device float* raw_dst = raw_keys + pos0 * 128u;
        raw_dst[d0] = k0;
        raw_dst[d1] = k1;
        raw_dst[d2] = k2;
        raw_dst[d3] = k3;

        const uint visible = pos0 + 1u;
        if ((visible % ratio) != 0u) {
            return;
        }
        const uint blk = pos0 / ratio;
        const uint blk_base = blk * ratio * 128u;

        float s0 = 0.0f;
        float s1 = 0.0f;
        float s2 = 0.0f;
        float s3 = 0.0f;
        for (uint t = 0u; t + 1u < ratio; ++t) {
            const uint row_base = blk_base + t * 128u;
            s0 += raw_keys[row_base + d0];
            s1 += raw_keys[row_base + d1];
            s2 += raw_keys[row_base + d2];
            s3 += raw_keys[row_base + d3];
        }
        s0 += k0;
        s1 += k1;
        s2 += k2;
        s3 += k3;

        const float inv_ratio = 1.0f / float(ratio);
        float v0 = index_round_bf16(s0 * inv_ratio);
        float v1 = index_round_bf16(s1 * inv_ratio);
        float v2 = index_round_bf16(s2 * inv_ratio);
        float v3 = index_round_bf16(s3 * inv_ratio);

        const float sq = ((v0 * v0 + v1 * v1) + v2 * v2) + v3 * v3;
        const float scale = rsqrt(simd_sum(sq) / 128.0f + eps);

        v0 = v0 * scale * index_bf16(k_norm_w[d0]);
        v1 = v1 * scale * index_bf16(k_norm_w[d1]);
        v2 = v2 * scale * index_bf16(k_norm_w[d2]);
        v3 = v3 * scale * index_bf16(k_norm_w[d3]);

        const float angle = float(blk * ratio) * pow(rope_theta, -exponent);
        const float s = sin(angle);
        const float c = cos(angle);
        const float r0 = v0 * c - v1 * s;
        const float r1 = v0 * s + v1 * c;

        device float* out = pooled + blk * 128u;
        out[d0] = index_round_bf16(r0);
        out[d1] = index_round_bf16(r1);
        out[d2] = index_round_bf16(v2);
        out[d3] = index_round_bf16(v3);
    }
}

/// Top-k serial (referência de paridade e caminho de 1 linha).
kernel void k_index_topk(
    device const float* scores   [[buffer(0)]],
    device uint*        ids      [[buffer(1)]],
    device uint*        valid    [[buffer(2)]],
    constant uint&      rows     [[buffer(3)]],
    constant uint&      n_blocks [[buffer(4)]],
    constant uint&      top_k    [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]])
{
    constexpr uint MAX_TOP_K = 512u;
    if (row >= rows || top_k == 0u || top_k > MAX_TOP_K) {
        return;
    }
    threadgroup float kept_scores[MAX_TOP_K];
    threadgroup uint kept_ids[MAX_TOP_K];

    const device float* row_scores = scores + row * n_blocks;
    uint count = 0u;
    for (uint blk = 0u; blk < n_blocks; ++blk) {
        const float score = row_scores[blk];
        if (!isfinite(score)) {
            continue;
        }
        // Descarta cedo tudo que não entra nem na última vaga.
        if (count == top_k && score <= kept_scores[top_k - 1u]) {
            continue;
        }
        uint slot = (count < top_k) ? count : (top_k - 1u);
        // Acha a posição de inserção (ordem decrescente de pontuação).
        while (slot > 0u && kept_scores[slot - 1u] < score) {
            if (slot < top_k) {
                kept_scores[slot] = kept_scores[slot - 1u];
                kept_ids[slot] = kept_ids[slot - 1u];
            }
            --slot;
        }
        kept_scores[slot] = score;
        kept_ids[slot] = blk;
        if (count < top_k) {
            ++count;
        }
    }

    // Ordem cronológica (o consumidor percorre em ordem, como a referência).
    for (uint i = 1u; i < count; ++i) {
        const uint id = kept_ids[i];
        const float score = kept_scores[i];
        uint j = i;
        while (j > 0u && kept_ids[j - 1u] > id) {
            kept_ids[j] = kept_ids[j - 1u];
            kept_scores[j] = kept_scores[j - 1u];
            --j;
        }
        kept_ids[j] = id;
        kept_scores[j] = score;
    }

    device uint* out_ids = ids + row * top_k;
    device uint* out_valid = valid + row * top_k;
    for (uint slot = 0u; slot < top_k; ++slot) {
        if (slot < count) {
            out_ids[slot] = kept_ids[slot];
            out_valid[slot] = 1u;
        } else {
            out_ids[slot] = 0u;
            out_valid[slot] = 0u;
        }
    }
}

// ============================================================================
// IDXf: Kernels otimizados de scoring BF16 (multi-row), prep+pool multi-row e
// atenção esparsa GQA-8 cooperativa (1-pass e 2-pass com chunks contíguos).
// ============================================================================

constant constexpr uint INDEX_SCORE_BF16_BLOCKS_PER_TG = 64u;
constant constexpr uint INDEX_SCORE_BF16_THREADS = 256u;
constant constexpr uint IDX_QSA_HEAD_DIM = 256u;
constant constexpr uint IDX_QSA_DIMS_PER_LANE = 8u;
constant constexpr uint IDX_SPARSE_2PASS_PARTS = 32u;

inline float idx_sigmoid_bf16(float value) {
    const float exponential = index_round_bf16(exp(abs(value)));
    const float denominator = index_round_bf16(1.0f + exponential);
    const float reciprocal = index_round_bf16(1.0f / denominator);
    if (value < 0.0f) return reciprocal;
    return index_round_bf16(1.0f - reciprocal);
}

inline ushort idx_f32_to_bf16_u16(float value) {
    return ushort(as_type<uint>(index_round_bf16(value)) >> 16);
}

inline float4 idx_unpack_bf16_4(ushort4 w) {
    return float4(
        as_type<float>(uint(w.x) << 16),
        as_type<float>(uint(w.y) << 16),
        as_type<float>(uint(w.z) << 16),
        as_type<float>(uint(w.w) << 16)
    );
}

/// Pooling com escrita simultânea em `pooled` (f32, compatibilidade) e
/// `pooled_bf16` (ushort, 2x menos banda em `k_index_score_bf16`).
kernel void k_index_pool_bf16(
    device const float*  raw_keys     [[buffer(0)]],
    device const ushort* norm_weight  [[buffer(1)]],
    device float*        pooled       [[buffer(2)]],
    device ushort*       pooled_bf16  [[buffer(3)]],
    constant uint&       n_blocks     [[buffer(4)]],
    constant uint&       ratio        [[buffer(5)]],
    constant uint&       head_dim     [[buffer(6)]],
    constant uint&       rotary_dim   [[buffer(7)]],
    constant float&      rope_theta   [[buffer(8)]],
    constant float&      eps          [[buffer(9)]],
    constant uint&       block_offset [[buffer(10)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (tgid >= n_blocks || head_dim != 128u || rotary_dim != 64u) {
        return;
    }
    const uint blk = block_offset + tgid;
    const uint base = blk * ratio * 128u;
    const uint d0 = lane;
    const uint d1 = lane + 32u;
    const uint d2 = lane + 64u;
    const uint d3 = lane + 96u;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint t = 0u; t < ratio; ++t) {
        const uint row_base = base + t * 128u;
        s0 += raw_keys[row_base + d0];
        s1 += raw_keys[row_base + d1];
        s2 += raw_keys[row_base + d2];
        s3 += raw_keys[row_base + d3];
    }
    const float inv_ratio = 1.0f / float(ratio);
    float v0 = index_round_bf16(s0 * inv_ratio);
    float v1 = index_round_bf16(s1 * inv_ratio);
    float v2 = index_round_bf16(s2 * inv_ratio);
    float v3 = index_round_bf16(s3 * inv_ratio);

    const float sq = ((v0 * v0 + v1 * v1) + v2 * v2) + v3 * v3;
    const float scale = rsqrt(simd_sum(sq) / 128.0f + eps);

    v0 = v0 * scale * index_bf16(norm_weight[d0]);
    v1 = v1 * scale * index_bf16(norm_weight[d1]);
    v2 = v2 * scale * index_bf16(norm_weight[d2]);
    v3 = v3 * scale * index_bf16(norm_weight[d3]);

    const float exponent = (2.0f * float(lane)) / 64.0f;
    const float angle = float(blk * ratio) * pow(rope_theta, -exponent);
    const float s = sin(angle);
    const float c = cos(angle);
    const float r0 = index_round_bf16(v0 * c - v1 * s);
    const float r1 = index_round_bf16(v0 * s + v1 * c);
    const float r2 = index_round_bf16(v2);
    const float r3 = index_round_bf16(v3);

    device float* out = pooled + blk * 128u;
    out[d0] = r0;
    out[d1] = r1;
    out[d2] = r2;
    out[d3] = r3;

    device ushort* out16 = pooled_bf16 + blk * 128u;
    out16[d0] = ushort(as_type<uint>(r0) >> 16);
    out16[d1] = ushort(as_type<uint>(r1) >> 16);
    out16[d2] = ushort(as_type<uint>(r2) >> 16);
    out16[d3] = ushort(as_type<uint>(r3) >> 16);
}

/// Multi-row (`rows = 1..4`) fusão de `split_qk + prepare + pool` gravando
/// `pooled` (f32) e `pooled_bf16` (ushort). Grid: `rows * 4 + 1` SGs (32 threads).
kernel void k_index_prep_pool_multi(
    device const float*  qk          [[buffer(0)]],
    device const ushort* q_norm_w    [[buffer(1)]],
    device const ushort* k_norm_w    [[buffer(2)]],
    device float*        q_out       [[buffer(3)]],
    device float*        raw_keys    [[buffer(4)]],
    device float*        pooled      [[buffer(5)]],
    device ushort*       pooled_bf16 [[buffer(6)]],
    constant uint&       pos0        [[buffer(7)]],
    constant uint&       rows        [[buffer(8)]],
    constant uint&       n_heads     [[buffer(9)]],
    constant uint&       head_dim    [[buffer(10)]],
    constant uint&       rotary_dim  [[buffer(11)]],
    constant uint&       ratio       [[buffer(12)]],
    constant float&      rope_theta  [[buffer(13)]],
    constant float&      eps         [[buffer(14)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (head_dim != 128u || rotary_dim != 64u) {
        return;
    }
    const uint d0 = lane;
    const uint d1 = lane + 32u;
    const uint d2 = lane + 64u;
    const uint d3 = lane + 96u;
    const float exponent = (2.0f * float(lane)) / 64.0f;
    const float inv_freq = pow(rope_theta, -exponent);
    const uint q_width = n_heads * 128u;
    const uint qk_width = q_width + 128u;
    const uint total_q = rows * n_heads;

    if (tgid < total_q) {
        const uint row = tgid / n_heads;
        const uint head = tgid - row * n_heads;
        const uint base = row * qk_width + head * 128u;
        float v0 = qk[base + d0];
        float v1 = qk[base + d1];
        float v2 = qk[base + d2];
        float v3 = qk[base + d3];

        const float sq = ((v0 * v0 + v1 * v1) + v2 * v2) + v3 * v3;
        const float scale = rsqrt(simd_sum(sq) / 128.0f + eps);

        v0 = v0 * scale * index_bf16(q_norm_w[d0]);
        v1 = v1 * scale * index_bf16(q_norm_w[d1]);
        v2 = v2 * scale * index_bf16(q_norm_w[d2]);
        v3 = v3 * scale * index_bf16(q_norm_w[d3]);

        const float angle = float(pos0 + row) * inv_freq;
        const float s = sin(angle);
        const float c = cos(angle);

        device float* out = q_out + (row * n_heads + head) * 128u;
        out[d0] = v0 * c - v1 * s;
        out[d1] = v0 * s + v1 * c;
        out[d2] = v2;
        out[d3] = v3;
        return;
    }

    if (tgid == total_q) {
        const float inv_ratio = 1.0f / float(ratio);
        const float kw0 = index_bf16(k_norm_w[d0]);
        const float kw1 = index_bf16(k_norm_w[d1]);
        const float kw2 = index_bf16(k_norm_w[d2]);
        const float kw3 = index_bf16(k_norm_w[d3]);

        for (uint r = 0u; r < rows; ++r) {
            const uint pos = pos0 + r;
            const uint k_src = r * qk_width + q_width;
            const float k0 = qk[k_src + d0];
            const float k1 = qk[k_src + d1];
            const float k2 = qk[k_src + d2];
            const float k3 = qk[k_src + d3];

            device float* raw_dst = raw_keys + pos * 128u;
            raw_dst[d0] = k0;
            raw_dst[d1] = k1;
            raw_dst[d2] = k2;
            raw_dst[d3] = k3;

            const uint visible = pos + 1u;
            if ((visible % ratio) == 0u) {
                const uint blk = pos / ratio;
                const uint blk_base = blk * ratio * 128u;
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                for (uint t = 0u; t + 1u < ratio; ++t) {
                    const uint row_base = blk_base + t * 128u;
                    s0 += raw_keys[row_base + d0];
                    s1 += raw_keys[row_base + d1];
                    s2 += raw_keys[row_base + d2];
                    s3 += raw_keys[row_base + d3];
                }
                s0 += k0; s1 += k1; s2 += k2; s3 += k3;

                float v0 = index_round_bf16(s0 * inv_ratio);
                float v1 = index_round_bf16(s1 * inv_ratio);
                float v2 = index_round_bf16(s2 * inv_ratio);
                float v3 = index_round_bf16(s3 * inv_ratio);

                const float sq = ((v0 * v0 + v1 * v1) + v2 * v2) + v3 * v3;
                const float scale = rsqrt(simd_sum(sq) / 128.0f + eps);

                v0 = v0 * scale * kw0;
                v1 = v1 * scale * kw1;
                v2 = v2 * scale * kw2;
                v3 = v3 * scale * kw3;

                const float angle = float(blk * ratio) * inv_freq;
                const float s = sin(angle);
                const float c = cos(angle);
                const float r0 = index_round_bf16(v0 * c - v1 * s);
                const float r1 = index_round_bf16(v0 * s + v1 * c);
                const float r2 = index_round_bf16(v2);
                const float r3 = index_round_bf16(v3);

                device float* out = pooled + blk * 128u;
                out[d0] = r0; out[d1] = r1; out[d2] = r2; out[d3] = r3;
                device ushort* out16 = pooled_bf16 + blk * 128u;
                out16[d0] = ushort(as_type<uint>(r0) >> 16);
                out16[d1] = ushort(as_type<uint>(r1) >> 16);
                out16[d2] = ushort(as_type<uint>(r2) >> 16);
                out16[d3] = ushort(as_type<uint>(r3) >> 16);
            }
        }
    }
}

/// Pontuação otimizada de blocos lendo `pooled_bf16` (2x menos tráfego de DRAM,
/// 100% bit-idêntica a `k_index_score` pois `pooled` já é arredondado em BF16).
///
/// 8 simdgroups (256 threads) por TG cobrindo `INDEX_SCORE_BF16_BLOCKS_PER_TG = 64`
/// blocos. Para `rows = 1..4` (decode e verify), lê `pooled_bf16` UMA ÚNICA VEZ
/// para todas as consultas simultaneamente (economia de 2x em M=1 e 6x-8x em verify).
kernel void k_index_score_bf16(
    device const float*  q           [[buffer(0)]],
    device const ushort* pooled_bf16 [[buffer(1)]],
    device float*        scores      [[buffer(2)]],
    constant uint&       rows        [[buffer(3)]],
    constant uint&       n_heads     [[buffer(4)]],
    constant uint&       head_dim    [[buffer(5)]],
    constant uint&       n_blocks    [[buffer(6)]],
    constant uint&       ratio       [[buffer(7)]],
    constant uint&       pos_start   [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (n_blocks == 0u || rows == 0u || head_dim != 128u || n_heads != 4u) {
        return;
    }
    const uint blk_base = tgid * INDEX_SCORE_BF16_BLOCKS_PER_TG;
    const uint sg_blk0 = blk_base + sgid * 8u;
    // IDXg: no caminho multi-linha TODOS os simdgroups precisam carregar
    // `q_sh` e chegar à barreira; o early-return antes dela deixava parte de
    // `q_sh` (linha 1 com rows = 3) sem carregar no último threadgroup.
    const bool sg_active = sg_blk0 < n_blocks;
    const float inv_sqrt_d = rsqrt(128.0f);
    device const ushort4* pooled4 = reinterpret_cast<device const ushort4*>(pooled_bf16);

    if (rows == 1u) {
        if (!sg_active) {
            return;
        }
        device const float4* q4 = reinterpret_cast<device const float4*>(q);
        const float4 q0 = q4[0u * 32u + lane];
        const float4 q1 = q4[1u * 32u + lane];
        const float4 q2 = q4[2u * 32u + lane];
        const float4 q3 = q4[3u * 32u + lane];
        const uint visible = (pos_start + 1u) / ratio;
        const uint full_end = min(n_blocks, visible);

        if (sg_blk0 + 8u <= full_end) {
            #pragma unroll
            for (uint pair = 0u; pair < 8u; pair += 2u) {
                const uint b0 = sg_blk0 + pair;
                const uint b1 = b0 + 1u;
                const float4 kv0 = idx_unpack_bf16_4(pooled4[b0 * 32u + lane]);
                const float4 kv1 = idx_unpack_bf16_4(pooled4[b1 * 32u + lane]);

                const float p00 = ((q0.x * kv0.x + q0.y * kv0.y) + q0.z * kv0.z) + q0.w * kv0.w;
                const float p01 = ((q1.x * kv0.x + q1.y * kv0.y) + q1.z * kv0.z) + q1.w * kv0.w;
                const float p02 = ((q2.x * kv0.x + q2.y * kv0.y) + q2.z * kv0.z) + q2.w * kv0.w;
                const float p03 = ((q3.x * kv0.x + q3.y * kv0.y) + q3.z * kv0.z) + q3.w * kv0.w;

                const float p10 = ((q0.x * kv1.x + q0.y * kv1.y) + q0.z * kv1.z) + q0.w * kv1.w;
                const float p11 = ((q1.x * kv1.x + q1.y * kv1.y) + q1.z * kv1.z) + q1.w * kv1.w;
                const float p12 = ((q2.x * kv1.x + q2.y * kv1.y) + q2.z * kv1.z) + q2.w * kv1.w;
                const float p13 = ((q3.x * kv1.x + q3.y * kv1.y) + q3.z * kv1.z) + q3.w * kv1.w;

                const float d00 = simd_sum(p00);
                const float d01 = simd_sum(p01);
                const float d02 = simd_sum(p02);
                const float d03 = simd_sum(p03);

                const float d10 = simd_sum(p10);
                const float d11 = simd_sum(p11);
                const float d12 = simd_sum(p12);
                const float d13 = simd_sum(p13);

                if (lane == 0u) {
                    const float t0 = ((max(d00, 0.0f) + max(d01, 0.0f)) + max(d02, 0.0f)) + max(d03, 0.0f);
                    const float t1 = ((max(d10, 0.0f) + max(d11, 0.0f)) + max(d12, 0.0f)) + max(d13, 0.0f);
                    scores[b0] = t0 * inv_sqrt_d - float(b0) * 1e-12f;
                    scores[b1] = t1 * inv_sqrt_d - float(b1) * 1e-12f;
                }
            }
        } else {
            for (uint off = 0u; off < 8u; ++off) {
                const uint blk = sg_blk0 + off;
                if (blk >= n_blocks) break;
                if (blk >= visible) {
                    if (lane == 0u) scores[blk] = -INFINITY;
                    continue;
                }
                const float4 kv = idx_unpack_bf16_4(pooled4[blk * 32u + lane]);
                const float d0 = simd_sum(((q0.x * kv.x + q0.y * kv.y) + q0.z * kv.z) + q0.w * kv.w);
                const float d1 = simd_sum(((q1.x * kv.x + q1.y * kv.y) + q1.z * kv.z) + q1.w * kv.w);
                const float d2 = simd_sum(((q2.x * kv.x + q2.y * kv.y) + q2.z * kv.z) + q2.w * kv.w);
                const float d3 = simd_sum(((q3.x * kv.x + q3.y * kv.y) + q3.z * kv.z) + q3.w * kv.w);
                if (lane == 0u) {
                    const float total = ((max(d0, 0.0f) + max(d1, 0.0f)) + max(d2, 0.0f)) + max(d3, 0.0f);
                    scores[blk] = total * inv_sqrt_d - float(blk) * 1e-12f;
                }
            }
        }
        return;
    }

    // Multi-row (verify rows = 2..4): carrega todas as queries em shared memory
    // e lê `pooled_bf16` uma única vez para todas as linhas, com unroll em pares.
    const uint clamped_rows = min(rows, 4u);
    threadgroup float4 q_sh[4][4][32];
    const uint tid = sgid * 32u + lane;
    device const float4* q_all4 = reinterpret_cast<device const float4*>(q);
    for (uint idx = tid; idx < clamped_rows * 128u; idx += INDEX_SCORE_BF16_THREADS) {
        const uint r = idx >> 7;
        const uint rem = idx & 127u;
        const uint h = rem >> 5;
        const uint l = rem & 31u;
        q_sh[r][h][l] = q_all4[idx];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg_active) {
        return;
    }

    const uint min_visible = (pos_start + 1u) / ratio;
    const uint full_end = min(n_blocks, min_visible);
    if (sg_blk0 + 8u <= full_end) {
        #pragma unroll
        for (uint pair = 0u; pair < 8u; pair += 2u) {
            const uint b0 = sg_blk0 + pair;
            const uint b1 = b0 + 1u;
            const float4 kv0 = idx_unpack_bf16_4(pooled4[b0 * 32u + lane]);
            const float4 kv1 = idx_unpack_bf16_4(pooled4[b1 * 32u + lane]);
            for (uint r = 0u; r < clamped_rows; ++r) {
                const float4 q0 = q_sh[r][0][lane];
                const float4 q1 = q_sh[r][1][lane];
                const float4 q2 = q_sh[r][2][lane];
                const float4 q3 = q_sh[r][3][lane];

                const float d00 = simd_sum(((q0.x * kv0.x + q0.y * kv0.y) + q0.z * kv0.z) + q0.w * kv0.w);
                const float d01 = simd_sum(((q1.x * kv0.x + q1.y * kv0.y) + q1.z * kv0.z) + q1.w * kv0.w);
                const float d02 = simd_sum(((q2.x * kv0.x + q2.y * kv0.y) + q2.z * kv0.z) + q2.w * kv0.w);
                const float d03 = simd_sum(((q3.x * kv0.x + q3.y * kv0.y) + q3.z * kv0.z) + q3.w * kv0.w);

                const float d10 = simd_sum(((q0.x * kv1.x + q0.y * kv1.y) + q0.z * kv1.z) + q0.w * kv1.w);
                const float d11 = simd_sum(((q1.x * kv1.x + q1.y * kv1.y) + q1.z * kv1.z) + q1.w * kv1.w);
                const float d12 = simd_sum(((q2.x * kv1.x + q2.y * kv1.y) + q2.z * kv1.z) + q2.w * kv1.w);
                const float d13 = simd_sum(((q3.x * kv1.x + q3.y * kv1.y) + q3.z * kv1.z) + q3.w * kv1.w);

                if (lane == 0u) {
                    const float t0 = ((max(d00, 0.0f) + max(d01, 0.0f)) + max(d02, 0.0f)) + max(d03, 0.0f);
                    const float t1 = ((max(d10, 0.0f) + max(d11, 0.0f)) + max(d12, 0.0f)) + max(d13, 0.0f);
                    scores[r * n_blocks + b0] = t0 * inv_sqrt_d - float(b0) * 1e-12f;
                    scores[r * n_blocks + b1] = t1 * inv_sqrt_d - float(b1) * 1e-12f;
                }
            }
        }
        return;
    }

    for (uint off = 0u; off < 8u; ++off) {
        const uint blk = sg_blk0 + off;
        if (blk >= n_blocks) break;
        const float4 kv = idx_unpack_bf16_4(pooled4[blk * 32u + lane]);
        for (uint r = 0u; r < clamped_rows; ++r) {
            const uint visible = (pos_start + r + 1u) / ratio;
            if (blk >= visible) {
                if (lane == 0u) scores[r * n_blocks + blk] = -INFINITY;
                continue;
            }
            const float4 q0 = q_sh[r][0][lane];
            const float4 q1 = q_sh[r][1][lane];
            const float4 q2 = q_sh[r][2][lane];
            const float4 q3 = q_sh[r][3][lane];
            const float d0 = simd_sum(((q0.x * kv.x + q0.y * kv.y) + q0.z * kv.z) + q0.w * kv.w);
            const float d1 = simd_sum(((q1.x * kv.x + q1.y * kv.y) + q1.z * kv.z) + q1.w * kv.w);
            const float d2 = simd_sum(((q2.x * kv.x + q2.y * kv.y) + q2.z * kv.z) + q2.w * kv.w);
            const float d3 = simd_sum(((q3.x * kv.x + q3.y * kv.y) + q3.z * kv.z) + q3.w * kv.w);
            if (lane == 0u) {
                const float total = ((max(d0, 0.0f) + max(d1, 0.0f)) + max(d2, 0.0f)) + max(d3, 0.0f);
                scores[r * n_blocks + blk] = total * inv_sqrt_d - float(blk) * 1e-12f;
            }
        }
    }
}

/// Busca binária de `n_valid` no array monotônico `row_valid[0..top_k]` (`1..1, 0..0`).
inline uint idx_count_valid_blocks(device const uint* row_valid, uint top_k) {
    if (top_k == 0u || row_valid[0] == 0u) return 0u;
    if (row_valid[top_k - 1u] != 0u) return top_k;
    uint lo = 0u;
    uint hi = top_k;
    while (lo < hi) {
        const uint mid = (lo + hi) >> 1;
        if (row_valid[mid] != 0u) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

/// Atenção esparsa 1-pass otimizada (zero barreiras, zero shared mem, 8x menos `precise::exp`,
/// busca binária de `n_valid` e unroll de 2 blocos = 8 tokens por iteração).
kernel void k_attn_sparse_gqa(
    device const float*    q           [[buffer(0)]],
    device const uint32_t* kcache      [[buffer(1)]],
    device const uint32_t* vcache      [[buffer(2)]],
    device float*          out         [[buffer(3)]],
    device const uint*     block_ids   [[buffer(4)]],
    device const uint*     block_valid [[buffer(5)]],
    constant uint&         heads       [[buffer(6)]],
    constant uint&         kv_heads    [[buffer(7)]],
    constant uint&         kv_len      [[buffer(8)]],
    constant uint&         q_len       [[buffer(9)]],
    constant uint&         top_k       [[buffer(10)]],
    constant uint&         ratio       [[buffer(11)]],
    constant float&        scale       [[buffer(12)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row = tgid / heads;
    const uint head = tgid - row * heads;
    const uint kv_head = (head * kv_heads) / heads;
    const uint dim0 = lane * IDX_QSA_DIMS_PER_LANE;
    const uint q_base = tgid * IDX_QSA_HEAD_DIM;
    const uint kv_offset_w = (kv_head * IDX_QSA_HEAD_DIM) >> 1;
    const uint kv_stride_w = (kv_heads * IDX_QSA_HEAD_DIM) >> 1;
    const uint lane_w = dim0 >> 1;

    const uint visible = kv_len - q_len + row + 1u;
    const uint complete_blocks = visible / ratio;
    const uint tail_start = complete_blocks * ratio;

    const float4 q0 = *reinterpret_cast<device const float4*>(q + q_base + dim0);
    const float4 q1 = *reinterpret_cast<device const float4*>(q + q_base + dim0 + 4u);
    const float q_lane[IDX_QSA_DIMS_PER_LANE] = {
        scale * q0.x, scale * q0.y, scale * q0.z, scale * q0.w,
        scale * q1.x, scale * q1.y, scale * q1.z, scale * q1.w,
    };

    float acc[IDX_QSA_DIMS_PER_LANE] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float running_max = -INFINITY;
    float running_sum = 0.0f;

    const device uint* row_ids = block_ids + row * top_k;
    const device uint* row_valid = block_valid + row * top_k;
    const uint n_valid = simd_broadcast(lane == 0u ? idx_count_valid_blocks(row_valid, top_k) : 0u, 0u);

    if (ratio == 4u) {
        uint slot = 0u;
        for (; slot + 1u < n_valid; slot += 2u) {
            const uint blk0 = row_ids[slot];
            const uint blk1 = row_ids[slot + 1u];
            const bool ok0 = (blk0 < complete_blocks);
            const bool ok1 = (blk1 < complete_blocks);
            if (!ok0 && !ok1) continue;

            float s[8];
            if (ok0) {
                const uint first0 = blk0 * 4u;
                #pragma unroll
                for (uint b = 0u; b < 4u; ++b) {
                    const uint4 kw = *reinterpret_cast<device const uint4*>(
                        kcache + (first0 + b) * kv_stride_w + kv_offset_w + lane_w);
                    float p = 0.0f;
                    p += q_lane[0] * as_type<float>(kw.x << 16);
                    p += q_lane[1] * as_type<float>(kw.x & 0xFFFF0000u);
                    p += q_lane[2] * as_type<float>(kw.y << 16);
                    p += q_lane[3] * as_type<float>(kw.y & 0xFFFF0000u);
                    p += q_lane[4] * as_type<float>(kw.z << 16);
                    p += q_lane[5] * as_type<float>(kw.z & 0xFFFF0000u);
                    p += q_lane[6] * as_type<float>(kw.w << 16);
                    p += q_lane[7] * as_type<float>(kw.w & 0xFFFF0000u);
                    s[b] = simd_sum(p);
                }
            } else {
                s[0] = -INFINITY; s[1] = -INFINITY; s[2] = -INFINITY; s[3] = -INFINITY;
            }
            if (ok1) {
                const uint first1 = blk1 * 4u;
                #pragma unroll
                for (uint b = 0u; b < 4u; ++b) {
                    const uint4 kw = *reinterpret_cast<device const uint4*>(
                        kcache + (first1 + b) * kv_stride_w + kv_offset_w + lane_w);
                    float p = 0.0f;
                    p += q_lane[0] * as_type<float>(kw.x << 16);
                    p += q_lane[1] * as_type<float>(kw.x & 0xFFFF0000u);
                    p += q_lane[2] * as_type<float>(kw.y << 16);
                    p += q_lane[3] * as_type<float>(kw.y & 0xFFFF0000u);
                    p += q_lane[4] * as_type<float>(kw.z << 16);
                    p += q_lane[5] * as_type<float>(kw.z & 0xFFFF0000u);
                    p += q_lane[6] * as_type<float>(kw.w << 16);
                    p += q_lane[7] * as_type<float>(kw.w & 0xFFFF0000u);
                    s[4u + b] = simd_sum(p);
                }
            } else {
                s[4] = -INFINITY; s[5] = -INFINITY; s[6] = -INFINITY; s[7] = -INFINITY;
            }

            const float m0 = max(max(s[0], s[1]), max(s[2], s[3]));
            const float m1 = max(max(s[4], s[5]), max(s[6], s[7]));
            const float bmax = max(m0, m1);
            if (bmax > running_max) {
                const float factor = (running_max > -INFINITY)
                    ? metal::precise::exp(running_max - bmax)
                    : 0.0f;
                running_sum *= factor;
                #pragma unroll
                for (uint j = 0u; j < IDX_QSA_DIMS_PER_LANE; ++j) acc[j] *= factor;
                running_max = bmax;
            }
            float my_w = 0.0f;
            if (lane < 8u) {
                const bool bok = (lane < 4u) ? ok0 : ok1;
                my_w = bok ? metal::precise::exp(s[lane] - running_max) : 0.0f;
            }
            running_sum += simd_sum(my_w);
            if (ok0) {
                const uint first0 = blk0 * 4u;
                #pragma unroll
                for (uint b = 0u; b < 4u; ++b) {
                    const float wb = simd_broadcast(my_w, b);
                    const uint4 vw = *reinterpret_cast<device const uint4*>(
                        vcache + (first0 + b) * kv_stride_w + kv_offset_w + lane_w);
                    acc[0] += wb * as_type<float>(vw.x << 16);
                    acc[1] += wb * as_type<float>(vw.x & 0xFFFF0000u);
                    acc[2] += wb * as_type<float>(vw.y << 16);
                    acc[3] += wb * as_type<float>(vw.y & 0xFFFF0000u);
                    acc[4] += wb * as_type<float>(vw.z << 16);
                    acc[5] += wb * as_type<float>(vw.z & 0xFFFF0000u);
                    acc[6] += wb * as_type<float>(vw.w << 16);
                    acc[7] += wb * as_type<float>(vw.w & 0xFFFF0000u);
                }
            }
            if (ok1) {
                const uint first1 = blk1 * 4u;
                #pragma unroll
                for (uint b = 0u; b < 4u; ++b) {
                    const float wb = simd_broadcast(my_w, 4u + b);
                    const uint4 vw = *reinterpret_cast<device const uint4*>(
                        vcache + (first1 + b) * kv_stride_w + kv_offset_w + lane_w);
                    acc[0] += wb * as_type<float>(vw.x << 16);
                    acc[1] += wb * as_type<float>(vw.x & 0xFFFF0000u);
                    acc[2] += wb * as_type<float>(vw.y << 16);
                    acc[3] += wb * as_type<float>(vw.y & 0xFFFF0000u);
                    acc[4] += wb * as_type<float>(vw.z << 16);
                    acc[5] += wb * as_type<float>(vw.z & 0xFFFF0000u);
                    acc[6] += wb * as_type<float>(vw.w << 16);
                    acc[7] += wb * as_type<float>(vw.w & 0xFFFF0000u);
                }
            }
        }
        if (slot < n_valid) {
            const uint blk = row_ids[slot];
            if (blk < complete_blocks) {
                const uint first = blk * 4u;
                float s[4];
                #pragma unroll
                for (uint b = 0u; b < 4u; ++b) {
                    const uint4 kw = *reinterpret_cast<device const uint4*>(
                        kcache + (first + b) * kv_stride_w + kv_offset_w + lane_w);
                    float p = 0.0f;
                    p += q_lane[0] * as_type<float>(kw.x << 16);
                    p += q_lane[1] * as_type<float>(kw.x & 0xFFFF0000u);
                    p += q_lane[2] * as_type<float>(kw.y << 16);
                    p += q_lane[3] * as_type<float>(kw.y & 0xFFFF0000u);
                    p += q_lane[4] * as_type<float>(kw.z << 16);
                    p += q_lane[5] * as_type<float>(kw.z & 0xFFFF0000u);
                    p += q_lane[6] * as_type<float>(kw.w << 16);
                    p += q_lane[7] * as_type<float>(kw.w & 0xFFFF0000u);
                    s[b] = simd_sum(p);
                }
                const float bmax = max(max(s[0], s[1]), max(s[2], s[3]));
                if (bmax > running_max) {
                    const float factor = (running_max > -INFINITY)
                        ? metal::precise::exp(running_max - bmax)
                        : 0.0f;
                    running_sum *= factor;
                    #pragma unroll
                    for (uint j = 0u; j < IDX_QSA_DIMS_PER_LANE; ++j) acc[j] *= factor;
                    running_max = bmax;
                }
                const float my_w = (lane < 4u) ? metal::precise::exp(s[lane] - running_max) : 0.0f;
                running_sum += simd_sum(my_w);
                #pragma unroll
                for (uint b = 0u; b < 4u; ++b) {
                    const float wb = simd_broadcast(my_w, b);
                    const uint4 vw = *reinterpret_cast<device const uint4*>(
                        vcache + (first + b) * kv_stride_w + kv_offset_w + lane_w);
                    acc[0] += wb * as_type<float>(vw.x << 16);
                    acc[1] += wb * as_type<float>(vw.x & 0xFFFF0000u);
                    acc[2] += wb * as_type<float>(vw.y << 16);
                    acc[3] += wb * as_type<float>(vw.y & 0xFFFF0000u);
                    acc[4] += wb * as_type<float>(vw.z << 16);
                    acc[5] += wb * as_type<float>(vw.z & 0xFFFF0000u);
                    acc[6] += wb * as_type<float>(vw.w << 16);
                    acc[7] += wb * as_type<float>(vw.w & 0xFFFF0000u);
                }
            }
        }
    } else {
        for (uint slot = 0u; slot < n_valid; ++slot) {
            const uint blk = row_ids[slot];
            if (blk >= complete_blocks) continue;
            const uint first = blk * ratio;
            for (uint t = first; t < first + ratio; ++t) {
                const uint4 kw = *reinterpret_cast<device const uint4*>(
                    kcache + t * kv_stride_w + kv_offset_w + lane_w);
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
                    for (uint j = 0u; j < IDX_QSA_DIMS_PER_LANE; ++j) acc[j] *= factor;
                    running_max = score;
                    weight = 1.0f;
                } else {
                    weight = metal::precise::exp(score - running_max);
                }
                running_sum += weight;
                const uint4 vw = *reinterpret_cast<device const uint4*>(
                    vcache + t * kv_stride_w + kv_offset_w + lane_w);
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
    }

    for (uint t = tail_start; t < visible; ++t) {
        const uint4 kw = *reinterpret_cast<device const uint4*>(
            kcache + t * kv_stride_w + kv_offset_w + lane_w);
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
            for (uint j = 0u; j < IDX_QSA_DIMS_PER_LANE; ++j) acc[j] *= factor;
            running_max = score;
            weight = 1.0f;
        } else {
            weight = metal::precise::exp(score - running_max);
        }
        running_sum += weight;
        const uint4 vw = *reinterpret_cast<device const uint4*>(
            vcache + t * kv_stride_w + kv_offset_w + lane_w);
        acc[0] += weight * as_type<float>(vw.x << 16);
        acc[1] += weight * as_type<float>(vw.x & 0xFFFF0000u);
        acc[2] += weight * as_type<float>(vw.y << 16);
        acc[3] += weight * as_type<float>(vw.y & 0xFFFF0000u);
        acc[4] += weight * as_type<float>(vw.z << 16);
        acc[5] += weight * as_type<float>(vw.z & 0xFFFF0000u);
        acc[6] += weight * as_type<float>(vw.w << 16);
        acc[7] += weight * as_type<float>(vw.w & 0xFFFF0000u);
    }

    const float reciprocal = running_sum > 0.0f ? 1.0f / running_sum : 0.0f;
    device float4* out4 = reinterpret_cast<device float4*>(out + q_base + dim0);
    out4[0] = float4(acc[0] * reciprocal, acc[1] * reciprocal, acc[2] * reciprocal, acc[3] * reciprocal);
    out4[1] = float4(acc[4] * reciprocal, acc[5] * reciprocal, acc[6] * reciprocal, acc[7] * reciprocal);
}

/// IDXm: variante de prefill de `k_attn_sparse_gqa` com K/V na memória do threadgroup.
kernel void k_attn_sparse_gqa_shared(
    device const float*    q           [[buffer(0)]],
    device const uint32_t* kcache      [[buffer(1)]],
    device const uint32_t* vcache      [[buffer(2)]],
    device float*          out         [[buffer(3)]],
    device const uint*     block_ids   [[buffer(4)]],
    device const uint*     block_valid [[buffer(5)]],
    constant uint&         heads       [[buffer(6)]],
    constant uint&         kv_heads    [[buffer(7)]],
    constant uint&         kv_len      [[buffer(8)]],
    constant uint&         q_len       [[buffer(9)]],
    constant uint&         top_k       [[buffer(10)]],
    constant uint&         ratio       [[buffer(11)]],
    constant float&        scale       [[buffer(12)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    // IDXm: um threadgroup por (linha, cabeça KV), um simdgroup por cabeça de
    // consulta do grupo GQA (8). Cada par de blocos (8 tokens) de K/V é lido
    // uma vez da memória do dispositivo para a memória do threadgroup e
    // reutilizado pelas 8 cabeças; a aritmética por cabeça é a mesma de
    // `k_attn_sparse_gqa` (mesmos valores, mesma ordem).
    threadgroup uint32_t sk[8u * (IDX_QSA_HEAD_DIM >> 1)];
    threadgroup uint32_t sv[8u * (IDX_QSA_HEAD_DIM >> 1)];
    const uint group = heads / kv_heads;
    const uint tg_row = tg / kv_heads;
    const uint tgid = tg_row * heads + (tg - tg_row * kv_heads) * group + sg;
    const uint row = tgid / heads;
    const uint head = tgid - row * heads;
    const uint kv_head = (head * kv_heads) / heads;
    const uint dim0 = lane * IDX_QSA_DIMS_PER_LANE;
    const uint q_base = tgid * IDX_QSA_HEAD_DIM;
    const uint kv_offset_w = (kv_head * IDX_QSA_HEAD_DIM) >> 1;
    const uint kv_stride_w = (kv_heads * IDX_QSA_HEAD_DIM) >> 1;
    const uint lane_w = dim0 >> 1;

    const uint visible = kv_len - q_len + row + 1u;
    const uint complete_blocks = visible / ratio;
    const uint tail_start = complete_blocks * ratio;

    const float4 q0 = *reinterpret_cast<device const float4*>(q + q_base + dim0);
    const float4 q1 = *reinterpret_cast<device const float4*>(q + q_base + dim0 + 4u);
    const float q_lane[IDX_QSA_DIMS_PER_LANE] = {
        scale * q0.x, scale * q0.y, scale * q0.z, scale * q0.w,
        scale * q1.x, scale * q1.y, scale * q1.z, scale * q1.w,
    };

    float acc[IDX_QSA_DIMS_PER_LANE] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float running_max = -INFINITY;
    float running_sum = 0.0f;

    const device uint* row_ids = block_ids + row * top_k;
    const device uint* row_valid = block_valid + row * top_k;
    const uint n_valid = simd_broadcast(lane == 0u ? idx_count_valid_blocks(row_valid, top_k) : 0u, 0u);

    if (ratio == 4u) {
        uint slot = 0u;
        for (; slot + 1u < n_valid; slot += 2u) {
            const uint blk0 = row_ids[slot];
            const uint blk1 = row_ids[slot + 1u];
            const bool ok0 = (blk0 < complete_blocks);
            const bool ok1 = (blk1 < complete_blocks);
            if (!ok0 && !ok1) continue;

            // Carga cooperativa: token t (0..7) da cabeça KV, 128 palavras
            // por token; 256 threads x 1 uint4 de K e 1 de V.
            {
                const uint t = tid >> 5u;
                const uint word = (tid & 31u) << 2u;
                const bool ok = (t < 4u) ? ok0 : ok1;
                if (ok) {
                    const uint tok = ((t < 4u) ? blk0 : blk1) * 4u + (t & 3u);
                    const uint src = tok * kv_stride_w + kv_offset_w + word;
                    *reinterpret_cast<threadgroup uint4*>(sk + t * (IDX_QSA_HEAD_DIM >> 1) + word) =
                        *reinterpret_cast<device const uint4*>(kcache + src);
                    *reinterpret_cast<threadgroup uint4*>(sv + t * (IDX_QSA_HEAD_DIM >> 1) + word) =
                        *reinterpret_cast<device const uint4*>(vcache + src);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float s[8];
            if (ok0) {
                const uint first0 = blk0 * 4u;
                #pragma unroll
                for (uint b = 0u; b < 4u; ++b) {
                    const uint4 kw = *reinterpret_cast<threadgroup const uint4*>(
                        sk + b * (IDX_QSA_HEAD_DIM >> 1) + lane_w);
                    float p = 0.0f;
                    p += q_lane[0] * as_type<float>(kw.x << 16);
                    p += q_lane[1] * as_type<float>(kw.x & 0xFFFF0000u);
                    p += q_lane[2] * as_type<float>(kw.y << 16);
                    p += q_lane[3] * as_type<float>(kw.y & 0xFFFF0000u);
                    p += q_lane[4] * as_type<float>(kw.z << 16);
                    p += q_lane[5] * as_type<float>(kw.z & 0xFFFF0000u);
                    p += q_lane[6] * as_type<float>(kw.w << 16);
                    p += q_lane[7] * as_type<float>(kw.w & 0xFFFF0000u);
                    s[b] = simd_sum(p);
                }
            } else {
                s[0] = -INFINITY; s[1] = -INFINITY; s[2] = -INFINITY; s[3] = -INFINITY;
            }
            if (ok1) {
                const uint first1 = blk1 * 4u;
                #pragma unroll
                for (uint b = 0u; b < 4u; ++b) {
                    const uint4 kw = *reinterpret_cast<threadgroup const uint4*>(
                        sk + (4u + b) * (IDX_QSA_HEAD_DIM >> 1) + lane_w);
                    float p = 0.0f;
                    p += q_lane[0] * as_type<float>(kw.x << 16);
                    p += q_lane[1] * as_type<float>(kw.x & 0xFFFF0000u);
                    p += q_lane[2] * as_type<float>(kw.y << 16);
                    p += q_lane[3] * as_type<float>(kw.y & 0xFFFF0000u);
                    p += q_lane[4] * as_type<float>(kw.z << 16);
                    p += q_lane[5] * as_type<float>(kw.z & 0xFFFF0000u);
                    p += q_lane[6] * as_type<float>(kw.w << 16);
                    p += q_lane[7] * as_type<float>(kw.w & 0xFFFF0000u);
                    s[4u + b] = simd_sum(p);
                }
            } else {
                s[4] = -INFINITY; s[5] = -INFINITY; s[6] = -INFINITY; s[7] = -INFINITY;
            }

            const float m0 = max(max(s[0], s[1]), max(s[2], s[3]));
            const float m1 = max(max(s[4], s[5]), max(s[6], s[7]));
            const float bmax = max(m0, m1);
            if (bmax > running_max) {
                const float factor = (running_max > -INFINITY)
                    ? metal::precise::exp(running_max - bmax)
                    : 0.0f;
                running_sum *= factor;
                #pragma unroll
                for (uint j = 0u; j < IDX_QSA_DIMS_PER_LANE; ++j) acc[j] *= factor;
                running_max = bmax;
            }
            float my_w = 0.0f;
            if (lane < 8u) {
                const bool bok = (lane < 4u) ? ok0 : ok1;
                my_w = bok ? metal::precise::exp(s[lane] - running_max) : 0.0f;
            }
            running_sum += simd_sum(my_w);
            if (ok0) {
                const uint first0 = blk0 * 4u;
                #pragma unroll
                for (uint b = 0u; b < 4u; ++b) {
                    const float wb = simd_broadcast(my_w, b);
                    const uint4 vw = *reinterpret_cast<threadgroup const uint4*>(
                        sv + b * (IDX_QSA_HEAD_DIM >> 1) + lane_w);
                    acc[0] += wb * as_type<float>(vw.x << 16);
                    acc[1] += wb * as_type<float>(vw.x & 0xFFFF0000u);
                    acc[2] += wb * as_type<float>(vw.y << 16);
                    acc[3] += wb * as_type<float>(vw.y & 0xFFFF0000u);
                    acc[4] += wb * as_type<float>(vw.z << 16);
                    acc[5] += wb * as_type<float>(vw.z & 0xFFFF0000u);
                    acc[6] += wb * as_type<float>(vw.w << 16);
                    acc[7] += wb * as_type<float>(vw.w & 0xFFFF0000u);
                }
            }
            if (ok1) {
                const uint first1 = blk1 * 4u;
                #pragma unroll
                for (uint b = 0u; b < 4u; ++b) {
                    const float wb = simd_broadcast(my_w, 4u + b);
                    const uint4 vw = *reinterpret_cast<threadgroup const uint4*>(
                        sv + (4u + b) * (IDX_QSA_HEAD_DIM >> 1) + lane_w);
                    acc[0] += wb * as_type<float>(vw.x << 16);
                    acc[1] += wb * as_type<float>(vw.x & 0xFFFF0000u);
                    acc[2] += wb * as_type<float>(vw.y << 16);
                    acc[3] += wb * as_type<float>(vw.y & 0xFFFF0000u);
                    acc[4] += wb * as_type<float>(vw.z << 16);
                    acc[5] += wb * as_type<float>(vw.z & 0xFFFF0000u);
                    acc[6] += wb * as_type<float>(vw.w << 16);
                    acc[7] += wb * as_type<float>(vw.w & 0xFFFF0000u);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (slot < n_valid) {
            const uint blk = row_ids[slot];
            if (blk < complete_blocks) {
                const uint first = blk * 4u;
                float s[4];
                #pragma unroll
                for (uint b = 0u; b < 4u; ++b) {
                    const uint4 kw = *reinterpret_cast<device const uint4*>(
                        kcache + (first + b) * kv_stride_w + kv_offset_w + lane_w);
                    float p = 0.0f;
                    p += q_lane[0] * as_type<float>(kw.x << 16);
                    p += q_lane[1] * as_type<float>(kw.x & 0xFFFF0000u);
                    p += q_lane[2] * as_type<float>(kw.y << 16);
                    p += q_lane[3] * as_type<float>(kw.y & 0xFFFF0000u);
                    p += q_lane[4] * as_type<float>(kw.z << 16);
                    p += q_lane[5] * as_type<float>(kw.z & 0xFFFF0000u);
                    p += q_lane[6] * as_type<float>(kw.w << 16);
                    p += q_lane[7] * as_type<float>(kw.w & 0xFFFF0000u);
                    s[b] = simd_sum(p);
                }
                const float bmax = max(max(s[0], s[1]), max(s[2], s[3]));
                if (bmax > running_max) {
                    const float factor = (running_max > -INFINITY)
                        ? metal::precise::exp(running_max - bmax)
                        : 0.0f;
                    running_sum *= factor;
                    #pragma unroll
                    for (uint j = 0u; j < IDX_QSA_DIMS_PER_LANE; ++j) acc[j] *= factor;
                    running_max = bmax;
                }
                const float my_w = (lane < 4u) ? metal::precise::exp(s[lane] - running_max) : 0.0f;
                running_sum += simd_sum(my_w);
                #pragma unroll
                for (uint b = 0u; b < 4u; ++b) {
                    const float wb = simd_broadcast(my_w, b);
                    const uint4 vw = *reinterpret_cast<device const uint4*>(
                        vcache + (first + b) * kv_stride_w + kv_offset_w + lane_w);
                    acc[0] += wb * as_type<float>(vw.x << 16);
                    acc[1] += wb * as_type<float>(vw.x & 0xFFFF0000u);
                    acc[2] += wb * as_type<float>(vw.y << 16);
                    acc[3] += wb * as_type<float>(vw.y & 0xFFFF0000u);
                    acc[4] += wb * as_type<float>(vw.z << 16);
                    acc[5] += wb * as_type<float>(vw.z & 0xFFFF0000u);
                    acc[6] += wb * as_type<float>(vw.w << 16);
                    acc[7] += wb * as_type<float>(vw.w & 0xFFFF0000u);
                }
            }
        }
    } else {
        for (uint slot = 0u; slot < n_valid; ++slot) {
            const uint blk = row_ids[slot];
            if (blk >= complete_blocks) continue;
            const uint first = blk * ratio;
            for (uint t = first; t < first + ratio; ++t) {
                const uint4 kw = *reinterpret_cast<device const uint4*>(
                    kcache + t * kv_stride_w + kv_offset_w + lane_w);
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
                    for (uint j = 0u; j < IDX_QSA_DIMS_PER_LANE; ++j) acc[j] *= factor;
                    running_max = score;
                    weight = 1.0f;
                } else {
                    weight = metal::precise::exp(score - running_max);
                }
                running_sum += weight;
                const uint4 vw = *reinterpret_cast<device const uint4*>(
                    vcache + t * kv_stride_w + kv_offset_w + lane_w);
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
    }

    for (uint t = tail_start; t < visible; ++t) {
        const uint4 kw = *reinterpret_cast<device const uint4*>(
            kcache + t * kv_stride_w + kv_offset_w + lane_w);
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
            for (uint j = 0u; j < IDX_QSA_DIMS_PER_LANE; ++j) acc[j] *= factor;
            running_max = score;
            weight = 1.0f;
        } else {
            weight = metal::precise::exp(score - running_max);
        }
        running_sum += weight;
        const uint4 vw = *reinterpret_cast<device const uint4*>(
            vcache + t * kv_stride_w + kv_offset_w + lane_w);
        acc[0] += weight * as_type<float>(vw.x << 16);
        acc[1] += weight * as_type<float>(vw.x & 0xFFFF0000u);
        acc[2] += weight * as_type<float>(vw.y << 16);
        acc[3] += weight * as_type<float>(vw.y & 0xFFFF0000u);
        acc[4] += weight * as_type<float>(vw.z << 16);
        acc[5] += weight * as_type<float>(vw.z & 0xFFFF0000u);
        acc[6] += weight * as_type<float>(vw.w << 16);
        acc[7] += weight * as_type<float>(vw.w & 0xFFFF0000u);
    }

    const float reciprocal = running_sum > 0.0f ? 1.0f / running_sum : 0.0f;
    device float4* out4 = reinterpret_cast<device float4*>(out + q_base + dim0);
    out4[0] = float4(acc[0] * reciprocal, acc[1] * reciprocal, acc[2] * reciprocal, acc[3] * reciprocal);
    out4[1] = float4(acc[4] * reciprocal, acc[5] * reciprocal, acc[6] * reciprocal, acc[7] * reciprocal);
}

/// Atenção esparsa 2-pass otimizada (passo 1, M=1..4):
/// - Particionamento contíguo sobre `[0, n_valid)` (localidade espacial em L2 +
///   zero teste de `row_valid` no laço interno).
/// - Tiles de 2 blocos (8 tokens) por barreira com carregamento paralelo K+V
///   pelos 8 SGs (metade das barreiras, 2x MLP, 1 rescale por 8 tokens).
kernel void k_attn_sparse_2pass_1_opt(
    device const float*    q           [[buffer(0)]],
    device const uint32_t* kcache      [[buffer(1)]],
    device const uint32_t* vcache      [[buffer(2)]],
    device float*          partials    [[buffer(3)]],
    device float*          sums        [[buffer(4)]],
    device float*          maxs        [[buffer(5)]],
    device const uint*     block_ids   [[buffer(6)]],
    device const uint*     block_valid [[buffer(7)]],
    constant uint&         heads       [[buffer(8)]],
    constant uint&         kv_heads    [[buffer(9)]],
    constant uint&         kv_len      [[buffer(10)]],
    constant uint&         q_len       [[buffer(11)]],
    constant uint&         top_k       [[buffer(12)]],
    constant uint&         ratio       [[buffer(13)]],
    constant float&        scale       [[buffer(14)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint gqa = heads / kv_heads;
    const uint part = tgid % IDX_SPARSE_2PASS_PARTS;
    const uint kv_row = tgid / IDX_SPARSE_2PASS_PARTS;
    const uint row = kv_row / kv_heads;
    const uint kv_head = kv_row - row * kv_heads;
    const uint head = kv_head * gqa + sgid;
    const uint row_head = row * heads + head;
    const uint dim0 = lane * IDX_QSA_DIMS_PER_LANE;
    const uint q_base = row_head * IDX_QSA_HEAD_DIM;
    const uint kv_offset_w = (kv_head * IDX_QSA_HEAD_DIM) >> 1;
    const uint kv_stride_w = (kv_heads * IDX_QSA_HEAD_DIM) >> 1;
    const uint lane_w = dim0 >> 1;

    const uint visible = kv_len - q_len + row + 1u;
    const uint complete_blocks = visible / ratio;
    const uint tail_start = complete_blocks * ratio;

    const device uint* row_ids = block_ids + row * top_k;
    const device uint* row_valid = block_valid + row * top_k;

    threadgroup uint valid_sh;
    if (sgid == 0u && lane == 0u) {
        valid_sh = idx_count_valid_blocks(row_valid, top_k);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n_valid = valid_sh;

    const uint chunk = (n_valid + IDX_SPARSE_2PASS_PARTS - 1u) / IDX_SPARSE_2PASS_PARTS;
    const uint slot_start = part * chunk;
    const uint slot_end = min(slot_start + chunk, n_valid);

    // Early-out para partições vazias (quando n_valid < 32, contexto muito curto).
    if (slot_start >= slot_end && (part != 0u || tail_start >= visible)) {
        const uint pslot = row_head * IDX_SPARSE_2PASS_PARTS + part;
        if (lane == 0u) {
            sums[pslot] = 0.0f;
            maxs[pslot] = -INFINITY;
        }
        device float4* pout = reinterpret_cast<device float4*>(partials + pslot * IDX_QSA_HEAD_DIM + dim0);
        pout[0] = float4(0.0f);
        pout[1] = float4(0.0f);
        return;
    }

    const float4 q0 = *reinterpret_cast<device const float4*>(q + q_base + dim0);
    const float4 q1 = *reinterpret_cast<device const float4*>(q + q_base + dim0 + 4u);
    const float q_lane[IDX_QSA_DIMS_PER_LANE] = {
        scale * q0.x, scale * q0.y, scale * q0.z, scale * q0.w,
        scale * q1.x, scale * q1.y, scale * q1.z, scale * q1.w,
    };

    float acc[IDX_QSA_DIMS_PER_LANE] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float running_max = -INFINITY;
    float running_sum = 0.0f;

    threadgroup uint4 k_sh[8][IDX_QSA_HEAD_DIM / 8u];
    threadgroup uint4 v_sh[8][IDX_QSA_HEAD_DIM / 8u];

    if (ratio == 4u && gqa == 8u) {
        uint slot = slot_start;
        for (; slot + 1u < slot_end; slot += 2u) {
            const uint blk0 = row_ids[slot];
            const uint blk1 = row_ids[slot + 1u];
            const bool ok0 = (blk0 < complete_blocks);
            const bool ok1 = (blk1 < complete_blocks);
            if (!ok0 && !ok1) continue;

            const uint blk = (sgid < 4u) ? (ok0 ? blk0 : 0u) : (ok1 ? blk1 : 0u);
            const uint tok = blk * 4u + (sgid & 3u);
            const bool load_ok = (sgid < 4u) ? ok0 : ok1;
            if (load_ok) {
                const uint addr = tok * kv_stride_w + kv_offset_w + lane_w;
                k_sh[sgid][lane] = *reinterpret_cast<device const uint4*>(kcache + addr);
                v_sh[sgid][lane] = *reinterpret_cast<device const uint4*>(vcache + addr);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float s[8];
            #pragma unroll
            for (uint b = 0u; b < 8u; ++b) {
                if ((b < 4u) ? ok0 : ok1) {
                    const uint4 kw = k_sh[b][lane];
                    float p = 0.0f;
                    p += q_lane[0] * as_type<float>(kw.x << 16);
                    p += q_lane[1] * as_type<float>(kw.x & 0xFFFF0000u);
                    p += q_lane[2] * as_type<float>(kw.y << 16);
                    p += q_lane[3] * as_type<float>(kw.y & 0xFFFF0000u);
                    p += q_lane[4] * as_type<float>(kw.z << 16);
                    p += q_lane[5] * as_type<float>(kw.z & 0xFFFF0000u);
                    p += q_lane[6] * as_type<float>(kw.w << 16);
                    p += q_lane[7] * as_type<float>(kw.w & 0xFFFF0000u);
                    s[b] = simd_sum(p);
                } else {
                    s[b] = -INFINITY;
                }
            }
            const float m0 = max(max(s[0], s[1]), max(s[2], s[3]));
            const float m1 = max(max(s[4], s[5]), max(s[6], s[7]));
            const float bmax = max(m0, m1);
            if (bmax > running_max) {
                const float factor = (running_max > -INFINITY)
                    ? metal::precise::exp(running_max - bmax)
                    : 0.0f;
                running_sum *= factor;
                #pragma unroll
                for (uint j = 0u; j < IDX_QSA_DIMS_PER_LANE; ++j) acc[j] *= factor;
                running_max = bmax;
            }
            // Só as 8 primeiras lanes avaliam `precise::exp` (1 exp por lane em vez de 8).
            float my_w = 0.0f;
            if (lane < 8u) {
                const bool bok = (lane < 4u) ? ok0 : ok1;
                my_w = bok ? metal::precise::exp(s[lane] - running_max) : 0.0f;
            }
            running_sum += simd_sum(my_w);
            if (ok0 && ok1) {
                #pragma unroll
                for (uint b = 0u; b < 8u; ++b) {
                    const float wb = simd_broadcast(my_w, b);
                    const uint4 vw = v_sh[b][lane];
                    acc[0] += wb * as_type<float>(vw.x << 16);
                    acc[1] += wb * as_type<float>(vw.x & 0xFFFF0000u);
                    acc[2] += wb * as_type<float>(vw.y << 16);
                    acc[3] += wb * as_type<float>(vw.y & 0xFFFF0000u);
                    acc[4] += wb * as_type<float>(vw.z << 16);
                    acc[5] += wb * as_type<float>(vw.z & 0xFFFF0000u);
                    acc[6] += wb * as_type<float>(vw.w << 16);
                    acc[7] += wb * as_type<float>(vw.w & 0xFFFF0000u);
                }
            } else {
                #pragma unroll
                for (uint b = 0u; b < 8u; ++b) {
                    if ((b < 4u) ? ok0 : ok1) {
                        const float wb = simd_broadcast(my_w, b);
                        const uint4 vw = v_sh[b][lane];
                        acc[0] += wb * as_type<float>(vw.x << 16);
                        acc[1] += wb * as_type<float>(vw.x & 0xFFFF0000u);
                        acc[2] += wb * as_type<float>(vw.y << 16);
                        acc[3] += wb * as_type<float>(vw.y & 0xFFFF0000u);
                        acc[4] += wb * as_type<float>(vw.z << 16);
                        acc[5] += wb * as_type<float>(vw.z & 0xFFFF0000u);
                        acc[6] += wb * as_type<float>(vw.w << 16);
                        acc[7] += wb * as_type<float>(vw.w & 0xFFFF0000u);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (slot < slot_end) {
            const uint blk = row_ids[slot];
            if (blk < complete_blocks) {
                if (sgid < 4u) {
                    const uint tok = blk * 4u + sgid;
                    const uint addr = tok * kv_stride_w + kv_offset_w + lane_w;
                    k_sh[sgid][lane] = *reinterpret_cast<device const uint4*>(kcache + addr);
                    v_sh[sgid][lane] = *reinterpret_cast<device const uint4*>(vcache + addr);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float s[4];
                #pragma unroll
                for (uint b = 0u; b < 4u; ++b) {
                    const uint4 kw = k_sh[b][lane];
                    float p = 0.0f;
                    p += q_lane[0] * as_type<float>(kw.x << 16);
                    p += q_lane[1] * as_type<float>(kw.x & 0xFFFF0000u);
                    p += q_lane[2] * as_type<float>(kw.y << 16);
                    p += q_lane[3] * as_type<float>(kw.y & 0xFFFF0000u);
                    p += q_lane[4] * as_type<float>(kw.z << 16);
                    p += q_lane[5] * as_type<float>(kw.z & 0xFFFF0000u);
                    p += q_lane[6] * as_type<float>(kw.w << 16);
                    p += q_lane[7] * as_type<float>(kw.w & 0xFFFF0000u);
                    s[b] = simd_sum(p);
                }
                const float bmax = max(max(s[0], s[1]), max(s[2], s[3]));
                if (bmax > running_max) {
                    const float factor = (running_max > -INFINITY)
                        ? metal::precise::exp(running_max - bmax)
                        : 0.0f;
                    running_sum *= factor;
                    #pragma unroll
                    for (uint j = 0u; j < IDX_QSA_DIMS_PER_LANE; ++j) acc[j] *= factor;
                    running_max = bmax;
                }
                #pragma unroll
                for (uint b = 0u; b < 4u; ++b) {
                    const float wb = metal::precise::exp(s[b] - running_max);
                    running_sum += wb;
                    const uint4 vw = v_sh[b][lane];
                    acc[0] += wb * as_type<float>(vw.x << 16);
                    acc[1] += wb * as_type<float>(vw.x & 0xFFFF0000u);
                    acc[2] += wb * as_type<float>(vw.y << 16);
                    acc[3] += wb * as_type<float>(vw.y & 0xFFFF0000u);
                    acc[4] += wb * as_type<float>(vw.z << 16);
                    acc[5] += wb * as_type<float>(vw.z & 0xFFFF0000u);
                    acc[6] += wb * as_type<float>(vw.w << 16);
                    acc[7] += wb * as_type<float>(vw.w & 0xFFFF0000u);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        for (uint slot = slot_start; slot < slot_end; ++slot) {
            const uint blk = row_ids[slot];
            if (blk >= complete_blocks) continue;
            const uint first = blk * ratio;
            for (uint t = first; t < first + ratio; ++t) {
                const uint4 kw = *reinterpret_cast<device const uint4*>(
                    kcache + t * kv_stride_w + kv_offset_w + lane_w);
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
                    for (uint j = 0u; j < IDX_QSA_DIMS_PER_LANE; ++j) acc[j] *= factor;
                    running_max = score;
                    weight = 1.0f;
                } else {
                    weight = metal::precise::exp(score - running_max);
                }
                running_sum += weight;
                const uint4 vw = *reinterpret_cast<device const uint4*>(
                    vcache + t * kv_stride_w + kv_offset_w + lane_w);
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
    }

    if (part == 0u) {
        for (uint t = tail_start; t < visible; ++t) {
            const uint4 kw = *reinterpret_cast<device const uint4*>(
                kcache + t * kv_stride_w + kv_offset_w + lane_w);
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
                for (uint j = 0u; j < IDX_QSA_DIMS_PER_LANE; ++j) acc[j] *= factor;
                running_max = score;
                weight = 1.0f;
            } else {
                weight = metal::precise::exp(score - running_max);
            }
            running_sum += weight;
            const uint4 vw = *reinterpret_cast<device const uint4*>(
                vcache + t * kv_stride_w + kv_offset_w + lane_w);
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

    const uint pslot = row_head * IDX_SPARSE_2PASS_PARTS + part;
    if (lane == 0u) {
        sums[pslot] = running_sum;
        maxs[pslot] = running_max;
    }
    device float4* pout = reinterpret_cast<device float4*>(partials + pslot * IDX_QSA_HEAD_DIM + dim0);
    pout[0] = float4(acc[0], acc[1], acc[2], acc[3]);
    pout[1] = float4(acc[4], acc[5], acc[6], acc[7]);
}

/// Atenção esparsa 2-pass passo 2 fundido com `k_qsa_output_gate`:
/// reduz as 32 partições em f32 e já aplica `round_bf16(att * sigmoid_bf16(gate))`.
kernel void k_attn_sparse_2pass_2_gate(
    device const float* partials [[buffer(0)]],
    device const float* sums     [[buffer(1)]],
    device const float* maxs     [[buffer(2)]],
    device const float* gate     [[buffer(3)]],
    device float*       out      [[buffer(4)]],
    constant uint&      heads    [[buffer(5)]],
    constant uint&      q_len    [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row_head = tgid >> 2;
    const uint dim_slice = tgid & 3u;
    const uint tid = sgid * 32u + lane;
    const uint dim = dim_slice * 64u + tid;
    const uint base = row_head * IDX_SPARSE_2PASS_PARTS;
    const uint q_base = row_head * IDX_QSA_HEAD_DIM;

    const float m = maxs[base + lane];
    const float s = sums[base + lane];
    const float global_max = simd_max(m);
    const float w = (m > -INFINITY) ? metal::precise::exp(m - global_max) : 0.0f;
    const float normalizer = simd_sum(s * w);

    float acc = 0.0f;
    size_t p_idx = size_t(base) * IDX_QSA_HEAD_DIM + dim;
    #pragma unroll(8)
    for (uint p = 0u; p < IDX_SPARSE_2PASS_PARTS; ++p) {
        const float wp = simd_broadcast(w, p);
        if (wp > 0.0f) {
            acc += partials[p_idx] * wp;
        }
        p_idx += IDX_QSA_HEAD_DIM;
    }
    const float att = (normalizer > 0.0f) ? (acc / normalizer) : 0.0f;
    out[q_base + dim] = index_round_bf16(att * idx_sigmoid_bf16(gate[q_base + dim]));
}
