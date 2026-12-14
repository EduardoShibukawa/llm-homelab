// IDXb (T-IDX, parte 2) — indexer QSA na GPU: pooling de blocos e seleção.
// Owner: IDXb.
//
// Oráculo: `model::qsa_indexer` (CPU, em f32), provado contra `qwen4_exp.py`
// com as capturas de `engine/scripts/capture_idxa_indexer.py`.
//
// Esta primeira versão é **de paridade**, não de velocidade: um thread por
// bloco e um thread por (consulta, bloco), com a soma na mesma ordem
// sequencial do oráculo. Assim a diferença contra o oráculo fica só no
// arredondamento de bf16, e não na ordem da soma. Os kernels paralelos
// (redução por simdgroup) ficam para quando a paridade estiver fechada.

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

/// Pooling de blocos completos: média em f32, arredonda para bf16, RMSNorm,
/// RoPE parcial na posição do início do bloco, arredonda de novo.
///
/// `gid` é o índice do bloco. Cada thread faz a linha inteira, na ordem do
/// oráculo (`prepare_blocks`).
kernel void k_index_pool(
    device const float* raw_keys    [[buffer(0)]],
    device const ushort* norm_weight [[buffer(1)]],
    device float*       pooled      [[buffer(2)]],
    constant uint&      n_blocks    [[buffer(3)]],
    constant uint&      ratio       [[buffer(4)]],
    constant uint&      head_dim    [[buffer(5)]],
    constant uint&      rotary_dim  [[buffer(6)]],
    constant float&     rope_theta  [[buffer(7)]],
    constant float&     eps         [[buffer(8)]],
    constant uint&      block_offset [[buffer(9)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= n_blocks) {
        return;
    }
    const uint blk = block_offset + uint(gid);
    device float* out = pooled + blk * head_dim;
    const uint base = blk * ratio * head_dim;

    // 1. média sequencial sobre os `ratio` tokens do bloco.
    for (uint d = 0u; d < head_dim; ++d) {
        float sum = 0.0f;
        for (uint t = 0u; t < ratio; ++t) {
            sum += raw_keys[base + t * head_dim + d];
        }
        out[d] = index_round_bf16(sum / float(ratio));
    }

    // 2. RMSNorm na linha inteira.
    float squares = 0.0f;
    for (uint d = 0u; d < head_dim; ++d) {
        squares += out[d] * out[d];
    }
    const float scale = rsqrt(squares / float(head_dim) + eps);
    for (uint d = 0u; d < head_dim; ++d) {
        out[d] = out[d] * scale * index_bf16(norm_weight[d]);
    }

    // 3. RoPE parcial: as primeiras `rotary_dim` dimensões giravam em pares
    //    (i, i + rotary_dim/2), com o ângulo da posição do início do bloco.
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

    // 4. O cache guarda bf16.
    for (uint d = 0u; d < head_dim; ++d) {
        out[d] = index_round_bf16(out[d]);
    }
}

/// Pontuação de cada bloco para uma consulta.
///
/// `gid = row * n_blocks + blk`. Blocos ainda não completos recebem `-inf`;
/// os válidos levam o desempate `-blk * 1e-12` (menor índice vence).
kernel void k_index_score(
    device const float* q        [[buffer(0)]],
    device const float* pooled   [[buffer(1)]],
    device float*       scores   [[buffer(2)]],
    constant uint&      rows     [[buffer(3)]],
    constant uint&      n_heads  [[buffer(4)]],
    constant uint&      head_dim [[buffer(5)]],
    constant uint&      n_blocks [[buffer(6)]],
    constant uint&      ratio    [[buffer(7)]],
    constant uint&      pos_start [[buffer(8)]],
    uint gid [[thread_position_in_grid]])
{
    if (n_blocks == 0u || gid >= rows * n_blocks) {
        return;
    }
    const uint row = gid / n_blocks;
    const uint blk = gid % n_blocks;
    if (row >= rows) {
        return;
    }
    const uint query_pos = pos_start + row;
    const uint visible = (query_pos + 1u) / ratio;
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
        score -= (float)blk * 1e-12f;
    }
    scores[gid] = score;
}

/// Chave monotônica do valor f32: comparar chaves ordena como comparar floats.
inline uint index_key(float value) {
    const uint bits = as_type<uint>(value);
    return (bits & 0x80000000u) != 0u ? ~bits : (bits | 0x80000000u);
}

/// Threads por linha do top-k paralelo.
constant constexpr uint TOPK_THREADS = 256;

/// Top-k por consulta, com ids em ordem cronológica.
///
/// Um threadgroup por linha. O corte é achado por busca binária na chave
/// monotônica das pontuações (`TOPK_THREADS` threads contando por rodada);
/// depois cada thread grava os blocos acima do corte num array de threadgroup,
/// e um thread ordena os ids. Determinístico: a ordem final não depende de
/// quem chegou primeiro.
///
/// A chave de desempate já vem aplicada na pontuação (`-blk * 1e-12`), então o
/// corte separa exatamente `top_k` blocos quando as pontuações são distintas.
/// Empate exato cai na ordem crescente de id, como na referência.
kernel void k_index_topk_parallel(
    device const float* scores  [[buffer(0)]],
    device uint*        ids     [[buffer(1)]],
    device uint*        valid   [[buffer(2)]],
    constant uint&      rows    [[buffer(3)]],
    constant uint&      n_blocks [[buffer(4)]],
    constant uint&      top_k   [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]])
{
    constexpr uint MAX_TOP_K = 512u;
    constexpr uint SIMD_GROUPS = TOPK_THREADS / 32u;
    if (row >= rows || top_k == 0u || top_k > MAX_TOP_K) {
        return;
    }
    if (n_blocks == 0u) {
        device uint* out_ids = ids + row * top_k;
        device uint* out_valid = valid + row * top_k;
        for (uint slot = tid; slot < top_k; slot += TOPK_THREADS) {
            out_ids[slot] = 0u;
            out_valid[slot] = 0u;
        }
        return;
    }
    threadgroup uint partials[SIMD_GROUPS];
    threadgroup uint chosen[MAX_TOP_K];
    threadgroup uint wanted;
    threadgroup uint threshold;
    threadgroup atomic_uint slots;

    const device float* row_scores = scores + row * n_blocks;

    // 1. Quantos blocos são válidos (finitos).
    uint local_finite = 0u;
    for (uint blk = tid; blk < n_blocks; blk += TOPK_THREADS) {
        if (isfinite(row_scores[blk])) {
            ++local_finite;
        }
    }
    // `simd_sum` é coletivo: todas as lanes chamam, só a lane 0 grava.
    const uint finite_sum = simd_sum(local_finite);
    if (lane == 0u) {
        partials[sgid] = finite_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint finite = 0u;
        for (uint group = 0u; group < SIMD_GROUPS; ++group) {
            finite += partials[group];
        }
        wanted = min(top_k, finite);
        threshold = 0u;
        atomic_store_explicit(&slots, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Busca binária do corte: maior chave `t` com `#(chave >= t) >= wanted`.
    uint lo = 0u;
    uint hi = 0xffffffffu;
    while (lo < hi) {
        // Em `ulong` para não estourar quando `hi - lo + 1` passa de 2^32.
        const uint mid = (uint)(((ulong)lo + (ulong)hi + 1ul) >> 1);
        uint local = 0u;
        for (uint blk = tid; blk < n_blocks; blk += TOPK_THREADS) {
            const float score = row_scores[blk];
            if (isfinite(score) && index_key(score) >= mid) {
                ++local;
            }
        }
        const uint local_sum = simd_sum(local);
        if (lane == 0u) {
            partials[sgid] = local_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint accepted = 0u;
        if (tid == 0u) {
            uint total = 0u;
            for (uint group = 0u; group < SIMD_GROUPS; ++group) {
                total += partials[group];
            }
            if (total >= wanted) {
                threshold = mid;
                accepted = 1u;
            }
            partials[0] = accepted;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        accepted = partials[0];
        if (accepted != 0u) {
            lo = mid;
        } else {
            hi = mid - 1u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Quantos blocos ficam acima do corte. Com pontuações distintas são
    //    exatamente `wanted`; com empate exato passa.
    uint local_over = 0u;
    for (uint blk = tid; blk < n_blocks; blk += TOPK_THREADS) {
        const float score = row_scores[blk];
        if (isfinite(score) && index_key(score) >= threshold) {
            ++local_over;
        }
    }
    const uint over_sum = simd_sum(local_over);
    if (lane == 0u) {
        partials[sgid] = over_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Sem empate cada thread reivindica as vagas do seu pedaço, em paralelo.
    //    Com empate, o thread 0 escolhe em ordem de id (o desempate da
    //    referência), porque a vaga reivindicada em paralelo não tem ordem.
    if (tid == 0u) {
        uint over = 0u;
        for (uint group = 0u; group < SIMD_GROUPS; ++group) {
            over += partials[group];
        }
        partials[0] = (over == wanted) ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool no_ties = partials[0] != 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (no_ties) {
        for (uint blk = tid; blk < n_blocks; blk += TOPK_THREADS) {
            const float score = row_scores[blk];
            if (!isfinite(score) || index_key(score) < threshold) {
                continue;
            }
            const uint slot = atomic_fetch_add_explicit(&slots, 1u, memory_order_relaxed);
            if (slot < MAX_TOP_K) {
                chosen[slot] = blk;
            }
        }
    } else {
        if (tid == 0u) {
            // Caminho raro: empate no corte. Ordena por (chave desc, id asc) e
            // fica com os `wanted` primeiros, que é o desempate da referência.
            uint count = 0u;
            for (uint blk = 0u; blk < n_blocks; ++blk) {
                const float score = row_scores[blk];
                if (!isfinite(score) || index_key(score) < threshold) {
                    continue;
                }
                const uint key = index_key(score);
                uint pos = 0u;
                while (pos < count) {
                    const uint prev = chosen[pos];
                    const uint prev_key = index_key(row_scores[prev]);
                    if (prev_key > key || (prev_key == key && prev < blk)) {
                        ++pos;
                    } else {
                        break;
                    }
                }
                if (pos >= wanted) {
                    continue;
                }
                for (uint j = min(count, wanted - 1u); j > pos; --j) {
                    chosen[j] = chosen[j - 1u];
                }
                chosen[pos] = blk;
                if (count < wanted) {
                    ++count;
                }
            }
            atomic_store_explicit(&slots, count, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint count = min(atomic_load_explicit(&slots, memory_order_relaxed), MAX_TOP_K);
    if (count == 0u && wanted > 0u) {
        count = wanted;
    }
    count = min(count, wanted);
    if (tid == 0u) {
        for (uint i = 1u; i < count; ++i) {
            const uint id = chosen[i];
            uint j = i;
            while (j > 0u && chosen[j - 1u] > id) {
                chosen[j] = chosen[j - 1u];
                --j;
            }
            chosen[j] = id;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device uint* out_ids = ids + row * top_k;
    device uint* out_valid = valid + row * top_k;
    for (uint slot = tid; slot < top_k; slot += TOPK_THREADS) {
        if (slot < count) {
            out_ids[slot] = chosen[slot];
            out_valid[slot] = 1u;
        } else {
            out_ids[slot] = 0u;
            out_valid[slot] = 0u;
        }
    }
}

/// Separa a saída de `index_qk_proj` (`[rows, (n_heads+1) * head_dim]`) em
/// consultas (`[rows, n_heads * head_dim]`) e chaves cruas (`[rows, head_dim]`).
kernel void k_index_split_qk(
    device const float* qk      [[buffer(0)]],
    device float*       q       [[buffer(1)]],
    device float*       k       [[buffer(2)]],
    constant uint&      rows    [[buffer(3)]],
    constant uint&      n_heads [[buffer(4)]],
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
/// posição `pos_start + row`. Um thread por (linha, cabeça), na ordem do
/// oráculo (`prepare_queries`).
kernel void k_index_prepare(
    device const float* raw         [[buffer(0)]],
    device const ushort* norm_weight [[buffer(1)]],
    device float*       out         [[buffer(2)]],
    constant uint&      rows        [[buffer(3)]],
    constant uint&      n_heads     [[buffer(4)]],
    constant uint&      head_dim    [[buffer(5)]],
    constant uint&      rotary_dim  [[buffer(6)]],
    constant uint&      pos_start   [[buffer(7)]],
    constant float&     rope_theta  [[buffer(8)]],
    constant float&     eps         [[buffer(9)]],
    uint gid [[thread_position_in_grid]])
{
    const uint total = rows * n_heads;
    if (gid >= total) {
        return;
    }
    const uint row = gid / n_heads;
    const uint base = gid * head_dim;
    device float* line = out + base;

    for (uint d = 0u; d < head_dim; ++d) {
        line[d] = raw[base + d];
    }

    // RMSNorm na cabeça inteira.
    float squares = 0.0f;
    for (uint d = 0u; d < head_dim; ++d) {
        squares += line[d] * line[d];
    }
    const float scale = rsqrt(squares / float(head_dim) + eps);
    for (uint d = 0u; d < head_dim; ++d) {
        line[d] = line[d] * scale * index_bf16(norm_weight[d]);
    }

    // RoPE parcial na posição da consulta.
    const uint rot_half = rotary_dim / 2u;
    const uint query_pos = pos_start + row;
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

/// Top-k serial (referência de paridade e caminho de 1 linha).
kernel void k_index_topk(
    device const float* scores  [[buffer(0)]],
    device uint*        ids     [[buffer(1)]],
    device uint*        valid   [[buffer(2)]],
    constant uint&      rows    [[buffer(3)]],
    constant uint&      n_blocks [[buffer(4)]],
    constant uint&      top_k   [[buffer(5)]],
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
