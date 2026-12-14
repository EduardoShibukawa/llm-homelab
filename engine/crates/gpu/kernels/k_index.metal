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

/// Pooling de blocos completos: média em f32, arredonda para bf16, RMSNorm,
/// RoPE parcial na posição do início do bloco, arredonda de novo.
///
/// `gid` é o índice do bloco. Cada thread faz a linha inteira, na ordem do
/// oráculo (`prepare_blocks`).
kernel void k_index_pool(
    device const float* raw_keys    [[buffer(0)]],
    device const float* norm_weight [[buffer(1)]],
    device float*       pooled      [[buffer(2)]],
    constant uint&      n_blocks    [[buffer(3)]],
    constant uint&      ratio       [[buffer(4)]],
    constant uint&      head_dim    [[buffer(5)]],
    constant uint&      rotary_dim  [[buffer(6)]],
    constant float&     rope_theta  [[buffer(7)]],
    constant float&     eps         [[buffer(8)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= n_blocks) {
        return;
    }
    device float* out = pooled + uint(gid) * head_dim;
    const uint base = uint(gid) * ratio * head_dim;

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
        out[d] = out[d] * scale * norm_weight[d];
    }

    // 3. RoPE parcial: as primeiras `rotary_dim` dimensões giravam em pares
    //    (i, i + rotary_dim/2), com o ângulo da posição do início do bloco.
    const uint rot_half = rotary_dim / 2u;
    const uint blk_start = uint(gid) * ratio;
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

/// Top-k por consulta, com ids em ordem cronológica.
///
/// Um thread por linha, threadgroup de 1: a ordem é a mesma do oráculo
/// (`select_blocks`). `top_k <= 512` é o teto do índice deste kernel.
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
