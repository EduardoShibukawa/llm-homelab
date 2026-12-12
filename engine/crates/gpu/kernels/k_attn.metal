// V7 — QSA de decode: RoPE parcial, cache de KV na GPU, sdpa_vector/2-pass e
// gate de saída (plano V1 §3, fatia V7). Owner: V7.
//
// Oráculo CPU: `model::qsa` (`apply_partial_rope_at`, `dense_attention_head`,
// `Qsa::forward_with_precision`), já validado contra o MLX 0.32.2 pela S4b.
// A receita autoritativa é `docs/reference/mlx-0.32.2-quantized-dispatch.md` §5:
//   - **RoPE parcial** (`qsa.rs:348`): nas 64 primeiras dims,
//     `x[i] = orig[i]*cos[i] + rot(i)*sin[i]`, com `rot = -orig[i+32]` para
//     i < 32 e `orig[i-32]` acima; `cos/sin` indexados pela frequência
//     `i % 32`, ângulo = posição * theta^-(2f/64), theta = 1e7. As 192 dims
//     restantes passam intactas. Cada dimensão rotacionada é arredondada para
//     BF16 (a fronteira `rp(Bf16Emu)` do oráculo). As tabelas vêm do host —
//     mesma arquitetura do MLX e `cosf`/`sinf` idênticos aos do oráculo Rust.
//   - **sdpa_vector** (q_len <= 4, gqa 8, D = 256): `scale` em f32 aplicado
//     depois do produto escalar, `exp` preciso (o oráculo aproxima o
//     `fast::exp` do MLX pelo `expf` corretamente arredondado), máximo global,
//     normalizador acumulado em f32 e **divisão no fim**, com um único
//     arredondamento BF16 na saída. Um simdgroup (32 lanes) por cabeça de
//     query: 8 dims por lane, `simd_sum` (árvore xor) para o score. Nenhuma
//     atômica, nenhuma ordem dependente de agendamento.
//   - **sdpa_vector_2pass** para kL >= 1024 (o MLX a usa em dispositivo 's'):
//     blocos de 1024 chaves, cada um com máximo/normalizador/parciais em f32 e
//     combinação no fim pelo máximo global. Os parciais do MLX são gravados em
//     BF16 (o dtype do intermediário); aqui ficam em f32 — desvio documentado,
//     coberto pelo tier T1 da fatia.
//   - **gate de saída** (`qsa.rs:277`): `round_bf16(atendido * sigmoid_bf16(gate))`
//     com o sigmoid eager do MLX (`1/(1+exp(|x|))`, cada passo arredondado).
//
// Layout do cache de KV: `[token, kv_head, head_dim]` BF16 empacotado 2 por
// uint32 (elemento 2j na metade baixa da word j), o mesmo empacotamento dos
// escalas/viés do pack. É o layout row-major do `kvcache.rs` — `append` escreve
// um bloco contíguo e `truncate(len)` é O(1) no host.
//
// Os helpers daqui têm nomes próprios (`attn_*`) de propósito: cada arquivo
// .metal é compilado numa MTLLibrary própria, e os helpers de nome genérico de
// outras fatias (`bf16_element` em k_qmv.metal e k_elem.metal) colidiriam se
// os fontes fossem concatenados numa biblioteca só — que é o que o motor (V9)
// precisa para manter um command buffer por passo.

#include <metal_stdlib>
using namespace metal;

// Sem contração FMA implícita: os produtos e somas do oráculo são operações
// separadas arredondadas em f32, e a contração mudaria o último bit.
#pragma clang fp contract(off)

constant constexpr uint QSA_HEAD_DIM = 256;
constant constexpr uint QSA_SIMD = 32;
/// Dims por lane no dot de atenção (256 / 32).
constant constexpr uint QSA_DIMS_PER_LANE = QSA_HEAD_DIM / QSA_SIMD;
/// Teto do cache denso (cap padrão do MVP; T-IDX levanta para 65.536).
constant constexpr uint QSA_MAX_KEYS = 2048;
/// Tamanho do bloco do sdpa_vector_2pass (`sdpa_vector.h` em dispositivo 's').
constant constexpr uint QSA_BLOCK_KEYS = 1024;
constant constexpr uint QSA_MAX_BLOCKS = QSA_MAX_KEYS / QSA_BLOCK_KEYS;
/// Dimensões rotacionadas pelo RoPE parcial (`partial_rotary_factor = 0.25`).
constant constexpr uint QSA_ROTARY_DIM = 64;

/// `model::precision::round_bf16`: RNE f32 -> BF16, NaN devolvido sem toque.
inline float attn_round_to_bf16(float value) {
    if (isnan(value)) return value;
    const uint bits = as_type<uint>(value);
    const uint lsb = (bits >> 16) & 1u;
    return as_type<float>(((bits + 0x7FFFu + lsb) >> 16) << 16);
}

/// Elemento `index` de um array BF16 empacotado 2 por uint32.
inline float attn_bf16_at(device const uint32_t* packed, uint index) {
    const uint word = packed[index >> 1];
    return (index & 1u) != 0u ? as_type<float>(word & 0xFFFF0000u)
                              : as_type<float>(word << 16);
}

/// Oito elementos BF16 contíguos a partir de `base` (par) em quatro palavras:
/// uma carga por word e UM shift por elemento. O `attn_bf16_at` de cima faz
/// indexação e seleção por elemento; aqui o caminho é reto, o que corta pela
/// metade as instruções do laço de atenção (onde 8 elementos por lane por
/// token é a unidade de trabalho). O valor devolvido é idêntico, bit a bit.
inline void attn_load8(
    device const uint32_t* packed,
    uint base,
    thread float out[QSA_DIMS_PER_LANE]) {
    device const uint32_t* words = packed + (base >> 1);
    const uint w0 = words[0];
    const uint w1 = words[1];
    const uint w2 = words[2];
    const uint w3 = words[3];
    out[0] = as_type<float>(w0 << 16);
    out[1] = as_type<float>(w0 & 0xFFFF0000u);
    out[2] = as_type<float>(w1 << 16);
    out[3] = as_type<float>(w1 & 0xFFFF0000u);
    out[4] = as_type<float>(w2 << 16);
    out[5] = as_type<float>(w2 & 0xFFFF0000u);
    out[6] = as_type<float>(w3 << 16);
    out[7] = as_type<float>(w3 & 0xFFFF0000u);
}

/// Dois elementos f32 (valores BF16) numa word: metade baixa = 2p, alta = 2p+1.
inline uint attn_pack_bf16_pair(float low, float high) {
    const uint lo = as_type<uint>(attn_round_to_bf16(low)) >> 16;
    const uint hi = as_type<uint>(attn_round_to_bf16(high)) >> 16;
    return lo | (hi << 16);
}

/// `mlx_emu::emu::sigmoid_bf16`: `1/(1+exp(|x|))`, cada passo arredondado.
inline float attn_sigmoid_bf16(float value) {
    const float exponential = attn_round_to_bf16(exp(abs(value)));
    const float denominator = attn_round_to_bf16(1.0f + exponential);
    const float reciprocal = attn_round_to_bf16(1.0f / denominator);
    if (value < 0.0f) return reciprocal;
    return attn_round_to_bf16(1.0f - reciprocal);
}

// --------------------------------------------------------------- split q/gate

/// `q_proj` guarda `[q | output_gate]` dentro de cada cabeça
/// (`qsa.rs:180-196`): separa as duas metades de `[rows, heads, 512]` em dois
/// buffers `[rows, heads, 256]`. Cópia pura: nenhuma aritmética, T0.
kernel void k_split_q_gate(
    device const float* q_projected [[buffer(0)]],
    device float* q [[buffer(1)]],
    device float* gate [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid >= n) return;
    const uint value = tid >> 8;         // tid / 256
    const uint dim = tid & 255u;
    q[tid] = q_projected[value * 512u + dim];
    gate[tid] = q_projected[value * 512u + 256u + dim];
}

// ------------------------------------------------------------------- RoPE

/// RoPE parcial não intercalado de `[rows, heads, 256]`, uma threadgroup por
/// (linha, cabeça).
///
/// As tabelas `cos`/`sin` vêm do **host** (`tables`: 32 cossenos + 32 senos por
/// linha, na ordem das frequências), calculadas com a mesma expressão do
/// oráculo (`qsa.rs:363` `rope_tables`). É a arquitetura do próprio MLX, que
/// pré-computa as tabelas de RoPE fora do kernel — e é o que torna o kernel
/// **bit a bit** igual ao oráculo: as transcendentais (`cos`/`sin` do Metal)
/// divergem do `cosf`/`sinf` da CPU em até ~1e-3 relativo (medido no gate), o
/// que em dimensões rotacionadas com cancelamento custaria vários ULP de BF16.
kernel void k_rope_partial(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    device const float* tables [[buffer(2)]],
    constant uint& heads [[buffer(3)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]]) {
    const uint row = gid / heads;
    device const float* cos_row = tables + row * QSA_ROTARY_DIM;
    device const float* sin_row = cos_row + QSA_ROTARY_DIM / 2;
    const uint base = gid * QSA_HEAD_DIM;
    for (uint dim = tid; dim < QSA_HEAD_DIM; dim += tpg) {
        if (dim < QSA_ROTARY_DIM) {
            const uint frequency = dim & (QSA_ROTARY_DIM / 2u - 1u);
            const uint partner = (dim < QSA_ROTARY_DIM / 2u) ? (dim + QSA_ROTARY_DIM / 2u)
                                                             : (dim - QSA_ROTARY_DIM / 2u);
            const float original = x[base + dim];
            const float rotated =
                (dim < QSA_ROTARY_DIM / 2u) ? -x[base + partner] : x[base + partner];
            y[base + dim] = attn_round_to_bf16(
                original * cos_row[frequency] + rotated * sin_row[frequency]);
        } else {
            y[base + dim] = x[base + dim];
        }
    }
}

// ------------------------------------------------------------- cache de KV

/// `KvCache::append` (`kvcache.rs:96`): grava `rows` linhas `[rows, kv_heads,
/// head_dim]` (f32 com valores BF16) no cache BF16 a partir do token
/// `token0`. Uma thread por par de elementos BF16; o par é sempre alinhado
/// porque `kv_heads * head_dim` é par.
kernel void k_kv_append(
    device const float* k [[buffer(0)]],
    device const float* v [[buffer(1)]],
    device uint32_t* kcache [[buffer(2)]],
    device uint32_t* vcache [[buffer(3)]],
    constant uint& kv_heads [[buffer(4)]],
    constant uint& token0 [[buffer(5)]],
    constant uint& pairs [[buffer(6)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid >= pairs) return;
    // elementos por token no cache (kv_heads * head_dim); o par BF16 vira uma
    // word de 32 bits, daí o `>> 1` abaixo.
    const uint per_token = kv_heads * QSA_HEAD_DIM;
    const uint element = 2u * tid;
    const uint token = token0 + element / per_token;
    const uint within = element % per_token;
    const uint destination = token * per_token + within;
    const uint word = destination >> 1;
    kcache[word] = attn_pack_bf16_pair(k[element], k[element + 1u]);
    vcache[word] = attn_pack_bf16_pair(v[element], v[element + 1u]);
}

// --------------------------------------------------------------- atenção

/// Estado de um dot de atenção: 8 dims por lane, score por `simd_sum`.
struct AttnQuery {
    float values[QSA_DIMS_PER_LANE];
};

/// `sdpa_vector` (q_len <= 4): um simdgroup por (linha, cabeça de query).
/// A linha `r` vê `pos0 + r + 1` tokens (máscara causal interna).
kernel void k_sdpa_vector(
    device const float* q [[buffer(0)]],
    device const uint32_t* kcache [[buffer(1)]],
    device const uint32_t* vcache [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& heads [[buffer(4)]],
    constant uint& kv_heads [[buffer(5)]],
    constant uint& pos0 [[buffer(6)]],
    constant float& scale [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint row = tgid / heads;
    const uint head = tgid - row * heads;
    const uint kv_head = (head * kv_heads) / heads;
    const uint visible = pos0 + row + 1u;
    const uint q_base = tgid * QSA_HEAD_DIM;
    const uint dim0 = lane * QSA_DIMS_PER_LANE;
    const uint kv_offset = kv_head * QSA_HEAD_DIM;
    const uint kv_stride = kv_heads * QSA_HEAD_DIM;
    threadgroup float scores[QSA_MAX_KEYS];

    AttnQuery query;
    #pragma unroll
    for (uint i = 0u; i < QSA_DIMS_PER_LANE; ++i) query.values[i] = q[q_base + dim0 + i];

    // 1. scores: dot em f32 por lane (8 dims contíguas) + simd_sum; o scale
    //    entra depois da soma, como no oráculo e no kernel do MLX.
    //    Tokens em grupos de 4: as 4 cargas de chaves são emitidas juntas, o
    //    que esconde a latência sem mudar UMA única operação da aritmética
    //    (cada token tem o seu próprio dot, na mesma ordem por token).
    uint t = 0u;
    for (; t + 4u <= visible; t += 4u) {
        float acc[4];
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            float key[QSA_DIMS_PER_LANE];
            attn_load8(kcache, (t + c) * kv_stride + kv_offset + dim0, key);
            float a = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < QSA_DIMS_PER_LANE; ++i) {
                a += query.values[i] * key[i];
            }
            acc[c] = a;
        }
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            // `simd_sum` é COLETIVA: todas as lanes participam (só a 0 grava).
            const float score = simd_sum(acc[c]) * scale;
            if (lane == 0u) scores[t + c] = score;
        }
    }
    for (; t < visible; ++t) {
        float key[QSA_DIMS_PER_LANE];
        attn_load8(kcache, t * kv_stride + kv_offset + dim0, key);
        float acc = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < QSA_DIMS_PER_LANE; ++i) {
            acc += query.values[i] * key[i];
        }
        const float score = simd_sum(acc) * scale;
        if (lane == 0u) scores[t] = score;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. máximo global (seed -infinito, igual ao fold do oráculo).
    float local_max = -INFINITY;
    for (uint t = lane; t < visible; t += QSA_SIMD) local_max = max(local_max, scores[t]);
    const float maximum = simd_max(local_max);

    // 3. exp e normalizador em f32.
    float local_sum = 0.0f;
    for (uint t = lane; t < visible; t += QSA_SIMD) {
        const float probability = exp(scores[t] - maximum);
        scores[t] = probability;
        local_sum += probability;
    }
    const float normalizer = simd_sum(local_sum);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. soma acumulada em f32 e divisão no fim (não multiplicação pelo
    //    recíproco): um único arredondamento BF16 por dimensão.
    float accumulator[QSA_DIMS_PER_LANE];
    #pragma unroll
    for (uint i = 0u; i < QSA_DIMS_PER_LANE; ++i) accumulator[i] = 0.0f;
    uint tok = 0u;
    for (; tok + 4u <= visible; tok += 4u) {
        float probability[4];
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) probability[c] = scores[tok + c];
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            float value[QSA_DIMS_PER_LANE];
            attn_load8(vcache, (tok + c) * kv_stride + kv_offset + dim0, value);
            #pragma unroll
            for (uint i = 0u; i < QSA_DIMS_PER_LANE; ++i) {
                accumulator[i] += probability[c] * value[i];
            }
        }
    }
    for (; tok < visible; ++tok) {
        const float probability = scores[tok];
        float value[QSA_DIMS_PER_LANE];
        attn_load8(vcache, tok * kv_stride + kv_offset + dim0, value);
        #pragma unroll
        for (uint i = 0u; i < QSA_DIMS_PER_LANE; ++i) {
            accumulator[i] += probability * value[i];
        }
    }
    #pragma unroll
    for (uint i = 0u; i < QSA_DIMS_PER_LANE; ++i) {
        out[q_base + dim0 + i] = attn_round_to_bf16(accumulator[i] / normalizer);
    }
}

/// `sdpa_vector_2pass` (kL >= 1024): blocos de `QSA_BLOCK_KEYS` chaves. O
/// pass 1 guarda, por bloco, o máximo, a soma dos `exp` e a saída parcial em
/// f32; o pass 2 combina pelo máximo global e divide no fim. Sem atômicas.
kernel void k_sdpa_vector_2pass(
    device const float* q [[buffer(0)]],
    device const uint32_t* kcache [[buffer(1)]],
    device const uint32_t* vcache [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& heads [[buffer(4)]],
    constant uint& kv_heads [[buffer(5)]],
    constant uint& pos0 [[buffer(6)]],
    constant float& scale [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint row = tgid / heads;
    const uint head = tgid - row * heads;
    const uint kv_head = (head * kv_heads) / heads;
    const uint visible = pos0 + row + 1u;
    const uint q_base = tgid * QSA_HEAD_DIM;
    const uint dim0 = lane * QSA_DIMS_PER_LANE;
    const uint kv_offset = kv_head * QSA_HEAD_DIM;
    const uint kv_stride = kv_heads * QSA_HEAD_DIM;
    threadgroup float scores[QSA_BLOCK_KEYS];
    threadgroup float block_output[QSA_MAX_BLOCKS][QSA_HEAD_DIM];
    threadgroup float block_max[QSA_MAX_BLOCKS];
    threadgroup float block_sum[QSA_MAX_BLOCKS];

    AttnQuery query;
    #pragma unroll
    for (uint i = 0u; i < QSA_DIMS_PER_LANE; ++i) query.values[i] = q[q_base + dim0 + i];

    const uint blocks = (visible + QSA_BLOCK_KEYS - 1u) / QSA_BLOCK_KEYS;
    for (uint b = 0u; b < blocks; ++b) {
        const uint begin = b * QSA_BLOCK_KEYS;
        const uint end = min(begin + QSA_BLOCK_KEYS, visible);
        const uint block_len = end - begin;
        for (uint t = begin; t < end; ++t) {
            float acc = 0.0f;
            const uint key = t * kv_stride + kv_offset + dim0;
            #pragma unroll
            for (uint i = 0u; i < QSA_DIMS_PER_LANE; ++i) {
                acc += query.values[i] * attn_bf16_at(kcache, key + i);
            }
            // `simd_sum` é coletiva: TODAS as lanes participam (só a 0 grava).
            const float score = simd_sum(acc) * scale;
            if (lane == 0u) scores[t - begin] = score;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float local_max = -INFINITY;
        for (uint i = lane; i < block_len; i += QSA_SIMD) local_max = max(local_max, scores[i]);
        const float maximum = simd_max(local_max);

        float local_sum = 0.0f;
        for (uint i = lane; i < block_len; i += QSA_SIMD) {
            const float probability = exp(scores[i] - maximum);
            scores[i] = probability;
            local_sum += probability;
        }
        const float normalizer = simd_sum(local_sum);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float accumulator[QSA_DIMS_PER_LANE];
        #pragma unroll
        for (uint i = 0u; i < QSA_DIMS_PER_LANE; ++i) accumulator[i] = 0.0f;
        uint i = 0u;
        for (; i + 4u <= block_len; i += 4u) {
            float probability[4];
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) probability[c] = scores[i + c];
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                float value[QSA_DIMS_PER_LANE];
                attn_load8(vcache, (begin + i + c) * kv_stride + kv_offset + dim0, value);
                #pragma unroll
                for (uint j = 0u; j < QSA_DIMS_PER_LANE; ++j) {
                    accumulator[j] += probability[c] * value[j];
                }
            }
        }
        for (; i < block_len; ++i) {
            const float probability = scores[i];
            float value[QSA_DIMS_PER_LANE];
            attn_load8(vcache, (begin + i) * kv_stride + kv_offset + dim0, value);
            #pragma unroll
            for (uint j = 0u; j < QSA_DIMS_PER_LANE; ++j) {
                accumulator[j] += probability * value[j];
            }
        }
        // A parcial guardada é a soma CRUA dos `exp(s - max_b) * v`: a divisão
        // acontece uma única vez, no fim, pelo normalizador total (como no
        // `sdpa_vector_2pass` do MLX). Normalizar aqui daria `bo / n / n`.
        #pragma unroll
        for (uint i = 0u; i < QSA_DIMS_PER_LANE; ++i) {
            block_output[b][dim0 + i] = accumulator[i];
        }
        if (lane == 0u) {
            block_max[b] = maximum;
            block_sum[b] = normalizer;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // pass 2: máximo global, reescala dos blocos e divisão no fim.
    float maximum = -INFINITY;
    for (uint b = 0u; b < blocks; ++b) maximum = max(maximum, block_max[b]);
    float accumulator[QSA_DIMS_PER_LANE];
    #pragma unroll
    for (uint i = 0u; i < QSA_DIMS_PER_LANE; ++i) accumulator[i] = 0.0f;
    float normalizer = 0.0f;
    for (uint b = 0u; b < blocks; ++b) {
        const float weight = exp(block_max[b] - maximum);
        #pragma unroll
        for (uint i = 0u; i < QSA_DIMS_PER_LANE; ++i) {
            accumulator[i] += block_output[b][dim0 + i] * weight;
        }
        normalizer += block_sum[b] * weight;
    }
    #pragma unroll
    for (uint i = 0u; i < QSA_DIMS_PER_LANE; ++i) {
        out[q_base + dim0 + i] = attn_round_to_bf16(accumulator[i] / normalizer);
    }
}

// ---------------------------------------------------------- gate de saída

/// `qsa.rs:277-287`: `round_bf16(atendido * sigmoid_bf16(gate))`. O gate vem do
/// segundo stream de `q_proj` e é um tensor BF16 na referência.
kernel void k_qsa_output_gate(
    device const float* attended [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid >= n) return;
    y[tid] = attn_round_to_bf16(attended[tid] * attn_sigmoid_bf16(gate[tid]));
}
