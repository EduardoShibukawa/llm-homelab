// V7 — QSA de decode: RoPE parcial, cache de KV na GPU, sdpa_vector/2-pass,
// composição não fundida (prefill) e gate de saída (plano V1 §3, fatia V7).
// Owner: V7.
//
// Oráculo CPU: `model::qsa` (`apply_partial_rope_at`, `dense_attention_head`,
// `Qsa::forward_with_precision`) e `model::mlx_emu::attn::unfused_row`
// (composição não fundida do MLX), já validados contra o MLX 0.32.2 pelas
// S4b/S5. A receita autoritativa é
// `docs/reference/mlx-0.32.2-quantized-dispatch.md` §5.
//
// Decisões de ordem de soma (a razão de ser de cada uma):
//   - **dot sequencial por token.** O oráculo (`dense_attention_head`) soma os
//     256 produtos q·k em sequência em f32. A soma "8 dims por lane +
//     simd_sum" do kernel do MLX desloca os scores em ~1e-7 relativo, o que
//     em elementos de cancelamento (|x| < 1e-3·rms da linha) custava até 15
//     ULP de BF16 (medido no gate). Um thread por token com o dot sequencial
//     deixa os scores **bit a bit** iguais aos do oráculo: o ULP some.
//   - **exp preciso.** `exp` puro do MSL é o `fast::exp` (medido: divergência
//     de até 58 ULP f32 do `expf` do oráculo). `metal::precise::exp` diverge
//     em no máximo 1 ULP f32, o que o T1 absorve. O softmax é em dois tempos
//     (máximo global, `exp`, normalizador) com **divisão no fim** e um único
//     arredondamento BF16 — a mesma forma do oráculo.
//   - **sdpa_vector_2pass** com 32 blocos de chaves intercaladas (bloco `b`
//     trata os tokens b, b+32, ...), parciais por bloco gravadas em **BF16**
//     (o dtype do intermediário do MLX, `sdpa_vector.h`), somas e máximos em
//     f32, e um segundo kernel que combina pelo máximo global e divide no fim
//     — a estrutura de `sdpa_vector_2pass_1/2` da referência.
//   - **composição não fundida** (`k_sdpa_unfused`) para q_len > 4: `q` pré-
//     escalado e arredondado, scores BF16 (GEMM f32 sequencial), máscara
//     causal com `finfo(bf16).min`, softmax precise (f32, multiplicação pelo
//     recíproco, saída BF16) e `P_bf16 · V` com um único arredondamento — o
//     caminho que o MLX usa para q_len > 8 em D=256 (receita §5).
//
// Layout do cache de KV: `[token, kv_head, head_dim]` BF16 empacotado 2 por
// uint32, o mesmo do `kvcache.rs` do oráculo. `append` escreve um bloco
// contíguo e `truncate(len)` é O(1) no host.
//
// Os helpers daqui têm nomes próprios (`attn_*`) de propósito: cada arquivo
// .metal é compilado numa MTLLibrary própria, e os helpers de nome genérico
// de outras fatias (`bf16_element` em k_qmv.metal e k_elem.metal) colidiriam
// se os fontes fossem concatenados numa biblioteca só — que é o que o motor
// (V9) precisa para manter um command buffer por passo.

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
/// Blocos do `sdpa_vector_2pass` (a referência usa 32 em dispositivo 's').
constant constexpr uint QSA_ATTN_BLOCKS = 32;
/// Teto de tokens por bloco do 2-pass (`QSA_MAX_KEYS / QSA_ATTN_BLOCKS`).
constant constexpr uint QSA_BLOCK_TOKENS = QSA_MAX_KEYS / QSA_ATTN_BLOCKS;
/// Dimensões rotacionadas pelo RoPE parcial (`partial_rotary_factor = 0.25`).
constant constexpr uint QSA_ROTARY_DIM = 64;
/// `finfo(bfloat16).min`, a máscara causal da composição não fundida.
constant constexpr float QSA_BF16_MIN = -3.3895314e38f;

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
/// uma carga por word e UM shift por elemento. O valor devolvido é idêntico,
/// bit a bit, ao de `attn_bf16_at`.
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

/// Quatro palavras (8 elementos BF16) de `packed` a partir do elemento `base`.
inline void attn_store8(
    device uint32_t* packed,
    uint base,
    thread const float value[QSA_DIMS_PER_LANE]) {
    device uint32_t* words = packed + (base >> 1);
    words[0] = attn_pack_bf16_pair(value[0], value[1]);
    words[1] = attn_pack_bf16_pair(value[2], value[3]);
    words[2] = attn_pack_bf16_pair(value[4], value[5]);
    words[3] = attn_pack_bf16_pair(value[6], value[7]);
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

/// Dot sequencial de um token: 8 elementos por carga, somados em f32 na ordem
/// das dimensões 0..255 — bit a bit contra o `.sum::<f32>()` do oráculo.
/// `base` é o índice do primeiro elemento do token no cache empacotado.
inline float attn_sequential_dot(
    device const uint32_t* kcache,
    uint base,
    threadgroup const float* q) {
    float acc = 0.0f;
    for (uint i = 0u; i < QSA_HEAD_DIM; i += 8u) {
        float key[QSA_DIMS_PER_LANE];
        attn_load8(kcache, base + i, key);
        #pragma unroll
        for (uint j = 0u; j < QSA_DIMS_PER_LANE; ++j) {
            acc += q[i + j] * key[j];
        }
    }
    return acc;
}

/// Carrega `q` `[256]` para a memória de threadgroup: o dot sequencial precisa
/// de todas as dimensões em cada thread, e a leitura é broadcast no SIMD.
inline void attn_load_q_shared(
    device const float* q,
    uint q_base,
    threadgroup float* q_shared,
    uint lane) {
    for (uint i = lane; i < QSA_HEAD_DIM; i += QSA_SIMD) q_shared[i] = q[q_base + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

/// `sdpa_vector` (q_len <= 4): um simdgroup por (linha, cabeça de query).
/// A linha `r` vê `pos0 + r + 1` tokens (máscara causal interna).
///
/// Fase A: um thread por token (os 32 threads cobrem 32 tokens por rodada),
/// cada um com o **dot sequencial** — scores bit a bit contra o oráculo.
/// Quatro tokens por thread em paralelo escondem a latência das cargas sem
/// mudar uma única operação da aritmética. Fase B: máximo global (exato),
/// `metal::precise::exp`, normalizador em f32, acumulação sequencial em `t`
/// (a ordem do oráculo), divisão no fim e um único arredondamento BF16.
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
    threadgroup float q_shared[QSA_HEAD_DIM];

    attn_load_q_shared(q, q_base, q_shared, lane);

    // fase A: scores. Tokens em grupos de 4 por thread (ILP), cada token com
    // o seu dot sequencial; a atribuição thread→token é a mesma em todas as
    // rodadas (determinismo).
    uint t = lane;
    for (; t + 3u * QSA_SIMD < visible; t += 4u * QSA_SIMD) {
        float acc[4];
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            acc[c] = attn_sequential_dot(kcache, (t + c * QSA_SIMD) * kv_stride + kv_offset, q_shared);
        }
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            scores[t + c * QSA_SIMD] = acc[c] * scale;
        }
    }
    for (; t < visible; t += QSA_SIMD) {
        scores[t] = attn_sequential_dot(kcache, t * kv_stride + kv_offset, q_shared) * scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // fase B: máximo global (seed -infinito, igual ao fold do oráculo).
    float local_max = -INFINITY;
    for (uint t = lane; t < visible; t += QSA_SIMD) local_max = max(local_max, scores[t]);
    const float maximum = simd_max(local_max);

    // exp preciso e normalizador em f32.
    float local_sum = 0.0f;
    for (uint t = lane; t < visible; t += QSA_SIMD) {
        const float probability = metal::precise::exp(scores[t] - maximum);
        scores[t] = probability;
        local_sum += probability;
    }
    const float normalizer = simd_sum(local_sum);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // soma acumulada em f32 e divisão no fim (não multiplicação pelo
    // recíproco): um único arredondamento BF16 por dimensão.
    float accumulator[QSA_DIMS_PER_LANE];
    #pragma unroll
    for (uint i = 0u; i < QSA_DIMS_PER_LANE; ++i) accumulator[i] = 0.0f;
    for (uint tok = 0u; tok < visible; ++tok) {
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

/// `sdpa_vector_2pass` passo 1 (kL >= 1024): um threadgroup por
/// (linha, cabeça, bloco); o bloco `b` trata os tokens `b, b+32, b+64, ...`
/// (intercalados, como na referência). Cada bloco faz o seu próprio máximo,
/// `exp` e acumulação em f32; a parcial é gravada em **BF16** (o dtype do
/// intermediário do MLX) e a soma/máximo em f32, para o passo 2 combinar.
kernel void k_sdpa_vector_2pass_1(
    device const float* q [[buffer(0)]],
    device const uint32_t* kcache [[buffer(1)]],
    device const uint32_t* vcache [[buffer(2)]],
    device uint32_t* partials [[buffer(3)]],
    device float* sums [[buffer(4)]],
    device float* maxs [[buffer(5)]],
    constant uint& heads [[buffer(6)]],
    constant uint& kv_heads [[buffer(7)]],
    constant uint& pos0 [[buffer(8)]],
    constant float& scale [[buffer(9)]],
    constant uint& q_len [[buffer(10)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint row_head_total = q_len * heads;
    const uint row_head = tgid % row_head_total;
    const uint block = tgid / row_head_total;
    const uint row = row_head / heads;
    const uint head = row_head - row * heads;
    const uint kv_head = (head * kv_heads) / heads;
    const uint visible = pos0 + row + 1u;
    const uint q_base = row_head * QSA_HEAD_DIM;
    const uint dim0 = lane * QSA_DIMS_PER_LANE;
    const uint kv_offset = kv_head * QSA_HEAD_DIM;
    const uint kv_stride = kv_heads * QSA_HEAD_DIM;
    const uint slot = row_head * QSA_ATTN_BLOCKS + block;
    threadgroup float scores[QSA_BLOCK_TOKENS];
    threadgroup float q_shared[QSA_HEAD_DIM];

    attn_load_q_shared(q, q_base, q_shared, lane);

    // fase A: os tokens do bloco são {block + 32*j}; o thread `lane` trata os
    // índices j = lane, lane+32, ... — dot sequencial, score bit a bit.
    const uint block_len = (visible > block)
        ? (visible - block + QSA_ATTN_BLOCKS - 1u) / QSA_ATTN_BLOCKS
        : 0u;
    uint j = lane;
    for (; j + QSA_SIMD < block_len; j += 2u * QSA_SIMD) {
        float acc[2];
        #pragma unroll
        for (uint c = 0u; c < 2u; ++c) {
            const uint token = block + (j + c * QSA_SIMD) * QSA_ATTN_BLOCKS;
            acc[c] = attn_sequential_dot(kcache, token * kv_stride + kv_offset, q_shared);
        }
        #pragma unroll
        for (uint c = 0u; c < 2u; ++c) {
            scores[j + c * QSA_SIMD] = acc[c] * scale;
        }
    }
    for (; j < block_len; j += QSA_SIMD) {
        const uint token = block + j * QSA_ATTN_BLOCKS;
        scores[j] = attn_sequential_dot(kcache, token * kv_stride + kv_offset, q_shared) * scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // fase B por bloco: máximo, exp preciso, normalizador, parcial em BF16.
    float local_max = -INFINITY;
    for (uint i = lane; i < block_len; i += QSA_SIMD) local_max = max(local_max, scores[i]);
    const float maximum = simd_max(local_max);
    float local_sum = 0.0f;
    for (uint i = lane; i < block_len; i += QSA_SIMD) {
        const float probability = metal::precise::exp(scores[i] - maximum);
        scores[i] = probability;
        local_sum += probability;
    }
    const float normalizer = simd_sum(local_sum);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float accumulator[QSA_DIMS_PER_LANE];
    #pragma unroll
    for (uint i = 0u; i < QSA_DIMS_PER_LANE; ++i) accumulator[i] = 0.0f;
    for (uint j = 0u; j < block_len; ++j) {
        const float probability = scores[j];
        const uint token = block + j * QSA_ATTN_BLOCKS;
        float value[QSA_DIMS_PER_LANE];
        attn_load8(vcache, token * kv_stride + kv_offset + dim0, value);
        #pragma unroll
        for (uint i = 0u; i < QSA_DIMS_PER_LANE; ++i) {
            accumulator[i] += probability * value[i];
        }
    }
    // A parcial é a soma CRUA dos `exp(s - max_b) * v`: a normalização acontece
    // uma única vez, no fim, pelo normalizador total (como no 2-pass do MLX).
    // Gravada em BF16 — o dtype do intermediário da referência.
    attn_store8(partials, slot * QSA_HEAD_DIM + dim0, accumulator);
    if (lane == 0u) {
        sums[slot] = normalizer;
        maxs[slot] = block_len > 0u ? maximum : -INFINITY;
    }
}

/// `sdpa_vector_2pass` passo 2: um threadgroup por (linha, cabeça). Reduz o
/// máximo sobre os 32 blocos, reescala cada parcial por
/// `precise::exp(max_b - max)` e soma, divide no fim e arredonda uma vez.
kernel void k_sdpa_vector_2pass_2(
    device const uint32_t* partials [[buffer(0)]],
    device const float* sums [[buffer(1)]],
    device const float* maxs [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& heads [[buffer(4)]],
    constant uint& q_len [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint row_head = tgid;
    const uint q_base = row_head * QSA_HEAD_DIM;
    const uint dim0 = lane * QSA_DIMS_PER_LANE;
    const uint base = row_head * QSA_ATTN_BLOCKS;
    float maximum = -INFINITY;
    for (uint b = 0u; b < QSA_ATTN_BLOCKS; ++b) maximum = max(maximum, maxs[base + b]);
    float accumulator[QSA_DIMS_PER_LANE];
    #pragma unroll
    for (uint i = 0u; i < QSA_DIMS_PER_LANE; ++i) accumulator[i] = 0.0f;
    float normalizer = 0.0f;
    for (uint b = 0u; b < QSA_ATTN_BLOCKS; ++b) {
        const float weight = metal::precise::exp(maxs[base + b] - maximum);
        float partial[QSA_DIMS_PER_LANE];
        attn_load8(partials, (base + b) * QSA_HEAD_DIM + dim0, partial);
        #pragma unroll
        for (uint i = 0u; i < QSA_DIMS_PER_LANE; ++i) {
            accumulator[i] += partial[i] * weight;
        }
        normalizer += sums[base + b] * weight;
    }
    #pragma unroll
    for (uint i = 0u; i < QSA_DIMS_PER_LANE; ++i) {
        out[q_base + dim0 + i] = attn_round_to_bf16(accumulator[i] / normalizer);
    }
}

/// XOR butterfly de 32 lanes em f32 (`mlx_emu::emu::simd_sum_xor_f32`): em
/// cada passo `v[l] = v[l] + v[l ^ off]` para off = 1, 2, 4, 8, 16. Lanes
/// diferentes terminam com somas em ordens diferentes; como o oráculo lê a
/// lane 0, o resultado é o da lane 0 difundido para todas.
inline float attn_xor_butterfly(float value) {
    value = value + simd_shuffle_xor(value, 1u);
    value = value + simd_shuffle_xor(value, 2u);
    value = value + simd_shuffle_xor(value, 4u);
    value = value + simd_shuffle_xor(value, 8u);
    value = value + simd_shuffle_xor(value, 16u);
    return simd_broadcast(value, 0u);
}

/// Composição **não fundida** (`attn::unfused_row`, receita §5) para
/// q_len > 4 — o caminho que o MLX usa em D=256. Um threadgroup (32 threads)
/// por (linha, cabeça), com a ordem exata do oráculo em cada etapa:
///
/// 1. `q` pré-escalado e arredondado (`bf(bf16(scale) * q)`);
/// 2. scores BF16: GEMM Steel com K = 256 (múltiplo de 16, sem cauda), dot
///    sequencial em f32 e um arredondamento;
/// 3. máscara causal `finfo(bf16).min` (offset `kv_len - q_len`): os tokens
///    mascarados têm `exp(min - max) == 0` e não mudam nenhuma soma;
/// 4. softmax preciso (`emu::softmax_precise_row`): máximo, `exp(s - max)`,
///    normalizador com a estrutura do `block_softmax`: cada thread soma em
///    sequência 4 elementos contíguos (`N_READS = 4`), `simd_sum` em butterfly
///    xor por simdgroup e outra butterfly sobre as somas dos simdgroups;
///    `P = bf(e * (1/soma))` (multiplicação pelo recíproco);
/// 5. `P_bf16 · V`: GEMM Steel com K = `kv_len` — a **cauda** `K % 16` é
///    acumulada primeiro e depois `0..K - K % 16` (`steel_dot_strided`), em
///    f32, com um único arredondamento BF16.
kernel void k_sdpa_unfused(
    device const float* q [[buffer(0)]],
    device const uint32_t* kcache [[buffer(1)]],
    device const uint32_t* vcache [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& heads [[buffer(4)]],
    constant uint& kv_heads [[buffer(5)]],
    constant uint& kv_len [[buffer(6)]],
    constant uint& q_len [[buffer(7)]],
    constant float& scale [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint row = tgid / heads;
    const uint head = tgid - row * heads;
    const uint kv_head = (head * kv_heads) / heads;
    const uint offset = kv_len - q_len;
    const uint visible = offset + row + 1u;
    const uint q_base = tgid * QSA_HEAD_DIM;
    const uint dim0 = lane * QSA_DIMS_PER_LANE;
    const uint kv_offset = kv_head * QSA_HEAD_DIM;
    const uint kv_stride = kv_heads * QSA_HEAD_DIM;
    threadgroup float scores[QSA_MAX_KEYS];
    threadgroup float q_shared[QSA_HEAD_DIM];

    // 1. `q` pré-escalado e arredondado (fronteira BF16 do fallback do MLX).
    const float scale_bf16 = attn_round_to_bf16(scale);
    for (uint i = lane; i < QSA_HEAD_DIM; i += QSA_SIMD) {
        q_shared[i] = attn_round_to_bf16(scale_bf16 * q[q_base + i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. scores BF16, um thread por token, dot sequencial (K = 256, sem cauda).
    for (uint t = lane; t < visible; t += QSA_SIMD) {
        const float score = attn_sequential_dot(kcache, t * kv_stride + kv_offset, q_shared);
        scores[t] = attn_round_to_bf16(score);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4a. máximo (a ordem não importa; os mascarados são `finfo.min`).
    float local_max = QSA_BF16_MIN;
    for (uint t = lane; t < visible; t += QSA_SIMD) local_max = max(local_max, scores[t]);
    const float maximum = simd_max(local_max);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4b. exponenciais in place (os mascarados valem 0 e não são gravados).
    for (uint t = lane; t < visible; t += QSA_SIMD) {
        scores[t] = metal::precise::exp(scores[t] - maximum);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4c. normalizador com a estrutura do `block_softmax` sobre `kv_len`
    //     elementos: thread lógico `g*32 + lane` soma 4 contíguos em
    //     sequência; butterfly por simdgroup lógico; butterfly das somas.
    const uint threads = (kv_len + 3u) / 4u;
    const uint groups = (threads + QSA_SIMD - 1u) / QSA_SIMD;
    float group_sum = 0.0f; // lane `g` guarda a soma do simdgroup lógico `g`
    for (uint g = 0u; g < groups; ++g) {
        const uint thread_index = g * QSA_SIMD + lane;
        float partial = 0.0f;
        for (uint i = 0u; i < 4u; ++i) {
            const uint index = thread_index * 4u + i;
            if (index < visible) partial += scores[index];
        }
        const float reduced = attn_xor_butterfly(partial);
        if (lane == g) group_sum = reduced;
    }
    const float normalizer = attn_xor_butterfly(group_sum);

    // 5. `P` em BF16 (`e * 1/soma`) e `P · V` em f32, cauda `kv_len % 16`
    //    primeiro e depois `0..aligned` (os mascarados contribuem 0).
    const float reciprocal = 1.0f / normalizer;
    const uint aligned = kv_len - kv_len % 16u;
    float accumulator[QSA_DIMS_PER_LANE];
    #pragma unroll
    for (uint i = 0u; i < QSA_DIMS_PER_LANE; ++i) accumulator[i] = 0.0f;
    const uint tail_end = min(kv_len, visible);
    for (uint t = aligned; t < tail_end; ++t) {
        const float probability = attn_round_to_bf16(scores[t] * reciprocal);
        float value[QSA_DIMS_PER_LANE];
        attn_load8(vcache, t * kv_stride + kv_offset + dim0, value);
        #pragma unroll
        for (uint i = 0u; i < QSA_DIMS_PER_LANE; ++i) {
            accumulator[i] += probability * value[i];
        }
    }
    const uint head_end = min(aligned, visible);
    for (uint t = 0u; t < head_end; ++t) {
        const float probability = attn_round_to_bf16(scores[t] * reciprocal);
        float value[QSA_DIMS_PER_LANE];
        attn_load8(vcache, t * kv_stride + kv_offset + dim0, value);
        #pragma unroll
        for (uint i = 0u; i < QSA_DIMS_PER_LANE; ++i) {
            accumulator[i] += probability * value[i];
        }
    }
    #pragma unroll
    for (uint i = 0u; i < QSA_DIMS_PER_LANE; ++i) {
        out[q_base + dim0 + i] = attn_round_to_bf16(accumulator[i]);
    }
}

// ------------------------------------------- projeção em lote (M >= VL)

/// Máximo de partições de split-k (`K / max(gs, 32)` com K <= 4096, gs = 64).
constant constexpr uint QSA_QMM_MAX_SPLIT_K = 64;

/// `mlx_emu::qk::splitk_reduce` (`col_reduce_small` para sk < 32 e
/// `col_reduce_looped` para 32 <= sk <= 64): parciais já em BF16, somas BF16
/// e, no ramo looped, butterfly xor f32 sobre 32 lanes com um arredondamento.
inline float attn_splitk_reduce(thread const float* partials, uint split_k) {
    if (split_k < 32u) {
        const uint lanes = min(split_k, 8u);
        float output = 0.0f;
        for (uint lane = 0u; lane < lanes; ++lane) {
            float total = 0.0f;
            for (uint index = lane; index < split_k; index += lanes) {
                total = attn_round_to_bf16(partials[index] + total);
            }
            output = lane == 0u ? total : attn_round_to_bf16(total + output);
        }
        return output;
    }
    float lanes[32];
    for (uint lane = 0u; lane < 32u; ++lane) {
        float total = 0.0f;
        for (uint index = lane; index < split_k; index += 32u) {
            total = attn_round_to_bf16(partials[index] + total);
        }
        lanes[lane] = total;
    }
    for (uint off = 1u; off < 32u; off <<= 1u) {
        float previous[32];
        for (uint lane = 0u; lane < 32u; ++lane) previous[lane] = lanes[lane];
        for (uint lane = 0u; lane < 32u; ++lane) {
            lanes[lane] = previous[lane] + previous[lane ^ off];
        }
    }
    return attn_round_to_bf16(lanes[0]);
}

/// Projeção quantizada em lote com a aritmética do `qmm_t`/`qmm_t_splitk` do
/// MLX 0.32.2 (receita §1/§3; oráculo `mlx_emu::qk::forward` com
/// `rows >= batch_limit`): peso desquantizado **em BF16**
/// (`bf(s*q + b)`), `x` arredondado a BF16, acumulação f32 **sequencial em k**
/// dentro de cada partição, cada partição gravada em BF16 e reduzida pelo
/// `col_reduce` BF16 do split-k. Um thread por (linha m, saída n).
///
/// É a forma de referência (porta direta da ordem de soma, sem tiles), usada
/// pelo prefill do bloco QSA (`rows >= VL`) enquanto o `qmm` tilado da V8b
/// não existe; o decode (M = 1) continua no `qmv` da V1.
kernel void k_qsa_qmm(
    device const float* x [[buffer(0)]],
    device const uint32_t* weight [[buffer(1)]],
    device const uint32_t* scales [[buffer(2)]],
    device const uint32_t* biases [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant uint& input [[buffer(5)]],
    constant uint& out_features [[buffer(6)]],
    constant uint& rows [[buffer(7)]],
    constant uint& group_size [[buffer(8)]],
    constant uint& bits [[buffer(9)]],
    constant uint& split_k [[buffer(10)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid >= rows * out_features) return;
    const uint m = tid / out_features;
    const uint n = tid - m * out_features;
    const uint values_per_word = 32u / bits;
    const uint mask = (1u << bits) - 1u;
    const uint words_per_row = input / values_per_word;
    const uint groups = input / group_size;
    const uint partition = input / split_k;
    device const uint32_t* w_row = weight + n * words_per_row;
    device const float* x_row = x + m * input;
    float partials[QSA_QMM_MAX_SPLIT_K];
    for (uint part = 0u; part < split_k; ++part) {
        float accumulator = 0.0f;
        const uint start = part * partition;
        for (uint k = start; k < start + partition; ++k) {
            const uint word = w_row[k / values_per_word];
            const float quant = float((word >> ((k % values_per_word) * bits)) & mask);
            const uint group = n * groups + k / group_size;
            const float scale = attn_bf16_at(scales, group);
            const float bias = attn_bf16_at(biases, group);
            const float dequantized = attn_round_to_bf16(quant * scale + bias);
            accumulator += attn_round_to_bf16(x_row[k]) * dequantized;
        }
        partials[part] = accumulator;
    }
    if (split_k <= 1u) {
        y[tid] = attn_round_to_bf16(partials[0]);
        return;
    }
    for (uint part = 0u; part < split_k; ++part) {
        partials[part] = attn_round_to_bf16(partials[part]);
    }
    y[tid] = attn_splitk_reduce(partials, split_k);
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