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
/// Blocos do `sdpa_vector_2pass` (E4 / V11b: 256 blocos intercalados com
/// carregamento cooperativo GQA-8 e redução paralela no passo 2).
constant constexpr uint QSA_ATTN_BLOCKS = 256;
/// Teto de tokens por bloco do 2-pass (`QSA_MAX_KEYS / QSA_ATTN_BLOCKS` = 8).
constant constexpr uint QSA_BLOCK_TOKENS = QSA_MAX_KEYS / QSA_ATTN_BLOCKS;
/// Simdgroups por threadgroup no 1-pass e no passo 2 do 2-pass.
constant constexpr uint QSA_ATTN_SG = 8;
/// Máximo de cabeças de query por cabeça KV no passo 1 GQA (Qwen4 usa 8).
constant constexpr uint QSA_MAX_GQA = 8;
/// Blocos por threadgroup no passo 1 do 2-pass (`256 / 8 = 32` grupos × 2 KV =
/// 64 TGs com 32/32 lanes ativas em dot sequencial exato 0..255).
constant constexpr uint QSA_2PASS_BLOCKS_PER_TG = 8;
/// Tokens em staging no passo 1 (`32` tokens = 16 KB `kv_sh` com swizzle XOR).
constant constexpr uint QSA_2PASS_TG_TOKENS = 32;
/// Fatias de dimensão no passo 2 do 2-pass (`256 / 64 = 4` TGs × 2 SGs por
/// cabeça = 64 TGs / 128 SGs, `ushort` = 128 B/linha de cache coalescente,
/// metade dos `exp` e soma sequencial exata 0..255).
constant constexpr uint QSA_2PASS2_DIM_SLICES = 4;
constant constexpr uint QSA_2PASS2_SG = 2;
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

/// Quatro palavras (8 elementos BF16) de `packed` a partir do elemento `base`
/// gravadas numa única transação vetorizada `uint4` (16 B alinhados).
inline void attn_store8(
    device uint32_t* packed,
    uint base,
    thread const float value[QSA_DIMS_PER_LANE]) {
    const uint4 out = uint4(
        attn_pack_bf16_pair(value[0], value[1]),
        attn_pack_bf16_pair(value[2], value[3]),
        attn_pack_bf16_pair(value[4], value[5]),
        attn_pack_bf16_pair(value[6], value[7])
    );
    *reinterpret_cast<device uint4*>(packed + (base >> 1)) = out;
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
    const uint n4 = n >> 2;
    if (tid >= n4) return;
    const uint value = tid >> 6;         // tid / 64 (256 floats = 64 float4)
    const uint dim4 = tid & 63u;
    device const float4* src = reinterpret_cast<device const float4*>(q_projected);
    device float4* q4 = reinterpret_cast<device float4*>(q);
    device float4* g4 = reinterpret_cast<device float4*>(gate);
    q4[tid] = src[value * 128u + dim4];
    g4[tid] = src[value * 128u + 64u + dim4];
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

// ------------------------------------------- RMSNorm + RoPE parcial fundidos

/// `RMSNorm` (peso BF16) seguido de `RoPE` parcial num único dispatch, **bit a
/// bit** igual a `k_rms_norm_row` (grupo 256, 2 simdgroups) seguido de
/// `k_rope_partial`: mesma ordem de soma (`float4` contíguo por thread, 4
/// `fma`, `simd_sum`, `tree[2]`), mesmo inverso (`1 / sqrt`, não `rsqrt`) e as
/// mesmas fronteiras de arredondamento BF16.
///
/// Uma threadgroup por (linha, cabeça), 64 threads (2 simdgroups), 4 dims por
/// thread. As 64 primeiras dims são normalizadas, guardadas em `rope_sh[64]` e
/// rotacionadas por `sgid == 0` (uma lane por frequência: `original * cos +
/// rotated * sin`, com `rotated = -x[dim+32]` nas dims 0..31). As 192 dims
/// restantes recebem só a norma, intactas.
kernel void k_norm_rope_partial(
    device const float* x [[buffer(0)]],
    device const uint32_t* weight [[buffer(1)]],
    device float* y [[buffer(2)]],
    device const float* tables [[buffer(3)]],
    constant uint& heads [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tree[2];
    threadgroup float rope_sh[QSA_ROTARY_DIM];

    const uint row = gid / heads;
    const uint base = gid * QSA_HEAD_DIM;
    const uint start = tid * 4u;
    const float4 xv = *reinterpret_cast<device const float4*>(x + base + start);

    float acc = 0.0f;
    acc = fma(xv.x, xv.x, acc);
    acc = fma(xv.y, xv.y, acc);
    acc = fma(xv.z, xv.z, acc);
    acc = fma(xv.w, xv.w, acc);
    const float partial = simd_sum(acc);
    if (lane == 0u) tree[sgid] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = 1.0f / sqrt((tree[0] + tree[1]) / (float)QSA_HEAD_DIM + eps);

    const float n0 = attn_round_to_bf16(attn_round_to_bf16(xv.x * inv) * attn_bf16_at(weight, start + 0u));
    const float n1 = attn_round_to_bf16(attn_round_to_bf16(xv.y * inv) * attn_bf16_at(weight, start + 1u));
    const float n2 = attn_round_to_bf16(attn_round_to_bf16(xv.z * inv) * attn_bf16_at(weight, start + 2u));
    const float n3 = attn_round_to_bf16(attn_round_to_bf16(xv.w * inv) * attn_bf16_at(weight, start + 3u));

    if (start < QSA_ROTARY_DIM) {
        rope_sh[start + 0u] = n0;
        rope_sh[start + 1u] = n1;
        rope_sh[start + 2u] = n2;
        rope_sh[start + 3u] = n3;
    } else {
        *reinterpret_cast<device float4*>(y + base + start) = float4(n0, n1, n2, n3);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        device const float* cos_row = tables + row * QSA_ROTARY_DIM;
        device const float* sin_row = cos_row + QSA_ROTARY_DIM / 2u;
        const uint dim = lane;
        const uint partner = lane + QSA_ROTARY_DIM / 2u;
        const float c = cos_row[lane];
        const float s = sin_row[lane];
        const float original = rope_sh[dim];
        const float rotated = -rope_sh[partner];
        y[base + dim] = attn_round_to_bf16(original * c + rotated * s);
        y[base + partner] = attn_round_to_bf16(rope_sh[partner] * c + rope_sh[dim] * s);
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
    const uint per_token = kv_heads * QSA_HEAD_DIM;
    const uint element = 2u * tid;
    const uint destination = (element < per_token)
        ? (token0 * per_token + element)
        : ((token0 + element / per_token) * per_token + (element % per_token));
    const uint word = destination >> 1;
    const float2 kf = *reinterpret_cast<device const float2*>(k + element);
    const float2 vf = *reinterpret_cast<device const float2*>(v + element);
    kcache[word] = attn_pack_bf16_pair(kf.x, kf.y);
    vcache[word] = attn_pack_bf16_pair(vf.x, vf.y);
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

/// `sdpa_vector` (q_len <= 4, kL < 1024): 8 simdgroups (256 threads) por
/// (linha, cabeça de query).
/// - Fase A: todos os 256 threads rodam em paralelo (`t = tid, tid+256, ...`),
///   cobrindo até 256 tokens em uma única passagem com cargas `uint4` (8 BF16
///   por carga) e dot **sequencial exato** 0..255 (scores bit a bit iguais ao
///   oráculo). Memória de threadgroup reduzida (~9 KB) para máxima ocupação.
/// - Fase B: máximo global e `precise::exp` em 256 threads.
/// - Fase C: `P·V` em ordem **sequencial exata** `0..visible` com 128 threads
///   lendo `uint32_t` (2 BF16 contíguos por thread = 512 B coalescentes por
///   token), divisão no fim e um único arredondamento BF16.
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
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint tid = sgid * QSA_SIMD + lane;
    const uint row = tgid / heads;
    const uint head = tgid - row * heads;
    const uint kv_head = (head * kv_heads) / heads;
    const uint visible = pos0 + row + 1u;
    const uint q_base = tgid * QSA_HEAD_DIM;
    const uint kv_offset_w = (kv_head * QSA_HEAD_DIM) >> 1;
    const uint kv_stride_w = (kv_heads * QSA_HEAD_DIM) >> 1;

    threadgroup float q_shared[QSA_HEAD_DIM];
    threadgroup float scores[QSA_MAX_KEYS];
    threadgroup float sg_max[QSA_ATTN_SG];
    threadgroup float sg_sum[QSA_ATTN_SG];

    // Carrega `q` [256] coalescente (1 elemento por thread).
    q_shared[tid] = q[q_base + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Fase A: 256 tokens em paralelo com cargas vetorizadas `uint4` (32 cargas
    // por token) e dot sequencial exato 0..255.
    for (uint t = tid; t < visible; t += QSA_ATTN_SG * QSA_SIMD) {
        device const uint4* kvec =
            reinterpret_cast<device const uint4*>(kcache + t * kv_stride_w + kv_offset_w);
        float acc = 0.0f;
        for (uint g = 0u; g < QSA_HEAD_DIM / 8u; ++g) {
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

    // Fase B: máximo global e exp preciso em 256 threads.
    float local_max = -INFINITY;
    for (uint t = tid; t < visible; t += QSA_ATTN_SG * QSA_SIMD) {
        local_max = max(local_max, scores[t]);
    }
    const float sg_m = simd_max(local_max);
    if (lane == 0u) sg_max[sgid] = sg_m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float maximum = simd_max(lane < QSA_ATTN_SG ? sg_max[lane] : -INFINITY);

    float local_sum = 0.0f;
    for (uint t = tid; t < visible; t += QSA_ATTN_SG * QSA_SIMD) {
        const float probability = metal::precise::exp(scores[t] - maximum);
        scores[t] = probability;
        local_sum += probability;
    }
    const float sg_s = simd_sum(local_sum);
    if (lane == 0u) sg_sum[sgid] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float normalizer = simd_sum(lane < QSA_ATTN_SG ? sg_sum[lane] : 0.0f);

    // Fase C: `P·V` em ordem sequencial exata `0..visible`. 128 threads lêem
    // `uint32_t` (2 BF16 = 4 B/thread -> 512 B coalescentes por token).
    if (tid < QSA_HEAD_DIM / 2u) {
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        uint v_word = kv_offset_w + tid;
        for (uint tok = 0u; tok < visible; ++tok) {
            const float p = scores[tok];
            const uint word = vcache[v_word];
            acc0 += p * as_type<float>(word << 16);
            acc1 += p * as_type<float>(word & 0xFFFF0000u);
            v_word += kv_stride_w;
        }
        out[q_base + 2u * tid] = attn_round_to_bf16(acc0 / normalizer);
        out[q_base + 2u * tid + 1u] = attn_round_to_bf16(acc1 / normalizer);
    }
}

/// `sdpa_vector_2pass` passo 1 (kL >= 1024, E4): 64 TGs (32 grupos de 8 blocos
/// × 2 cabeças KV) com `gqa` simdgroups, 32/32 lanes ativas em dot sequencial
/// exato 0..255 e `kv_sh[32][32]` de `uint4` com swizzle XOR `col ^ row` (zero
/// conflito de banco) reutilizado entre K e V.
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
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint gqa = heads / kv_heads;
    const uint kv_row_total = q_len * kv_heads;
    const uint kv_row = tgid % kv_row_total;
    const uint block_group = tgid / kv_row_total;
    const uint block0 = block_group * QSA_2PASS_BLOCKS_PER_TG;
    const uint row = kv_row / kv_heads;
    const uint kv_head = kv_row - row * kv_heads;
    const uint head = kv_head * gqa + sgid;
    const uint row_head = row * heads + head;
    const uint visible = pos0 + row + 1u;
    const uint q_base = row_head * QSA_HEAD_DIM;
    const uint dim0 = lane * QSA_DIMS_PER_LANE;
    const uint kv_offset_w = (kv_head * QSA_HEAD_DIM) >> 1;
    const uint kv_stride_w = (kv_heads * QSA_HEAD_DIM) >> 1;

    threadgroup uint4 q_sh[QSA_MAX_GQA][QSA_HEAD_DIM / 8u];
    threadgroup uint4 kv_sh[QSA_2PASS_TG_TOKENS][QSA_HEAD_DIM / 8u];

    // 1. Cada simdgroup carrega sua cabeça Q empacotada em BF16 (`uint4`/lane).
    {
        const float4 q0 = *reinterpret_cast<device const float4*>(q + q_base + dim0);
        const float4 q1 = *reinterpret_cast<device const float4*>(q + q_base + dim0 + 4u);
        q_sh[sgid][lane] = uint4(
            (as_type<uint>(q0.x) >> 16) | (as_type<uint>(q0.y) & 0xFFFF0000u),
            (as_type<uint>(q0.z) >> 16) | (as_type<uint>(q0.w) & 0xFFFF0000u),
            (as_type<uint>(q1.x) >> 16) | (as_type<uint>(q1.y) & 0xFFFF0000u),
            (as_type<uint>(q1.z) >> 16) | (as_type<uint>(q1.w) & 0xFFFF0000u)
        );
    }

    // 2. Caminho `visible <= 1024`: 8 blocos × <=4 tokens = 32 lanes (100% ativas).
    if (visible <= 1024u) {
        const uint b_lane = lane >> 2;  // 0..7
        const uint j_lane = lane & 3u;  // 0..3
        const uint my_block = block0 + b_lane;
        const bool full_1024 = (visible == 1024u);
        const uint my_block_len = full_1024
            ? 4u
            : ((visible > my_block)
                ? (visible - my_block + QSA_ATTN_BLOCKS - 1u) / QSA_ATTN_BLOCKS
                : 0u);

        for (uint sub = sgid; sub < 32u; sub += gqa) {
            const uint bo = sub >> 2;
            const uint j = sub & 3u;
            const uint blk = block0 + bo;
            const uint blen = full_1024
                ? 4u
                : ((visible > blk)
                    ? (visible - blk + QSA_ATTN_BLOCKS - 1u) / QSA_ATTN_BLOCKS
                    : 0u);
            if (j < blen) {
                const uint token = blk + j * QSA_ATTN_BLOCKS;
                kv_sh[sub][lane ^ sub] = *reinterpret_cast<device const uint4*>(
                    kcache + token * kv_stride_w + kv_offset_w + (dim0 >> 1));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float score = -INFINITY;
        const bool active = full_1024 || (j_lane < my_block_len);
        if (active) {
            float acc = 0.0f;
            #pragma unroll(4)
            for (uint g = 0u; g < QSA_HEAD_DIM / 8u; ++g) {
                const uint4 kw = kv_sh[lane][g ^ lane];
                const uint4 qw = q_sh[sgid][g];
                acc += as_type<float>(qw.x << 16) * as_type<float>(kw.x << 16);
                acc += as_type<float>(qw.x & 0xFFFF0000u) * as_type<float>(kw.x & 0xFFFF0000u);
                acc += as_type<float>(qw.y << 16) * as_type<float>(kw.y << 16);
                acc += as_type<float>(qw.y & 0xFFFF0000u) * as_type<float>(kw.y & 0xFFFF0000u);
                acc += as_type<float>(qw.z << 16) * as_type<float>(kw.z << 16);
                acc += as_type<float>(qw.z & 0xFFFF0000u) * as_type<float>(kw.z & 0xFFFF0000u);
                acc += as_type<float>(qw.w << 16) * as_type<float>(kw.w << 16);
                acc += as_type<float>(qw.w & 0xFFFF0000u) * as_type<float>(kw.w & 0xFFFF0000u);
            }
            score = acc * scale;
        }
        float maximum = score;
        maximum = max(maximum, simd_shuffle_xor(maximum, 1u));
        maximum = max(maximum, simd_shuffle_xor(maximum, 2u));
        const float prob = active ? metal::precise::exp(score - maximum) : 0.0f;
        float normalizer = prob;
        normalizer += simd_shuffle_xor(normalizer, 1u);
        normalizer += simd_shuffle_xor(normalizer, 2u);
        if (j_lane == 0u) {
            const uint slot = row_head * QSA_ATTN_BLOCKS + my_block;
            sums[slot] = normalizer;
            maxs[slot] = my_block_len > 0u ? maximum : -INFINITY;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint sub = sgid; sub < 32u; sub += gqa) {
            const uint bo = sub >> 2;
            const uint j = sub & 3u;
            const uint blk = block0 + bo;
            const uint blen = full_1024
                ? 4u
                : ((visible > blk)
                    ? (visible - blk + QSA_ATTN_BLOCKS - 1u) / QSA_ATTN_BLOCKS
                    : 0u);
            if (j < blen) {
                const uint token = blk + j * QSA_ATTN_BLOCKS;
                kv_sh[sub][lane ^ sub] = *reinterpret_cast<device const uint4*>(
                    vcache + token * kv_stride_w + kv_offset_w + (dim0 >> 1));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint bo = 0u; bo < 8u; ++bo) {
            const uint blk = block0 + bo;
            const uint blen = full_1024
                ? 4u
                : ((visible > blk)
                    ? (visible - blk + QSA_ATTN_BLOCKS - 1u) / QSA_ATTN_BLOCKS
                    : 0u);
            float accumulator[QSA_DIMS_PER_LANE];
            #pragma unroll
            for (uint i = 0u; i < QSA_DIMS_PER_LANE; ++i) accumulator[i] = 0.0f;
            const uint sub0 = bo * 4u;
            if (full_1024) {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    const uint sub = sub0 + j;
                    const float p = simd_broadcast(prob, sub);
                    const uint4 vw = kv_sh[sub][lane ^ sub];
                    accumulator[0] += p * as_type<float>(vw.x << 16);
                    accumulator[1] += p * as_type<float>(vw.x & 0xFFFF0000u);
                    accumulator[2] += p * as_type<float>(vw.y << 16);
                    accumulator[3] += p * as_type<float>(vw.y & 0xFFFF0000u);
                    accumulator[4] += p * as_type<float>(vw.z << 16);
                    accumulator[5] += p * as_type<float>(vw.z & 0xFFFF0000u);
                    accumulator[6] += p * as_type<float>(vw.w << 16);
                    accumulator[7] += p * as_type<float>(vw.w & 0xFFFF0000u);
                }
            } else {
                for (uint j = 0u; j < blen; ++j) {
                    const uint sub = sub0 + j;
                    const float p = simd_broadcast(prob, sub);
                    const uint4 vw = kv_sh[sub][lane ^ sub];
                    accumulator[0] += p * as_type<float>(vw.x << 16);
                    accumulator[1] += p * as_type<float>(vw.x & 0xFFFF0000u);
                    accumulator[2] += p * as_type<float>(vw.y << 16);
                    accumulator[3] += p * as_type<float>(vw.y & 0xFFFF0000u);
                    accumulator[4] += p * as_type<float>(vw.z << 16);
                    accumulator[5] += p * as_type<float>(vw.z & 0xFFFF0000u);
                    accumulator[6] += p * as_type<float>(vw.w << 16);
                    accumulator[7] += p * as_type<float>(vw.w & 0xFFFF0000u);
                }
            }
            const uint slot = row_head * QSA_ATTN_BLOCKS + blk;
            attn_store8(partials, slot * QSA_HEAD_DIM + dim0, accumulator);
        }
        return;
    }

    // 3. Caminho `visible > 1024`: 2 passagens de 4 blocos × <=8 tokens = 32 lanes.
    const uint b_lane = lane >> 3;      // 0..3
    const uint j_lane = lane & 7u;      // 0..7
    for (uint hidx = 0u; hidx < 2u; ++hidx) {
        const uint hb0 = block0 + hidx * 4u;
        const uint my_block = hb0 + b_lane;
        const uint my_block_len = (visible > my_block)
            ? (visible - my_block + QSA_ATTN_BLOCKS - 1u) / QSA_ATTN_BLOCKS
            : 0u;

        for (uint sub = sgid; sub < 32u; sub += gqa) {
            const uint bo = sub >> 3;
            const uint j = sub & 7u;
            const uint blk = hb0 + bo;
            const uint blen = (visible > blk)
                ? (visible - blk + QSA_ATTN_BLOCKS - 1u) / QSA_ATTN_BLOCKS
                : 0u;
            if (j < blen) {
                const uint token = blk + j * QSA_ATTN_BLOCKS;
                kv_sh[sub][lane ^ sub] = *reinterpret_cast<device const uint4*>(
                    kcache + token * kv_stride_w + kv_offset_w + (dim0 >> 1));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float score = -INFINITY;
        const bool active = (j_lane < my_block_len);
        if (active) {
            float acc = 0.0f;
            #pragma unroll(4)
            for (uint g = 0u; g < QSA_HEAD_DIM / 8u; ++g) {
                const uint4 kw = kv_sh[lane][g ^ lane];
                const uint4 qw = q_sh[sgid][g];
                acc += as_type<float>(qw.x << 16) * as_type<float>(kw.x << 16);
                acc += as_type<float>(qw.x & 0xFFFF0000u) * as_type<float>(kw.x & 0xFFFF0000u);
                acc += as_type<float>(qw.y << 16) * as_type<float>(kw.y << 16);
                acc += as_type<float>(qw.y & 0xFFFF0000u) * as_type<float>(kw.y & 0xFFFF0000u);
                acc += as_type<float>(qw.z << 16) * as_type<float>(kw.z << 16);
                acc += as_type<float>(qw.z & 0xFFFF0000u) * as_type<float>(kw.z & 0xFFFF0000u);
                acc += as_type<float>(qw.w << 16) * as_type<float>(kw.w << 16);
                acc += as_type<float>(qw.w & 0xFFFF0000u) * as_type<float>(kw.w & 0xFFFF0000u);
            }
            score = acc * scale;
        }
        float maximum = score;
        maximum = max(maximum, simd_shuffle_xor(maximum, 1u));
        maximum = max(maximum, simd_shuffle_xor(maximum, 2u));
        maximum = max(maximum, simd_shuffle_xor(maximum, 4u));
        const float prob = active ? metal::precise::exp(score - maximum) : 0.0f;
        float normalizer = prob;
        normalizer += simd_shuffle_xor(normalizer, 1u);
        normalizer += simd_shuffle_xor(normalizer, 2u);
        normalizer += simd_shuffle_xor(normalizer, 4u);
        if (j_lane == 0u) {
            const uint slot = row_head * QSA_ATTN_BLOCKS + my_block;
            sums[slot] = normalizer;
            maxs[slot] = my_block_len > 0u ? maximum : -INFINITY;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint sub = sgid; sub < 32u; sub += gqa) {
            const uint bo = sub >> 3;
            const uint j = sub & 7u;
            const uint blk = hb0 + bo;
            const uint blen = (visible > blk)
                ? (visible - blk + QSA_ATTN_BLOCKS - 1u) / QSA_ATTN_BLOCKS
                : 0u;
            if (j < blen) {
                const uint token = blk + j * QSA_ATTN_BLOCKS;
                kv_sh[sub][lane ^ sub] = *reinterpret_cast<device const uint4*>(
                    vcache + token * kv_stride_w + kv_offset_w + (dim0 >> 1));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint bo = 0u; bo < 4u; ++bo) {
            const uint blk = hb0 + bo;
            const uint blen = (visible > blk)
                ? (visible - blk + QSA_ATTN_BLOCKS - 1u) / QSA_ATTN_BLOCKS
                : 0u;
            float accumulator[QSA_DIMS_PER_LANE];
            #pragma unroll
            for (uint i = 0u; i < QSA_DIMS_PER_LANE; ++i) accumulator[i] = 0.0f;
            const uint sub0 = bo * QSA_BLOCK_TOKENS;
            for (uint j = 0u; j < blen; ++j) {
                const uint sub = sub0 + j;
                const float p = simd_broadcast(prob, sub);
                const uint4 vw = kv_sh[sub][lane ^ sub];
                accumulator[0] += p * as_type<float>(vw.x << 16);
                accumulator[1] += p * as_type<float>(vw.x & 0xFFFF0000u);
                accumulator[2] += p * as_type<float>(vw.y << 16);
                accumulator[3] += p * as_type<float>(vw.y & 0xFFFF0000u);
                accumulator[4] += p * as_type<float>(vw.z << 16);
                accumulator[5] += p * as_type<float>(vw.z & 0xFFFF0000u);
                accumulator[6] += p * as_type<float>(vw.w << 16);
                accumulator[7] += p * as_type<float>(vw.w & 0xFFFF0000u);
            }
            const uint slot = row_head * QSA_ATTN_BLOCKS + blk;
            attn_store8(partials, slot * QSA_HEAD_DIM + dim0, accumulator);
        }
        if (hidx == 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

/// `sdpa_vector_2pass` passo 2 (E4): 4 TGs × 2 SGs (64 threads/TG) por cabeça
/// = 64 TGs / 128 SGs saturando os 40 cores; 1 `ushort`/thread = 128 B
/// coalescentes/bloco (linha de cache cheia), metade dos `exp` e soma
/// sequencial exata 0..255 (ULP <= 1 estrutural!).
kernel void k_sdpa_vector_2pass_2(
    device const uint32_t* partials [[buffer(0)]],
    device const float* sums [[buffer(1)]],
    device const float* maxs [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& heads [[buffer(4)]],
    constant uint& q_len [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint row_head = tgid / QSA_2PASS2_DIM_SLICES;
    const uint dim_slice = tgid - row_head * QSA_2PASS2_DIM_SLICES;
    const uint q_base = row_head * QSA_HEAD_DIM;
    const uint base = row_head * QSA_ATTN_BLOCKS;
    const uint tid = sgid * QSA_SIMD + lane;     // 0..63
    const uint dim = dim_slice * 64u + tid;      // 0..255

    threadgroup float weights_sh[QSA_ATTN_BLOCKS];
    threadgroup float sg_max[QSA_2PASS2_SG];
    threadgroup float sg_sum[QSA_2PASS2_SG];

    const float m0 = maxs[base + tid];
    const float m1 = maxs[base + 64u + tid];
    const float m2 = maxs[base + 128u + tid];
    const float m3 = maxs[base + 192u + tid];
    const float sg_m = simd_max(max(max(m0, m1), max(m2, m3)));
    if (lane == 0u) sg_max[sgid] = sg_m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float maximum = max(sg_max[0], sg_max[1]);

    const float w0 = metal::precise::exp(m0 - maximum);
    const float w1 = metal::precise::exp(m1 - maximum);
    const float w2 = metal::precise::exp(m2 - maximum);
    const float w3 = metal::precise::exp(m3 - maximum);
    weights_sh[tid] = w0;
    weights_sh[64u + tid] = w1;
    weights_sh[128u + tid] = w2;
    weights_sh[192u + tid] = w3;
    const float sg_n = simd_sum(
        ((sums[base + tid] * w0 + sums[base + 64u + tid] * w1)
         + sums[base + 128u + tid] * w2)
        + sums[base + 192u + tid] * w3);
    if (lane == 0u) sg_sum[sgid] = sg_n;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float normalizer = sg_sum[0] + sg_sum[1];

    float acc = 0.0f;
    device const ushort* p16 = reinterpret_cast<device const ushort*>(partials);
    size_t p_idx = size_t(base) * QSA_HEAD_DIM + dim;
    for (uint b = 0u; b < QSA_ATTN_BLOCKS; b += 8u) {
        const uint p0 = uint(p16[p_idx]) << 16;
        const uint p1 = uint(p16[p_idx + 1u * QSA_HEAD_DIM]) << 16;
        const uint p2 = uint(p16[p_idx + 2u * QSA_HEAD_DIM]) << 16;
        const uint p3 = uint(p16[p_idx + 3u * QSA_HEAD_DIM]) << 16;
        const uint p4 = uint(p16[p_idx + 4u * QSA_HEAD_DIM]) << 16;
        const uint p5 = uint(p16[p_idx + 5u * QSA_HEAD_DIM]) << 16;
        const uint p6 = uint(p16[p_idx + 6u * QSA_HEAD_DIM]) << 16;
        const uint p7 = uint(p16[p_idx + 7u * QSA_HEAD_DIM]) << 16;
        acc += as_type<float>(p0) * weights_sh[b + 0u];
        acc += as_type<float>(p1) * weights_sh[b + 1u];
        acc += as_type<float>(p2) * weights_sh[b + 2u];
        acc += as_type<float>(p3) * weights_sh[b + 3u];
        acc += as_type<float>(p4) * weights_sh[b + 4u];
        acc += as_type<float>(p5) * weights_sh[b + 5u];
        acc += as_type<float>(p6) * weights_sh[b + 6u];
        acc += as_type<float>(p7) * weights_sh[b + 7u];
        p_idx += 8u * QSA_HEAD_DIM;
    }
    out[q_base + dim] = attn_round_to_bf16(acc / normalizer);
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
/// Soma de `P·V` de um token, com as mesmas cargas do caminho denso.
inline void attn_sparse_token_value(
    device const uint32_t* vcache,
    uint base,
    float weight,
    thread float accumulator[QSA_DIMS_PER_LANE]) {
    float value[QSA_DIMS_PER_LANE];
    attn_load8(vcache, base, value);
    #pragma unroll
    for (uint j = 0u; j < QSA_DIMS_PER_LANE; ++j) {
        accumulator[j] += weight * value[j];
    }
}

/// Partições do `k_attn_sparse_2pass` (32 partições × 2 KV = 64 TGs × 8 SGs
/// = 512 SGs saturando os 40 cores do M3 Max com carregamento cooperativo GQA-8).
constant constexpr uint QSA_SPARSE_2PASS_PARTS = 32;

/// Atenção esparsa (1-pass, usada para `rows > 1` no prefill em lote ou sem scratch):
/// cada consulta lê só os blocos escolhidos pelo indexer mais a cauda incompleta,
/// com cargas vetorizadas `uint4` e softmax online por bloco de 4 tokens.
kernel void k_attn_sparse(
    device const float* q [[buffer(0)]],
    device const uint32_t* kcache [[buffer(1)]],
    device const uint32_t* vcache [[buffer(2)]],
    device float* out [[buffer(3)]],
    device const uint* block_ids [[buffer(4)]],
    device const uint* block_valid [[buffer(5)]],
    constant uint& heads [[buffer(6)]],
    constant uint& kv_heads [[buffer(7)]],
    constant uint& kv_len [[buffer(8)]],
    constant uint& q_len [[buffer(9)]],
    constant uint& top_k [[buffer(10)]],
    constant uint& ratio [[buffer(11)]],
    constant float& scale [[buffer(12)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row = tgid / heads;
    const uint head = tgid - row * heads;
    const uint kv_head = (head * kv_heads) / heads;
    const uint dim0 = lane * QSA_DIMS_PER_LANE;
    const uint q_base = tgid * QSA_HEAD_DIM;
    const uint kv_offset_w = (kv_head * QSA_HEAD_DIM) >> 1;
    const uint kv_stride_w = (kv_heads * QSA_HEAD_DIM) >> 1;
    const uint lane_w = dim0 >> 1;

    // Tokens visíveis da linha e a primeira posição da cauda incompleta.
    const uint visible = kv_len - q_len + row + 1u;
    const uint complete_blocks = visible / ratio;
    const uint tail_start = complete_blocks * ratio;

    const float4 q0 = *reinterpret_cast<device const float4*>(q + q_base + dim0);
    const float4 q1 = *reinterpret_cast<device const float4*>(q + q_base + dim0 + 4u);
    const float q_lane[QSA_DIMS_PER_LANE] = {
        scale * q0.x, scale * q0.y, scale * q0.z, scale * q0.w,
        scale * q1.x, scale * q1.y, scale * q1.z, scale * q1.w,
    };

    float accumulator[QSA_DIMS_PER_LANE] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float running_max = -INFINITY;
    float running_sum = 0.0f;

    const device uint* row_ids = block_ids + row * top_k;
    const device uint* row_valid = block_valid + row * top_k;

    // 1. Blocos escolhidos, em ordem crescente de id (válidos sempre vêm primeiro).
    if (ratio == 4u) {
        for (uint slot = 0u; slot < top_k; ++slot) {
            if (row_valid[slot] == 0u) {
                break;
            }
            const uint blk = row_ids[slot];
            if (blk >= complete_blocks) {
                continue;
            }
            const uint first = blk * 4u;
            float s[4];
            #pragma unroll
            for (uint b = 0u; b < 4u; ++b) {
                const uint4 kw = *reinterpret_cast<device const uint4*>(
                    kcache + (first + b) * kv_stride_w + kv_offset_w + lane_w);
                float partial = 0.0f;
                partial += q_lane[0] * as_type<float>(kw.x << 16);
                partial += q_lane[1] * as_type<float>(kw.x & 0xFFFF0000u);
                partial += q_lane[2] * as_type<float>(kw.y << 16);
                partial += q_lane[3] * as_type<float>(kw.y & 0xFFFF0000u);
                partial += q_lane[4] * as_type<float>(kw.z << 16);
                partial += q_lane[5] * as_type<float>(kw.z & 0xFFFF0000u);
                partial += q_lane[6] * as_type<float>(kw.w << 16);
                partial += q_lane[7] * as_type<float>(kw.w & 0xFFFF0000u);
                s[b] = simd_sum(partial);
            }
            const float bmax = max(max(s[0], s[1]), max(s[2], s[3]));
            if (bmax > running_max) {
                const float factor = (running_max > -INFINITY)
                    ? metal::precise::exp(running_max - bmax)
                    : 0.0f;
                running_sum *= factor;
                #pragma unroll
                for (uint j = 0u; j < QSA_DIMS_PER_LANE; ++j) {
                    accumulator[j] *= factor;
                }
                running_max = bmax;
            }
            const float w0 = metal::precise::exp(s[0] - running_max);
            const float w1 = metal::precise::exp(s[1] - running_max);
            const float w2 = metal::precise::exp(s[2] - running_max);
            const float w3 = metal::precise::exp(s[3] - running_max);
            running_sum += (w0 + w1) + (w2 + w3);
            const float ws[4] = {w0, w1, w2, w3};
            #pragma unroll
            for (uint b = 0u; b < 4u; ++b) {
                const float wb = ws[b];
                const uint4 vw = *reinterpret_cast<device const uint4*>(
                    vcache + (first + b) * kv_stride_w + kv_offset_w + lane_w);
                accumulator[0] += wb * as_type<float>(vw.x << 16);
                accumulator[1] += wb * as_type<float>(vw.x & 0xFFFF0000u);
                accumulator[2] += wb * as_type<float>(vw.y << 16);
                accumulator[3] += wb * as_type<float>(vw.y & 0xFFFF0000u);
                accumulator[4] += wb * as_type<float>(vw.z << 16);
                accumulator[5] += wb * as_type<float>(vw.z & 0xFFFF0000u);
                accumulator[6] += wb * as_type<float>(vw.w << 16);
                accumulator[7] += wb * as_type<float>(vw.w & 0xFFFF0000u);
            }
        }
    } else {
        for (uint slot = 0u; slot < top_k; ++slot) {
            if (row_valid[slot] == 0u) {
                break;
            }
            const uint blk = row_ids[slot];
            if (blk >= complete_blocks) {
                continue;
            }
            const uint first = blk * ratio;
            for (uint t = first; t < first + ratio; ++t) {
                const uint4 kw = *reinterpret_cast<device const uint4*>(
                    kcache + t * kv_stride_w + kv_offset_w + lane_w);
                float partial = 0.0f;
                partial += q_lane[0] * as_type<float>(kw.x << 16);
                partial += q_lane[1] * as_type<float>(kw.x & 0xFFFF0000u);
                partial += q_lane[2] * as_type<float>(kw.y << 16);
                partial += q_lane[3] * as_type<float>(kw.y & 0xFFFF0000u);
                partial += q_lane[4] * as_type<float>(kw.z << 16);
                partial += q_lane[5] * as_type<float>(kw.z & 0xFFFF0000u);
                partial += q_lane[6] * as_type<float>(kw.w << 16);
                partial += q_lane[7] * as_type<float>(kw.w & 0xFFFF0000u);
                const float score = simd_sum(partial);
                float weight;
                if (score > running_max) {
                    const float factor = (running_max > -INFINITY)
                        ? metal::precise::exp(running_max - score)
                        : 0.0f;
                    running_sum *= factor;
                    #pragma unroll
                    for (uint j = 0u; j < QSA_DIMS_PER_LANE; ++j) {
                        accumulator[j] *= factor;
                    }
                    running_max = score;
                    weight = 1.0f;
                } else {
                    weight = metal::precise::exp(score - running_max);
                }
                running_sum += weight;
                const uint4 vw = *reinterpret_cast<device const uint4*>(
                    vcache + t * kv_stride_w + kv_offset_w + lane_w);
                accumulator[0] += weight * as_type<float>(vw.x << 16);
                accumulator[1] += weight * as_type<float>(vw.x & 0xFFFF0000u);
                accumulator[2] += weight * as_type<float>(vw.y << 16);
                accumulator[3] += weight * as_type<float>(vw.y & 0xFFFF0000u);
                accumulator[4] += weight * as_type<float>(vw.z << 16);
                accumulator[5] += weight * as_type<float>(vw.z & 0xFFFF0000u);
                accumulator[6] += weight * as_type<float>(vw.w << 16);
                accumulator[7] += weight * as_type<float>(vw.w & 0xFFFF0000u);
            }
        }
    }

    // 2. Cauda incompleta: sempre visível (não entrou no pooling).
    for (uint t = tail_start; t < visible; ++t) {
        const uint4 kw = *reinterpret_cast<device const uint4*>(
            kcache + t * kv_stride_w + kv_offset_w + lane_w);
        float partial = 0.0f;
        partial += q_lane[0] * as_type<float>(kw.x << 16);
        partial += q_lane[1] * as_type<float>(kw.x & 0xFFFF0000u);
        partial += q_lane[2] * as_type<float>(kw.y << 16);
        partial += q_lane[3] * as_type<float>(kw.y & 0xFFFF0000u);
        partial += q_lane[4] * as_type<float>(kw.z << 16);
        partial += q_lane[5] * as_type<float>(kw.z & 0xFFFF0000u);
        partial += q_lane[6] * as_type<float>(kw.w << 16);
        partial += q_lane[7] * as_type<float>(kw.w & 0xFFFF0000u);
        const float score = simd_sum(partial);
        float weight;
        if (score > running_max) {
            const float factor = (running_max > -INFINITY)
                ? metal::precise::exp(running_max - score)
                : 0.0f;
            running_sum *= factor;
            #pragma unroll
            for (uint j = 0u; j < QSA_DIMS_PER_LANE; ++j) {
                accumulator[j] *= factor;
            }
            running_max = score;
            weight = 1.0f;
        } else {
            weight = metal::precise::exp(score - running_max);
        }
        running_sum += weight;
        const uint4 vw = *reinterpret_cast<device const uint4*>(
            vcache + t * kv_stride_w + kv_offset_w + lane_w);
        accumulator[0] += weight * as_type<float>(vw.x << 16);
        accumulator[1] += weight * as_type<float>(vw.x & 0xFFFF0000u);
        accumulator[2] += weight * as_type<float>(vw.y << 16);
        accumulator[3] += weight * as_type<float>(vw.y & 0xFFFF0000u);
        accumulator[4] += weight * as_type<float>(vw.z << 16);
        accumulator[5] += weight * as_type<float>(vw.z & 0xFFFF0000u);
        accumulator[6] += weight * as_type<float>(vw.w << 16);
        accumulator[7] += weight * as_type<float>(vw.w & 0xFFFF0000u);
    }

    const float reciprocal = running_sum > 0.0f ? 1.0f / running_sum : 0.0f;
    device float4* out4 = reinterpret_cast<device float4*>(out + q_base + dim0);
    out4[0] = float4(
        accumulator[0] * reciprocal,
        accumulator[1] * reciprocal,
        accumulator[2] * reciprocal,
        accumulator[3] * reciprocal
    );
    out4[1] = float4(
        accumulator[4] * reciprocal,
        accumulator[5] * reciprocal,
        accumulator[6] * reciprocal,
        accumulator[7] * reciprocal
    );
}

/// Atenção esparsa 2-pass, passo 1 (M=1 / decode): 64 TGs (32 partições × 2 KV)
/// × `gqa` simdgroups = 512 SGs saturando os 40 cores do M3 Max.
///
/// Cada TG compartilha o carregamento de K e V entre as 8 cabeças GQA (redução
/// de 8× no tráfego de memória): SGs 0..3 carregam K[0..3] e SGs 4..7 carregam
/// V[0..3] de cada bloco de 4 tokens em `k_sh`/`v_sh` (4 KB total, 1 `uint4`
/// coalescente por thread), seguido de softmax online por bloco em f32.
/// As parciais são gravadas em f32 no buffer `TwoPassScratch::partials`
/// (32 × 256 × 4 B = 32 KB/cabeça <= 128 KB já alocados).
kernel void k_attn_sparse_2pass_1(
    device const float* q [[buffer(0)]],
    device const uint32_t* kcache [[buffer(1)]],
    device const uint32_t* vcache [[buffer(2)]],
    device float* partials [[buffer(3)]],
    device float* sums [[buffer(4)]],
    device float* maxs [[buffer(5)]],
    device const uint* block_ids [[buffer(6)]],
    device const uint* block_valid [[buffer(7)]],
    constant uint& heads [[buffer(8)]],
    constant uint& kv_heads [[buffer(9)]],
    constant uint& kv_len [[buffer(10)]],
    constant uint& q_len [[buffer(11)]],
    constant uint& top_k [[buffer(12)]],
    constant uint& ratio [[buffer(13)]],
    constant float& scale [[buffer(14)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint gqa = heads / kv_heads;
    const uint part = tgid % QSA_SPARSE_2PASS_PARTS;
    const uint kv_row = tgid / QSA_SPARSE_2PASS_PARTS;
    const uint row = kv_row / kv_heads;
    const uint kv_head = kv_row - row * kv_heads;
    const uint head = kv_head * gqa + sgid;
    const uint row_head = row * heads + head;
    const uint dim0 = lane * QSA_DIMS_PER_LANE;
    const uint q_base = row_head * QSA_HEAD_DIM;
    const uint kv_offset_w = (kv_head * QSA_HEAD_DIM) >> 1;
    const uint kv_stride_w = (kv_heads * QSA_HEAD_DIM) >> 1;
    const uint lane_w = dim0 >> 1;

    const uint visible = kv_len - q_len + row + 1u;
    const uint complete_blocks = visible / ratio;
    const uint tail_start = complete_blocks * ratio;

    const float4 q0 = *reinterpret_cast<device const float4*>(q + q_base + dim0);
    const float4 q1 = *reinterpret_cast<device const float4*>(q + q_base + dim0 + 4u);
    const float q_lane[QSA_DIMS_PER_LANE] = {
        scale * q0.x, scale * q0.y, scale * q0.z, scale * q0.w,
        scale * q1.x, scale * q1.y, scale * q1.z, scale * q1.w,
    };

    float acc[QSA_DIMS_PER_LANE] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float running_max = -INFINITY;
    float running_sum = 0.0f;

    const device uint* row_ids = block_ids + row * top_k;
    const device uint* row_valid = block_valid + row * top_k;

    threadgroup uint4 k_sh[4][QSA_HEAD_DIM / 8u];
    threadgroup uint4 v_sh[4][QSA_HEAD_DIM / 8u];

    if (ratio == 4u && gqa == 8u) {
        for (uint slot = part; slot < top_k; slot += QSA_SPARSE_2PASS_PARTS) {
            if (row_valid[slot] == 0u) {
                break;
            }
            const uint blk = row_ids[slot];
            if (blk >= complete_blocks) {
                continue;
            }
            const uint first = blk * 4u;
            if (sgid < 4u) {
                const uint tok = first + sgid;
                k_sh[sgid][lane] = *reinterpret_cast<device const uint4*>(
                    kcache + tok * kv_stride_w + kv_offset_w + lane_w);
            } else {
                const uint tok = first + (sgid - 4u);
                v_sh[sgid - 4u][lane] = *reinterpret_cast<device const uint4*>(
                    vcache + tok * kv_stride_w + kv_offset_w + lane_w);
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
                for (uint j = 0u; j < QSA_DIMS_PER_LANE; ++j) {
                    acc[j] *= factor;
                }
                running_max = bmax;
            }
            const float w0 = metal::precise::exp(s[0] - running_max);
            const float w1 = metal::precise::exp(s[1] - running_max);
            const float w2 = metal::precise::exp(s[2] - running_max);
            const float w3 = metal::precise::exp(s[3] - running_max);
            running_sum += (w0 + w1) + (w2 + w3);
            const float ws[4] = {w0, w1, w2, w3};
            #pragma unroll
            for (uint b = 0u; b < 4u; ++b) {
                const float wb = ws[b];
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
    } else {
        for (uint slot = part; slot < top_k; slot += QSA_SPARSE_2PASS_PARTS) {
            if (row_valid[slot] == 0u) {
                break;
            }
            const uint blk = row_ids[slot];
            if (blk >= complete_blocks) {
                continue;
            }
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
                    for (uint j = 0u; j < QSA_DIMS_PER_LANE; ++j) {
                        acc[j] *= factor;
                    }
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

    // Cauda incompleta: só a partição 0 processa os 0..ratio-1 tokens finais.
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
                for (uint j = 0u; j < QSA_DIMS_PER_LANE; ++j) {
                    acc[j] *= factor;
                }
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

    const uint pslot = row_head * QSA_SPARSE_2PASS_PARTS + part;
    if (lane == 0u) {
        sums[pslot] = running_sum;
        maxs[pslot] = running_max;
    }
    device float4* pout = reinterpret_cast<device float4*>(partials + pslot * QSA_HEAD_DIM + dim0);
    pout[0] = float4(acc[0], acc[1], acc[2], acc[3]);
    pout[1] = float4(acc[4], acc[5], acc[6], acc[7]);
}

/// Atenção esparsa 2-pass, passo 2: combina as 32 partições em f32 sem memória
/// de threadgroup e sem barreiras (`QSA_SPARSE_2PASS_PARTS == 32 == QSA_SIMD`).
/// 4 TGs × 64 threads por cabeça = 64 TGs saturando o M3 Max.
kernel void k_attn_sparse_2pass_2(
    device const float* partials [[buffer(0)]],
    device const float* sums [[buffer(1)]],
    device const float* maxs [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& heads [[buffer(4)]],
    constant uint& q_len [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row_head = tgid / QSA_2PASS2_DIM_SLICES;
    const uint dim_slice = tgid - row_head * QSA_2PASS2_DIM_SLICES;
    const uint tid = sgid * QSA_SIMD + lane;
    const uint dim = dim_slice * 64u + tid;
    const uint base = row_head * QSA_SPARSE_2PASS_PARTS;
    const uint q_base = row_head * QSA_HEAD_DIM;

    const float m = maxs[base + lane];
    const float s = sums[base + lane];
    const float global_max = simd_max(m);
    const float w = (m > -INFINITY) ? metal::precise::exp(m - global_max) : 0.0f;
    const float normalizer = simd_sum(s * w);

    float acc = 0.0f;
    size_t p_idx = size_t(base) * QSA_HEAD_DIM + dim;
    #pragma unroll(8)
    for (uint p = 0u; p < QSA_SPARSE_2PASS_PARTS; ++p) {
        const float wp = simd_broadcast(w, p);
        if (wp > 0.0f) {
            acc += partials[p_idx] * wp;
        }
        p_idx += QSA_HEAD_DIM;
    }
    out[q_base + dim] = (normalizer > 0.0f) ? (acc / normalizer) : 0.0f;
}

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
    const uint n4 = n >> 2;
    if (tid >= n4) return;
    const float4 a = reinterpret_cast<device const float4*>(attended)[tid];
    const float4 g = reinterpret_cast<device const float4*>(gate)[tid];
    reinterpret_cast<device float4*>(y)[tid] = float4(
        attn_round_to_bf16(a.x * attn_sigmoid_bf16(g.x)),
        attn_round_to_bf16(a.y * attn_sigmoid_bf16(g.y)),
        attn_round_to_bf16(a.z * attn_sigmoid_bf16(g.z)),
        attn_round_to_bf16(a.w * attn_sigmoid_bf16(g.w))
    );
}

// ------------------------------------------------- KV int8 assimétrico (audit #5)
//
// Fatia isolada do cache KV int8 assimétrico `u8` (`LLMH_KV_DTYPE=int8`):
// apenso contíguo e SDPA densa de token único sobre `uchar` com `min`/`scale`
// `f16` por grupo de 16. A aritmética espelha
// `gpu::kv_quant::quantize_u8_group16_asym` (min = f16(vmin),
// scale = f16((vmax - vmin)/255), q = rint((x - min)/scale) em [0..255]).
// Helpers têm prefixo `kvi8_` e os kernels nomes próprios: nada colide com
// `attn_*` daqui nem com `pkvi8_*`/`k_paged_*_i8` da biblioteca combinada.
//
// Layout dos buffers (contíguo, sem paginação):
//   k_cache / v_cache  : uchar [cap, kv_heads, head_dim]
//   k_scales / v_scales: half  [cap, kv_heads, head_dim / 16]  (escala f16 por
//                        grupo de 16 — 1 grupo por 2 lanes de atenção de 8 dims!)
//   k_mins   / v_mins  : half  [cap, kv_heads, head_dim / 16]  (min f16 por grupo)

constant constexpr uint KVI8_GROUP = 16u;
constant constexpr uint KVI8_HEAD_DIM = QSA_HEAD_DIM;
constant constexpr uint KVI8_DIMS_PER_LANE = 8u;

/// Quantiza um grupo de 16 floats assimétrico: grava os 16 `u8` em `dst`, a
/// escala `f16` em `scale_out` e o `min` `f16` em `min_out`, com
/// round-to-nearest-even (`rint`) e o `min` efetivo re-convertido de `f16`.
inline void kvi8_quantize_group16_asym(
    device const float* src,
    device uchar* dst,
    device half* scale_out,
    device half* min_out) {
    float vmin = INFINITY;
    float vmax = -INFINITY;
    #pragma unroll
    for (uint j = 0u; j < KVI8_GROUP; ++j) {
        vmin = fmin(vmin, src[j]);
        vmax = fmax(vmax, src[j]);
    }

    half min_h = isfinite(vmin) ? half(vmin) : half(0.0f);
    const float min = (float)min_h;
    const float range = vmax - vmin;
    half scale_h = (range > 0.0f && isfinite(range)) ? half(range / 255.0f) : half(0.0f);
    const float scale = (float)scale_h;
    const float inv = (scale > 0.0f && isfinite(scale)) ? (1.0f / scale) : 0.0f;
    *scale_out = scale_h;
    *min_out = min_h;

    #pragma unroll
    for (uint j = 0u; j < KVI8_GROUP; ++j) {
        const float q = rint((src[j] - min) * inv);
        dst[j] = (uchar)clamp(q, 0.0f, 255.0f);
    }
}

/// Anexa `rows` tokens de K/V (F32 `[rows, kv_heads, head_dim]`) no cache
/// contíguo int8 assimétrico a partir do token `token0`.
///
/// 1 thread por `(row, kv_head, group_idx)`: lê 16 floats de K e de V, calcula
/// `min`/`max` de cada grupo, grava a escala e o min `f16` exatos e os 16
/// valores `u8` quantizados.
kernel void k_kv_append_i8(
    device const float*  k_in     [[buffer(0)]],
    device const float*  v_in     [[buffer(1)]],
    device uchar*        k_cache  [[buffer(2)]],
    device uchar*        v_cache  [[buffer(3)]],
    device half*         k_scales [[buffer(4)]],
    device half*         v_scales [[buffer(5)]],
    device half*         k_mins   [[buffer(6)]],
    device half*         v_mins   [[buffer(7)]],
    constant uint32_t&   kv_heads [[buffer(8)]],
    constant uint32_t&   token0   [[buffer(9)]],
    constant uint32_t&   rows     [[buffer(10)]],
    constant uint32_t&   groups   [[buffer(11)]],
    uint gid [[thread_position_in_grid]]) {
    const uint width_groups = kv_heads * groups;
    const uint total = rows * width_groups;
    if (gid >= total) return;

    const uint row = gid / width_groups;
    const uint rem = gid - row * width_groups;
    const uint kv_head = rem / groups;
    const uint group_idx = rem - kv_head * groups;

    const size_t src = size_t(row) * (kv_heads * KVI8_HEAD_DIM)
                     + size_t(kv_head) * KVI8_HEAD_DIM
                     + size_t(group_idx) * KVI8_GROUP;
    const size_t dst = (size_t(token0) + size_t(row)) * (kv_heads * KVI8_HEAD_DIM)
                     + size_t(kv_head) * KVI8_HEAD_DIM
                     + size_t(group_idx) * KVI8_GROUP;
    const size_t scale_dst = ((size_t(token0) + size_t(row)) * kv_heads + kv_head) * groups
                           + group_idx;

    kvi8_quantize_group16_asym(k_in + src, k_cache + dst, k_scales + scale_dst, k_mins + scale_dst);
    kvi8_quantize_group16_asym(v_in + src, v_cache + dst, v_scales + scale_dst, v_mins + scale_dst);
}

/// SDPA densa int8 assimétrica de token único (`head_dim = 256`, 1 simdgroup /
/// 32 lanes por cabeça de query). Cada lane cobre 8 dims; um grupo de 16 cobre
/// 2 lanes (`group_idx = lane >> 1`). O dot é `q·(u8·scale + min)` com o termo
/// `min` acumulado via `q_sum` por lane, e a acumulação de V usa um `min_acc`
/// escalar. A saída é F32 arredondado para BF16, como `k_sdpa_vector`.
kernel void k_sdpa_vector_i8(
    device const float*   q        [[buffer(0)]],
    device const uchar*   k_cache  [[buffer(1)]],
    device const uchar*   v_cache  [[buffer(2)]],
    device const half*    k_scales [[buffer(3)]],
    device const half*    v_scales [[buffer(4)]],
    device const half*    k_mins   [[buffer(5)]],
    device const half*    v_mins   [[buffer(6)]],
    device float*         out      [[buffer(7)]],
    constant uint32_t&    heads    [[buffer(8)]],
    constant uint32_t&    kv_heads [[buffer(9)]],
    constant uint32_t&    kv_len   [[buffer(10)]],
    constant float&       scale    [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    if (tgid >= heads) return;
    const uint gqa = heads / kv_heads;
    const uint kv_head = tgid / gqa;
    const uint dim0 = lane * KVI8_DIMS_PER_LANE;
    // 8 dims por lane caem dentro de um único grupo de 16 (2 lanes por grupo).
    const uint groups = KVI8_HEAD_DIM / KVI8_GROUP;
    const uint group_idx = dim0 / KVI8_GROUP;
    const uint q_base = tgid * KVI8_HEAD_DIM;
    const uint kv_offset = kv_head * KVI8_HEAD_DIM + dim0;
    const uint kv_stride = kv_heads * KVI8_HEAD_DIM;
    const uint scale_offset = kv_head * groups + group_idx;
    const uint scale_stride = kv_heads * groups;

    const float4 q0 = *reinterpret_cast<device const float4*>(q + q_base + dim0);
    const float4 q1 = *reinterpret_cast<device const float4*>(q + q_base + dim0 + 4u);
    const float q_lane[KVI8_DIMS_PER_LANE] = {
        scale * q0.x, scale * q0.y, scale * q0.z, scale * q0.w,
        scale * q1.x, scale * q1.y, scale * q1.z, scale * q1.w,
    };
    // Soma dos 8 q por lane, constante ao longo dos tokens (grupo de 16).
    const float q_sum = q_lane[0] + q_lane[1] + q_lane[2] + q_lane[3]
                      + q_lane[4] + q_lane[5] + q_lane[6] + q_lane[7];

    float acc[KVI8_DIMS_PER_LANE] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float min_acc = 0.0f;
    float running_max = -INFINITY;
    float running_sum = 0.0f;

    for (uint t = 0u; t < kv_len; ++t) {
        const size_t addr = size_t(t) * kv_stride + kv_offset;
        const size_t scale_addr = size_t(t) * scale_stride + scale_offset;

        const float k_scale = (float)k_scales[scale_addr];
        const float k_min = (float)k_mins[scale_addr];
        const uchar4 k0 = *reinterpret_cast<device const uchar4*>(k_cache + addr);
        const uchar4 k1 = *reinterpret_cast<device const uchar4*>(k_cache + addr + 4u);
        float p = 0.0f;
        p += q_lane[0] * (float)k0.x;
        p += q_lane[1] * (float)k0.y;
        p += q_lane[2] * (float)k0.z;
        p += q_lane[3] * (float)k0.w;
        p += q_lane[4] * (float)k1.x;
        p += q_lane[5] * (float)k1.y;
        p += q_lane[6] * (float)k1.z;
        p += q_lane[7] * (float)k1.w;
        p = p * k_scale + k_min * q_sum;
        const float score = simd_sum(p);

        float weight;
        if (score > running_max) {
            const float factor = (running_max > -INFINITY)
                ? metal::precise::exp(running_max - score)
                : 0.0f;
            running_sum *= factor;
            #pragma unroll
            for (uint j = 0u; j < KVI8_DIMS_PER_LANE; ++j) acc[j] *= factor;
            min_acc *= factor;
            running_max = score;
            weight = 1.0f;
        } else {
            weight = metal::precise::exp(score - running_max);
        }
        running_sum += weight;

        const float v_scale = (float)v_scales[scale_addr];
        const float v_min = (float)v_mins[scale_addr];
        const uchar4 v0 = *reinterpret_cast<device const uchar4*>(v_cache + addr);
        const uchar4 v1 = *reinterpret_cast<device const uchar4*>(v_cache + addr + 4u);
        const float wv = weight * v_scale;
        acc[0] = fma(wv, (float)v0.x, acc[0]);
        acc[1] = fma(wv, (float)v0.y, acc[1]);
        acc[2] = fma(wv, (float)v0.z, acc[2]);
        acc[3] = fma(wv, (float)v0.w, acc[3]);
        acc[4] = fma(wv, (float)v1.x, acc[4]);
        acc[5] = fma(wv, (float)v1.y, acc[5]);
        acc[6] = fma(wv, (float)v1.z, acc[6]);
        acc[7] = fma(wv, (float)v1.w, acc[7]);
        min_acc = fma(weight, v_min, min_acc);
    }

    const float inv_sum = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
    device float* dst = out + q_base + dim0;
    #pragma unroll
    for (uint j = 0u; j < KVI8_DIMS_PER_LANE; ++j) {
        dst[j] = attn_round_to_bf16((acc[j] + min_acc) * inv_sum);
    }
}

/// Atenção esparsa 2-pass, passo 1, **KV int8 assimétrico** (audit #5): mesma
/// grade e mesmo layout de `k_attn_sparse_2pass_1` (`tgid` por linha × cabeça
/// KV × partição; `sgid` = cabeça de consulta dentro do grupo GQA), mas lendo
/// K/V em `uchar` com `scale`/`min` `f16` por grupo de 16 (`KvCacheInt8`).
/// Cada lane cobre 8 dims (`dim0 = lane * 8`, 2 lanes compartilham 1 grupo de
/// 16: `group_idx = lane >> 1`); o dot e o softmax online em f32 seguem a
/// aritmética de `k_sdpa_vector_i8`. As parciais/somas/máximos gravados são
/// **os mesmos** consumidos por `k_attn_sparse_2pass_2`, que é reutilizado sem
/// alteração (`min_acc` é somado a cada `acc[j]` antes de gravar `partials`).
/// Busca binária de `n_valid` no array monotônico `row_valid[0..top_k]` (`1..1, 0..0`).
inline uint kvi8_count_valid_blocks(device const uint* row_valid, uint top_k) {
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

inline float kvi8_dot_lane(const thread float* q_lane, float q_sum, uint2 kw, float k_scale, float k_min) {
    const uchar4 k0 = as_type<uchar4>(kw.x);
    const uchar4 k1 = as_type<uchar4>(kw.y);
    float p = q_lane[0] * float(k0.x);
    p = fma(q_lane[1], float(k0.y), p);
    p = fma(q_lane[2], float(k0.z), p);
    p = fma(q_lane[3], float(k0.w), p);
    p = fma(q_lane[4], float(k1.x), p);
    p = fma(q_lane[5], float(k1.y), p);
    p = fma(q_lane[6], float(k1.z), p);
    p = fma(q_lane[7], float(k1.w), p);
    return fma(p, k_scale, k_min * q_sum);
}

inline void kvi8_acc_v_lane(thread float* acc, thread float* min_acc, uint2 vw, float ws, float weight, float v_min) {
    const uchar4 v0 = as_type<uchar4>(vw.x);
    const uchar4 v1 = as_type<uchar4>(vw.y);
    acc[0] = fma(ws, float(v0.x), acc[0]);
    acc[1] = fma(ws, float(v0.y), acc[1]);
    acc[2] = fma(ws, float(v0.z), acc[2]);
    acc[3] = fma(ws, float(v0.w), acc[3]);
    acc[4] = fma(ws, float(v1.x), acc[4]);
    acc[5] = fma(ws, float(v1.y), acc[5]);
    acc[6] = fma(ws, float(v1.z), acc[6]);
    acc[7] = fma(ws, float(v1.w), acc[7]);
    *min_acc = fma(weight, v_min, *min_acc);
}

kernel void k_attn_sparse_2pass_1_i8(
    device const float*  q         [[buffer(0)]],
    device const uchar*  kcache    [[buffer(1)]],
    device const uchar*  vcache    [[buffer(2)]],
    device const half*   k_scales  [[buffer(3)]],
    device const half*   v_scales  [[buffer(4)]],
    device const half*   k_mins    [[buffer(5)]],
    device const half*   v_mins    [[buffer(6)]],
    device float*        partials  [[buffer(7)]],
    device float*        sums      [[buffer(8)]],
    device float*        maxs      [[buffer(9)]],
    device const uint*   block_ids    [[buffer(10)]],
    device const uint*   block_valid   [[buffer(11)]],
    constant uint& heads    [[buffer(12)]],
    constant uint& kv_heads [[buffer(13)]],
    constant uint& kv_len   [[buffer(14)]],
    constant uint& q_len    [[buffer(15)]],
    constant uint& top_k    [[buffer(16)]],
    constant uint& ratio    [[buffer(17)]],
    constant float& scale   [[buffer(18)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint gqa = heads / kv_heads;
    const uint part = tgid % QSA_SPARSE_2PASS_PARTS;
    const uint kv_row = tgid / QSA_SPARSE_2PASS_PARTS;
    const uint row = kv_row / kv_heads;
    const uint kv_head = kv_row - row * kv_heads;
    const uint head = kv_head * gqa + sgid;
    const uint row_head = row * heads + head;
    const uint dim0 = lane * KVI8_DIMS_PER_LANE;
    const uint groups = KVI8_HEAD_DIM / KVI8_GROUP;
    const uint group_idx = dim0 / KVI8_GROUP;
    const uint q_base = row_head * QSA_HEAD_DIM;
    const uint kv_stride = kv_heads * KVI8_HEAD_DIM;
    const uint scale_stride = kv_heads * groups;
    const uint kv_offset = kv_head * KVI8_HEAD_DIM + dim0;
    const uint scale_offset = kv_head * groups + group_idx;

    const uint visible = kv_len - q_len + row + 1u;
    const uint complete_blocks = visible / ratio;
    const uint tail_start = complete_blocks * ratio;

    const device uint* row_ids = block_ids + row * top_k;
    const device uint* row_valid = block_valid + row * top_k;

    threadgroup uint valid_sh;
    if (sgid == 0u && lane == 0u) {
        valid_sh = kvi8_count_valid_blocks(row_valid, top_k);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n_valid = valid_sh;

    const uint chunk = (n_valid + QSA_SPARSE_2PASS_PARTS - 1u) / QSA_SPARSE_2PASS_PARTS;
    const uint slot_start = part * chunk;
    const uint slot_end = min(slot_start + chunk, n_valid);

    if (slot_start >= slot_end && (part != 0u || tail_start >= visible)) {
        const uint pslot = row_head * QSA_SPARSE_2PASS_PARTS + part;
        if (lane == 0u) {
            sums[pslot] = 0.0f;
            maxs[pslot] = -INFINITY;
        }
        device float4* pout = reinterpret_cast<device float4*>(partials + pslot * QSA_HEAD_DIM + dim0);
        pout[0] = float4(0.0f);
        pout[1] = float4(0.0f);
        return;
    }

    const float4 q0 = *reinterpret_cast<device const float4*>(q + q_base + dim0);
    const float4 q1 = *reinterpret_cast<device const float4*>(q + q_base + dim0 + 4u);
    const float q_lane[QSA_DIMS_PER_LANE] = {
        scale * q0.x, scale * q0.y, scale * q0.z, scale * q0.w,
        scale * q1.x, scale * q1.y, scale * q1.z, scale * q1.w,
    };
    // Soma dos 8 q por lane, constante ao longo dos tokens (grupo de 16).
    const float q_sum = q_lane[0] + q_lane[1] + q_lane[2] + q_lane[3]
                      + q_lane[4] + q_lane[5] + q_lane[6] + q_lane[7];

    float acc[QSA_DIMS_PER_LANE] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float min_acc = 0.0f;
    float running_max = -INFINITY;
    float running_sum = 0.0f;

    // GQA=8 shared staging: 1 token loaded per simdgroup, reused by all 8 query heads.
    threadgroup uint2 k_sh[8][32];
    threadgroup uint2 v_sh[8][32];
    threadgroup half  ks_sh[8][32];
    threadgroup half  vs_sh[8][32];
    threadgroup half  km_sh[8][32];
    threadgroup half  vm_sh[8][32];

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
                const size_t addr = size_t(tok) * kv_stride + kv_offset;
                const size_t saddr = size_t(tok) * scale_stride + scale_offset;
                k_sh[sgid][lane] = *reinterpret_cast<device const uint2*>(kcache + addr);
                v_sh[sgid][lane] = *reinterpret_cast<device const uint2*>(vcache + addr);
                ks_sh[sgid][lane] = k_scales[saddr];
                vs_sh[sgid][lane] = v_scales[saddr];
                km_sh[sgid][lane] = k_mins[saddr];
                vm_sh[sgid][lane] = v_mins[saddr];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float s[8];
            #pragma unroll
            for (uint b = 0u; b < 8u; ++b) {
                if ((b < 4u) ? ok0 : ok1) {
                    const float p = kvi8_dot_lane(q_lane, q_sum, k_sh[b][lane], float(ks_sh[b][lane]), float(km_sh[b][lane]));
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
                for (uint j = 0u; j < QSA_DIMS_PER_LANE; ++j) acc[j] *= factor;
                min_acc *= factor;
                running_max = bmax;
            }
            float my_w = 0.0f;
            if (lane < 8u) {
                const bool bok = (lane < 4u) ? ok0 : ok1;
                my_w = bok ? metal::precise::exp(s[lane] - running_max) : 0.0f;
            }
            running_sum += simd_sum(my_w);
            if (ok0 && ok1) {
                #pragma unroll
                for (uint b = 0u; b < 8u; ++b) {
                    const float w = simd_broadcast(my_w, b);
                    kvi8_acc_v_lane(acc, &min_acc, v_sh[b][lane], w * float(vs_sh[b][lane]), w, float(vm_sh[b][lane]));
                }
            } else {
                #pragma unroll
                for (uint b = 0u; b < 8u; ++b) {
                    if ((b < 4u) ? ok0 : ok1) {
                        const float w = simd_broadcast(my_w, b);
                        kvi8_acc_v_lane(acc, &min_acc, v_sh[b][lane], w * float(vs_sh[b][lane]), w, float(vm_sh[b][lane]));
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
                    const size_t addr = size_t(tok) * kv_stride + kv_offset;
                    const size_t saddr = size_t(tok) * scale_stride + scale_offset;
                    k_sh[sgid][lane] = *reinterpret_cast<device const uint2*>(kcache + addr);
                    v_sh[sgid][lane] = *reinterpret_cast<device const uint2*>(vcache + addr);
                    ks_sh[sgid][lane] = k_scales[saddr];
                    vs_sh[sgid][lane] = v_scales[saddr];
                    km_sh[sgid][lane] = k_mins[saddr];
                    vm_sh[sgid][lane] = v_mins[saddr];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float s[4];
                #pragma unroll
                for (uint b = 0u; b < 4u; ++b) {
                    const float p = kvi8_dot_lane(q_lane, q_sum, k_sh[b][lane], float(ks_sh[b][lane]), float(km_sh[b][lane]));
                    s[b] = simd_sum(p);
                }
                const float bmax = max(max(s[0], s[1]), max(s[2], s[3]));
                if (bmax > running_max) {
                    const float factor = (running_max > -INFINITY)
                        ? metal::precise::exp(running_max - bmax)
                        : 0.0f;
                    running_sum *= factor;
                    #pragma unroll
                    for (uint j = 0u; j < QSA_DIMS_PER_LANE; ++j) acc[j] *= factor;
                    min_acc *= factor;
                    running_max = bmax;
                }
                float my_w = 0.0f;
                if (lane < 4u) {
                    my_w = metal::precise::exp(s[lane] - running_max);
                }
                running_sum += simd_sum(my_w);
                #pragma unroll
                for (uint b = 0u; b < 4u; ++b) {
                    const float w = simd_broadcast(my_w, b);
                    kvi8_acc_v_lane(acc, &min_acc, v_sh[b][lane], w * float(vs_sh[b][lane]), w, float(vm_sh[b][lane]));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        for (uint slot = slot_start; slot < slot_end; ++slot) {
            const uint blk = row_ids[slot];
            if (blk >= complete_blocks) continue;
            for (uint t = blk * ratio; t < (blk + 1u) * ratio; ++t) {
                const size_t addr = size_t(t) * kv_stride + kv_offset;
                const size_t saddr = size_t(t) * scale_stride + scale_offset;
                const uint2 kw = *reinterpret_cast<device const uint2*>(kcache + addr);
                const float score = simd_sum(kvi8_dot_lane(q_lane, q_sum, kw, float(k_scales[saddr]), float(k_mins[saddr])));
                float weight;
                if (score > running_max) {
                    const float factor = (running_max > -INFINITY)
                        ? metal::precise::exp(running_max - score)
                        : 0.0f;
                    running_sum *= factor;
                    #pragma unroll
                    for (uint j = 0u; j < QSA_DIMS_PER_LANE; ++j) acc[j] *= factor;
                    min_acc *= factor;
                    running_max = score;
                    weight = 1.0f;
                } else {
                    weight = metal::precise::exp(score - running_max);
                }
                running_sum += weight;
                const uint2 vw = *reinterpret_cast<device const uint2*>(vcache + addr);
                kvi8_acc_v_lane(acc, &min_acc, vw, weight * float(v_scales[saddr]), weight, float(v_mins[saddr]));
            }
        }
    }

    // Cauda incompleta: só a partição 0 processa os tokens [tail_start, visible).
    if (part == 0u) {
        for (uint t = tail_start; t < visible; ++t) {
            const size_t addr = size_t(t) * kv_stride + kv_offset;
            const size_t saddr = size_t(t) * scale_stride + scale_offset;
            const uint2 kw = *reinterpret_cast<device const uint2*>(kcache + addr);
            const float score = simd_sum(kvi8_dot_lane(q_lane, q_sum, kw, float(k_scales[saddr]), float(k_mins[saddr])));
            float weight;
            if (score > running_max) {
                const float factor = (running_max > -INFINITY)
                    ? metal::precise::exp(running_max - score)
                    : 0.0f;
                running_sum *= factor;
                #pragma unroll
                for (uint j = 0u; j < QSA_DIMS_PER_LANE; ++j) acc[j] *= factor;
                min_acc *= factor;
                running_max = score;
                weight = 1.0f;
            } else {
                weight = metal::precise::exp(score - running_max);
            }
            running_sum += weight;
            const uint2 vw = *reinterpret_cast<device const uint2*>(vcache + addr);
            kvi8_acc_v_lane(acc, &min_acc, vw, weight * float(v_scales[saddr]), weight, float(v_mins[saddr]));
        }
    }

    const uint pslot = row_head * QSA_SPARSE_2PASS_PARTS + part;
    if (lane == 0u) {
        sums[pslot] = running_sum;
        maxs[pslot] = running_max;
    }
    device float4* pout = reinterpret_cast<device float4*>(partials + pslot * QSA_HEAD_DIM + dim0);
    pout[0] = float4(acc[0] + min_acc, acc[1] + min_acc, acc[2] + min_acc, acc[3] + min_acc);
    pout[1] = float4(acc[4] + min_acc, acc[5] + min_acc, acc[6] + min_acc, acc[7] + min_acc);
}