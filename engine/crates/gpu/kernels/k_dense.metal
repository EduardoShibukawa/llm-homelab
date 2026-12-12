// V4a — GEMV/GEMM denso BF16 (HC, PLE e `fc` da MTP).
// Owner: V4a. Outras fatias não editam este arquivo.
//
// Porta dos kernels `gemv` e `steel` do MLX 0.32.2 para pesos BF16 2D, com a
// aritmética do oráculo CPU `model::mlx_emu::dense` (validado bit a bit contra
// o MLX; ver `docs/reference/mlx-0.32.2-quantized-dispatch.md`):
//
// - **M = 1 (`dense_gemv_bn1` / `dense_gemv_bn8`, `mlx_emu.rs:989`):** BN
//   simdgroups (BN = 8 quando K >= 16*N e K > 64, senão 1) de 32 lanes
//   percorrem K em passos de 4 valores contíguos por lane, com **FMA
//   explícito** (`result = fma(w, x, result)`); redução com borboleta
//   **descendente** 16/8/4/2/1 dentro de cada simdgroup (`simd_shuffle_down`,
//   NÃO `simd_sum`: a árvore do MSL é ascendente) e soma **sequencial** dos
//   parciais dos simdgroups; saída arredondada em BF16.
// - **M >= 2 (`dense_steel`, `mlx_emu.rs:946/1024`):** uma cadeia sequencial em
//   f32 por saída (`acc += x * w`, produto e soma arredondados separadamente),
//   com a sobra de `K % 16` processada **antes** do prefixo alinhado. Cada
//   thread produz uma saída; os tiles de `x` e `w` passam por memória de
//   threadgroup (reuso: `w` é lido ceil(M/BM) vezes, `x` ceil(N/BN) vezes).
//   É o mesmo caminho que o oráculo usa para os despachos `GemvWide` e
//   `Steel`.
// - **Split-K (`dense_steel` com `partitions > 0`):** partições de K somadas
//   sequencialmente em f32, como no despacho `SplitK` do oráculo
//   (`mlx_emu.rs:1000-1018`). Sem atômicas: dois passes determinísticos não
//   são necessários porque um thread accumula todas as partições da sua saída.
//
// O despacho (qual kernel para qual shape) é espelhado no lado Rust
// (`k_dense::dense_kernel`), para que GPU e oráculo somem na mesma ordem.

#include <metal_stdlib>
using namespace metal;

// Sem contração FMA: `a * b + c` precisa arredondar como no oráculo Rust
// (`acc += x * w`, com `mul` e `add` separados). O caminho GEMV usa `fma()`
// explícito, que o pragma não afeta.
#pragma METAL fp contract(off)

// ---------------------------------------------------------------- utilitários

// Round-to-nearest-even para BF16 — mesmo algoritmo do `harness::bf16_bits` e
// do `round_bf16` do oráculo.
inline float dense_round_bf16(float value) {
    uint bits = as_type<uint>(value);
    const uint lsb = (bits >> 16u) & 1u;
    bits += 0x7FFFu + lsb;
    return as_type<float>(bits & 0xFFFF0000u);
}

// BF16 (2 B, metade alta de um f32) -> f32, sem custo de conversão.
inline float dense_bf16(ushort bits) {
    return as_type<float>((uint)bits << 16u);
}

// Redução do `gemv` do MLX: borboleta **descendente** 16/8/4/2/1
// (`v[lane] += v[lane + step]`, `mlx_emu.rs:1003-1011`). NÃO é `simd_sum`: o
// `simd_sum` do MSL faz a árvore ascendente (1/2/4/8/16), que em f32 dá outro
// resultado quando há cancelamento (medido: 1024 ULP em 2 de 8192 linhas do
// pack). Por isso a borboleta é explícita, com `simd_shuffle_down` na ordem do
// oráculo.
inline float dense_simd_sum_desc(float value) {
    value += simd_shuffle_down(value, 16);
    value += simd_shuffle_down(value, 8);
    value += simd_shuffle_down(value, 4);
    value += simd_shuffle_down(value, 2);
    value += simd_shuffle_down(value, 1);
    return value;
}

// 4 valores contíguos de uma linha de `w` (BF16, 8 B) contra 4 de `x` (f32,
// 16 B), fundidos em `result` na ordem do `gemv_dot` do oráculo: FMA explícito,
// índice a índice, **sem arredondamento intermediário entre os blocos** (a
// cadeia de FMA atravessa os passos de 128/1024 elementos — quebrar a cadeia
// introduz um arredondamento extra e 1 ULP de BF16 em ~2e-4 das saídas).
inline void dense_gemv_quad(device const ushort* wrow,
                             device const float* x,
                             uint start,
                             thread float& result) {
    const ushort4 wv = *((device const ushort4*)(wrow + start));
    const float4 xv = *((device const float4*)(x + start));
    result = fma(dense_bf16(wv.x), xv.x, result);
    result = fma(dense_bf16(wv.y), xv.y, result);
    result = fma(dense_bf16(wv.z), xv.z, result);
    result = fma(dense_bf16(wv.w), xv.w, result);
}

// ------------------------------------------------------------- GEMV (M = 1)

// BN = 1: um simdgroup por linha, `ROWS_PER_TG` linhas por threadgroup (mais
// warps por threadgroup = mais memória em voo por SM; a aritmética por linha é
// idêntica, cada simdgroup tem o mesmo mapeamento de lanes). Cada lane acumula
// 4 valores contíguos e caminha em passos de 128 (32 lanes x 4).
kernel void dense_gemv_bn1(
    device const ushort* w [[buffer(0)]],
    device const float*  x [[buffer(1)]],
    device float*        y [[buffer(2)]],
    constant uint&       K [[buffer(3)]],
    constant uint&       N [[buffer(4)]],
    constant uint&       ROWS_PER_TG [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint row = tgid * ROWS_PER_TG + sgid;
    if (row >= N) return;
    device const ushort* wrow = w + size_t(row) * K;
    float result = 0.0f;
    uint start = lane * 4u;
    while (start + 4u <= K) {
        dense_gemv_quad(wrow, x, start, result);
        start += 128u;
    }
    for (uint k = start; k < K; ++k) {
        result = fma(dense_bf16(wrow[k]), x[k], result);
    }
    const float total = dense_simd_sum_desc(result);
    if (lane == 0u) {
        y[row] = dense_round_bf16(total);
    }
}

// BN = 8: oito simdgroups por linha, cada um cobrindo 128 posições por passo de
// 1024; parciais somados sequencialmente (ordem de simdgroup).
kernel void dense_gemv_bn8(
    device const ushort* w [[buffer(0)]],
    device const float*  x [[buffer(1)]],
    device float*        y [[buffer(2)]],
    constant uint&       K [[buffer(3)]],
    constant uint&       N [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    if (tgid >= N) return;
    const uint row = tgid;
    device const ushort* wrow = w + size_t(row) * K;
    float result = 0.0f;
    uint start = sgid * 128u + lane * 4u;
    while (start + 4u <= K) {
        dense_gemv_quad(wrow, x, start, result);
        start += 1024u;
    }
    for (uint k = start; k < K; ++k) {
        result = fma(dense_bf16(wrow[k]), x[k], result);
    }
    const float total = dense_simd_sum_desc(result);
    threadgroup float partials[8];
    if (lane == 0u) {
        partials[sgid] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u && lane == 0u) {
        float sum = partials[0];
        for (uint g = 1u; g < 8u; ++g) {
            sum += partials[g];
        }
        y[row] = dense_round_bf16(sum);
    }
}

// ------------------------------------------------------- STEEL / SPLIT-K

// Tile do threadgroup: 8 linhas de `x` por 32 colunas de `w`, 64 de K por
// passo. 256 threads, uma saída por thread. Stride com padding de 2 elementos
// para evitar conflito de banco na leitura de `acc`.
constant constexpr uint DENSE_BM = 8;
constant constexpr uint DENSE_BN = 32;
constant constexpr uint DENSE_BK = 64;
constant constexpr uint DENSE_THREADS = DENSE_BM * DENSE_BN; // 256
constant constexpr uint DENSE_SX_STRIDE = DENSE_BK + 2;
constant constexpr uint DENSE_SW_STRIDE = DENSE_BK + 2;

// Roda a faixa [begin, end) de K para a saída (m, n), com tiles em memória de
// threadgroup. **Todas** as threads do threadgroup chamam esta função (há
// barreiras dentro); threads inativas apenas ajudam no staging.
inline void dense_run_range(
    device const ushort* w,
    device const float*  x,
    threadgroup float (&sx)[DENSE_BM][DENSE_SX_STRIDE],
    threadgroup ushort (&sw)[DENSE_BN][DENSE_SW_STRIDE],
    uint K, uint M, uint N,
    uint m0, uint n0, uint m, uint n, uint mi, uint ni, uint tid,
    bool active, uint begin, uint end,
    thread float& acc) {
    uint k = begin;
    for (; k + DENSE_BK <= end; k += DENSE_BK) {
        // ---- staging de x: [BM][BK], 2 floats (8 B) por thread
        const uint xloads = (DENSE_BM * DENSE_BK) / 2u; // 256
        for (uint i = tid; i < xloads; i += DENSE_THREADS) {
            const uint r = i / (DENSE_BK / 2u);
            const uint c = (i % (DENSE_BK / 2u)) * 2u;
            const uint mm = m0 + r;
            const float2 v =
                (mm < M) ? *((device const float2*)(x + size_t(mm) * K + k + c))
                         : float2(0.0f, 0.0f);
            sx[r][c] = v.x;
            sx[r][c + 1u] = v.y;
        }
        // ---- staging de w: [BN][BK], 4 BF16 (8 B) por thread
        const uint wloads = (DENSE_BN * DENSE_BK) / 4u; // 512
        for (uint i = tid; i < wloads; i += DENSE_THREADS) {
            const uint r = i / (DENSE_BK / 4u);
            const uint c = (i % (DENSE_BK / 4u)) * 4u;
            const uint nn = n0 + r;
            const ushort4 v =
                (nn < N) ? *((device const ushort4*)(w + size_t(nn) * K + k + c))
                         : ushort4(0);
            sw[r][c] = v.x;
            sw[r][c + 1u] = v.y;
            sw[r][c + 2u] = v.z;
            sw[r][c + 3u] = v.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            for (uint kk = 0; kk < DENSE_BK; ++kk) {
                acc += sx[mi][kk] * dense_bf16(sw[ni][kk]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Cauda da faixa (menos de BK elementos): acesso direto, escalar.
    if (active) {
        for (uint kk = k; kk < end; ++kk) {
            acc += x[size_t(m) * K + kk] * dense_bf16(w[size_t(n) * K + kk]);
        }
    }
}

// `partitions == 0`: faixa única [0, K) com a sobra de K % 16 primeiro (Steel).
// `partitions > 0`: split-k com `partition` elementos por partição.
kernel void dense_steel(
    device const ushort* w [[buffer(0)]],
    device const float*  x [[buffer(1)]],
    device float*        y [[buffer(2)]],
    constant uint&       K [[buffer(3)]],
    constant uint&       N [[buffer(4)]],
    constant uint&       M [[buffer(5)]],
    constant uint&       DENSE_PARTITIONS [[buffer(6)]],
    constant uint&       DENSE_PARTITION [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]) {
    threadgroup float sx[DENSE_BM][DENSE_SX_STRIDE];
    threadgroup ushort sw[DENSE_BN][DENSE_SW_STRIDE];

    const uint m0 = tgid.y * DENSE_BM;
    const uint n0 = tgid.x * DENSE_BN;
    // `tid` é uint3 porque `tgid` também é (MSL exige atributos de entrada
    // todos escalares ou todos vetores do mesmo tamanho); o threadgroup é 1-D,
    // então `tid.x` é o índice linear.
    const uint mi = tid.x / DENSE_BN;
    const uint ni = tid.x % DENSE_BN;
    const uint m = m0 + mi;
    const uint n = n0 + ni;
    const bool active = (m < M) && (n < N);

    if (DENSE_PARTITIONS == 0u) {
        // Steel: sobra de K % 16 primeiro, depois o prefixo alinhado.
        float acc = 0.0f;
        const uint aligned = K - (K % 16u);
        if (active) {
            for (uint k = aligned; k < K; ++k) {
                acc += x[size_t(m) * K + k] * dense_bf16(w[size_t(n) * K + k]);
            }
        }
        dense_run_range(w, x, sx, sw, K, M, N, m0, n0, m, n, mi, ni, tid.x,
                        active, 0u, aligned, acc);
        if (active) {
            y[size_t(m) * N + n] = dense_round_bf16(acc);
        }
    } else {
        // Split-k: uma cadeia por partição, somadas sequencialmente em f32.
        float total = 0.0f;
        for (uint p = 0u; p < DENSE_PARTITIONS; ++p) {
            const uint begin = p * DENSE_PARTITION;
            const uint end = (p + 1u == DENSE_PARTITIONS) ? K : begin + DENSE_PARTITION;
            float acc = 0.0f;
            dense_run_range(w, x, sx, sw, K, M, N, m0, n0, m, n, mi, ni, tid.x,
                            active, begin, end, acc);
            total += acc;
        }
        if (active) {
            y[size_t(m) * N + n] = dense_round_bf16(total);
        }
    }
}