// Phase -1 spike: kernel GEMV 4-bit compartilhado por TODOS os bracos Metal direto
// (Zig, Rust/objc2-metal, Obj-C). Fonte unica: o sha256 deste arquivo e gravado
// no JSON de cada braco.
//
// Quantizacao afim estilo MLX (bits=4, group_size=gs):
//   w_real[n][k] = scale[n][k/gs] * q[n][k] + bias[n][k/gs]
//
// Layout (identico ao formato de checkpoint MLX, row-major):
//   w      : uint32 [N, K/8]   8 nibbles por palavra, elemento 8*i+j nos bits 4j..4j+3
//   scales : half   [N, K/gs]
//   biases : half   [N, K/gs]
//   x      : half   [K]
//   y      : half   [N]
//
// gemv_4bit_opt (estilo qmv_fast do MLX):
//   - threadgroup de 64 threads = 2 simdgroups; cada simdgroup calcula 4 linhas
//     -> 8 linhas por threadgroup, grade de N/8 threadgroups (512 para N=4096)
//   - cada lane processa 16 valores de K por passo (8 B de pesos por linha);
//     um passo do simdgroup cobre 512 elementos de K
//   - x vai para registradores uma vez por passo, pre-escalado (1, 1/16, 1/256,
//     1/4096) e reutilizado nas 4 linhas; bias fatorado: s*sum(q*x) + b*sum(x)
//   - reducao com simd_sum; a lane 0 escreve
//   Restricoes: K % 512 == 0, N % 8 == 0, group_size % 16 == 0.
//   Dispatch: dispatchThreadgroups(N/8, 1, 1) x threadsPerThreadgroup(64, 1, 1).
//
// trivial_gemv: 1 thread por linha, laco escalar. Usado so para medir custo
//   marginal de dispatch (64x64). Mesmo layout e mesma assinatura.

#include <metal_stdlib>
using namespace metal;

constant constexpr uint SIMD_SIZE = 32;
constant constexpr uint NUM_SIMDGROUPS = 2;
constant constexpr uint ROWS_PER_SIMDGROUP = 4;
constant constexpr uint VALUES_PER_THREAD = 16;
constant constexpr uint BLOCK_K = VALUES_PER_THREAD * SIMD_SIZE; // 512

kernel void gemv_4bit_opt(
    device const half*     x       [[buffer(0)]],
    device const uint32_t* w       [[buffer(1)]],
    device const half*     scales  [[buffer(2)]],
    device const half*     biases  [[buffer(3)]],
    device half*           y       [[buffer(4)]],
    constant uint32_t&     K       [[buffer(5)]],
    constant uint32_t&     N       [[buffer(6)]],
    constant uint32_t&     gs      [[buffer(7)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint row0 = (tgid * NUM_SIMDGROUPS + sgid) * ROWS_PER_SIMDGROUP;
    if (row0 >= N) return;

    const uint words_per_row = K / 8;
    const uint groups_per_row = K / gs;

    float acc[ROWS_PER_SIMDGROUP] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint kb = 0; kb < K; kb += BLOCK_K) {
        const uint k0 = kb + lane * VALUES_PER_THREAD;

        // x em registradores, pre-escalado para dispensar shifts
        float xt[VALUES_PER_THREAD];
        float xsum = 0.0f;
        #pragma unroll
        for (uint i = 0; i < VALUES_PER_THREAD; i += 4) {
            const float a = float(x[k0 + i + 0]);
            const float b = float(x[k0 + i + 1]);
            const float c = float(x[k0 + i + 2]);
            const float d = float(x[k0 + i + 3]);
            xsum += a + b + c + d;
            xt[i + 0] = a;
            xt[i + 1] = b * (1.0f / 16.0f);
            xt[i + 2] = c * (1.0f / 256.0f);
            xt[i + 3] = d * (1.0f / 4096.0f);
        }

        const uint g = k0 / gs;

        #pragma unroll
        for (uint r = 0; r < ROWS_PER_SIMDGROUP; ++r) {
            const uint row = row0 + r;
            // 16 nibbles = 2 palavras uint32 = 8 B, lidas como uint2
            const uint2 packed = *((device const uint2*)(w + row * words_per_row + k0 / 8));
            const float s = float(scales[row * groups_per_row + g]);
            const float b = float(biases[row * groups_per_row + g]);

            float dot = 0.0f;
            #pragma unroll
            for (uint h = 0; h < 4; ++h) {
                const uint word = (h < 2) ? packed.x : packed.y;
                const uint q = (h & 1) ? (word >> 16) : (word & 0xFFFFu);
                dot += xt[4 * h + 0] * float(q & 0x000Fu)
                     + xt[4 * h + 1] * float(q & 0x00F0u)
                     + xt[4 * h + 2] * float(q & 0x0F00u)
                     + xt[4 * h + 3] * float(q & 0xF000u);
            }
            acc[r] += s * dot + b * xsum;
        }
    }

    #pragma unroll
    for (uint r = 0; r < ROWS_PER_SIMDGROUP; ++r) {
        const float v = simd_sum(acc[r]);
        if (lane == 0) {
            y[row0 + r] = half(v);
        }
    }
}

kernel void trivial_gemv(
    device const half*     x       [[buffer(0)]],
    device const uint32_t* w       [[buffer(1)]],
    device const half*     scales  [[buffer(2)]],
    device const half*     biases  [[buffer(3)]],
    device half*           y       [[buffer(4)]],
    constant uint32_t&     K       [[buffer(5)]],
    constant uint32_t&     N       [[buffer(6)]],
    constant uint32_t&     gs      [[buffer(7)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= N) return;
    const uint words_per_row = K / 8;
    const uint groups_per_row = K / gs;
    float acc = 0.0f;
    for (uint k = 0; k < K; ++k) {
        const uint word = w[tid * words_per_row + k / 8];
        const float q = float((word >> (4 * (k % 8))) & 0xFu);
        const float s = float(scales[tid * groups_per_row + k / gs]);
        const float b = float(biases[tid * groups_per_row + k / gs]);
        acc += float(x[k]) * (q * s + b);
    }
    y[tid] = half(acc);
}
