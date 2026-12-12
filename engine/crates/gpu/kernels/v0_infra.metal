// V0b — infra Metal kernels (device, no-copy buffers, pipeline cache, recorder).
// Owner: V0b. Other slices add their own kernel file (k_qmv.metal, ...).
//
// v0_noop      : trivial kernel, measures pure encode/dispatch host cost.
// v0_scale_f32 : y = 2*x, exact in f32 — T0 lane of the parity harness.
// v0_gemv_4bit : spike GEMV 4-bit (2 simdgroups x 4 rows, simd_sum), adapted
//                to the pack: f32 activation, BF16 scales/biases read as packed
//                uint32 pairs, f32 output. No weight copy (no-copy buffers).

#include <metal_stdlib>
using namespace metal;

constant constexpr uint SIMD_WIDTH = 32;
constant constexpr uint NUM_SIMDGROUPS = 2;
constant constexpr uint ROWS_PER_SIMDGROUP = 4;
constant constexpr uint VALUES_PER_THREAD = 16;
constant constexpr uint BLOCK_K = VALUES_PER_THREAD * SIMD_WIDTH; // 512

// BF16 element at `index` inside an array packed two per uint32 (low, high).
inline float bf16_element(device const uint32_t* packed, uint index) {
    const uint word = packed[index >> 1];
    return (index & 1u) != 0u ? as_type<float>(word & 0xFFFF0000u)
                              : as_type<float>(word << 16);
}

kernel void v0_noop(device float* out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    if (tid == 0u) {
        out[0] = 1.0f;
    }
}

// Referência lenta (1 thread por linha, laço escalar, mesmo arredondamento do
// oráculo CPU `q*s + b` por elemento): serve de A/B contra o kernel do spike e
// de diagnóstico de layout. Restrições: K % 8 == 0, N % 8 == 0.
kernel void v0_gemv_naive(
    device const float*     x       [[buffer(0)]],
    device const uint32_t*  w       [[buffer(1)]],
    device const uint32_t*  scales  [[buffer(2)]],
    device const uint32_t*  biases  [[buffer(3)]],
    device float*           y       [[buffer(4)]],
    constant uint32_t&      K       [[buffer(5)]],
    constant uint32_t&      N       [[buffer(6)]],
    constant uint32_t&      gs      [[buffer(7)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= N) return;
    const uint row = tid;
    const uint words_per_row = K / 8u;
    const uint groups_per_row = K / gs;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0; k < K; k += 4) {
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            const uint kk = k + j;
            const uint word = w[row * words_per_row + kk / 8u];
            const uint q = (word >> (4u * (kk % 8u))) & 0xFu;
            const uint g = kk / gs;
            const float s = bf16_element(scales, row * groups_per_row + g);
            const float b = bf16_element(biases, row * groups_per_row + g);
            acc[j] += (float(q) * s + b) * x[kk];
        }
    }
    y[row] = (acc[0] + acc[1]) + (acc[2] + acc[3]);
}

kernel void v0_scale_f32(
    device const float* x [[buffer(0)]],
    device float*       y [[buffer(1)]],
    uint tid [[thread_position_in_grid]]) {
    y[tid] = x[tid] * 2.0f;
}

kernel void v0_gemv_4bit(
    device const float*     x       [[buffer(0)]],
    device const uint32_t*  w       [[buffer(1)]],
    device const uint32_t*  scales  [[buffer(2)]],
    device const uint32_t*  biases  [[buffer(3)]],
    device float*           y       [[buffer(4)]],
    constant uint32_t&      K       [[buffer(5)]],
    constant uint32_t&      N       [[buffer(6)]],
    constant uint32_t&      gs      [[buffer(7)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]) {
    const uint row0 = (tgid * NUM_SIMDGROUPS + sgid) * ROWS_PER_SIMDGROUP;
    if (row0 >= N) return;

    const uint words_per_row = K / 8u;
    const uint groups_per_row = K / gs;

    float acc[ROWS_PER_SIMDGROUP] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint kb = 0; kb < K; kb += BLOCK_K) {
        const uint k0 = kb + lane * VALUES_PER_THREAD;

        // x em registradores, pre-escalado para dispensar shifts.
        float xt[VALUES_PER_THREAD];
        float xsum = 0.0f;
        #pragma unroll
        for (uint i = 0; i < VALUES_PER_THREAD; i += 4) {
            const float a = x[k0 + i + 0];
            const float b = x[k0 + i + 1];
            const float c = x[k0 + i + 2];
            const float d = x[k0 + i + 3];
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
            const uint2 packed = *((device const uint2*)(w + row * words_per_row + k0 / 8u));
            const float s = bf16_element(scales, row * groups_per_row + g);
            const float b = bf16_element(biases, row * groups_per_row + g);

            float dot = 0.0f;
            #pragma unroll
            for (uint h = 0; h < 4; ++h) {
                const uint word = (h < 2) ? packed.x : packed.y;
                const uint q = (h & 1u) ? (word >> 16) : (word & 0xFFFFu);
                dot += xt[4 * h + 0] * float(q & 0x000Fu)
                     + xt[4 * h + 1] * float(q & 0x00F0u)
                     + xt[4 * h + 2] * float(q & 0x0F00u)
                     + xt[4 * h + 3] * float(q & 0xF000u);
            }
            acc[r] += s * dot + b * xsum;
        }
    }

    // ATENÇÃO: `simd_sum` TEM de correr em todas as lanes do simdgroup — é uma
    // redução coletiva. Só a escrita é condicionada a `lane == 0`.
    #pragma unroll
    for (uint r = 0; r < ROWS_PER_SIMDGROUP; ++r) {
        const float v = simd_sum(acc[r]);
        if (lane == 0u) {
            y[row0 + r] = v;
        }
    }
}