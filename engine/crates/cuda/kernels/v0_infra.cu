// V0b em CUDA: porta de engine/crates/gpu/kernels/v0_infra.metal.
//
// Mesma lógica e mesma ordem de operações do MSL. Diferenças só de dialeto:
//   simdgroup (32 lanes)        -> warp (32 lanes)
//   simd_sum                    -> redução xor em árvore com __shfl_xor_sync
//   as_type<float>(uint)        -> __uint_as_float
//   [[thread_position_in_grid]] -> blockIdx.x * blockDim.x + threadIdx.x
// Compilado pelo NVRTC com --fmad=false (ver src/context.rs).
//
// v0_noop      : kernel trivial, mede só o custo de lançamento.
// v0_scale_f32 : y = 2*x, exato em f32 (lane T0 do harness).
// v0_gemv_naive: referência lenta, 1 thread por linha.
// v0_gemv_4bit : GEMV 4-bit do spike (2 warps x 4 linhas por bloco).

#define SIMD_WIDTH 32u
#define NUM_SIMDGROUPS 2u
#define ROWS_PER_SIMDGROUP 4u
#define VALUES_PER_THREAD 16u
#define BLOCK_K (VALUES_PER_THREAD * SIMD_WIDTH)

typedef unsigned int u32;

// Elemento BF16 `index` num array com dois por uint32 (baixo, alto).
__device__ __forceinline__ float bf16_element(const u32* packed, u32 index) {
    const u32 word = packed[index >> 1];
    return (index & 1u) != 0u ? __uint_as_float(word & 0xFFFF0000u)
                              : __uint_as_float(word << 16);
}

// simd_sum do Metal: soma de todas as lanes, resultado em todas.
__device__ __forceinline__ float warp_sum(float value) {
    #pragma unroll
    for (u32 offset = SIMD_WIDTH / 2u; offset > 0u; offset >>= 1) {
        value += __shfl_xor_sync(0xFFFFFFFFu, value, offset);
    }
    return value;
}

extern "C" __global__ void v0_noop(float* out) {
    if (blockIdx.x * blockDim.x + threadIdx.x == 0u) {
        out[0] = 1.0f;
    }
}

extern "C" __global__ void v0_gemv_naive(
    const float* __restrict__ x,
    const u32* __restrict__ w,
    const u32* __restrict__ scales,
    const u32* __restrict__ biases,
    float* __restrict__ y,
    u32 K, u32 N, u32 gs)
{
    const u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N) return;
    const u32 row = tid;
    const u32 words_per_row = K / 8u;
    const u32 groups_per_row = K / gs;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (u32 k = 0; k < K; k += 4) {
        #pragma unroll
        for (u32 j = 0; j < 4; ++j) {
            const u32 kk = k + j;
            const u32 word = w[row * words_per_row + kk / 8u];
            const u32 q = (word >> (4u * (kk % 8u))) & 0xFu;
            const u32 g = kk / gs;
            const float s = bf16_element(scales, row * groups_per_row + g);
            const float b = bf16_element(biases, row * groups_per_row + g);
            acc[j] += (float(q) * s + b) * x[kk];
        }
    }
    y[row] = (acc[0] + acc[1]) + (acc[2] + acc[3]);
}

extern "C" __global__ void v0_scale_f32(const float* __restrict__ x, float* __restrict__ y, u32 n) {
    const u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        y[tid] = x[tid] * 2.0f;
    }
}

extern "C" __global__ void v0_gemv_4bit(
    const float* __restrict__ x,
    const u32* __restrict__ w,
    const u32* __restrict__ scales,
    const u32* __restrict__ biases,
    float* __restrict__ y,
    u32 K, u32 N, u32 gs)
{
    const u32 tgid = blockIdx.x;
    const u32 sgid = threadIdx.x / SIMD_WIDTH;
    const u32 lane = threadIdx.x % SIMD_WIDTH;
    const u32 row0 = (tgid * NUM_SIMDGROUPS + sgid) * ROWS_PER_SIMDGROUP;
    // Igual ao Metal: o warp inteiro sai junto, então a redução abaixo
    // continua coletiva para quem fica.
    if (row0 >= N) return;

    const u32 words_per_row = K / 8u;
    const u32 groups_per_row = K / gs;

    float acc[ROWS_PER_SIMDGROUP] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (u32 kb = 0; kb < K; kb += BLOCK_K) {
        const u32 k0 = kb + lane * VALUES_PER_THREAD;

        float xt[VALUES_PER_THREAD];
        float xsum = 0.0f;
        #pragma unroll
        for (u32 i = 0; i < VALUES_PER_THREAD; i += 4) {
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

        const u32 g = k0 / gs;

        #pragma unroll
        for (u32 r = 0; r < ROWS_PER_SIMDGROUP; ++r) {
            const u32 row = row0 + r;
            const uint2 packed = *reinterpret_cast<const uint2*>(w + row * words_per_row + k0 / 8u);
            const float s = bf16_element(scales, row * groups_per_row + g);
            const float b = bf16_element(biases, row * groups_per_row + g);

            float dot = 0.0f;
            #pragma unroll
            for (u32 h = 0; h < 4; ++h) {
                const u32 word = (h < 2) ? packed.x : packed.y;
                const u32 q = (h & 1u) ? (word >> 16) : (word & 0xFFFFu);
                dot += xt[4 * h + 0] * float(q & 0x000Fu)
                     + xt[4 * h + 1] * float(q & 0x00F0u)
                     + xt[4 * h + 2] * float(q & 0x0F00u)
                     + xt[4 * h + 3] * float(q & 0xF000u);
            }
            acc[r] += s * dot + b * xsum;
        }
    }

    #pragma unroll
    for (u32 r = 0; r < ROWS_PER_SIMDGROUP; ++r) {
        const float v = warp_sum(acc[r]);
        if (lane == 0u) {
            y[row0 + r] = v;
        }
    }
}
