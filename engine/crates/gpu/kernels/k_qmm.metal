// V8b — MLX 0.32.2 qmm / qmm_splitk / gather_qmm_rhs (M3, generation 15).
//
// Every output keeps one sequential f32 accumulator in increasing k order.
// Quantized weights are dequantized as bf16(f32(scale*q + bias)); activations
// are rounded to bf16 before the multiply. BK=32 tiles only stage data and do
// not change that order. Split-k stores each partition as bf16 and uses the
// exact col_reduce_small / col_reduce_looped order from MLX. No atomics and no
// generation-17 matrix instructions (the M3 is generation 15).

#include <metal_stdlib>
using namespace metal;

#pragma METAL fp contract(off)

constant constexpr uint V8B_BM = 8;
constant constexpr uint V8B_BN = 32;
constant constexpr uint V8B_BK = 32;
constant constexpr uint V8B_THREADS = 256;
constant constexpr uint V8B_STRIDE = V8B_BK + 2;
constant constexpr uint V8B_GATHER_BN = 256;

inline float v8b_round_bf16(float value) {
    uint bits = as_type<uint>(value);
    const uint lsb = (bits >> 16u) & 1u;
    bits += 0x7FFFu + lsb;
    return as_type<float>(bits & 0xFFFF0000u);
}

inline float v8b_bf16(ushort bits) {
    return as_type<float>((uint)bits << 16u);
}

template <uint BITS>
inline float v8b_weight_bf16(
    device const uint* weight,
    device const ushort* scales,
    device const ushort* biases,
    uint row,
    uint column,
    uint kpacked,
    uint groups,
    uint group_size) {
    constexpr uint VALUES_PER_WORD = 32u / BITS;
    const uint word = weight[size_t(row) * kpacked + column / VALUES_PER_WORD];
    const uint shift = (column % VALUES_PER_WORD) * BITS;
    const uint q = (word >> shift) & ((1u << BITS) - 1u);
    const uint group = column / group_size;
    const size_t sb_index = size_t(row) * groups + group;
    const float scale = v8b_bf16(scales[sb_index]);
    const float bias = v8b_bf16(biases[sb_index]);
    // scale*q is exact for BF16 scales and q<=255. Keep the add and the BF16
    // store explicit, matching QuantizedBlockLoader and the CPU oracle.
    return v8b_round_bf16(scale * float(q) + bias);
}

// Stage and compute one [begin,end) range, with end-begin a multiple of 32.
// All threads must enter: there are barriers even for partial M/N tiles.
template <uint BITS>
inline void v8b_qmm_range(
    device const float* x,
    device const uint* weight,
    device const ushort* scales,
    device const ushort* biases,
    threadgroup float (&sx)[V8B_BM][V8B_STRIDE],
    threadgroup float (&sw)[V8B_BN][V8B_STRIDE],
    uint K,
    uint N,
    uint M,
    uint group_size,
    uint m0,
    uint n0,
    uint mi,
    uint ni,
    uint tid,
    uint begin,
    uint end,
    thread float& accumulator) {
    const uint kpacked = K / (32u / BITS);
    const uint groups = K / group_size;
    const uint m = m0 + mi;
    const uint n = n0 + ni;
    const bool active = m < M && n < N;

    for (uint k = begin; k < end; k += V8B_BK) {
        // x tile: 8*32 values, two scalar loads for each of 128 workers.
        for (uint i = tid; i < (V8B_BM * V8B_BK) / 2u; i += V8B_THREADS) {
            const uint r = i / (V8B_BK / 2u);
            const uint c = (i % (V8B_BK / 2u)) * 2u;
            const uint mm = m0 + r;
            sx[r][c] = mm < M ? v8b_round_bf16(x[size_t(mm) * K + k + c]) : 0.0f;
            sx[r][c + 1u] = mm < M ? v8b_round_bf16(x[size_t(mm) * K + k + c + 1u]) : 0.0f;
        }
        // Weight tile: 32*32 values, four per thread. Store the BF16-rounded
        // value in f32 threadgroup memory; its low 16 bits are zero.
        for (uint i = tid; i < (V8B_BN * V8B_BK) / 4u; i += V8B_THREADS) {
            const uint r = i / (V8B_BK / 4u);
            const uint c = (i % (V8B_BK / 4u)) * 4u;
            const uint nn = n0 + r;
            for (uint j = 0; j < 4u; ++j) {
                sw[r][c + j] = nn < N
                    ? v8b_weight_bf16<BITS>(weight, scales, biases, nn, k + c + j,
                                            kpacked, groups, group_size)
                    : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            for (uint kk = 0; kk < V8B_BK; ++kk) {
                accumulator += sx[mi][kk] * sw[ni][kk];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <uint BITS>
inline void v8b_qmm_main(
    device const float* x,
    device const uint* weight,
    device const ushort* scales,
    device const ushort* biases,
    device float* y,
    threadgroup float (&sx)[V8B_BM][V8B_STRIDE],
    threadgroup float (&sw)[V8B_BN][V8B_STRIDE],
    uint K,
    uint N,
    uint M,
    uint group_size,
    uint3 tgid,
    uint tid) {
    const uint m0 = tgid.y * V8B_BM;
    const uint n0 = tgid.x * V8B_BN;
    const uint mi = tid / V8B_BN;
    const uint ni = tid % V8B_BN;
    const uint m = m0 + mi;
    const uint n = n0 + ni;
    float accumulator = 0.0f;
    v8b_qmm_range<BITS>(x, weight, scales, biases, sx, sw, K, N, M, group_size,
                        m0, n0, mi, ni, tid, 0u, K, accumulator);
    if (m < M && n < N) {
        y[size_t(m) * N + n] = v8b_round_bf16(accumulator);
    }
}

kernel void k_qmm_q4(
    device const float* x [[buffer(0)]], device const uint* w [[buffer(1)]],
    device const ushort* s [[buffer(2)]], device const ushort* b [[buffer(3)]],
    device float* y [[buffer(4)]], constant uint& K [[buffer(5)]],
    constant uint& N [[buffer(6)]], constant uint& M [[buffer(7)]],
    constant uint& GS [[buffer(8)]], uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]) {
    threadgroup float sx[V8B_BM][V8B_STRIDE];
    threadgroup float sw[V8B_BN][V8B_STRIDE];
    v8b_qmm_main<4u>(x, w, s, b, y, sx, sw, K, N, M, GS, tgid, tid.x);
}

kernel void k_qmm_q8(
    device const float* x [[buffer(0)]], device const uint* w [[buffer(1)]],
    device const ushort* s [[buffer(2)]], device const ushort* b [[buffer(3)]],
    device float* y [[buffer(4)]], constant uint& K [[buffer(5)]],
    constant uint& N [[buffer(6)]], constant uint& M [[buffer(7)]],
    constant uint& GS [[buffer(8)]], uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]) {
    threadgroup float sx[V8B_BM][V8B_STRIDE];
    threadgroup float sw[V8B_BN][V8B_STRIDE];
    v8b_qmm_main<8u>(x, w, s, b, y, sx, sw, K, N, M, GS, tgid, tid.x);
}

template <uint BITS>
inline void v8b_splitk_main(
    device const float* x,
    device const uint* weight,
    device const ushort* scales,
    device const ushort* biases,
    device float* partials,
    threadgroup float (&sx)[V8B_BM][V8B_STRIDE],
    threadgroup float (&sw)[V8B_BN][V8B_STRIDE],
    uint K,
    uint N,
    uint M,
    uint group_size,
    uint partition,
    uint3 tgid,
    uint tid) {
    const uint m0 = tgid.y * V8B_BM;
    const uint n0 = tgid.x * V8B_BN;
    const uint mi = tid / V8B_BN;
    const uint ni = tid % V8B_BN;
    const uint m = m0 + mi;
    const uint n = n0 + ni;
    const uint begin = tgid.z * partition;
    float accumulator = 0.0f;
    v8b_qmm_range<BITS>(x, weight, scales, biases, sx, sw, K, N, M, group_size,
                        m0, n0, mi, ni, tid, begin, begin + partition, accumulator);
    if (m < M && n < N) {
        const size_t index = (size_t(tgid.z) * M + m) * N + n;
        partials[index] = v8b_round_bf16(accumulator);
    }
}

kernel void k_qmm_splitk_q4(
    device const float* x [[buffer(0)]], device const uint* w [[buffer(1)]],
    device const ushort* s [[buffer(2)]], device const ushort* b [[buffer(3)]],
    device float* partials [[buffer(4)]], constant uint& K [[buffer(5)]],
    constant uint& N [[buffer(6)]], constant uint& M [[buffer(7)]],
    constant uint& GS [[buffer(8)]], constant uint& PARTITION [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]) {
    threadgroup float sx[V8B_BM][V8B_STRIDE];
    threadgroup float sw[V8B_BN][V8B_STRIDE];
    v8b_splitk_main<4u>(x, w, s, b, partials, sx, sw, K, N, M, GS, PARTITION, tgid, tid.x);
}

kernel void k_qmm_splitk_q8(
    device const float* x [[buffer(0)]], device const uint* w [[buffer(1)]],
    device const ushort* s [[buffer(2)]], device const ushort* b [[buffer(3)]],
    device float* partials [[buffer(4)]], constant uint& K [[buffer(5)]],
    constant uint& N [[buffer(6)]], constant uint& M [[buffer(7)]],
    constant uint& GS [[buffer(8)]], constant uint& PARTITION [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]) {
    threadgroup float sx[V8B_BM][V8B_STRIDE];
    threadgroup float sw[V8B_BN][V8B_STRIDE];
    v8b_splitk_main<8u>(x, w, s, b, partials, sx, sw, K, N, M, GS, PARTITION, tgid, tid.x);
}

// One output per thread. This is intentionally scalar: it makes every BF16
// rounding point of reduce_col explicit and deterministic.
kernel void k_qmm_splitk_reduce(
    device const float* partials [[buffer(0)]], device float* y [[buffer(1)]],
    constant uint& M [[buffer(2)]], constant uint& N [[buffer(3)]],
    constant uint& SK [[buffer(4)]], uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
    const uint output = tgid * V8B_THREADS + tid;
    const uint count = M * N;
    if (output >= count) return;

    if (SK < 32u) {
        const uint lanes = min(SK, 8u);
        float grouped[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint lane = 0; lane < lanes; ++lane) {
            float total = 0.0f;
            for (uint p = lane; p < SK; p += lanes) {
                total = v8b_round_bf16(partials[size_t(p) * count + output] + total);
            }
            grouped[lane] = total;
        }
        float result = grouped[0];
        for (uint lane = 1; lane < lanes; ++lane) {
            result = v8b_round_bf16(grouped[lane] + result);
        }
        y[output] = result;
    } else {
        float lanes[32];
        for (uint lane = 0; lane < 32u; ++lane) {
            float total = 0.0f;
            for (uint p = lane; p < SK; p += 32u) {
                total = v8b_round_bf16(partials[size_t(p) * count + output] + total);
            }
            lanes[lane] = total;
        }
        // simd_sum XOR butterfly, ascending offsets 1/2/4/8/16.
        for (uint offset = 1u; offset < 32u; offset <<= 1u) {
            float previous[32];
            for (uint lane = 0; lane < 32u; ++lane) previous[lane] = lanes[lane];
            for (uint lane = 0; lane < 32u; ++lane) {
                lanes[lane] = previous[lane] + previous[lane ^ offset];
            }
        }
        y[output] = v8b_round_bf16(lanes[0]);
    }
}

// gather_qmm_rhs: rows are (token,expert) pairs sorted by expert. Each
// threadgroup handles one pair and 256 output columns. The x tile is shared;
// each output owns its sequential k chain and BF16-rounded weight stream.
template <uint BITS>
inline void v8b_gather_rhs_main(
    device const float* x,
    device const uint* weight,
    device const ushort* scales,
    device const ushort* biases,
    device const uint* token_indices,
    device const uint* expert_indices,
    device float* y,
    threadgroup float (&sx)[V8B_BK],
    uint K,
    uint N,
    uint group_size,
    uint3 tgid,
    uint tid) {
    const uint pair = tgid.y;
    const uint token = token_indices[pair];
    const uint expert = expert_indices[pair];
    const uint n = tgid.x * V8B_GATHER_BN + tid;
    const uint kpacked = K / (32u / BITS);
    const uint groups = K / group_size;
    device const uint* expert_w = weight + size_t(expert) * N * kpacked;
    device const ushort* expert_s = scales + size_t(expert) * N * groups;
    device const ushort* expert_b = biases + size_t(expert) * N * groups;
    float accumulator = 0.0f;

    for (uint k = 0; k < K; k += V8B_BK) {
        for (uint i = tid; i < V8B_BK; i += V8B_GATHER_BN) {
            sx[i] = v8b_round_bf16(x[size_t(token) * K + k + i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (n < N) {
            for (uint kk = 0; kk < V8B_BK; ++kk) {
                const float w = v8b_weight_bf16<BITS>(
                    expert_w, expert_s, expert_b, n, k + kk, kpacked, groups, group_size);
                accumulator += sx[kk] * w;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (n < N) y[size_t(pair) * N + n] = v8b_round_bf16(accumulator);
}

kernel void k_gather_qmm_rhs_q4(
    device const float* x [[buffer(0)]], device const uint* w [[buffer(1)]],
    device const ushort* s [[buffer(2)]], device const ushort* b [[buffer(3)]],
    device const uint* token_indices [[buffer(4)]],
    device const uint* expert_indices [[buffer(5)]], device float* y [[buffer(6)]],
    constant uint& K [[buffer(7)]], constant uint& N [[buffer(8)]],
    constant uint& GS [[buffer(9)]], uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]) {
    threadgroup float sx[V8B_BK];
    v8b_gather_rhs_main<4u>(x, w, s, b, token_indices, expert_indices, y, sx,
                            K, N, GS, tgid, tid.x);
}

kernel void k_gather_qmm_rhs_q8(
    device const float* x [[buffer(0)]], device const uint* w [[buffer(1)]],
    device const ushort* s [[buffer(2)]], device const ushort* b [[buffer(3)]],
    device const uint* token_indices [[buffer(4)]],
    device const uint* expert_indices [[buffer(5)]], device float* y [[buffer(6)]],
    constant uint& K [[buffer(7)]], constant uint& N [[buffer(8)]],
    constant uint& GS [[buffer(9)]], uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]) {
    threadgroup float sx[V8B_BK];
    v8b_gather_rhs_main<8u>(x, w, s, b, token_indices, expert_indices, y, sx,
                            K, N, GS, tgid, tid.x);
}
