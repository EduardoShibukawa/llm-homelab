// V12 — kernels do prefill em lote.
//
// Este arquivo concentra três operações que não podem reutilizar um kernel de
// decode sem voltar ao host:
//
//   * `k_prefill_moe_sort`: ordena os pares (token, expert) por expert sem
//     readback e sem atomics.  Um threadgroup (256 threads) conta os experts,
//     calcula o prefix sum e espalha os pares em ordem estável;
//   * `k_prefill_moe_combine`: recombina os outputs ordenados por expert na
//     ordem de execução original do router, preservando as fronteiras BF16 do
//     oráculo;
//   * `k_prefill_attention`: composição não fundida da atenção para q_len > 8.
//     A soma dos scores e a redução P·V são sequenciais, como no oráculo CPU;
//     a máscara causal usa `finfo(bf16).min` e o softmax é preciso.
//
// Todos os helpers têm prefixo `prefill_` para poder ser concatenado à
// biblioteca combinada do engine sem colidir com as fatias irmãs.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#pragma clang fp contract(off)

constant constexpr uint PREFILL_HEAD_DIM = 256;
constant constexpr uint PREFILL_SIMD = 32;
constant constexpr uint PREFILL_DIMS_PER_LANE = PREFILL_HEAD_DIM / PREFILL_SIMD;
constant constexpr uint PREFILL_MAX_KEYS = 2048;
constant constexpr uint PREFILL_MOE_EXPERTS = 256;
constant constexpr float PREFILL_BF16_MIN = -3.3895314e38f;

inline float prefill_round_bf16(float value) {
    if (isnan(value)) return value;
    const uint bits = as_type<uint>(value);
    const uint lsb = (bits >> 16) & 1u;
    return as_type<float>(((bits + 0x7FFFu + lsb) >> 16) << 16);
}

inline float prefill_bf16_at(device const uint32_t* packed, uint index) {
    const uint word = packed[index >> 1];
    return (index & 1u) != 0u ? as_type<float>(word & 0xFFFF0000u)
                              : as_type<float>(word << 16);
}

inline void prefill_load8(
    device const uint32_t* packed,
    uint base,
    thread float out[PREFILL_DIMS_PER_LANE]) {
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

inline float prefill_xor_butterfly(float value) {
    value = value + simd_shuffle_xor(value, 1u);
    value = value + simd_shuffle_xor(value, 2u);
    value = value + simd_shuffle_xor(value, 4u);
    value = value + simd_shuffle_xor(value, 8u);
    value = value + simd_shuffle_xor(value, 16u);
    return simd_broadcast(value, 0u);
}

// ------------------------------------------------------------ MoE por expert

/// Ordena os pares (token, expert) por expert, sem atomics e sem readback.
///
/// `indices` é `[rows, top_k]` na ordem de execução do router.  Cada thread
/// conta um expert; o thread 0 transforma as contagens em offsets e cada
/// thread espalha seu segmento.  A ordem dentro de um expert é estável
/// (token crescente e, dentro do token, a ordem original do argpartition).
/// `sorted_pos[token * top_k + slot]` guarda a posição final do par, para o
/// combine recuperar a ordem original do router.
kernel void k_prefill_moe_sort(
    device const uint32_t* indices [[buffer(0)]],
    device uint32_t* token_indices [[buffer(1)]],
    device uint32_t* expert_indices [[buffer(2)]],
    device uint32_t* sorted_pos [[buffer(3)]],
    device uint32_t* offsets [[buffer(4)]],
    device uint32_t* counts [[buffer(5)]],
    constant uint& rows [[buffer(6)]],
    constant uint& top_k [[buffer(7)]],
    uint expert [[thread_position_in_threadgroup]]) {
    if (expert >= PREFILL_MOE_EXPERTS) return;
    const uint pairs = rows * top_k;

    uint count = 0u;
    for (uint pair = 0u; pair < pairs; ++pair) {
        count += indices[pair] == expert ? 1u : 0u;
    }
    offsets[expert] = count;
    counts[expert] = count;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (expert == 0u) {
        uint total = 0u;
        for (uint index = 0u; index < PREFILL_MOE_EXPERTS; ++index) {
            const uint current = offsets[index];
            offsets[index] = total;
            total += current;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint destination = offsets[expert];
    for (uint pair = 0u; pair < pairs; ++pair) {
        if (indices[pair] == expert) {
            const uint token = pair / top_k;
            const uint slot = pair % top_k;
            token_indices[destination] = token;
            expert_indices[destination] = expert;
            sorted_pos[token * top_k + slot] = destination;
            ++destination;
        }
    }
}

/// Copia a linha do token de cada par ordenado para a entrada do
/// `gather_qmv`, reproduzindo o `repeat_row` do decode sem readback.
kernel void k_prefill_gather_rows(
    device const float* x [[buffer(0)]],
    device const uint32_t* token_indices [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& pairs [[buffer(3)]],
    constant uint& width [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
    const uint index = tid / width;
    const uint column = tid % width;
    if (index >= pairs) return;
    const uint token = token_indices[index];
    y[size_t(index) * width + column] = x[size_t(token) * width + column];
}

/// Carrega a fatia BF16 de x de uma lane e preserva a soma/pré-escala do
/// `qmv_fast` da V1.
template <uint BITS, uint VPT>
inline void prefill_qmv_load_x(
    device const float* xv,
    thread float* x_thread,
    thread float& sum) {
    #pragma unroll
    for (uint i = 0u; i < VPT; ++i) {
        x_thread[i] = prefill_round_bf16(xv[i]);
    }
    sum = 0.0f;
    if (BITS == 4u) {
        #pragma unroll
        for (uint i = 0u; i < VPT; i += 4u) {
            const float partial = prefill_round_bf16(prefill_round_bf16(prefill_round_bf16(
                x_thread[i] + x_thread[i + 1]) + x_thread[i + 2]) + x_thread[i + 3]);
            sum += partial;
            x_thread[i + 1] /= 16.0f;
            x_thread[i + 2] /= 256.0f;
            x_thread[i + 3] /= 4096.0f;
        }
    } else {
        #pragma unroll
        for (uint i = 0u; i < VPT; ++i) {
            sum += x_thread[i];
        }
    }
}

/// `qdot_full` bit-exato do `qmv_fast` da V1.
template <uint BITS, uint VPT>
inline float prefill_qmv_qdot(
    const device uint32_t* wl,
    const thread float* x_thread,
    float scale,
    float bias,
    float sum) {
    float accum = 0.0f;
    if (BITS == 4u) {
        #pragma unroll
        for (uint g = 0u; g < VPT / 4u; ++g) {
            const uint word = wl[g >> 1u];
            const uint packed = (g & 1u) != 0u ? (word >> 16u) : (word & 0xFFFFu);
            const float product = x_thread[4u * g + 0u] * float(packed & 0x000Fu)
                                + x_thread[4u * g + 1u] * float(packed & 0x00F0u)
                                + x_thread[4u * g + 2u] * float(packed & 0x0F00u)
                                + x_thread[4u * g + 3u] * float(packed & 0xF000u);
            accum += product;
        }
    } else {
        #pragma unroll
        for (uint i = 0u; i < VPT; ++i) {
            const uint word = wl[i >> 2u];
            const uint quant = (word >> (8u * (i & 3u))) & 0xFFu;
            accum += x_thread[i] * float(quant);
        }
    }
    return fma(scale, accum, sum * bias);
}

/// Projeção quantizada M=T com a aritmética M=1 do `qmv_fast`.
///
/// Cada threadgroup mantém oito saídas e duas rows de x; os 32 lanes de cada
/// simdgroup reduzem exatamente como no decode.  As rows são independentes,
/// mas todos os tokens são despachados em um único comando.
template <uint BITS>
inline void prefill_qmv_batch_main(
    device const float* x,
    device const uint32_t* weight,
    device const uint32_t* scales,
    device const uint32_t* biases,
    device float* y,
    constant uint& K,
    constant uint& N,
    constant uint& M,
    constant uint& GS,
    uint3 tgid,
    uint simd_gid,
    uint simd_lid) {
    constexpr uint PACKS_PER_THREAD = 2u;
    constexpr uint PACK_FACTOR = 32u / BITS;
    constexpr uint VALUES_PER_THREAD = PACK_FACTOR * PACKS_PER_THREAD;
    constexpr uint BLOCK = VALUES_PER_THREAD * PREFILL_SIMD;
    constexpr uint BLOCK_WORDS = BLOCK * BITS / 32u;

    const uint row = tgid.y;
    const uint out_base = tgid.x * 8u + simd_gid * 4u;
    const uint words_per_row = K * BITS / 32u;
    const uint groups_per_row = K / GS;
    const uint lane_group = simd_lid / (GS / VALUES_PER_THREAD);
    device const float* xv = x + size_t(row) * K + size_t(simd_lid) * VALUES_PER_THREAD;
    device const uint32_t* wl = weight
        + size_t(out_base) * words_per_row
        + size_t(simd_lid) * PACKS_PER_THREAD;
    thread float x_thread[VALUES_PER_THREAD];
    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint k = 0u; k < K; k += BLOCK) {
        float sum = 0.0f;
        prefill_qmv_load_x<BITS, VALUES_PER_THREAD>(xv, x_thread, sum);
        const uint group = k / GS;
        #pragma unroll
        for (uint output = 0u; output < 4u; ++output) {
            const uint out_row = out_base + output;
            if (out_row >= N) continue;
            const device uint32_t* wr = wl
                + size_t(output) * words_per_row
                + BLOCK_WORDS * (k / BLOCK);
            const float scale = prefill_bf16_at(
                scales, size_t(out_row) * groups_per_row + group + lane_group);
            const float bias = prefill_bf16_at(
                biases, size_t(out_row) * groups_per_row + group + lane_group);
            result[output] += prefill_qmv_qdot<BITS, VALUES_PER_THREAD>(
                wr, x_thread, scale, bias, sum);
        }
        xv += BLOCK;
    }
    #pragma unroll
    for (uint output = 0u; output < 4u; ++output) {
        const uint out_row = out_base + output;
        const float reduced = simd_sum(result[output]);
        if (out_row < N && simd_lid == 0u) {
            y[size_t(row) * N + out_row] = prefill_round_bf16(reduced);
        }
    }
}

kernel void k_prefill_qmv_batch_q4(
    device const float* x [[buffer(0)]],
    device const uint32_t* weight [[buffer(1)]],
    device const uint32_t* scales [[buffer(2)]],
    device const uint32_t* biases [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    constant uint& N [[buffer(6)]],
    constant uint& M [[buffer(7)]],
    constant uint& GS [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
    prefill_qmv_batch_main<4u>(
        x, weight, scales, biases, y, K, N, M, GS, tgid, simd_gid, simd_lid);
}

kernel void k_prefill_qmv_batch_q8(
    device const float* x [[buffer(0)]],
    device const uint32_t* weight [[buffer(1)]],
    device const uint32_t* scales [[buffer(2)]],
    device const uint32_t* biases [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    constant uint& N [[buffer(6)]],
    constant uint& M [[buffer(7)]],
    constant uint& GS [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
    prefill_qmv_batch_main<8u>(
        x, weight, scales, biases, y, K, N, M, GS, tgid, simd_gid, simd_lid);
}

/// Soma os oito experts na ordem de execução original e acrescenta o shared
/// expert por último.  Cada produto e cada soma são materializados em BF16,
/// exatamente como `moe_block::combine`.
kernel void k_prefill_moe_combine(
    device const float* experts [[buffer(0)]],
    device const float* weights [[buffer(1)]],
    device const uint32_t* sorted_pos [[buffer(2)]],
    device const float* shared [[buffer(3)]],
    device const float* gain [[buffer(4)]],
    device float* y [[buffer(5)]],
    constant uint& top_k [[buffer(6)]],
    constant uint& hidden [[buffer(7)]],
    constant uint& rows [[buffer(8)]],
    uint tid [[thread_position_in_grid]]) {
    const uint output = tid / hidden;
    const uint column = tid % hidden;
    if (output >= rows) return;

    float accumulator = 0.0f;
    for (uint slot = 0u; slot < top_k; ++slot) {
        const uint pair = sorted_pos[output * top_k + slot];
        const float term = prefill_round_bf16(
            weights[output * top_k + slot] * experts[size_t(pair) * hidden + column]);
        accumulator = prefill_round_bf16(accumulator + term);
    }
    const float shared_term = prefill_round_bf16(
        gain[output] * shared[size_t(output) * hidden + column]);
    y[size_t(output) * hidden + column] = prefill_round_bf16(accumulator + shared_term);
}

// ------------------------------------------------------ qmm denso em lote

template <uint BITS>
inline float4 prefill_weight4(
    device const uint32_t* weight,
    device const uint16_t* scales,
    device const uint16_t* biases,
    uint row,
    uint column,
    uint kpacked,
    uint groups,
    uint group_size);

constant constexpr uint PREFILL_QMM_BM = 128;
constant constexpr uint PREFILL_QMM_BN = 64;
constant constexpr uint PREFILL_QMM_BK = 64;
constant constexpr uint PREFILL_QMM_STRIDE = PREFILL_QMM_BK + 2;
constant constexpr uint PREFILL_QMM_XSTRIDE = PREFILL_QMM_BK + 2;
constant constexpr uint PREFILL_QMM_SWSTRIDE = PREFILL_QMM_BN + 4;
constant constexpr uint PREFILL_QMM_THREADS = 512;

template <uint BITS>
inline float prefill_qmm_weight(
    device const uint32_t* weight,
    device const uint16_t* scales,
    device const uint16_t* biases,
    uint row,
    uint column,
    uint kpacked,
    uint groups,
    uint group_size) {
    constexpr uint VALUES_PER_WORD = 32u / BITS;
    const uint word = weight[size_t(row) * kpacked + column / VALUES_PER_WORD];
    const uint shift = (column % VALUES_PER_WORD) * BITS;
    const uint quant = (word >> shift) & ((1u << BITS) - 1u);
    const uint group = column / group_size;
    const size_t index = size_t(row) * groups + group;
    const float scale = as_type<float>(uint(scales[index]) << 16u);
    const float bias = as_type<float>(uint(biases[index]) << 16u);
    return prefill_round_bf16(scale * float(quant) + bias);
}

/// `qmm_t` com BM=32: o tile de peso é reutilizado por 32 linhas.  A ordem da
/// soma é estritamente crescente em K e a fronteira BF16 é a mesma da V8b.
template <uint BITS>
inline void prefill_qmm_main(
    device const float* x,
    device const uint32_t* weight,
    device const uint16_t* scales,
    device const uint16_t* biases,
    device float* y,
    threadgroup bfloat (&sx)[PREFILL_QMM_BM][PREFILL_QMM_STRIDE],
    threadgroup bfloat (&sw)[PREFILL_QMM_BK][PREFILL_QMM_SWSTRIDE],
    uint K,
    uint N,
    uint M,
    uint group_size,
    uint3 tgid,
    uint tid) {
    threadgroup bfloat* sx_data = &sx[0][0];
    threadgroup bfloat* sw_data = &sw[0][0];
    const uint m0 = tgid.y * PREFILL_QMM_BM;
    const uint n0 = tgid.x * PREFILL_QMM_BN;
    const uint row_group = tid / 16u;
    const uint col_group = tid % 16u;
    const uint mi = row_group * 4u;
    const uint ni = col_group * 4u;
    const uint kpacked = K / (32u / BITS);
    const uint groups = K / group_size;
    const uint simd_group = tid / PREFILL_SIMD;
    const uint sg_m = simd_group / 2u;
    const uint sg_n = simd_group % 2u;
    simdgroup_matrix<float, 8, 8> accumulator[2][4];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            accumulator[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint k = 0u; k < K; k += PREFILL_QMM_BK) {
        for (uint base = tid * 8u; base < PREFILL_QMM_BM * PREFILL_QMM_BK; base += PREFILL_QMM_THREADS * 8u) {
            const uint row = base / PREFILL_QMM_BK;
            const uint column = base % PREFILL_QMM_BK;
            const uint logical_row = m0 + row;
            #pragma unroll
            for (uint index = 0u; index < 8u; ++index) {
                sx[row][column + index] = bfloat(logical_row < M
                    ? prefill_round_bf16(x[size_t(logical_row) * K + k + column + index])
                    : 0.0f);
            }
        }
        for (uint base = tid * 4u; base < PREFILL_QMM_BN * PREFILL_QMM_BK; base += PREFILL_QMM_THREADS * 4u) {
            const uint row = base / PREFILL_QMM_BK;
            const uint column = base % PREFILL_QMM_BK;
            const uint logical_column = n0 + row;
            if (logical_column < N) {
                const float4 values = prefill_weight4<BITS>(
                    weight, scales, biases, logical_column, k + column,
                    kpacked, groups, group_size);
                sw[column][row] = bfloat(values.x);
                sw[column + 1u][row] = bfloat(values.y);
                sw[column + 2u][row] = bfloat(values.z);
                sw[column + 3u][row] = bfloat(values.w);
            } else {
                sw[column][row] = bfloat(0.0f);
                sw[column + 1u][row] = bfloat(0.0f);
                sw[column + 2u][row] = bfloat(0.0f);
                sw[column + 3u][row] = bfloat(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint ks = 0u; ks < PREFILL_QMM_BK; ks += 8u) {
            simdgroup_matrix<bfloat, 8, 8> a[2];
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) {
                simdgroup_load(
                    a[i],
                    sx_data + (sg_m * 16u + i * 8u) * PREFILL_QMM_STRIDE + ks,
                    PREFILL_QMM_STRIDE);
            }
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_matrix<bfloat, 8, 8> b;
                simdgroup_load(
                    b,
                    sw_data + ks * PREFILL_QMM_SWSTRIDE + sg_n * 32u + j * 8u,
                    PREFILL_QMM_SWSTRIDE);
                #pragma unroll
                for (uint i = 0u; i < 2u; ++i) {
                    simdgroup_multiply_accumulate(
                        accumulator[i][j], a[i], b, accumulator[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            simdgroup_matrix<bfloat, 8, 8> rounded;
            rounded.thread_elements()[0] = bfloat(accumulator[i][j].thread_elements()[0]);
            rounded.thread_elements()[1] = bfloat(accumulator[i][j].thread_elements()[1]);
            simdgroup_store(
                rounded,
                sx_data + (sg_m * 16u + i * 8u) * PREFILL_QMM_STRIDE + sg_n * 32u + j * 8u,
                PREFILL_QMM_STRIDE);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint row = 0u; row < 4u; ++row) {
        const uint m = m0 + mi + row;
        if (m >= M) continue;
        #pragma unroll
        for (uint column_index = 0u; column_index < 4u; ++column_index) {
            const uint n = n0 + ni + column_index;
            if (n < N) {
                y[size_t(m) * N + n] = float(sx[mi + row][ni + column_index]);
            }
        }
    }
}

kernel void k_prefill_qmm_q4(
    device const float* x [[buffer(0)]],
    device const uint32_t* weight [[buffer(1)]],
    device const uint16_t* scales [[buffer(2)]],
    device const uint16_t* biases [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    constant uint& N [[buffer(6)]],
    constant uint& M [[buffer(7)]],
    constant uint& GS [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]) {
    threadgroup bfloat sx[PREFILL_QMM_BM][PREFILL_QMM_STRIDE];
    threadgroup bfloat sw[PREFILL_QMM_BK][PREFILL_QMM_SWSTRIDE];
    prefill_qmm_main<4u>(
        x, weight, scales, biases, y, sx, sw,
        K, N, M, GS, tgid, tid.x);
}

kernel void k_prefill_qmm_q8(
    device const float* x [[buffer(0)]],
    device const uint32_t* weight [[buffer(1)]],
    device const uint16_t* scales [[buffer(2)]],
    device const uint16_t* biases [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    constant uint& N [[buffer(6)]],
    constant uint& M [[buffer(7)]],
    constant uint& GS [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]) {
    threadgroup bfloat sx[PREFILL_QMM_BM][PREFILL_QMM_STRIDE];
    threadgroup bfloat sw[PREFILL_QMM_BK][PREFILL_QMM_SWSTRIDE];
    prefill_qmm_main<8u>(
        x, weight, scales, biases, y, sx, sw,
        K, N, M, GS, tgid, tid.x);
}

// ------------------------------------------- gather_qmm_rhs por expert

constant constexpr uint PREFILL_GATHER_BM = 16;
constant constexpr uint PREFILL_GATHER_BN = 32;
constant constexpr uint PREFILL_GATHER_BK = 128;
constant constexpr uint PREFILL_GATHER_STRIDE = PREFILL_GATHER_BK + 2;
constant constexpr uint PREFILL_GATHER_SWSTRIDE = PREFILL_GATHER_BN + 4;
constant constexpr uint PREFILL_GATHER_THREADS = 128;
constant constexpr uint PREFILL_GATHER_EXPERTS_PER_GROUP = 1;

inline float4 prefill_weight4_q4(
    device const uint32_t* weight,
    device const uint16_t* scales,
    device const uint16_t* biases,
    uint row,
    uint column,
    uint kpacked,
    uint groups,
    uint group_size) {
    const uint word = weight[size_t(row) * kpacked + column / 8u];
    const uint shift = (column % 8u) * 4u;
    const uint q0 = (word >> shift) & 0xFu;
    const uint q1 = (word >> (shift + 4u)) & 0xFu;
    const uint q2 = (word >> (shift + 8u)) & 0xFu;
    const uint q3 = (word >> (shift + 12u)) & 0xFu;
    const uint group = column / group_size;
    const size_t index = size_t(row) * groups + group;
    const float scale = as_type<float>(uint(scales[index]) << 16u);
    const float bias = as_type<float>(uint(biases[index]) << 16u);
    return float4(
        prefill_round_bf16(scale * float(q0) + bias),
        prefill_round_bf16(scale * float(q1) + bias),
        prefill_round_bf16(scale * float(q2) + bias),
        prefill_round_bf16(scale * float(q3) + bias));
}

inline float4 prefill_weight4_q8(
    device const uint32_t* weight,
    device const uint16_t* scales,
    device const uint16_t* biases,
    uint row,
    uint column,
    uint kpacked,
    uint groups,
    uint group_size) {
    const uint word = weight[size_t(row) * kpacked + column / 4u];
    const uint shift = (column % 4u) * 8u;
    const uint q0 = (word >> shift) & 0xFFu;
    const uint q1 = (word >> (shift + 8u)) & 0xFFu;
    const uint q2 = (word >> (shift + 16u)) & 0xFFu;
    const uint q3 = (word >> (shift + 24u)) & 0xFFu;
    const uint group = column / group_size;
    const size_t index = size_t(row) * groups + group;
    const float scale = as_type<float>(uint(scales[index]) << 16u);
    const float bias = as_type<float>(uint(biases[index]) << 16u);
    return float4(
        prefill_round_bf16(scale * float(q0) + bias),
        prefill_round_bf16(scale * float(q1) + bias),
        prefill_round_bf16(scale * float(q2) + bias),
        prefill_round_bf16(scale * float(q3) + bias));
}

template <uint BITS>
inline float4 prefill_weight4(
    device const uint32_t* weight,
    device const uint16_t* scales,
    device const uint16_t* biases,
    uint row,
    uint column,
    uint kpacked,
    uint groups,
    uint group_size) {
    if (BITS == 4u) {
        return prefill_weight4_q4(
            weight, scales, biases, row, column, kpacked, groups, group_size);
    }
    return prefill_weight4_q8(
        weight, scales, biases, row, column, kpacked, groups, group_size);
}

template <uint BITS>
inline float prefill_gather_weight(
    device const uint32_t* weight,
    device const uint16_t* scales,
    device const uint16_t* biases,
    uint row,
    uint column,
    uint kpacked,
    uint groups,
    uint group_size) {
    constexpr uint VALUES_PER_WORD = 32u / BITS;
    const uint word = weight[size_t(row) * kpacked + column / VALUES_PER_WORD];
    const uint shift = (column % VALUES_PER_WORD) * BITS;
    const uint quant = (word >> shift) & ((1u << BITS) - 1u);
    const uint group = column / group_size;
    const size_t index = size_t(row) * groups + group;
    const float scale = as_type<float>(uint(scales[index]) << 16u);
    const float bias = as_type<float>(uint(biases[index]) << 16u);
    return prefill_round_bf16(scale * float(quant) + bias);
}

/// `gather_qmm_rhs` com o peso de cada expert reutilizado por até 16 linhas.
///
/// O V8b expõe a aritméticaMlX, mas o kernel de referência faz um dispatch por
/// par e relê o expert inteiro.  Esta forma equivalente usa BM=16: o tile de
/// pesos é carregado uma vez para até 16 tokens do mesmo expert.  A ordem da
/// soma continua estritamente crescente em K, com peso BF16, x BF16 e
/// acumulador f32.
template <uint BITS>
inline void prefill_gather_main(
    device const float* x,
    device const uint32_t* weight,
    device const uint16_t* scales,
    device const uint16_t* biases,
    device const uint32_t* token_indices,
    device const uint32_t* offsets,
    device const uint32_t* counts,
    device float* y,
    threadgroup bfloat (&sx)[PREFILL_GATHER_BM][PREFILL_GATHER_STRIDE],
    threadgroup bfloat (&sw)[PREFILL_GATHER_BK][PREFILL_GATHER_SWSTRIDE],
    uint K,
    uint N,
    uint group_size,
    uint3 tgid,
    uint tid) {
    threadgroup bfloat* sx_data = &sx[0][0];
    threadgroup bfloat* sw_data = &sw[0][0];
    const uint n0 = tgid.x * PREFILL_GATHER_BN;
    const uint kpacked = K / (32u / BITS);
    const uint groups = K / group_size;
    // BM=16, BN=32, com quatro colunas por thread na saída.
    const uint mi = tid / 8u;
    const uint ni = (tid % 8u) * 4u;
    const uint simd_group = tid / PREFILL_SIMD;
    const uint sg_m = simd_group / 2u;
    const uint sg_n = simd_group % 2u;

    // Quatro experts por threadgroup: o launch e a occupancy melhoram sem
    // alterar a ordem aritmética de cada expert.
    for (uint expert_slot = 0u; expert_slot < PREFILL_GATHER_EXPERTS_PER_GROUP; ++expert_slot) {
        const uint expert = tgid.z * PREFILL_GATHER_EXPERTS_PER_GROUP + expert_slot;
        const uint count = counts[expert];
        const uint offset = offsets[expert];
        device const uint32_t* expert_weight = weight + size_t(expert) * N * kpacked;
        device const uint16_t* expert_scales = scales + size_t(expert) * N * groups;
        device const uint16_t* expert_biases = biases + size_t(expert) * N * groups;

        for (uint m0 = 0u; m0 < count; m0 += PREFILL_GATHER_BM) {
            simdgroup_matrix<float, 8, 8> accumulator[2];
            accumulator[0] = simdgroup_matrix<float, 8, 8>(0.0f);
            accumulator[1] = simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint k = 0u; k < K; k += PREFILL_GATHER_BK) {
                for (uint base = tid * 2u; base < PREFILL_GATHER_BM * PREFILL_GATHER_BK; base += PREFILL_GATHER_THREADS * 2u) {
                    const uint row = base / PREFILL_GATHER_BK;
                    const uint column = base % PREFILL_GATHER_BK;
                    const uint logical_row = m0 + row;
                    #pragma unroll
                    for (uint index = 0u; index < 2u; ++index) {
                        sx[row][column + index] = bfloat(logical_row < count
                            ? prefill_round_bf16(x[size_t(token_indices[offset + logical_row]) * K + k + column + index])
                            : 0.0f);
                    }
                }
                for (uint base = tid * 4u; base < PREFILL_GATHER_BN * PREFILL_GATHER_BK; base += PREFILL_GATHER_THREADS * 4u) {
                    const uint row = base / PREFILL_GATHER_BK;
                    const uint column = base % PREFILL_GATHER_BK;
                    const uint logical_column = n0 + row;
                    if (logical_column < N) {
                        const float4 values = prefill_weight4<BITS>(
                            expert_weight, expert_scales, expert_biases,
                            logical_column, k + column, kpacked, groups, group_size);
                        sw[column][row] = bfloat(values.x);
                        sw[column + 1u][row] = bfloat(values.y);
                        sw[column + 2u][row] = bfloat(values.z);
                        sw[column + 3u][row] = bfloat(values.w);
                    } else {
                        sw[column][row] = bfloat(0.0f);
                        sw[column + 1u][row] = bfloat(0.0f);
                        sw[column + 2u][row] = bfloat(0.0f);
                        sw[column + 3u][row] = bfloat(0.0f);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint ks = 0u; ks < PREFILL_GATHER_BK; ks += 8u) {
                    simdgroup_matrix<bfloat, 8, 8> a;
                    simdgroup_load(
                        a, sx_data + sg_m * 8u * PREFILL_GATHER_STRIDE + ks,
                        PREFILL_GATHER_STRIDE);
                    #pragma unroll
                    for (uint j = 0u; j < 2u; ++j) {
                        simdgroup_matrix<bfloat, 8, 8> b;
                        simdgroup_load(
                            b,
                            sw_data + ks * PREFILL_GATHER_SWSTRIDE + sg_n * 16u + j * 8u,
                            PREFILL_GATHER_SWSTRIDE);
                        simdgroup_multiply_accumulate(
                            accumulator[j], a, b, accumulator[j]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                simdgroup_matrix<bfloat, 8, 8> rounded;
                rounded.thread_elements()[0] = bfloat(accumulator[j].thread_elements()[0]);
                rounded.thread_elements()[1] = bfloat(accumulator[j].thread_elements()[1]);
                simdgroup_store(
                    rounded,
                    sx_data + sg_m * 8u * PREFILL_GATHER_STRIDE + sg_n * 16u + j * 8u,
                    PREFILL_GATHER_STRIDE);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint logical_row = m0 + mi;
            if (logical_row < count) {
                #pragma unroll
                for (uint column_index = 0u; column_index < 4u; ++column_index) {
                    const uint logical_column = n0 + ni + column_index;
                    if (logical_column < N) {
                        y[size_t(offset + logical_row) * N + logical_column] =
                            float(sx[mi][ni + column_index]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void k_prefill_gather_qmm_rhs_q4(
    device const float* x [[buffer(0)]],
    device const uint32_t* weight [[buffer(1)]],
    device const uint16_t* scales [[buffer(2)]],
    device const uint16_t* biases [[buffer(3)]],
    device const uint32_t* token_indices [[buffer(4)]],
    device const uint32_t* offsets [[buffer(5)]],
    device const uint32_t* counts [[buffer(6)]],
    device float* y [[buffer(7)]],
    constant uint& K [[buffer(8)]],
    constant uint& N [[buffer(9)]],
    constant uint& GS [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]) {
    threadgroup bfloat sx[PREFILL_GATHER_BM][PREFILL_GATHER_STRIDE];
    threadgroup bfloat sw[PREFILL_GATHER_BK][PREFILL_GATHER_SWSTRIDE];
    prefill_gather_main<4u>(
        x, weight, scales, biases, token_indices, offsets, counts, y,
        sx, sw, K, N, GS, tgid, tid.x);
}

kernel void k_prefill_gather_qmm_rhs_q8(
    device const float* x [[buffer(0)]],
    device const uint32_t* weight [[buffer(1)]],
    device const uint16_t* scales [[buffer(2)]],
    device const uint16_t* biases [[buffer(3)]],
    device const uint32_t* token_indices [[buffer(4)]],
    device const uint32_t* offsets [[buffer(5)]],
    device const uint32_t* counts [[buffer(6)]],
    device float* y [[buffer(7)]],
    constant uint& K [[buffer(8)]],
    constant uint& N [[buffer(9)]],
    constant uint& GS [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]) {
    threadgroup bfloat sx[PREFILL_GATHER_BM][PREFILL_GATHER_STRIDE];
    threadgroup bfloat sw[PREFILL_GATHER_BK][PREFILL_GATHER_SWSTRIDE];
    prefill_gather_main<8u>(
        x, weight, scales, biases, token_indices, offsets, counts, y,
        sx, sw, K, N, GS, tgid, tid.x);
}

// Gate/up fundidos: um único tile de x alimenta as duas matrizes do expert.

template <uint BITS>
inline void prefill_gather_dual_main(
    device const float* x,
    device const uint32_t* gate_weight,
    device const uint16_t* gate_scales,
    device const uint16_t* gate_biases,
    device const uint32_t* up_weight,
    device const uint16_t* up_scales,
    device const uint16_t* up_biases,
    device const uint32_t* token_indices,
    device const uint32_t* offsets,
    device const uint32_t* counts,
    device float* gate_out,
    device float* up_out,
    threadgroup float (&sx)[PREFILL_GATHER_BM][PREFILL_GATHER_STRIDE],
    threadgroup ushort (&gate_s)[PREFILL_GATHER_BN][PREFILL_GATHER_STRIDE],
    threadgroup ushort (&up_s)[PREFILL_GATHER_BN][PREFILL_GATHER_STRIDE],
    uint K,
    uint N,
    uint group_size,
    uint3 tgid,
    uint tid) {
    const uint expert = tgid.z;
    const uint n0 = tgid.x * PREFILL_GATHER_BN;
    const uint count = counts[expert];
    const uint offset = offsets[expert];
    const uint kpacked = K / (32u / BITS);
    const uint groups = K / group_size;
    device const uint32_t* gate_weights = gate_weight + size_t(expert) * N * kpacked;
    device const uint16_t* gate_scale_values = gate_scales + size_t(expert) * N * groups;
    device const uint16_t* gate_bias_values = gate_biases + size_t(expert) * N * groups;
    device const uint32_t* up_weights = up_weight + size_t(expert) * N * kpacked;
    device const uint16_t* up_scale_values = up_scales + size_t(expert) * N * groups;
    device const uint16_t* up_bias_values = up_biases + size_t(expert) * N * groups;
    const uint mi = (tid / 64u) * 2u;
    const uint ni = (tid % 64u) * 2u;

    for (uint m0 = 0u; m0 < count; m0 += PREFILL_GATHER_BM) {
        float gate_accumulator[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float up_accumulator[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint k = 0u; k < K; k += PREFILL_GATHER_BK) {
            for (uint index = tid; index < PREFILL_GATHER_BM * PREFILL_GATHER_BK; index += PREFILL_GATHER_THREADS) {
                const uint row = index / PREFILL_GATHER_BK;
                const uint column = index % PREFILL_GATHER_BK;
                const uint logical_row = m0 + row;
                sx[row][column] = logical_row < count
                    ? prefill_round_bf16(x[size_t(token_indices[offset + logical_row]) * K + k + column])
                    : 0.0f;
            }
            for (uint index = tid; index < PREFILL_GATHER_BN * PREFILL_GATHER_BK; index += PREFILL_GATHER_THREADS) {
                const uint row = index / PREFILL_GATHER_BK;
                const uint column = index % PREFILL_GATHER_BK;
                const uint logical_column = n0 + row;
                const float gate_value = logical_column < N
                    ? prefill_gather_weight<BITS>(
                        gate_weights, gate_scale_values, gate_bias_values,
                        logical_column, k + column, kpacked, groups, group_size)
                    : 0.0f;
                const float up_value = logical_column < N
                    ? prefill_gather_weight<BITS>(
                        up_weights, up_scale_values, up_bias_values,
                        logical_column, k + column, kpacked, groups, group_size)
                    : 0.0f;
                gate_s[row][column] = ushort(as_type<uint>(gate_value) >> 16u);
                up_s[row][column] = ushort(as_type<uint>(up_value) >> 16u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint column = 0u; column < PREFILL_GATHER_BK; ++column) {
                float x_value[2];
                #pragma unroll
                for (uint row = 0u; row < 2u; ++row) {
                    x_value[row] = sx[mi + row][column];
                }
                #pragma unroll
                for (uint column_index = 0u; column_index < 2u; ++column_index) {
                    const uint packed_column = ni + column_index;
                    const float gate_weight_value = as_type<float>(
                        uint(gate_s[packed_column][column]) << 16u);
                    const float up_weight_value = as_type<float>(
                        uint(up_s[packed_column][column]) << 16u);
                    #pragma unroll
                    for (uint row = 0u; row < 2u; ++row) {
                        gate_accumulator[row * 2u + column_index] = fma(
                            x_value[row], gate_weight_value,
                            gate_accumulator[row * 2u + column_index]);
                        up_accumulator[row * 2u + column_index] = fma(
                            x_value[row], up_weight_value,
                            up_accumulator[row * 2u + column_index]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma unroll
        for (uint row = 0u; row < 2u; ++row) {
            const uint logical_row = m0 + mi + row;
            if (logical_row >= count) continue;
            #pragma unroll
            for (uint column_index = 0u; column_index < 2u; ++column_index) {
                const uint logical_column = n0 + ni + column_index;
                if (logical_column < N) {
                    const size_t index = size_t(offset + logical_row) * N + logical_column;
                    gate_out[index] = prefill_round_bf16(gate_accumulator[row * 2u + column_index]);
                    up_out[index] = prefill_round_bf16(up_accumulator[row * 2u + column_index]);
                }
            }
        }
    }
}

kernel void k_prefill_gather_qmm_rhs_dual_q4(
    device const float* x [[buffer(0)]],
    device const uint32_t* gate_weight [[buffer(1)]],
    device const uint16_t* gate_scales [[buffer(2)]],
    device const uint16_t* gate_biases [[buffer(3)]],
    device const uint32_t* up_weight [[buffer(4)]],
    device const uint16_t* up_scales [[buffer(5)]],
    device const uint16_t* up_biases [[buffer(6)]],
    device const uint32_t* token_indices [[buffer(7)]],
    device const uint32_t* offsets [[buffer(8)]],
    device const uint32_t* counts [[buffer(9)]],
    device float* gate_out [[buffer(10)]],
    device float* up_out [[buffer(11)]],
    constant uint& K [[buffer(12)]],
    constant uint& N [[buffer(13)]],
    constant uint& GS [[buffer(14)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]) {
    threadgroup float sx[PREFILL_GATHER_BM][PREFILL_GATHER_STRIDE];
    threadgroup ushort gate_s[PREFILL_GATHER_BN][PREFILL_GATHER_STRIDE];
    threadgroup ushort up_s[PREFILL_GATHER_BN][PREFILL_GATHER_STRIDE];
    prefill_gather_dual_main<4u>(
        x, gate_weight, gate_scales, gate_biases,
        up_weight, up_scales, up_biases,
        token_indices, offsets, counts, gate_out, up_out,
        sx, gate_s, up_s, K, N, GS, tgid, tid.x);
}

kernel void k_prefill_gather_qmm_rhs_dual_q8(
    device const float* x [[buffer(0)]],
    device const uint32_t* gate_weight [[buffer(1)]],
    device const uint16_t* gate_scales [[buffer(2)]],
    device const uint16_t* gate_biases [[buffer(3)]],
    device const uint32_t* up_weight [[buffer(4)]],
    device const uint16_t* up_scales [[buffer(5)]],
    device const uint16_t* up_biases [[buffer(6)]],
    device const uint32_t* token_indices [[buffer(7)]],
    device const uint32_t* offsets [[buffer(8)]],
    device const uint32_t* counts [[buffer(9)]],
    device float* gate_out [[buffer(10)]],
    device float* up_out [[buffer(11)]],
    constant uint& K [[buffer(12)]],
    constant uint& N [[buffer(13)]],
    constant uint& GS [[buffer(14)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]) {
    threadgroup float sx[PREFILL_GATHER_BM][PREFILL_GATHER_STRIDE];
    threadgroup ushort gate_s[PREFILL_GATHER_BN][PREFILL_GATHER_STRIDE];
    threadgroup ushort up_s[PREFILL_GATHER_BN][PREFILL_GATHER_STRIDE];
    prefill_gather_dual_main<8u>(
        x, gate_weight, gate_scales, gate_biases,
        up_weight, up_scales, up_biases,
        token_indices, offsets, counts, gate_out, up_out,
        sx, gate_s, up_s, K, N, GS, tgid, tid.x);
}

// -------------------------------------------------------------- atenção QSA

inline float prefill_sequential_dot(
    device const uint32_t* kcache,
    uint base,
    threadgroup const float* q) {
    float accumulator = 0.0f;
    for (uint index = 0u; index < PREFILL_HEAD_DIM; index += 8u) {
        float key[PREFILL_DIMS_PER_LANE];
        prefill_load8(kcache, base + index, key);
        #pragma unroll
        for (uint lane = 0u; lane < PREFILL_DIMS_PER_LANE; ++lane) {
            accumulator += q[index + lane] * key[lane];
        }
    }
    return accumulator;
}

/// Atenção não fundida para o prefill em lote (`q_len > 8`).
///
/// A linha `r` do chunk vê `offset + r + 1` tokens, com
/// `offset = kv_len - rows`.  Os scores são BF16, a máscara causal vale
/// `finfo(bf16).min`, o softmax é preciso e a multiplicação P·V acumula em f32
/// com a cauda de K primeiro, como `attn::unfused_row`.
kernel void k_prefill_attention(
    device const float* q [[buffer(0)]],
    device const uint32_t* kcache [[buffer(1)]],
    device const uint32_t* vcache [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& heads [[buffer(4)]],
    constant uint& kv_heads [[buffer(5)]],
    constant uint& kv_len [[buffer(6)]],
    constant uint& rows [[buffer(7)]],
    constant float& scale [[buffer(8)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint row = group / heads;
    const uint head = group - row * heads;
    const uint kv_head = (head * kv_heads) / heads;
    const uint offset = kv_len - rows;
    const uint visible = offset + row + 1u;
    const uint q_base = group * PREFILL_HEAD_DIM;
    const uint dim0 = lane * PREFILL_DIMS_PER_LANE;
    const uint kv_offset = kv_head * PREFILL_HEAD_DIM;
    const uint kv_stride = kv_heads * PREFILL_HEAD_DIM;
    threadgroup float scores[PREFILL_MAX_KEYS];
    threadgroup float q_shared[PREFILL_HEAD_DIM];

    const float scale_bf16 = prefill_round_bf16(scale);
    for (uint index = lane; index < PREFILL_HEAD_DIM; index += PREFILL_SIMD) {
        q_shared[index] = prefill_round_bf16(scale_bf16 * q[q_base + index]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Scores: um thread por token visível, dot sequencial nas 256 dims.
    for (uint token = lane; token < visible; token += PREFILL_SIMD) {
        const float score = prefill_sequential_dot(
            kcache, token * kv_stride + kv_offset, q_shared);
        scores[token] = prefill_round_bf16(score);
    }
    // A máscara causal é equivalente a `finfo(bf16).min`: os tokens além de
    // `visible` não entram no máximo, no exponencial nem no normalizador.
    // Não calculamos exp(BF16_MIN - max): oArgument Reduction preciso do
    // Metal pode ser patológico nesse extremo.
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_max = PREFILL_BF16_MIN;
    for (uint token = lane; token < visible; token += PREFILL_SIMD) {
        local_max = max(local_max, scores[token]);
    }
    const float maximum = simd_max(local_max);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint token = lane; token < visible; token += PREFILL_SIMD) {
        scores[token] = metal::precise::exp(scores[token] - maximum);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Soma com a estrutura do block_softmax do MLX: quatro valores por
    // thread lógico, butterfly xor por simdgroup e butterfly entre grupos.
    const uint threads = (kv_len + 3u) / 4u;
    const uint groups = (threads + PREFILL_SIMD - 1u) / PREFILL_SIMD;
    float group_sum = 0.0f;
    for (uint group_index = 0u; group_index < groups; ++group_index) {
        const uint thread_index = group_index * PREFILL_SIMD + lane;
        float partial = 0.0f;
        for (uint item = 0u; item < 4u; ++item) {
            const uint index = thread_index * 4u + item;
            if (index < visible) partial += scores[index];
        }
        const float reduced = prefill_xor_butterfly(partial);
        if (lane == group_index) group_sum = reduced;
    }
    const float normalizer = prefill_xor_butterfly(group_sum);
    const float reciprocal = 1.0f / normalizer;

    float accumulator[PREFILL_DIMS_PER_LANE];
    #pragma unroll
    for (uint index = 0u; index < PREFILL_DIMS_PER_LANE; ++index) accumulator[index] = 0.0f;

    // A cauda de K é acumulada primeiro; depois o bloco alinhado.
    const uint aligned = kv_len - kv_len % 16u;
    const uint tail_end = min(kv_len, visible);
    for (uint token = aligned; token < tail_end; ++token) {
        const float probability = prefill_round_bf16(scores[token] * reciprocal);
        float value[PREFILL_DIMS_PER_LANE];
        prefill_load8(vcache, token * kv_stride + kv_offset + dim0, value);
        #pragma unroll
        for (uint index = 0u; index < PREFILL_DIMS_PER_LANE; ++index) {
            accumulator[index] += probability * value[index];
        }
    }
    const uint head_end = min(aligned, visible);
    for (uint token = 0u; token < head_end; ++token) {
        const float probability = prefill_round_bf16(scores[token] * reciprocal);
        float value[PREFILL_DIMS_PER_LANE];
        prefill_load8(vcache, token * kv_stride + kv_offset + dim0, value);
        #pragma unroll
        for (uint index = 0u; index < PREFILL_DIMS_PER_LANE; ++index) {
            accumulator[index] += probability * value[index];
        }
    }
    #pragma unroll
    for (uint index = 0u; index < PREFILL_DIMS_PER_LANE; ++index) {
        out[q_base + dim0 + index] = prefill_round_bf16(accumulator[index]);
    }
}
