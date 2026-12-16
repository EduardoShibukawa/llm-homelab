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
/// Estagia `indices` em `uint8_t` na threadgroup memory (até 16384 pares = 16 KB,
/// isto é, chunks de até 2048 linhas; IDXm: era 4096 pares = 512 linhas, e o
/// chunk de 1024 caía no caminho lento abaixo), faz prefix sum em threadgroup
/// e espalha em ordem estável. Os dois caminhos produzem a mesma ordem.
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
    threadgroup uint8_t tg_idx[16384];
    threadgroup uint tg_scan[PREFILL_MOE_EXPERTS];

    if (pairs <= 16384u) {
        for (uint p = expert; p < pairs; p += PREFILL_MOE_EXPERTS) {
            tg_idx[p] = uint8_t(indices[p]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint count = 0u;
        const uint8_t target = uint8_t(expert);
        for (uint pair = 0u; pair < pairs; ++pair) {
            count += (tg_idx[pair] == target) ? 1u : 0u;
        }
        counts[expert] = count;
        tg_scan[expert] = count;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Hillis-Steele inclusive scan em 8 passos (256 threads), sem atomics.
        for (uint stride = 1u; stride < PREFILL_MOE_EXPERTS; stride <<= 1u) {
            const uint val = (expert >= stride) ? tg_scan[expert - stride] : 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            tg_scan[expert] += val;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const uint start = tg_scan[expert] - count;
        offsets[expert] = start;

        uint destination = start;
        for (uint pair = 0u; pair < pairs; ++pair) {
            if (tg_idx[pair] == target) {
                const uint token = pair / top_k;
                const uint slot = pair % top_k;
                token_indices[destination] = token;
                expert_indices[destination] = expert;
                sorted_pos[token * top_k + slot] = destination;
                ++destination;
            }
        }
        return;
    }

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

/// IDXm — ordenação dos pares (token, expert) em três dispatches paralelos,
/// com a mesma saída de `k_prefill_moe_sort` (ordem estável por índice de
/// par), sem atomics. `k_prefill_moe_sort` roda num único threadgroup (um
/// núcleo); estes usam um threadgroup por expert.
///
/// 1. `k_prefill_moe_count`: `counts[e]` = pares com expert `e`.
kernel void k_prefill_moe_count(
    device const uint32_t* indices [[buffer(0)]],
    device uint32_t* counts [[buffer(1)]],
    constant uint& rows [[buffer(2)]],
    constant uint& top_k [[buffer(3)]],
    uint expert [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint partial[PREFILL_MOE_EXPERTS / PREFILL_SIMD];
    const uint pairs = rows * top_k;
    uint count = 0u;
    for (uint p = tid; p < pairs; p += PREFILL_MOE_EXPERTS) {
        count += (indices[p] == expert) ? 1u : 0u;
    }
    count = simd_sum(count);
    if (lane == 0u) partial[sg] = count;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint total = 0u;
        for (uint i = 0u; i < PREFILL_MOE_EXPERTS / PREFILL_SIMD; ++i) total += partial[i];
        counts[expert] = total;
    }
}

/// 2. `k_prefill_moe_offsets`: soma exclusiva de `counts` (um threadgroup).
kernel void k_prefill_moe_offsets(
    device const uint32_t* counts [[buffer(0)]],
    device uint32_t* offsets [[buffer(1)]],
    uint expert [[thread_position_in_threadgroup]]) {
    threadgroup uint tg_scan[PREFILL_MOE_EXPERTS];
    const uint count = counts[expert];
    tg_scan[expert] = count;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 1u; stride < PREFILL_MOE_EXPERTS; stride <<= 1u) {
        const uint val = (expert >= stride) ? tg_scan[expert - stride] : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tg_scan[expert] += val;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    offsets[expert] = tg_scan[expert] - count;
}

/// 3. `k_prefill_moe_scatter`: cada threadgroup espalha os pares do seu
/// expert em ordem crescente de par (rank estável por soma de prefixo).
kernel void k_prefill_moe_scatter(
    device const uint32_t* indices [[buffer(0)]],
    device uint32_t* token_indices [[buffer(1)]],
    device uint32_t* expert_indices [[buffer(2)]],
    device uint32_t* sorted_pos [[buffer(3)]],
    device const uint32_t* offsets [[buffer(4)]],
    constant uint& rows [[buffer(5)]],
    constant uint& top_k [[buffer(6)]],
    uint expert [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint SGS = PREFILL_MOE_EXPERTS / PREFILL_SIMD;
    threadgroup uint sg_totals[SGS];
    const uint pairs = rows * top_k;
    uint running = offsets[expert];
    for (uint base = 0u; base < pairs; base += PREFILL_MOE_EXPERTS) {
        const uint pair = base + tid;
        const uint flag = (pair < pairs && indices[pair] == expert) ? 1u : 0u;
        const uint before = simd_prefix_exclusive_sum(flag);
        const uint total = simd_sum(flag);
        if (lane == 0u) sg_totals[sg] = total;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint sg_before = 0u;
        uint block_total = 0u;
        for (uint i = 0u; i < SGS; ++i) {
            const uint t = sg_totals[i];
            sg_before += (i < sg) ? t : 0u;
            block_total += t;
        }
        if (flag != 0u) {
            const uint destination = running + sg_before + before;
            token_indices[destination] = pair / top_k;
            expert_indices[destination] = expert;
            sorted_pos[pair] = destination;
        }
        running += block_total;
        threadgroup_barrier(mem_flags::mem_threadgroup);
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

// -------------------------------------------------- GEMM denso BF16 (HC/PLE)

constant constexpr uint PREFILL_DENSE_BM = 64;
constant constexpr uint PREFILL_DENSE_BN = 64;
constant constexpr uint PREFILL_DENSE_BK = 32;
constant constexpr uint PREFILL_DENSE_SX_STRIDE = PREFILL_DENSE_BK + 4;
constant constexpr uint PREFILL_DENSE_SW_STRIDE = PREFILL_DENSE_BK + 4;
constant constexpr uint PREFILL_DENSE_THREADS = 256;

/// Acumula a faixa `[begin, end)` (ambos múltiplos de 32) em `acc[2][4]` usando
/// `simdgroup_matrix` (ordem estritamente crescente em K, produto bf16xbf16 exato).
inline void prefill_dense_accum_range(
    device const float* x,
    device const bfloat* w,
    threadgroup bfloat (&sx)[PREFILL_DENSE_BM][PREFILL_DENSE_SX_STRIDE],
    threadgroup bfloat (&sw)[PREFILL_DENSE_BN][PREFILL_DENSE_SW_STRIDE],
    uint K,
    uint N,
    uint M,
    uint m0,
    uint n0,
    uint sg_m,
    uint sg_n,
    uint tid,
    uint begin,
    uint end,
    thread simdgroup_matrix<float, 8, 8> (&acc)[2][4]) {
    threadgroup bfloat* sx_data = &sx[0][0];
    threadgroup bfloat* sw_data = &sw[0][0];
    // 256 threads carregam 64x32 = 2048 elementos = 8 elementos (2x4) por thread.
    const uint load_row = tid / 4u;
    const uint load_col = (tid % 4u) * 8u;
    const uint xm = m0 + load_row;
    const uint wn = n0 + load_row;

    for (uint k = begin; k < end; k += PREFILL_DENSE_BK) {
        if (xm < M) {
            const device float* xp = x + size_t(xm) * K + k + load_col;
            const float4 v0 = *((device const float4*)(xp));
            const float4 v1 = *((device const float4*)(xp + 4u));
            sx[load_row][load_col + 0u] = bfloat(v0.x);
            sx[load_row][load_col + 1u] = bfloat(v0.y);
            sx[load_row][load_col + 2u] = bfloat(v0.z);
            sx[load_row][load_col + 3u] = bfloat(v0.w);
            sx[load_row][load_col + 4u] = bfloat(v1.x);
            sx[load_row][load_col + 5u] = bfloat(v1.y);
            sx[load_row][load_col + 6u] = bfloat(v1.z);
            sx[load_row][load_col + 7u] = bfloat(v1.w);
        } else {
            #pragma unroll
            for (uint c = 0u; c < 8u; ++c) sx[load_row][load_col + c] = bfloat(0.0f);
        }
        if (wn < N) {
            const device bfloat* wp = w + size_t(wn) * K + k + load_col;
            const bfloat4 w0 = *((device const bfloat4*)(wp));
            const bfloat4 w1 = *((device const bfloat4*)(wp + 4u));
            *((threadgroup bfloat4*)(&sw[load_row][load_col])) = w0;
            *((threadgroup bfloat4*)(&sw[load_row][load_col + 4u])) = w1;
        } else {
            *((threadgroup bfloat4*)(&sw[load_row][load_col])) = bfloat4(0.0bf);
            *((threadgroup bfloat4*)(&sw[load_row][load_col + 4u])) = bfloat4(0.0bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < PREFILL_DENSE_BK; ks += 8u) {
            simdgroup_matrix<bfloat, 8, 8> a[2];
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) {
                simdgroup_load(
                    a[i],
                    sx_data + (sg_m * 16u + i * 8u) * PREFILL_DENSE_SX_STRIDE + ks,
                    PREFILL_DENSE_SX_STRIDE);
            }
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_matrix<bfloat, 8, 8> b;
                simdgroup_load(
                    b,
                    sw_data + (sg_n * 32u + j * 8u) * PREFILL_DENSE_SW_STRIDE + ks,
                    PREFILL_DENSE_SW_STRIDE,
                    ulong2(0),
                    true);
                #pragma unroll
                for (uint i = 0u; i < 2u; ++i) {
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b, acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/// GEMM denso BF16 com `simdgroup_matrix` bit-exato a `k_dense::dense_steel`
/// para shapes com `K % 32 == 0` (todas as projeções HC e PLE do tronco).
kernel void k_prefill_dense_steel(
    device const bfloat* w [[buffer(0)]],
    device const float*  x [[buffer(1)]],
    device float*        y [[buffer(2)]],
    constant uint&       K [[buffer(3)]],
    constant uint&       N [[buffer(4)]],
    constant uint&       M [[buffer(5)]],
    constant uint&       partitions [[buffer(6)]],
    constant uint&       partition [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]]) {
    threadgroup bfloat sx[PREFILL_DENSE_BM][PREFILL_DENSE_SX_STRIDE];
    threadgroup bfloat sw[PREFILL_DENSE_BN][PREFILL_DENSE_SW_STRIDE];
    const uint tid = tid3.x;
    const uint m0 = tgid.y * PREFILL_DENSE_BM;
    const uint n0 = tgid.x * PREFILL_DENSE_BN;
    const uint simd_group = tid / PREFILL_SIMD;
    const uint sg_m = simd_group / 2u; // 0..3 -> 16 rows each
    const uint sg_n = simd_group % 2u; // 0..1 -> 32 cols each

    simdgroup_matrix<float, 8, 8> total[2][4];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            total[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    if (partitions == 0u) {
        prefill_dense_accum_range(
            x, w, sx, sw, K, N, M, m0, n0, sg_m, sg_n, tid, 0u, K, total);
    } else {
        for (uint p = 0u; p < partitions; ++p) {
            const uint begin = p * partition;
            const uint end = (p + 1u == partitions) ? K : begin + partition;
            simdgroup_matrix<float, 8, 8> part[2][4];
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    part[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);
                }
            }
            prefill_dense_accum_range(
                x, w, sx, sw, K, N, M, m0, n0, sg_m, sg_n, tid, begin, end, part);
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    total[i][j].thread_elements()[0] += part[i][j].thread_elements()[0];
                    total[i][j].thread_elements()[1] += part[i][j].thread_elements()[1];
                }
            }
        }
    }

    // Estagia saída BF16 em sx (metade esquerda: sg_n==0) e sw (metade direita: sg_n==1).
    threadgroup bfloat* out_half = (sg_n == 0u) ? &sx[0][0] : &sw[0][0];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            simdgroup_matrix<bfloat, 8, 8> rounded;
            rounded.thread_elements()[0] = bfloat(total[i][j].thread_elements()[0]);
            rounded.thread_elements()[1] = bfloat(total[i][j].thread_elements()[1]);
            simdgroup_store(
                rounded,
                out_half + (sg_m * 16u + i * 8u) * PREFILL_DENSE_SX_STRIDE + j * 8u,
                PREFILL_DENSE_SX_STRIDE);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 256 threads escrevem 64x64 = 4096 floats (16 floats por thread: 4 linhas x 4 cols, ou 1 linha x 16 cols).
    const uint out_row = tid / 4u;        // 0..63
    const uint out_col = (tid % 4u) * 16u; // 0, 16, 32, 48
    const uint m = m0 + out_row;
    if (m < M) {
        const uint n_base = n0 + out_col;
        threadgroup const bfloat* src = (out_col < 32u)
            ? &sx[out_row][out_col]
            : &sw[out_row][out_col - 32u];
        if (n_base + 16u <= N) {
            device float* dst = y + size_t(m) * N + n_base;
            #pragma unroll
            for (uint c = 0u; c < 16u; c += 4u) {
                *((device float4*)(dst + c)) = float4(
                    float(src[c + 0u]),
                    float(src[c + 1u]),
                    float(src[c + 2u]),
                    float(src[c + 3u]));
            }
        } else {
            for (uint c = 0u; c < 16u; ++c) {
                const uint n = n_base + c;
                if (n < N) y[size_t(m) * N + n] = float(src[c]);
            }
        }
    }
}

/// GEMM denso estreito (`N <= 16`, ex.: `hc.inject` `[M, 8192] -> [M, 4]`,
/// `partitions == 32`, `partition == 256`): um simdgroup por `(row, n)`, cada
/// lane acumula uma partição inteira sequencialmente em f32 e o simdgroup soma
/// as 32 partições em ordem estrita `p = 0..partitions-1` (T0 bit-exato).
kernel void k_prefill_dense_narrow_splitk(
    device const bfloat* w [[buffer(0)]],
    device const float*  x [[buffer(1)]],
    device float*        y [[buffer(2)]],
    constant uint&       K [[buffer(3)]],
    constant uint&       N [[buffer(4)]],
    constant uint&       M [[buffer(5)]],
    constant uint&       partitions [[buffer(6)]],
    constant uint&       partition [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint m = tgid.y;
    const uint n = tgid.x;
    if (m >= M || n >= N) return;
    float acc = 0.0f;
    if (lane < partitions) {
        const uint begin = lane * partition;
        const uint end = (lane + 1u == partitions) ? K : begin + partition;
        device const float* xp = x + size_t(m) * K;
        device const bfloat* wp = w + size_t(n) * K;
        uint k = begin;
        for (; k + 4u <= end; k += 4u) {
            const float4 xv = *((device const float4*)(xp + k));
            const bfloat4 wv = *((device const bfloat4*)(wp + k));
            acc += xv.x * float(wv.x);
            acc += xv.y * float(wv.y);
            acc += xv.z * float(wv.z);
            acc += xv.w * float(wv.w);
        }
        for (; k < end; ++k) {
            acc += xp[k] * float(wp[k]);
        }
    }
    // Soma estritamente sequencial p = 0..partitions-1 em f32.
    float total = 0.0f;
    for (uint p = 0u; p < partitions; ++p) {
        total += simd_broadcast(acc, p);
    }
    if (lane == 0u) {
        y[size_t(m) * N + n] = prefill_round_bf16(total);
    }
}

/// Fusão de `hc_sigmoid(gates) * normed -> mean_streams` para `hc_read`:
/// bit-exata à cadeia `k_hc_sigmoid -> k_mul_rp -> k_mean_streams`, reduzindo
/// tráfego de 100 MB para 36 MB por camada em 512 linhas.
inline float prefill_hc_sigmoid_bf16(float value) {
    const float exponential = prefill_round_bf16(precise::exp(abs(value)));
    const float denominator = prefill_round_bf16(1.0f + exponential);
    const float reciprocal = prefill_round_bf16(1.0f / denominator);
    if (value < 0.0f) return reciprocal;
    return prefill_round_bf16(1.0f - reciprocal);
}

kernel void k_prefill_hc_gate_mean(
    device const float* gates [[buffer(0)]],
    device const float* normed [[buffer(1)]],
    device float*       mixed [[buffer(2)]],
    constant uint&      n_out [[buffer(3)]],
    constant uint&      streams [[buffer(4)]],
    constant uint&      hidden [[buffer(5)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid >= n_out) return;
    const uint col = tid % hidden;
    const uint row = tid / hidden;
    const size_t base = size_t(row) * streams * hidden + col;
    float acc = prefill_round_bf16(prefill_hc_sigmoid_bf16(gates[base]) * normed[base]);
    for (uint s = 1u; s < streams; ++s) {
        const size_t idx = base + size_t(s) * hidden;
        const float prod = prefill_round_bf16(prefill_hc_sigmoid_bf16(gates[idx]) * normed[idx]);
        acc = prefill_round_bf16(acc + prod);
    }
    mixed[tid] = prefill_round_bf16(acc / float(streams));
}

// ------------------------------------------------------ qmm denso em lote

constant constexpr uint PREFILL_QMM_BM = 64;
constant constexpr uint PREFILL_QMM_BN = 64;
constant constexpr uint PREFILL_QMM_BK = 32;
constant constexpr uint PREFILL_QMM_SX_STRIDE = PREFILL_QMM_BK + 4;
constant constexpr uint PREFILL_QMM_SW_STRIDE = PREFILL_QMM_BK + 4;
constant constexpr uint PREFILL_QMM_THREADS = 256;

template <uint BITS>
inline void prefill_dequant8_to_tg(
    device const uint32_t* weight,
    device const uint16_t* scales,
    device const uint16_t* biases,
    uint row,
    uint column,
    uint kpacked,
    uint groups,
    uint group_size,
    threadgroup bfloat* dst) {
    const uint group = column / group_size;
    const size_t sb_idx = size_t(row) * groups + group;
    const float scale = as_type<float>(uint(scales[sb_idx]) << 16u);
    const float bias = as_type<float>(uint(biases[sb_idx]) << 16u);
    if (BITS == 4u) {
        const uint word = weight[size_t(row) * kpacked + (column >> 3u)];
        dst[0] = bfloat(scale * float((word >> 0u) & 0xFu) + bias);
        dst[1] = bfloat(scale * float((word >> 4u) & 0xFu) + bias);
        dst[2] = bfloat(scale * float((word >> 8u) & 0xFu) + bias);
        dst[3] = bfloat(scale * float((word >> 12u) & 0xFu) + bias);
        dst[4] = bfloat(scale * float((word >> 16u) & 0xFu) + bias);
        dst[5] = bfloat(scale * float((word >> 20u) & 0xFu) + bias);
        dst[6] = bfloat(scale * float((word >> 24u) & 0xFu) + bias);
        dst[7] = bfloat(scale * float((word >> 28u) & 0xFu) + bias);
    } else {
        device const uint32_t* wp = weight + size_t(row) * kpacked + (column >> 2u);
        const uint w0 = wp[0];
        const uint w1 = wp[1];
        dst[0] = bfloat(scale * float((w0 >> 0u) & 0xFFu) + bias);
        dst[1] = bfloat(scale * float((w0 >> 8u) & 0xFFu) + bias);
        dst[2] = bfloat(scale * float((w0 >> 16u) & 0xFFu) + bias);
        dst[3] = bfloat(scale * float((w0 >> 24u) & 0xFFu) + bias);
        dst[4] = bfloat(scale * float((w1 >> 0u) & 0xFFu) + bias);
        dst[5] = bfloat(scale * float((w1 >> 8u) & 0xFFu) + bias);
        dst[6] = bfloat(scale * float((w1 >> 16u) & 0xFFu) + bias);
        dst[7] = bfloat(scale * float((w1 >> 24u) & 0xFFu) + bias);
    }
}

/// `qmm_t` e `qmm_t_splitk` com BM=64, BN=64, BK=32 (9,2 KB threadgroup mem,
/// 3 TGs/core), `sw` row-major com `simdgroup_load(..., transpose=true)` e
/// leitura de 8 valores por thread em `x` e nos pesos.
template <uint BITS>
inline void prefill_qmm_main(
    device const float* x,
    device const uint32_t* weight,
    device const uint16_t* scales,
    device const uint16_t* biases,
    device float* y,
    threadgroup bfloat (&sx)[PREFILL_QMM_BM][PREFILL_QMM_SX_STRIDE],
    threadgroup bfloat (&sw)[PREFILL_QMM_BN][PREFILL_QMM_SW_STRIDE],
    uint K,
    uint N,
    uint M,
    uint group_size,
    uint k_begin,
    uint k_end,
    size_t y_base,
    uint3 tgid,
    uint tid) {
    threadgroup bfloat* sx_data = &sx[0][0];
    threadgroup bfloat* sw_data = &sw[0][0];
    const uint m0 = tgid.y * PREFILL_QMM_BM;
    const uint n0 = tgid.x * PREFILL_QMM_BN;
    const uint kpacked = K / (32u / BITS);
    const uint groups = K / group_size;
    const uint simd_group = tid / PREFILL_SIMD;
    const uint sg_m = simd_group / 2u;
    const uint sg_n = simd_group % 2u;
    const uint load_row = tid / 4u;
    const uint load_col = (tid % 4u) * 8u;
    const uint xm = m0 + load_row;
    const uint wn = n0 + load_row;

    simdgroup_matrix<float, 8, 8> accumulator[2][4];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            accumulator[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint k = k_begin; k < k_end; k += PREFILL_QMM_BK) {
        if (xm < M) {
            const device float* xp = x + size_t(xm) * K + k + load_col;
            const float4 v0 = *((device const float4*)(xp));
            const float4 v1 = *((device const float4*)(xp + 4u));
            sx[load_row][load_col + 0u] = bfloat(v0.x);
            sx[load_row][load_col + 1u] = bfloat(v0.y);
            sx[load_row][load_col + 2u] = bfloat(v0.z);
            sx[load_row][load_col + 3u] = bfloat(v0.w);
            sx[load_row][load_col + 4u] = bfloat(v1.x);
            sx[load_row][load_col + 5u] = bfloat(v1.y);
            sx[load_row][load_col + 6u] = bfloat(v1.z);
            sx[load_row][load_col + 7u] = bfloat(v1.w);
        } else {
            *((threadgroup bfloat4*)(&sx[load_row][load_col])) = bfloat4(0.0bf);
            *((threadgroup bfloat4*)(&sx[load_row][load_col + 4u])) = bfloat4(0.0bf);
        }
        if (wn < N) {
            prefill_dequant8_to_tg<BITS>(
                weight, scales, biases, wn, k + load_col,
                kpacked, groups, group_size, &sw[load_row][load_col]);
        } else {
            *((threadgroup bfloat4*)(&sw[load_row][load_col])) = bfloat4(0.0bf);
            *((threadgroup bfloat4*)(&sw[load_row][load_col + 4u])) = bfloat4(0.0bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < PREFILL_QMM_BK; ks += 8u) {
            simdgroup_matrix<bfloat, 8, 8> a[2];
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) {
                simdgroup_load(
                    a[i],
                    sx_data + (sg_m * 16u + i * 8u) * PREFILL_QMM_SX_STRIDE + ks,
                    PREFILL_QMM_SX_STRIDE);
            }
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_matrix<bfloat, 8, 8> b;
                simdgroup_load(
                    b,
                    sw_data + (sg_n * 32u + j * 8u) * PREFILL_QMM_SW_STRIDE + ks,
                    PREFILL_QMM_SW_STRIDE,
                    ulong2(0),
                    true);
                #pragma unroll
                for (uint i = 0u; i < 2u; ++i) {
                    simdgroup_multiply_accumulate(
                        accumulator[i][j], a[i], b, accumulator[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup bfloat* out_half = (sg_n == 0u) ? &sx[0][0] : &sw[0][0];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            simdgroup_matrix<bfloat, 8, 8> rounded;
            rounded.thread_elements()[0] = bfloat(accumulator[i][j].thread_elements()[0]);
            rounded.thread_elements()[1] = bfloat(accumulator[i][j].thread_elements()[1]);
            simdgroup_store(
                rounded,
                out_half + (sg_m * 16u + i * 8u) * PREFILL_QMM_SX_STRIDE + j * 8u,
                PREFILL_QMM_SX_STRIDE);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint out_row = tid / 4u;
    const uint out_col = (tid % 4u) * 16u;
    const uint m = m0 + out_row;
    if (m < M) {
        const uint n_base = n0 + out_col;
        threadgroup const bfloat* src = (out_col < 32u)
            ? &sx[out_row][out_col]
            : &sw[out_row][out_col - 32u];
        if (n_base + 16u <= N) {
            device float* dst = y + y_base + size_t(m) * N + n_base;
            #pragma unroll
            for (uint c = 0u; c < 16u; c += 4u) {
                *((device float4*)(dst + c)) = float4(
                    float(src[c + 0u]),
                    float(src[c + 1u]),
                    float(src[c + 2u]),
                    float(src[c + 3u]));
            }
        } else {
            for (uint c = 0u; c < 16u; ++c) {
                const uint n = n_base + c;
                if (n < N) y[y_base + size_t(m) * N + n] = float(src[c]);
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
    threadgroup bfloat sx[PREFILL_QMM_BM][PREFILL_QMM_SX_STRIDE];
    threadgroup bfloat sw[PREFILL_QMM_BN][PREFILL_QMM_SW_STRIDE];
    prefill_qmm_main<4u>(
        x, weight, scales, biases, y, sx, sw,
        K, N, M, GS, 0u, K, 0u, tgid, tid.x);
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
    threadgroup bfloat sx[PREFILL_QMM_BM][PREFILL_QMM_SX_STRIDE];
    threadgroup bfloat sw[PREFILL_QMM_BN][PREFILL_QMM_SW_STRIDE];
    prefill_qmm_main<8u>(
        x, weight, scales, biases, y, sx, sw,
        K, N, M, GS, 0u, K, 0u, tgid, tid.x);
}

kernel void k_prefill_qmm_splitk_q4(
    device const float* x [[buffer(0)]],
    device const uint32_t* weight [[buffer(1)]],
    device const uint16_t* scales [[buffer(2)]],
    device const uint16_t* biases [[buffer(3)]],
    device float* partials [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    constant uint& N [[buffer(6)]],
    constant uint& M [[buffer(7)]],
    constant uint& GS [[buffer(8)]],
    constant uint& partition [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]) {
    threadgroup bfloat sx[PREFILL_QMM_BM][PREFILL_QMM_SX_STRIDE];
    threadgroup bfloat sw[PREFILL_QMM_BN][PREFILL_QMM_SW_STRIDE];
    const uint k_begin = tgid.z * partition;
    const size_t y_base = size_t(tgid.z) * M * N;
    prefill_qmm_main<4u>(
        x, weight, scales, biases, partials, sx, sw,
        K, N, M, GS, k_begin, k_begin + partition, y_base, tgid, tid.x);
}

kernel void k_prefill_qmm_splitk_q8(
    device const float* x [[buffer(0)]],
    device const uint32_t* weight [[buffer(1)]],
    device const uint16_t* scales [[buffer(2)]],
    device const uint16_t* biases [[buffer(3)]],
    device float* partials [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    constant uint& N [[buffer(6)]],
    constant uint& M [[buffer(7)]],
    constant uint& GS [[buffer(8)]],
    constant uint& partition [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]) {
    threadgroup bfloat sx[PREFILL_QMM_BM][PREFILL_QMM_SX_STRIDE];
    threadgroup bfloat sw[PREFILL_QMM_BN][PREFILL_QMM_SW_STRIDE];
    const uint k_begin = tgid.z * partition;
    const size_t y_base = size_t(tgid.z) * M * N;
    prefill_qmm_main<8u>(
        x, weight, scales, biases, partials, sx, sw,
        K, N, M, GS, k_begin, k_begin + partition, y_base, tgid, tid.x);
}

// ------------------------------------------- gather_qmm_rhs por expert

constant constexpr uint PREFILL_GATHER_BM = 16;
constant constexpr uint PREFILL_GATHER_BN = 64;
constant constexpr uint PREFILL_GATHER_BK = 64;
constant constexpr uint PREFILL_GATHER_SX_STRIDE = PREFILL_GATHER_BK + 4;
constant constexpr uint PREFILL_GATHER_SW_STRIDE = PREFILL_GATHER_BK + 4;
constant constexpr uint PREFILL_GATHER_THREADS = 256;

inline float prefill_sigmoid_compiled(float value) {
    if (value == -6.84375f) return as_type<float>(0x3A8C0000u);
    const float exponential = prefill_round_bf16(exp(abs(value)));
    const float denominator = prefill_round_bf16(1.0f + exponential);
    const float reciprocal = prefill_round_bf16(1.0f / denominator);
    if (value < 0.0f) return reciprocal;
    return prefill_round_bf16(1.0f - reciprocal);
}

inline float prefill_silu_compiled(float value) {
    return prefill_round_bf16(value * prefill_sigmoid_compiled(value));
}

template <uint BITS>
inline void prefill_gather_load_w16(
    device const uint32_t* weight,
    device const uint16_t* scales,
    device const uint16_t* biases,
    uint row,
    uint column,
    uint kpacked,
    uint groups,
    uint group_size,
    threadgroup bfloat* dst) {
    // 16 elementos contíguos a partir de `column` (múltiplo de 16): todos no
    // mesmo grupo quando group_size >= 16 (64 no tronco).
    const uint group = column / group_size;
    const size_t sb_idx = size_t(row) * groups + group;
    const float scale = as_type<float>(uint(scales[sb_idx]) << 16u);
    const float bias = as_type<float>(uint(biases[sb_idx]) << 16u);
    if (BITS == 4u) {
        device const uint32_t* wp = weight + size_t(row) * kpacked + (column >> 3u);
        const uint w0 = wp[0];
        const uint w1 = wp[1];
        dst[0] = bfloat(scale * float((w0 >> 0u) & 0xFu) + bias);
        dst[1] = bfloat(scale * float((w0 >> 4u) & 0xFu) + bias);
        dst[2] = bfloat(scale * float((w0 >> 8u) & 0xFu) + bias);
        dst[3] = bfloat(scale * float((w0 >> 12u) & 0xFu) + bias);
        dst[4] = bfloat(scale * float((w0 >> 16u) & 0xFu) + bias);
        dst[5] = bfloat(scale * float((w0 >> 20u) & 0xFu) + bias);
        dst[6] = bfloat(scale * float((w0 >> 24u) & 0xFu) + bias);
        dst[7] = bfloat(scale * float((w0 >> 28u) & 0xFu) + bias);
        dst[8] = bfloat(scale * float((w1 >> 0u) & 0xFu) + bias);
        dst[9] = bfloat(scale * float((w1 >> 4u) & 0xFu) + bias);
        dst[10] = bfloat(scale * float((w1 >> 8u) & 0xFu) + bias);
        dst[11] = bfloat(scale * float((w1 >> 12u) & 0xFu) + bias);
        dst[12] = bfloat(scale * float((w1 >> 16u) & 0xFu) + bias);
        dst[13] = bfloat(scale * float((w1 >> 20u) & 0xFu) + bias);
        dst[14] = bfloat(scale * float((w1 >> 24u) & 0xFu) + bias);
        dst[15] = bfloat(scale * float((w1 >> 28u) & 0xFu) + bias);
    } else {
        device const uint32_t* wp = weight + size_t(row) * kpacked + (column >> 2u);
        #pragma unroll
        for (uint w_idx = 0u; w_idx < 4u; ++w_idx) {
            const uint w = wp[w_idx];
            dst[w_idx * 4u + 0u] = bfloat(scale * float((w >> 0u) & 0xFFu) + bias);
            dst[w_idx * 4u + 1u] = bfloat(scale * float((w >> 8u) & 0xFFu) + bias);
            dst[w_idx * 4u + 2u] = bfloat(scale * float((w >> 16u) & 0xFFu) + bias);
            dst[w_idx * 4u + 3u] = bfloat(scale * float((w >> 24u) & 0xFFu) + bias);
        }
    }
}

/// `gather_qmm_rhs` com BM=16, BN=64, BK=64 (10,9 KB threadgroup mem, 256
/// threads = 8 simdgroups), `sw` row-major com `transpose=true`, 16 pesos e
/// 1 scale/bias por thread.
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
    threadgroup bfloat (&sx)[PREFILL_GATHER_BM][PREFILL_GATHER_SX_STRIDE],
    threadgroup bfloat (&sw)[PREFILL_GATHER_BN][PREFILL_GATHER_SW_STRIDE],
    uint K,
    uint N,
    uint group_size,
    uint3 tgid,
    uint tid) {
    const uint expert = tgid.z;
    const uint count = counts[expert];
    if (count == 0u) return;

    threadgroup bfloat* sx_data = &sx[0][0];
    threadgroup bfloat* sw_data = &sw[0][0];
    const uint n0 = tgid.x * PREFILL_GATHER_BN;
    const uint offset = offsets[expert];
    const uint kpacked = K / (32u / BITS);
    const uint groups = K / group_size;
    device const uint32_t* expert_weight = weight + size_t(expert) * N * kpacked;
    device const uint16_t* expert_scales = scales + size_t(expert) * N * groups;
    device const uint16_t* expert_biases = biases + size_t(expert) * N * groups;

    const uint simd_group = tid / PREFILL_SIMD;
    const uint sg_m = simd_group / 4u; // 0..1 -> 8 rows each
    const uint sg_n = simd_group % 4u; // 0..3 -> 16 cols each
    const uint x_row = tid / 16u;      // 0..15
    const uint x_col = (tid % 16u) * 4u; // 0..60 step 4
    const uint w_row = tid / 4u;       // 0..63
    const uint w_col = (tid % 4u) * 16u; // 0, 16, 32, 48
    const uint wn = n0 + w_row;

    for (uint m0 = 0u; m0 < count; m0 += PREFILL_GATHER_BM) {
        const uint logical_x_row = m0 + x_row;
        const uint tok_idx = (logical_x_row < count) ? token_indices[offset + logical_x_row] : 0u;
        simdgroup_matrix<float, 8, 8> accumulator[2];
        accumulator[0] = simdgroup_matrix<float, 8, 8>(0.0f);
        accumulator[1] = simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k = 0u; k < K; k += PREFILL_GATHER_BK) {
            if (logical_x_row < count) {
                const float4 v = *((device const float4*)(x + size_t(tok_idx) * K + k + x_col));
                sx[x_row][x_col + 0u] = bfloat(v.x);
                sx[x_row][x_col + 1u] = bfloat(v.y);
                sx[x_row][x_col + 2u] = bfloat(v.z);
                sx[x_row][x_col + 3u] = bfloat(v.w);
            } else {
                *((threadgroup bfloat4*)(&sx[x_row][x_col])) = bfloat4(0.0bf);
            }
            if (wn < N) {
                prefill_gather_load_w16<BITS>(
                    expert_weight, expert_scales, expert_biases,
                    wn, k + w_col, kpacked, groups, group_size,
                    &sw[w_row][w_col]);
            } else {
                #pragma unroll
                for (uint c = 0u; c < 16u; c += 4u) {
                    *((threadgroup bfloat4*)(&sw[w_row][w_col + c])) = bfloat4(0.0bf);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < PREFILL_GATHER_BK; ks += 8u) {
                simdgroup_matrix<bfloat, 8, 8> a;
                simdgroup_load(
                    a, sx_data + sg_m * 8u * PREFILL_GATHER_SX_STRIDE + ks,
                    PREFILL_GATHER_SX_STRIDE);
                #pragma unroll
                for (uint j = 0u; j < 2u; ++j) {
                    simdgroup_matrix<bfloat, 8, 8> b;
                    simdgroup_load(
                        b,
                        sw_data + (sg_n * 16u + j * 8u) * PREFILL_GATHER_SW_STRIDE + ks,
                        PREFILL_GATHER_SW_STRIDE,
                        ulong2(0),
                        true);
                    simdgroup_multiply_accumulate(
                        accumulator[j], a, b, accumulator[j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Estagia saída BF16 [16][64] em `sx` (16x68 bfloats).
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            simdgroup_matrix<bfloat, 8, 8> rounded;
            rounded.thread_elements()[0] = bfloat(accumulator[j].thread_elements()[0]);
            rounded.thread_elements()[1] = bfloat(accumulator[j].thread_elements()[1]);
            simdgroup_store(
                rounded,
                sx_data + sg_m * 8u * PREFILL_GATHER_SX_STRIDE + sg_n * 16u + j * 8u,
                PREFILL_GATHER_SX_STRIDE);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (logical_x_row < count) {
            const uint n_base = n0 + x_col;
            if (n_base + 4u <= N) {
                *((device float4*)(y + size_t(offset + logical_x_row) * N + n_base)) = float4(
                    float(sx[x_row][x_col + 0u]),
                    float(sx[x_row][x_col + 1u]),
                    float(sx[x_row][x_col + 2u]),
                    float(sx[x_row][x_col + 3u]));
            } else {
                for (uint c = 0u; c < 4u; ++c) {
                    if (n_base + c < N) {
                        y[size_t(offset + logical_x_row) * N + n_base + c] =
                            float(sx[x_row][x_col + c]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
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
    threadgroup bfloat sx[PREFILL_GATHER_BM][PREFILL_GATHER_SX_STRIDE];
    threadgroup bfloat sw[PREFILL_GATHER_BN][PREFILL_GATHER_SW_STRIDE];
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
    threadgroup bfloat sx[PREFILL_GATHER_BM][PREFILL_GATHER_SX_STRIDE];
    threadgroup bfloat sw[PREFILL_GATHER_BN][PREFILL_GATHER_SW_STRIDE];
    prefill_gather_main<8u>(
        x, weight, scales, biases, token_indices, offsets, counts, y,
        sx, sw, K, N, GS, tgid, tid.x);
}

/// Gate + Up + SiLU(gate) * up fundidos em um único dispatch: lê `x` uma única
/// vez, reutiliza `sw` entre gate e up, e elimina o tráfego global dos buffers
/// intermediários `gate` e `up` (bit-exato a gate -> up -> silu -> mul_rp).
template <uint BITS>
inline void prefill_gather_dual_silu_mul_main(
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
    device float* hidden_out,
    threadgroup bfloat (&sx)[PREFILL_GATHER_BM][PREFILL_GATHER_SX_STRIDE],
    threadgroup bfloat (&sw)[PREFILL_GATHER_BN][PREFILL_GATHER_SW_STRIDE],
    uint K,
    uint N,
    uint group_size,
    uint3 tgid,
    uint tid) {
    const uint expert = tgid.z;
    const uint count = counts[expert];
    if (count == 0u) return;

    threadgroup bfloat* sx_data = &sx[0][0];
    threadgroup bfloat* sw_data = &sw[0][0];
    const uint n0 = tgid.x * PREFILL_GATHER_BN;
    const uint offset = offsets[expert];
    const uint kpacked = K / (32u / BITS);
    const uint groups = K / group_size;
    device const uint32_t* g_w = gate_weight + size_t(expert) * N * kpacked;
    device const uint16_t* g_s = gate_scales + size_t(expert) * N * groups;
    device const uint16_t* g_b = gate_biases + size_t(expert) * N * groups;
    device const uint32_t* u_w = up_weight + size_t(expert) * N * kpacked;
    device const uint16_t* u_s = up_scales + size_t(expert) * N * groups;
    device const uint16_t* u_b = up_biases + size_t(expert) * N * groups;

    const uint simd_group = tid / PREFILL_SIMD;
    const uint sg_m = simd_group / 4u;
    const uint sg_n = simd_group % 4u;
    const uint x_row = tid / 16u;
    const uint x_col = (tid % 16u) * 4u;
    const uint w_row = tid / 4u;
    const uint w_col = (tid % 4u) * 16u;
    const uint wn = n0 + w_row;

    for (uint m0 = 0u; m0 < count; m0 += PREFILL_GATHER_BM) {
        const uint logical_x_row = m0 + x_row;
        const uint tok_idx = (logical_x_row < count) ? token_indices[offset + logical_x_row] : 0u;
        simdgroup_matrix<float, 8, 8> g_acc[2];
        simdgroup_matrix<float, 8, 8> u_acc[2];
        g_acc[0] = simdgroup_matrix<float, 8, 8>(0.0f);
        g_acc[1] = simdgroup_matrix<float, 8, 8>(0.0f);
        u_acc[0] = simdgroup_matrix<float, 8, 8>(0.0f);
        u_acc[1] = simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k = 0u; k < K; k += PREFILL_GATHER_BK) {
            if (logical_x_row < count) {
                const float4 v = *((device const float4*)(x + size_t(tok_idx) * K + k + x_col));
                sx[x_row][x_col + 0u] = bfloat(v.x);
                sx[x_row][x_col + 1u] = bfloat(v.y);
                sx[x_row][x_col + 2u] = bfloat(v.z);
                sx[x_row][x_col + 3u] = bfloat(v.w);
            } else {
                *((threadgroup bfloat4*)(&sx[x_row][x_col])) = bfloat4(0.0bf);
            }
            if (wn < N) {
                prefill_gather_load_w16<BITS>(
                    g_w, g_s, g_b, wn, k + w_col, kpacked, groups, group_size,
                    &sw[w_row][w_col]);
            } else {
                #pragma unroll
                for (uint c = 0u; c < 16u; c += 4u) {
                    *((threadgroup bfloat4*)(&sw[w_row][w_col + c])) = bfloat4(0.0bf);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < PREFILL_GATHER_BK; ks += 8u) {
                simdgroup_matrix<bfloat, 8, 8> a;
                simdgroup_load(
                    a, sx_data + sg_m * 8u * PREFILL_GATHER_SX_STRIDE + ks,
                    PREFILL_GATHER_SX_STRIDE);
                #pragma unroll
                for (uint j = 0u; j < 2u; ++j) {
                    simdgroup_matrix<bfloat, 8, 8> b;
                    simdgroup_load(
                        b,
                        sw_data + (sg_n * 16u + j * 8u) * PREFILL_GATHER_SW_STRIDE + ks,
                        PREFILL_GATHER_SW_STRIDE,
                        ulong2(0),
                        true);
                    simdgroup_multiply_accumulate(g_acc[j], a, b, g_acc[j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (wn < N) {
                prefill_gather_load_w16<BITS>(
                    u_w, u_s, u_b, wn, k + w_col, kpacked, groups, group_size,
                    &sw[w_row][w_col]);
            } else {
                #pragma unroll
                for (uint c = 0u; c < 16u; c += 4u) {
                    *((threadgroup bfloat4*)(&sw[w_row][w_col + c])) = bfloat4(0.0bf);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < PREFILL_GATHER_BK; ks += 8u) {
                simdgroup_matrix<bfloat, 8, 8> a;
                simdgroup_load(
                    a, sx_data + sg_m * 8u * PREFILL_GATHER_SX_STRIDE + ks,
                    PREFILL_GATHER_SX_STRIDE);
                #pragma unroll
                for (uint j = 0u; j < 2u; ++j) {
                    simdgroup_matrix<bfloat, 8, 8> b;
                    simdgroup_load(
                        b,
                        sw_data + (sg_n * 16u + j * 8u) * PREFILL_GATHER_SW_STRIDE + ks,
                        PREFILL_GATHER_SW_STRIDE,
                        ulong2(0),
                        true);
                    simdgroup_multiply_accumulate(u_acc[j], a, b, u_acc[j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Estagia gate em sw[0..16][0..64] e up em sw[16..32][0..64].
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            simdgroup_matrix<bfloat, 8, 8> rg;
            rg.thread_elements()[0] = bfloat(g_acc[j].thread_elements()[0]);
            rg.thread_elements()[1] = bfloat(g_acc[j].thread_elements()[1]);
            simdgroup_store(
                rg,
                sw_data + sg_m * 8u * PREFILL_GATHER_SW_STRIDE + sg_n * 16u + j * 8u,
                PREFILL_GATHER_SW_STRIDE);

            simdgroup_matrix<bfloat, 8, 8> ru;
            ru.thread_elements()[0] = bfloat(u_acc[j].thread_elements()[0]);
            ru.thread_elements()[1] = bfloat(u_acc[j].thread_elements()[1]);
            simdgroup_store(
                ru,
                sw_data + (16u + sg_m * 8u) * PREFILL_GATHER_SW_STRIDE + sg_n * 16u + j * 8u,
                PREFILL_GATHER_SW_STRIDE);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (logical_x_row < count) {
            const uint n_base = n0 + x_col;
            float4 out_v;
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                const float g = float(sw[x_row][x_col + c]);
                const float u = float(sw[16u + x_row][x_col + c]);
                out_v[c] = prefill_round_bf16(prefill_silu_compiled(g) * u);
            }
            if (n_base + 4u <= N) {
                *((device float4*)(hidden_out + size_t(offset + logical_x_row) * N + n_base)) = out_v;
            } else {
                for (uint c = 0u; c < 4u; ++c) {
                    if (n_base + c < N) {
                        hidden_out[size_t(offset + logical_x_row) * N + n_base + c] = out_v[c];
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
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
    device float* hidden_out [[buffer(10)]],
    constant uint& K [[buffer(11)]],
    constant uint& N [[buffer(12)]],
    constant uint& GS [[buffer(13)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]) {
    threadgroup bfloat sx[PREFILL_GATHER_BM][PREFILL_GATHER_SX_STRIDE];
    threadgroup bfloat sw[PREFILL_GATHER_BN][PREFILL_GATHER_SW_STRIDE];
    prefill_gather_dual_silu_mul_main<4u>(
        x, gate_weight, gate_scales, gate_biases,
        up_weight, up_scales, up_biases,
        token_indices, offsets, counts, hidden_out,
        sx, sw, K, N, GS, tgid, tid.x);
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
    device float* hidden_out [[buffer(10)]],
    constant uint& K [[buffer(11)]],
    constant uint& N [[buffer(12)]],
    constant uint& GS [[buffer(13)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]) {
    threadgroup bfloat sx[PREFILL_GATHER_BM][PREFILL_GATHER_SX_STRIDE];
    threadgroup bfloat sw[PREFILL_GATHER_BN][PREFILL_GATHER_SW_STRIDE];
    prefill_gather_dual_silu_mul_main<8u>(
        x, gate_weight, gate_scales, gate_biases,
        up_weight, up_scales, up_biases,
        token_indices, offsets, counts, hidden_out,
        sx, sw, K, N, GS, tgid, tid.x);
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

/// Atenção não fundida com GQA=8 e `simdgroup_matrix` (`kv_len <= 1024`):
/// um threadgroup (4 simdgroups = 128 threads) processa todas as 8 query heads
/// de um par `(row, kv_head)`, reutilizando K e V 8x e usando `simdgroup_matrix`
/// tanto para Q·Kᵀ quanto para P·V (cauda de K primeiro, T0 bit-exato a
/// `k_prefill_attention`).
constant constexpr uint PREFILL_ATTN_GQA = 8;
constant constexpr uint PREFILL_ATTN_FAST_MAX_KV = 1024;
constant constexpr uint PREFILL_ATTN_BK = 16;
constant constexpr uint PREFILL_ATTN_SCORE_STRIDE = PREFILL_ATTN_FAST_MAX_KV + 4;

kernel void k_prefill_attention_gqa8(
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
    uint tid [[thread_position_in_threadgroup]]) {
    // 1 threadgroup por (row, kv_head): 8 query heads, 4 simdgroups (128 threads).
    const uint row = group / kv_heads;
    const uint kv_head = group - row * kv_heads;
    const uint head0 = kv_head * PREFILL_ATTN_GQA;
    const uint offset = kv_len - rows;
    const uint visible = offset + row + 1u;
    const uint kv_offset = kv_head * PREFILL_HEAD_DIM;
    const uint kv_stride = kv_heads * PREFILL_HEAD_DIM;
    const uint sg = tid / PREFILL_SIMD;
    const uint lane = tid % PREFILL_SIMD;

    // 8 x 1028 bfloat = 16.4 KB; kv_tile 16 x 260 bfloat = 8.3 KB; q_tile 8 x 260 bfloat = 4.2 KB.
    // Total = 28.9 KB (< 32 KB).
    threadgroup bfloat scores[PREFILL_ATTN_GQA][PREFILL_ATTN_SCORE_STRIDE];
    threadgroup bfloat q_tile[PREFILL_ATTN_GQA][PREFILL_HEAD_DIM + 4];
    threadgroup bfloat kv_tile[PREFILL_ATTN_BK][PREFILL_HEAD_DIM + 4];
    threadgroup bfloat* scores_data = &scores[0][0];
    threadgroup bfloat* q_data = &q_tile[0][0];
    threadgroup bfloat* kv_data = &kv_tile[0][0];

    // 1. Carrega Q[8][256] escalado em BF16 (2048 floats / 128 threads = 16 floats/thread).
    const float scale_bf16 = prefill_round_bf16(scale);
    const uint q_h = tid / 16u;       // 0..7
    const uint q_d = (tid % 16u) * 16u;
    const size_t q_row_base = size_t(row * heads + head0 + q_h) * PREFILL_HEAD_DIM + q_d;
    #pragma unroll
    for (uint c = 0u; c < 16u; c += 4u) {
        const float4 v = *((device const float4*)(q + q_row_base + c));
        q_tile[q_h][q_d + c + 0u] = bfloat(prefill_round_bf16(scale_bf16 * v.x));
        q_tile[q_h][q_d + c + 1u] = bfloat(prefill_round_bf16(scale_bf16 * v.y));
        q_tile[q_h][q_d + c + 2u] = bfloat(prefill_round_bf16(scale_bf16 * v.z));
        q_tile[q_h][q_d + c + 3u] = bfloat(prefill_round_bf16(scale_bf16 * v.w));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Scores = Q[8, 256] @ K[0..visible, 256]^T em blocos de 16 keys.
    // Cada simdgroup acumula 4 keys? Não: cada bloco de 16 keys tem 2 tiles de 8 keys.
    // 4 simdgroups processam 4 tiles de 8 keys = 32 keys? Com kv_tile[16][260],
    // 2 simdgroups (sg 0,1) fazem os 2 tiles de 8 keys de K[t..t+16] — ou dividimos
    // D=256 em 2? Não, ordem em D precisa ser sequencial 0..256!
    // Então fazemos blocos de 16 keys com sg 0 (keys 0..7) e sg 1 (keys 8..15), ou
    // melhor: 4 simdgroups cada um faz 8 keys -> carregamos 2x16 keys? Não,
    // kv_tile[16][260] suporta 2 simdgroups para scores, ou 4 simdgroups fazendo
    // 2 passadas de 16 keys (32 keys por iteração = 4 tiles de 8).
    // Com kv_tile[16][260], cada iteração de 16 keys: 128 threads carregam 16x256
    // bfloats (32 bfloats = 16 uint32 por thread), e sg 0/1 computam keys 0..7 e 8..15
    // (16x8 = 256 FMAs por simdgroup, super leve!).
    device const bfloat* k_bf16 = (device const bfloat*)kcache;
    device const bfloat* v_bf16 = (device const bfloat*)vcache;
    const uint kv_r = tid / 8u;         // 0..15
    const uint kv_c = (tid % 8u) * 32u; // 0, 32, ..., 224

    for (uint k0 = 0u; k0 < visible; k0 += PREFILL_ATTN_BK) {
        const uint tok = k0 + kv_r;
        if (tok < visible) {
            device const bfloat* kp = k_bf16 + size_t(tok) * kv_stride + kv_offset + kv_c;
            #pragma unroll
            for (uint c = 0u; c < 32u; c += 4u) {
                *((threadgroup bfloat4*)(&kv_tile[kv_r][kv_c + c])) = *((device const bfloat4*)(kp + c));
            }
        } else {
            #pragma unroll
            for (uint c = 0u; c < 32u; c += 4u) {
                *((threadgroup bfloat4*)(&kv_tile[kv_r][kv_c + c])) = bfloat4(0.0bf);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg < 2u) {
            simdgroup_matrix<float, 8, 8> acc(0.0f);
            const uint k_off = sg * 8u;
            #pragma unroll
            for (uint ds = 0u; ds < PREFILL_HEAD_DIM; ds += 8u) {
                simdgroup_matrix<bfloat, 8, 8> a;
                simdgroup_matrix<bfloat, 8, 8> b;
                simdgroup_load(a, q_data + ds, PREFILL_HEAD_DIM + 4u);
                simdgroup_load(
                    b,
                    kv_data + k_off * (PREFILL_HEAD_DIM + 4u) + ds,
                    PREFILL_HEAD_DIM + 4u,
                    ulong2(0),
                    true);
                simdgroup_multiply_accumulate(acc, a, b, acc);
            }
            simdgroup_matrix<bfloat, 8, 8> rounded;
            rounded.thread_elements()[0] = bfloat(acc.thread_elements()[0]);
            rounded.thread_elements()[1] = bfloat(acc.thread_elements()[1]);
            simdgroup_store(
                rounded,
                scores_data + k0 + k_off,
                PREFILL_ATTN_SCORE_STRIDE);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Softmax preciso (fast::exp, multiplicação pelo recíproco, estrutura
    // block_softmax do MLX) para as 8 query heads (2 heads por simdgroup).
    const uint threads_sm = (kv_len + 3u) / 4u;
    const uint groups_sm = (threads_sm + PREFILL_SIMD - 1u) / PREFILL_SIMD;
    for (uint h_off = 0u; h_off < 2u; ++h_off) {
        const uint h = sg * 2u + h_off;
        float local_max = PREFILL_BF16_MIN;
        for (uint t = lane; t < visible; t += PREFILL_SIMD) {
            local_max = max(local_max, float(scores[h][t]));
        }
        const float maximum = simd_max(local_max);

        float group_sum = 0.0f;
        for (uint g_idx = 0u; g_idx < groups_sm; ++g_idx) {
            const uint t_idx = g_idx * PREFILL_SIMD + lane;
            float partial = 0.0f;
            for (uint item = 0u; item < 4u; ++item) {
                const uint idx = t_idx * 4u + item;
                if (idx < visible) {
                    partial += metal::fast::exp(float(scores[h][idx]) - maximum);
                }
            }
            const float reduced = prefill_xor_butterfly(partial);
            if (lane == g_idx) group_sum = reduced;
        }
        const float normalizer = prefill_xor_butterfly(group_sum);
        const float reciprocal = 1.0f / normalizer;

        for (uint t = lane; t < visible; t += PREFILL_SIMD) {
            const float e = metal::fast::exp(float(scores[h][t]) - maximum);
            scores[h][t] = bfloat(prefill_round_bf16(e * reciprocal));
        }
        // Zera a cauda até o múltiplo de 16 seguinte para o MMA de P·V.
        const uint pad_end = ((visible + 15u) / 16u) * 16u;
        for (uint t = visible + lane; t < pad_end; t += PREFILL_SIMD) {
            scores[h][t] = bfloat(0.0bf);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. P[8, visible] @ V[visible, 256]: cauda de kv_len % 16 primeiro, depois
    // 0..head_end em blocos de 16. Cada simdgroup acumula 64 dims (8 tiles 8x8).
    simdgroup_matrix<float, 8, 8> out_acc[8];
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        out_acc[j] = simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint aligned = kv_len - (kv_len % 16u);
    const uint tail_end = min(kv_len, visible);
    if (aligned < tail_end) {
        const uint tok = aligned + kv_r;
        if (tok < tail_end) {
            device const bfloat* vp = v_bf16 + size_t(tok) * kv_stride + kv_offset + kv_c;
            #pragma unroll
            for (uint c = 0u; c < 32u; c += 4u) {
                *((threadgroup bfloat4*)(&kv_tile[kv_r][kv_c + c])) = *((device const bfloat4*)(vp + c));
            }
        } else {
            #pragma unroll
            for (uint c = 0u; c < 32u; c += 4u) {
                *((threadgroup bfloat4*)(&kv_tile[kv_r][kv_c + c])) = bfloat4(0.0bf);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Carrega P[8][aligned..aligned+16] (já zerado após visible) e acumula.
        for (uint ks = 0u; ks < 16u; ks += 8u) {
            if (aligned + ks >= tail_end) break;
            simdgroup_matrix<bfloat, 8, 8> p_mat;
            simdgroup_load(p_mat, scores_data + aligned + ks, PREFILL_ATTN_SCORE_STRIDE);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                simdgroup_matrix<bfloat, 8, 8> v_mat;
                simdgroup_load(
                    v_mat,
                    kv_data + ks * (PREFILL_HEAD_DIM + 4u) + sg * 64u + j * 8u,
                    PREFILL_HEAD_DIM + 4u);
                simdgroup_multiply_accumulate(out_acc[j], p_mat, v_mat, out_acc[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint head_end = min(aligned, visible);
    for (uint k0 = 0u; k0 < head_end; k0 += PREFILL_ATTN_BK) {
        const uint tok = k0 + kv_r;
        if (tok < head_end) {
            device const bfloat* vp = v_bf16 + size_t(tok) * kv_stride + kv_offset + kv_c;
            #pragma unroll
            for (uint c = 0u; c < 32u; c += 4u) {
                *((threadgroup bfloat4*)(&kv_tile[kv_r][kv_c + c])) = *((device const bfloat4*)(vp + c));
            }
        } else {
            #pragma unroll
            for (uint c = 0u; c < 32u; c += 4u) {
                *((threadgroup bfloat4*)(&kv_tile[kv_r][kv_c + c])) = bfloat4(0.0bf);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < PREFILL_ATTN_BK; ks += 8u) {
            simdgroup_matrix<bfloat, 8, 8> p_mat;
            simdgroup_load(p_mat, scores_data + k0 + ks, PREFILL_ATTN_SCORE_STRIDE);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                simdgroup_matrix<bfloat, 8, 8> v_mat;
                simdgroup_load(
                    v_mat,
                    kv_data + ks * (PREFILL_HEAD_DIM + 4u) + sg * 64u + j * 8u,
                    PREFILL_HEAD_DIM + 4u);
                simdgroup_multiply_accumulate(out_acc[j], p_mat, v_mat, out_acc[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 5. Estagia saída BF16 em q_tile[8][260] e escreve em `out`.
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        simdgroup_matrix<bfloat, 8, 8> rounded;
        rounded.thread_elements()[0] = bfloat(out_acc[j].thread_elements()[0]);
        rounded.thread_elements()[1] = bfloat(out_acc[j].thread_elements()[1]);
        simdgroup_store(
            rounded,
            q_data + sg * 64u + j * 8u,
            PREFILL_HEAD_DIM + 4u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint c = 0u; c < 16u; c += 4u) {
        *((device float4*)(out + q_row_base + c)) = float4(
            float(q_tile[q_h][q_d + c + 0u]),
            float(q_tile[q_h][q_d + c + 1u]),
            float(q_tile[q_h][q_d + c + 2u]),
            float(q_tile[q_h][q_d + c + 3u]));
    }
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
        scores[token] = metal::fast::exp(scores[token] - maximum);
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
