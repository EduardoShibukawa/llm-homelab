// V1 — qmv / qmv_fast (affine q4/q8, transpose=True, M = 1).
// Owner: V1 (plano V1 §3). Porta exata de `qmv_fast_impl` (quantized.h:758) e
// `qmv_impl` (:825) do MLX 0.32.2 para o M3 Max (`applegpu_g15s`).
//
// Aritmética portada (receita autoritativa:
// docs/reference/mlx-0.32.2-quantized-dispatch.md §4, validada bit a bit pelo
// gate `v1_qmv` contra o oráculo CPU `model::mlx_emu::qk::qmv_row`):
//   - x é lido como f32 e arredondado a bf16 pelo kernel — equivale ao
//     `astype(x, bf16)` que o op faz antes do kernel, e ao `rp(Bf16Emu)` do
//     oráculo. As ativações do engine ficam em f32 (arena), o arredondamento
//     acontece aqui, uma única vez por elemento;
//   - 4 bits: somas parciais de 4 de x em aritmética bf16 (cada + arredonda);
//     produtos exatos em f32 porque os nibbles 1..3 vêm pré-escalados por
//     potências de 2 (x/16, x/256, x/4096) — mesma ordem de soma do MLX;
//   - 8 bits: sem pré-escala; `accum += x*q` sequencial;
//   - termo do grupo: `fma(scale, accum, sum * bias)` em f32, acumulado entre
//     blocos (`result[row] +=`);
//   - redução entre as 32 lanes por `simd_sum` (árvore xor 1,2,4,8,16), que é
//     o que o oráculo faz em `simd_sum_xor`;
//   - uma única conversão para bf16 na saída (RNE), guardada como f32 bits a
//     bit — o harness compara em BF16 (tier T0).
//
// `group_size` é parâmetro de execução (tronco 64, MTP 32); `bits` especializa
// o kernel por template, como no MLX. `k_qmv_fast_*` exige N % 8 == 0 e
// K % block == 0 (o wrapper Rust escolhe o caminho, igual ao despachador
// `dispatch_qmv` do MLX); `k_qmv_slow_*` cobre o resto, com as duas ramificações
// de `qmv_impl` (N < 8 com linhas protegidas; N >= 8 com a última tile recuada
// para não estourar N).

#include <metal_stdlib>
using namespace metal;

// Match the oracle's separate multiply/add rounding; implicit FMA contraction
// otherwise changes BF16 results in the fast q4/q8 paths.
#pragma METAL fp contract(off)

constant constexpr uint SIMD_WIDTH = 32;
constant constexpr uint NUM_SIMDGROUPS = 2;
constant constexpr uint RESULTS_PER_SIMDGROUP = 4;
constant constexpr uint ROWS_PER_THREADGROUP = NUM_SIMDGROUPS * RESULTS_PER_SIMDGROUP;

// Arredondamento RNE f32 -> bf16 (bits altos). Espelha `bf16_bits` do harness
// Rust e o `round_bf16` do oráculo CPU: mesmo resultado bit a bit.
inline float round_to_bf16(float value) {
    const uint bits = as_type<uint>(value);
    const uint lsb = (bits >> 16) & 1u;
    return as_type<float>((bits + (0x7FFFu + lsb)) & 0xFFFF0000u);
}

// Elemento bf16 de um array [N] de BF16 empacotados 2 por uint32 (low, high),
// como o pack grava (elemento 2j no meio abaixo, 2j+1 no meio alto).
inline float bf16_element(device const uint32_t* packed, size_t index) {
    const uint word = packed[index >> 1];
    return (index & 1u) != 0u ? as_type<float>(word & 0xFFFF0000u)
                              : as_type<float>(word << 16);
}

// Nibble `position` (0 = baixo, 1 = alto) de um byte.
inline float nibble_at(uint byte, uint position) {
    return float((byte >> (4u * position)) & 0xFu);
}

// Meio (16 bits) da word do grupo `g` da lane: `g` par -> meio baixo da word
// g/2, `g` ímpar -> meio alto. É o `ws[g]` (uint16) do MLX, já em uint.
inline uint word_half(const device uint32_t* wl, uint g) {
    const uint word = wl[g >> 1];
    return (g & 1u) != 0u ? (word >> 16) : (word & 0xFFFFu);
}

// `load_vector` do MLX (quantized.h:29): x em bf16 na thread, soma de 4 em
// aritmética bf16 nos 4 bits e pré-escala por potências de 2 dos nibbles 1..3.
// `sum` sai em f32. Usado nos blocos inteiros (X sempre dentro da linha).
// `VPT` é paramétrico porque o caminho rápido tem 2 packs por lane e o lento 1.
template <uint BITS, uint VPT>
inline void load_qmv_x(
    device const float* xv,
    thread float* x_thread,
    thread float& sum) {
    #pragma unroll
    for (uint i = 0; i < VPT; ++i) {
        x_thread[i] = round_to_bf16(xv[i]);
    }
    sum = 0.0f;
    if (BITS == 4u) {
        #pragma unroll
        for (uint i = 0; i < VPT; i += 4u) {
            const float partial = round_to_bf16(round_to_bf16(round_to_bf16(
                x_thread[i] + x_thread[i + 1]) + x_thread[i + 2]) + x_thread[i + 3]);
            sum += partial;
            x_thread[i + 1] /= 16.0f;
            x_thread[i + 2] /= 256.0f;
            x_thread[i + 3] /= 4096.0f;
        }
    } else {
        #pragma unroll
        for (uint i = 0; i < VPT; ++i) {
            sum += x_thread[i];
        }
    }
}

// `load_vector_safe` (quantized.h:108): apenas `remaining` valores são lidos
// (bloco parcial), o resto de x_thread fica zero. Sem pré-escala: a soma dos 4
// e os produtos usam x e q crus, como o ramo de resto do oráculo
// (`qmv_row`), que nunca é atingido com K % 4 == 0 mas mantém a semântica.
template <uint BITS, uint VPT>
inline void load_qmv_x_safe(
    device const float* xv,
    thread float* x_thread,
    thread float& sum,
    uint remaining) {
    #pragma unroll
    for (uint i = 0; i < VPT; ++i) {
        x_thread[i] = (i < remaining) ? round_to_bf16(xv[i]) : 0.0f;
    }
    sum = 0.0f;
    if (BITS == 4u) {
        for (uint g = 0; g < remaining / 4u; ++g) {
            const float partial = round_to_bf16(round_to_bf16(round_to_bf16(
                x_thread[4 * g] + x_thread[4 * g + 1]) + x_thread[4 * g + 2])
                + x_thread[4 * g + 3]);
            sum += partial;
        }
    } else {
        for (uint i = 0; i < remaining; ++i) {
            sum += x_thread[i];
        }
    }
}

// `qdot` (quantized.h:191) sobre um bloco inteiro: lê as words da lane (VPT/4
// grupos de 4 nibbles nos 4 bits; VPT bytes sequenciais nos 8 bits) e devolve
// `fma(scale, accum, sum * bias)`. Produtos exatos em f32 (x bf16 × q pequeno;
// a pré-escala é por potência de 2). Nos 4 bits o grupo g usa o meio (0 ou 16)
// da word g/2 e as máscaras 0xF/0xF0/0xF00/0xF000 — o nibble já sai
// multiplicado por 16^posição, o par do x pré-dividido (`x/16 * 16q` = `x*q`),
// que é a forma literal do MLX (`ws[i] & 0x000f, 0x00f0, 0x0f00, 0xf000`).
template <uint BITS, uint VPT>
inline float qdot_full(
    const device uint32_t* wl,
    const thread float* x_thread,
    float scale,
    float bias,
    float sum) {
    float accum = 0.0f;
    if (BITS == 4u) {
        #pragma unroll
        for (uint g = 0; g < VPT / 4u; ++g) {
            const uint packed = word_half(wl, g);
            // Each x_thread * masked_nibble product has <=12 significand bits
            // (BF16 * 4-bit int), so explicit FMA is bit-identical to rounded
            // mul + add while preserving full FMA throughput under contract(off).
            float p = x_thread[4 * g + 0] * float(packed & 0x000Fu);
            p = fma(x_thread[4 * g + 1], float(packed & 0x00F0u), p);
            p = fma(x_thread[4 * g + 2], float(packed & 0x0F00u), p);
            p = fma(x_thread[4 * g + 3], float(packed & 0xF000u), p);
            accum += p;
        }
    } else if (VPT == 8u) {
        // Fast q8 path (2 words per lane): single 64-bit load and hardware
        // uchar4 byte extraction. Each x_thread * q product has <=16 significand
        // bits (BF16 * 8-bit int), exact in f32, so explicit FMA is bit-identical
        // to rounded mul + add.
        const uint2 w = *reinterpret_cast<const device uint2*>(wl);
        const uchar4 b0 = as_type<uchar4>(w.x);
        const uchar4 b1 = as_type<uchar4>(w.y);
        accum = x_thread[0] * float(b0.x);
        accum = fma(x_thread[1], float(b0.y), accum);
        accum = fma(x_thread[2], float(b0.z), accum);
        accum = fma(x_thread[3], float(b0.w), accum);
        accum = fma(x_thread[4], float(b1.x), accum);
        accum = fma(x_thread[5], float(b1.y), accum);
        accum = fma(x_thread[6], float(b1.z), accum);
        accum = fma(x_thread[7], float(b1.w), accum);
    } else {
        // Slow q8 path (1 word per lane).
        accum = x_thread[0] * float(wl[0] & 0xFFu);
        #pragma unroll
        for (uint i = 1; i < VPT; ++i) {
            const uint word = wl[i >> 2];
            const uint q = (word >> (8u * (i & 3u))) & 0xFFu;
            accum = fma(x_thread[i], float(q), accum);
        }
    }
    return fma(scale, accum, sum * bias);
}

// `qdot_safe` (quantized.h:~300): bloco parcial, `remaining` valores válidos
// na lane. A leitura é por byte para nunca passar do fim da linha do peso —
// mesmo resultado do `qdot_full`, só que com endereço verificável.
template <uint BITS>
inline float qdot_partial(
    const device uint8_t* wb,
    const thread float* x_thread,
    float scale,
    float bias,
    float sum,
    uint remaining) {
    float accum = 0.0f;
    if (BITS == 4u) {
        for (uint g = 0; g < remaining / 4u; ++g) {
            const uint lo = wb[2 * g + 0];
            const uint hi = wb[2 * g + 1];
            const float p = x_thread[4 * g + 0] * nibble_at(lo, 0)
                          + x_thread[4 * g + 1] * nibble_at(lo, 1)
                          + x_thread[4 * g + 2] * nibble_at(hi, 0)
                          + x_thread[4 * g + 3] * nibble_at(hi, 1);
            accum += p;
        }
    } else {
        for (uint i = 0; i < remaining; ++i) {
            accum += x_thread[i] * float(wb[i]);
        }
    }
    return fma(scale, accum, sum * bias);
}

// `qmv_fast_impl` (quantized.h:758): 2 packs por lane, bloco = vpt*32, sem
// guardas — o despachador só o chama com N % 8 == 0 e K % block == 0.
template <uint BITS>
METAL_FUNC void qmv_fast_impl(
    device const float* x,
    device const uint32_t* w,
    device const uint32_t* scales,
    device const uint32_t* biases,
    device float* y,
    const constant uint32_t& in_vec_size,
    const constant uint32_t& out_vec_size,
    const constant uint32_t& group_size,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
    constexpr uint PACKS_PER_THREAD = 2;
    constexpr uint PACK_FACTOR = 32 / BITS;
    constexpr uint VALUES_PER_THREAD = PACK_FACTOR * PACKS_PER_THREAD;
    constexpr uint BLOCK = VALUES_PER_THREAD * SIMD_WIDTH;
    constexpr uint BLOCK_WORDS = BLOCK * BITS / 32;

    const uint out_row =
        tid.y * ROWS_PER_THREADGROUP + simd_gid * RESULTS_PER_SIMDGROUP;
    const uint words_per_row = in_vec_size * BITS / 32;
    const uint groups_per_row = in_vec_size / group_size;
    const uint scale_step = group_size / VALUES_PER_THREAD;
    const uint lane_group = simd_lid / scale_step;

    device float* yv = y + size_t(tid.x) * out_vec_size + out_row;
    device const uint32_t* wl =
        w + size_t(out_row) * words_per_row + size_t(simd_lid) * PACKS_PER_THREAD;
    device const float* xv =
        x + size_t(tid.x) * in_vec_size + size_t(simd_lid) * VALUES_PER_THREAD;

    thread float x_thread[VALUES_PER_THREAD];
    float result[RESULTS_PER_SIMDGROUP] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint groups_per_block = BLOCK / group_size;
    size_t sb_base = size_t(out_row) * groups_per_row + lane_group;

    for (uint k = 0; k < in_vec_size; k += BLOCK) {
        float sum = 0.0f;
        load_qmv_x<BITS, VALUES_PER_THREAD>(xv, x_thread, sum);
        #pragma unroll
        for (uint row = 0; row < RESULTS_PER_SIMDGROUP; ++row) {
            const device uint32_t* wr = wl + size_t(row) * words_per_row;
            const size_t sb_idx = sb_base + size_t(row) * groups_per_row;
            const float s = bf16_element(scales, sb_idx);
            const float b = bf16_element(biases, sb_idx);
            result[row] += qdot_full<BITS, VALUES_PER_THREAD>(wr, x_thread, s, b, sum);
        }
        xv += BLOCK;
        wl += BLOCK_WORDS;
        sb_base += groups_per_block;
    }

    #pragma unroll
    for (uint row = 0; row < RESULTS_PER_SIMDGROUP; ++row) {
        result[row] = simd_sum(result[row]);
        if (simd_lid == 0u) {
            yv[row] = round_to_bf16(result[row]);
        }
    }
}

// `qmv_impl` (quantized.h:825): 1 pack por lane, bloco = vpt*32 menor, laço
// inteiro + bloco parcial (`load_vector_safe`/`qdot_safe`) e as duas
// ramificações de borda do MLX (N < 8 com linhas protegidas; N >= 8 com a
// última tile recuada em `used_out_row`).
template <uint BITS>
METAL_FUNC void qmv_slow_impl(
    device const float* x,
    device const uint32_t* w,
    device const uint32_t* scales,
    device const uint32_t* biases,
    device float* y,
    const constant uint32_t& in_vec_size,
    const constant uint32_t& out_vec_size,
    const constant uint32_t& group_size,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
    constexpr uint PACKS_PER_THREAD = 1;
    constexpr uint PACK_FACTOR = 32 / BITS;
    constexpr uint VALUES_PER_THREAD = PACK_FACTOR * PACKS_PER_THREAD;
    constexpr uint BLOCK = VALUES_PER_THREAD * SIMD_WIDTH;
    constexpr uint BLOCK_WORDS = BLOCK * BITS / 32;

    const uint out_row =
        tid.y * ROWS_PER_THREADGROUP + simd_gid * RESULTS_PER_SIMDGROUP;
    if (int(out_row) >= int(out_vec_size)) {
        return;
    }

    const uint words_per_row = in_vec_size * BITS / 32;
    const uint groups_per_row = in_vec_size / group_size;
    const uint scale_step = group_size / VALUES_PER_THREAD;
    const uint lane_group = simd_lid / scale_step;

    // Ramo 1: menos de uma tile inteira — cada linha é protegida individual-
    // mente (o guarda `out_row + row < N` é uniforme no threadgroup, então o
    // `simd_sum` coletivo continua seguro). Ramo 2: a última tile é recuada
    // (`used_out_row`) para caber em N; as linhas recuadas são recalculadas
    // com os mesmos valores — o resultado é idêntico, só o endereço muda.
    const bool guarded_rows = out_vec_size < ROWS_PER_THREADGROUP;
    const uint base_row = guarded_rows
        ? out_row
        : uint(min(int(out_vec_size) - int(RESULTS_PER_SIMDGROUP), int(out_row)));
    const uint row_limit = guarded_rows
        ? min(RESULTS_PER_SIMDGROUP, out_vec_size - out_row)
        : RESULTS_PER_SIMDGROUP;

    device float* yv = y + size_t(tid.x) * out_vec_size + base_row;
    device const uint32_t* wl =
        w + size_t(base_row) * words_per_row + size_t(simd_lid) * PACKS_PER_THREAD;
    device const float* xv =
        x + size_t(tid.x) * in_vec_size + size_t(simd_lid) * VALUES_PER_THREAD;

    thread float x_thread[VALUES_PER_THREAD];
    float result[RESULTS_PER_SIMDGROUP] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int full_limit = int(in_vec_size) - int(BLOCK);
    int k = 0;
    for (; k < full_limit; k += int(BLOCK)) {
        float sum = 0.0f;
        load_qmv_x<BITS, VALUES_PER_THREAD>(xv, x_thread, sum);
        const uint g_pass = uint(k) / group_size;
        for (uint row = 0; row < row_limit; ++row) {
            const device uint32_t* wr = wl + size_t(row) * words_per_row;
            const float s = bf16_element(
                scales, size_t(base_row + row) * groups_per_row + g_pass + lane_group);
            const float b = bf16_element(
                biases, size_t(base_row + row) * groups_per_row + g_pass + lane_group);
            result[row] += qdot_full<BITS, VALUES_PER_THREAD>(wr, x_thread, s, b, sum);
        }
        xv += BLOCK;
        wl += BLOCK_WORDS;
    }

    const int available = int(in_vec_size) - k - int(simd_lid) * int(VALUES_PER_THREAD);
    const uint remaining =
        uint(min(max(available, 0), int(VALUES_PER_THREAD)));
    if (remaining > 0u) {
        float sum = 0.0f;
        load_qmv_x_safe<BITS, VALUES_PER_THREAD>(xv, x_thread, sum, remaining);
        const uint g_pass = uint(k) / group_size;
        for (uint row = 0; row < row_limit; ++row) {
            const device uint8_t* wb =
                (device const uint8_t*)(wl + size_t(row) * words_per_row);
            const float s = bf16_element(
                scales, size_t(base_row + row) * groups_per_row + g_pass + lane_group);
            const float b = bf16_element(
                biases, size_t(base_row + row) * groups_per_row + g_pass + lane_group);
            result[row] += qdot_partial<BITS>(wb, x_thread, s, b, sum, remaining);
        }
    }

    for (uint row = 0; row < row_limit; ++row) {
        result[row] = simd_sum(result[row]);
        if (simd_lid == 0u) {
            yv[row] = round_to_bf16(result[row]);
        }
    }
}

kernel void k_qmv_fast_q4(
    device const float* x [[buffer(0)]],
    device const uint32_t* w [[buffer(1)]],
    device const uint32_t* scales [[buffer(2)]],
    device const uint32_t* biases [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant uint32_t& in_vec_size [[buffer(5)]],
    constant uint32_t& out_vec_size [[buffer(6)]],
    constant uint32_t& group_size [[buffer(7)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
    qmv_fast_impl<4>(
        x, w, scales, biases, y, in_vec_size, out_vec_size, group_size, tid,
        simd_gid, simd_lid);
}

kernel void k_qmv_fast_q8(
    device const float* x [[buffer(0)]],
    device const uint32_t* w [[buffer(1)]],
    device const uint32_t* scales [[buffer(2)]],
    device const uint32_t* biases [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant uint32_t& in_vec_size [[buffer(5)]],
    constant uint32_t& out_vec_size [[buffer(6)]],
    constant uint32_t& group_size [[buffer(7)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
    qmv_fast_impl<8>(
        x, w, scales, biases, y, in_vec_size, out_vec_size, group_size, tid,
        simd_gid, simd_lid);
}

kernel void k_qmv_slow_q4(
    device const float* x [[buffer(0)]],
    device const uint32_t* w [[buffer(1)]],
    device const uint32_t* scales [[buffer(2)]],
    device const uint32_t* biases [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant uint32_t& in_vec_size [[buffer(5)]],
    constant uint32_t& out_vec_size [[buffer(6)]],
    constant uint32_t& group_size [[buffer(7)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
    qmv_slow_impl<4>(
        x, w, scales, biases, y, in_vec_size, out_vec_size, group_size, tid,
        simd_gid, simd_lid);
}

kernel void k_qmv_slow_q8(
    device const float* x [[buffer(0)]],
    device const uint32_t* w [[buffer(1)]],
    device const uint32_t* scales [[buffer(2)]],
    device const uint32_t* biases [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant uint32_t& in_vec_size [[buffer(5)]],
    constant uint32_t& out_vec_size [[buffer(6)]],
    constant uint32_t& group_size [[buffer(7)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
    qmv_slow_impl<8>(
        x, w, scales, biases, y, in_vec_size, out_vec_size, group_size, tid,
        simd_gid, simd_lid);
}