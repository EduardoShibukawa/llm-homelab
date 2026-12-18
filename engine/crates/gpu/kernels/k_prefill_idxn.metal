// IDXn — kernels de prefill em lote (MoE por lista de tiles).
//
// Concatenado depois de `k_prefill_attn.metal` (mesma translation unit):
// reusa `prefill_gather_load_w16`, `prefill_silu_compiled`,
// `prefill_round_bf16` e as constantes `PREFILL_GATHER_*`.
//
// Regra de paridade: cada elemento de saída é calculado com a MESMA sequência
// de `simdgroup_multiply_accumulate` 8x8x8 em K crescente (acumulador f32
// zerado), as mesmas conversões x→bf16 e a mesma desquantização dos kernels
// `k_prefill_gather_qmm_rhs_*`. Só muda quem calcula o quê (distribuição dos
// tiles entre threadgroups), então a saída é bit a bit igual.

// ---------------------------------------------- lista de tiles por expert

/// Uma entrada por tile de `bm` linhas de cada expert: `(expert, m0)`, em
/// ordem de expert. `tile_total[0]` = número de entradas. Um threadgroup de
/// 256 threads (= número de experts).
kernel void k_prefill_idxn_moe_tiles(
    device const uint* counts [[buffer(0)]],
    device uint2* tiles [[buffer(1)]],
    device uint* tile_total [[buffer(2)]],
    constant uint& bm [[buffer(3)]],
    constant uint& experts [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]]) {
    threadgroup uint scan[256];
    const uint count = (tid < experts) ? counts[tid] : 0u;
    const uint mine = (count + bm - 1u) / bm;
    scan[tid] = mine;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 1u; stride < 256u; stride <<= 1u) {
        const uint add = (tid >= stride) ? scan[tid - stride] : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        scan[tid] += add;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint start = scan[tid] - mine;
    for (uint i = 0u; i < mine; ++i) {
        tiles[start + i] = uint2(tid, i * bm);
    }
    if (tid == 255u) {
        tile_total[0] = scan[255];
    }
}

// ------------------------- v1: tiles de até 64 linhas, 8 simdgroups 4x2

// Tile de até 64 linhas `(expert, m0)`; cada simdgroup cobre 16 linhas e
// pula o MMA quando as suas 16 linhas estão todas fora do expert. BK = 32.
// A sequência de MMAs de cada elemento é a mesma dos kernels antigos (K
// crescente em passos de 8, acumulador f32 zerado), e a desquantização usa a
// mesma expressão `bfloat(scale * float(q) + bias)`.
constant constexpr uint IDXN_BM = 64;
constant constexpr uint IDXN_BK = 32;
constant constexpr uint IDXN_S = IDXN_BK + 4;   // stride (bf16) de sx/sw
constant constexpr uint IDXN_OS = 64 + 8;       // stride (bf16) do estágio de saída (BN = 64)

template <uint BITS>
inline void idxn_dequant8(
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
    bfloat4 lo;
    bfloat4 hi;
    if (BITS == 4u) {
        const uint word = weight[size_t(row) * kpacked + (column >> 3u)];
        lo[0] = bfloat(scale * float((word >> 0u) & 0xFu) + bias);
        lo[1] = bfloat(scale * float((word >> 4u) & 0xFu) + bias);
        lo[2] = bfloat(scale * float((word >> 8u) & 0xFu) + bias);
        lo[3] = bfloat(scale * float((word >> 12u) & 0xFu) + bias);
        hi[0] = bfloat(scale * float((word >> 16u) & 0xFu) + bias);
        hi[1] = bfloat(scale * float((word >> 20u) & 0xFu) + bias);
        hi[2] = bfloat(scale * float((word >> 24u) & 0xFu) + bias);
        hi[3] = bfloat(scale * float((word >> 28u) & 0xFu) + bias);
    } else {
        device const uint32_t* wp = weight + size_t(row) * kpacked + (column >> 2u);
        const uint w0 = wp[0];
        const uint w1 = wp[1];
        lo[0] = bfloat(scale * float((w0 >> 0u) & 0xFFu) + bias);
        lo[1] = bfloat(scale * float((w0 >> 8u) & 0xFFu) + bias);
        lo[2] = bfloat(scale * float((w0 >> 16u) & 0xFFu) + bias);
        lo[3] = bfloat(scale * float((w0 >> 24u) & 0xFFu) + bias);
        hi[0] = bfloat(scale * float((w1 >> 0u) & 0xFFu) + bias);
        hi[1] = bfloat(scale * float((w1 >> 8u) & 0xFFu) + bias);
        hi[2] = bfloat(scale * float((w1 >> 16u) & 0xFFu) + bias);
        hi[3] = bfloat(scale * float((w1 >> 24u) & 0xFFu) + bias);
    }
    *((threadgroup bfloat4*)(dst)) = lo;
    *((threadgroup bfloat4*)(dst + 4u)) = hi;
}

/// Carrega 8 floats de `x` (linha `src_row`, coluna `k`) como bf16, ou zeros.
inline void idxn_load_x8(
    device const float* x, bool valid, uint src_row, uint K, uint k, threadgroup bfloat* dst) {
    if (valid) {
        const device float* xp = x + size_t(src_row) * K + k;
        const float4 v0 = *((device const float4*)(xp));
        const float4 v1 = *((device const float4*)(xp + 4u));
        *((threadgroup bfloat4*)(dst)) = bfloat4(bfloat(v0.x), bfloat(v0.y), bfloat(v0.z), bfloat(v0.w));
        *((threadgroup bfloat4*)(dst + 4u)) = bfloat4(bfloat(v1.x), bfloat(v1.y), bfloat(v1.z), bfloat(v1.w));
    } else {
        *((threadgroup bfloat4*)(dst)) = bfloat4(0.0bf);
        *((threadgroup bfloat4*)(dst + 4u)) = bfloat4(0.0bf);
    }
}

/// IDXr: `x` já em bf16 (mesmo valor que `bfloat(float)` acima): 16 bytes.
inline void idxn_load_x8(
    device const bfloat* x, bool valid, uint src_row, uint K, uint k, threadgroup bfloat* dst) {
    if (valid) {
        const device bfloat* xp = x + size_t(src_row) * K + k;
        *((threadgroup bfloat4*)(dst)) = *((device const bfloat4*)(xp));
        *((threadgroup bfloat4*)(dst + 4u)) = *((device const bfloat4*)(xp + 4u));
    } else {
        *((threadgroup bfloat4*)(dst)) = bfloat4(0.0bf);
        *((threadgroup bfloat4*)(dst + 4u)) = bfloat4(0.0bf);
    }
}

/// Grava 4 valores bf16 do estágio como f32 (caminho IDXn) ou bf16 (IDXr).
inline void idxn_store4(device float* dst, threadgroup const bfloat* src) {
    *((device float4*)(dst)) = float4(float(src[0]), float(src[1]), float(src[2]), float(src[3]));
}
inline void idxn_store4(device bfloat* dst, threadgroup const bfloat* src) {
    *((device bfloat4*)(dst)) = *((threadgroup const bfloat4*)(src));
}

/// Gate + up + SiLU(gate)·up, tile de até 64 linhas × 64 colunas de saída.
/// `XT`/`OT`: float (IDXn) ou bfloat (IDXr, ativações em bf16 na memória;
/// os valores são os mesmos, porque x é arredondado para bf16 na carga e a
/// saída já é um bf16).
template <uint BITS, typename XT, typename OT>
inline void idxn_gather_dual_v1(
    device const XT* x,
    device const uint32_t* gate_weight,
    device const uint16_t* gate_scales,
    device const uint16_t* gate_biases,
    device const uint32_t* up_weight,
    device const uint16_t* up_scales,
    device const uint16_t* up_biases,
    device const uint32_t* token_indices,
    device const uint32_t* offsets,
    device const uint32_t* counts,
    device const uint2* tiles,
    device const uint* tile_total,
    device OT* hidden_out,
    threadgroup bfloat* sx,   // [64][IDXN_S]
    threadgroup bfloat* swg,  // [64][IDXN_S]; swg..swg+2*64*IDXN_S = estágio
    threadgroup bfloat* swu,  // [64][IDXN_S]
    uint K,
    uint N,
    uint group_size,
    uint3 tgid,
    uint tid) {
    if (tgid.y >= tile_total[0]) return;
    const uint2 tile = tiles[tgid.y];
    const uint expert = tile.x;
    const uint m0 = tile.y;
    const uint count = counts[expert];
    const uint valid = min(IDXN_BM, count - m0);
    const uint offset = offsets[expert];
    const uint n0 = tgid.x * 64u;
    const uint kpacked = K / (32u / BITS);
    const uint groups = K / group_size;
    device const uint32_t* g_w = gate_weight + size_t(expert) * N * kpacked;
    device const uint16_t* g_s = gate_scales + size_t(expert) * N * groups;
    device const uint16_t* g_b = gate_biases + size_t(expert) * N * groups;
    device const uint32_t* u_w = up_weight + size_t(expert) * N * kpacked;
    device const uint16_t* u_s = up_scales + size_t(expert) * N * groups;
    device const uint16_t* u_b = up_biases + size_t(expert) * N * groups;

    const uint sg = tid / PREFILL_SIMD;
    const uint sg_m = sg / 2u;          // 0..3 -> 16 linhas
    const uint sg_n = sg % 2u;          // 0..1 -> 32 colunas
    const bool active = sg_m * 16u < valid;
    const bool full = sg_m * 16u + 8u < valid;
    const uint ld_row = tid / 4u;       // 0..63
    const uint ld_col = (tid % 4u) * 8u;
    const bool x_ok = ld_row < valid;
    const uint tok = x_ok ? token_indices[offset + m0 + ld_row] : 0u;
    const uint wn = n0 + ld_row;        // N % 64 == 0 (512)

    simdgroup_matrix<float, 8, 8> ga[2][4];
    simdgroup_matrix<float, 8, 8> ua[2][4];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            ga[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);
            ua[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint k = 0u; k < K; k += IDXN_BK) {
        idxn_load_x8(x, x_ok, tok, K, k + ld_col, sx + ld_row * IDXN_S + ld_col);
        idxn_dequant8<BITS>(g_w, g_s, g_b, wn, k + ld_col, kpacked, groups, group_size,
                            swg + ld_row * IDXN_S + ld_col);
        idxn_dequant8<BITS>(u_w, u_s, u_b, wn, k + ld_col, kpacked, groups, group_size,
                            swu + ld_row * IDXN_S + ld_col);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (full) {
            #pragma unroll
            for (uint ks = 0u; ks < IDXN_BK; ks += 8u) {
                simdgroup_matrix<bfloat, 8, 8> a[2];
                simdgroup_load(a[0], sx + (sg_m * 16u) * IDXN_S + ks, IDXN_S);
                simdgroup_load(a[1], sx + (sg_m * 16u + 8u) * IDXN_S + ks, IDXN_S);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_matrix<bfloat, 8, 8> bg;
                    simdgroup_matrix<bfloat, 8, 8> bu;
                    simdgroup_load(bg, swg + (sg_n * 32u + j * 8u) * IDXN_S + ks, IDXN_S, ulong2(0), true);
                    simdgroup_load(bu, swu + (sg_n * 32u + j * 8u) * IDXN_S + ks, IDXN_S, ulong2(0), true);
                    simdgroup_multiply_accumulate(ga[0][j], a[0], bg, ga[0][j]);
                    simdgroup_multiply_accumulate(ga[1][j], a[1], bg, ga[1][j]);
                    simdgroup_multiply_accumulate(ua[0][j], a[0], bu, ua[0][j]);
                    simdgroup_multiply_accumulate(ua[1][j], a[1], bu, ua[1][j]);
                }
            }
        } else if (active) {
            // Só as 8 primeiras linhas do simdgroup são do expert.
            #pragma unroll
            for (uint ks = 0u; ks < IDXN_BK; ks += 8u) {
                simdgroup_matrix<bfloat, 8, 8> a0;
                simdgroup_load(a0, sx + (sg_m * 16u) * IDXN_S + ks, IDXN_S);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_matrix<bfloat, 8, 8> bg;
                    simdgroup_matrix<bfloat, 8, 8> bu;
                    simdgroup_load(bg, swg + (sg_n * 32u + j * 8u) * IDXN_S + ks, IDXN_S, ulong2(0), true);
                    simdgroup_load(bu, swu + (sg_n * 32u + j * 8u) * IDXN_S + ks, IDXN_S, ulong2(0), true);
                    simdgroup_multiply_accumulate(ga[0][j], a0, bg, ga[0][j]);
                    simdgroup_multiply_accumulate(ua[0][j], a0, bu, ua[0][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // SiLU(gate)·up nos registradores (mesmos elementos nos dois acumuladores)
    // e estágio BF16 [64][IDXN_OS] sobre swg/swu.
    threadgroup bfloat* stage = swg;
    if (active) {
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i) {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_matrix<bfloat, 8, 8> o;
                #pragma unroll
                for (uint e = 0u; e < 2u; ++e) {
                    const float g = float(bfloat(ga[i][j].thread_elements()[e]));
                    const float u = float(bfloat(ua[i][j].thread_elements()[e]));
                    o.thread_elements()[e] = bfloat(prefill_round_bf16(prefill_silu_compiled(g) * u));
                }
                simdgroup_store(o, stage + (sg_m * 16u + i * 8u) * IDXN_OS + sg_n * 32u + j * 8u, IDXN_OS);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint out_row = tid / 4u;
    const uint out_col = (tid % 4u) * 16u;
    if (out_row < valid) {
        device OT* dst = hidden_out + size_t(offset + m0 + out_row) * N + n0 + out_col;
        threadgroup const bfloat* src = stage + out_row * IDXN_OS + out_col;
        #pragma unroll
        for (uint c = 0u; c < 16u; c += 4u) {
            idxn_store4(dst + c, src + c);
        }
    }
}

#define IDXN_GATHER_DUAL_V1_KERNEL(NAME, BITS, XT, OT)                            \
kernel void NAME(                                                                 \
    device const XT* x [[buffer(0)]],                                             \
    device const uint32_t* gate_weight [[buffer(1)]],                             \
    device const uint16_t* gate_scales [[buffer(2)]],                             \
    device const uint16_t* gate_biases [[buffer(3)]],                             \
    device const uint32_t* up_weight [[buffer(4)]],                               \
    device const uint16_t* up_scales [[buffer(5)]],                               \
    device const uint16_t* up_biases [[buffer(6)]],                               \
    device const uint32_t* token_indices [[buffer(7)]],                           \
    device const uint32_t* offsets [[buffer(8)]],                                 \
    device const uint32_t* counts [[buffer(9)]],                                  \
    device const uint2* tiles [[buffer(10)]],                                     \
    device const uint* tile_total [[buffer(11)]],                                 \
    device OT* hidden_out [[buffer(12)]],                                         \
    constant uint& K [[buffer(13)]],                                              \
    constant uint& N [[buffer(14)]],                                              \
    constant uint& GS [[buffer(15)]],                                             \
    uint3 tgid [[threadgroup_position_in_grid]],                                  \
    uint3 tid [[thread_position_in_threadgroup]]) {                               \
    threadgroup bfloat sx[IDXN_BM * IDXN_S];                                      \
    threadgroup bfloat sw[2 * 64 * IDXN_S];                                       \
    idxn_gather_dual_v1<BITS, XT, OT>(                                            \
        x, gate_weight, gate_scales, gate_biases,                                 \
        up_weight, up_scales, up_biases,                                          \
        token_indices, offsets, counts, tiles, tile_total, hidden_out,            \
        sx, sw, sw + 64 * IDXN_S, K, N, GS, tgid, tid.x);                         \
}

IDXN_GATHER_DUAL_V1_KERNEL(k_prefill_idxn_gather_dual_v1_q4, 4u, float, float)
IDXN_GATHER_DUAL_V1_KERNEL(k_prefill_idxn_gather_dual_v1_q8, 8u, float, float)
IDXN_GATHER_DUAL_V1_KERNEL(k_prefill_idxr_gather_dual_bf16_q4, 4u, bfloat, bfloat)
IDXN_GATHER_DUAL_V1_KERNEL(k_prefill_idxr_gather_dual_bf16_q8, 8u, bfloat, bfloat)
#undef IDXN_GATHER_DUAL_V1_KERNEL

/// `gather_qmm_rhs` (down), tile de até 64 linhas × 128 colunas, 8 simdgroups
/// 4x2 com 16 linhas × 64 colunas cada. `XT`/`OT` como no gate/up.
template <uint BITS, typename XT, typename OT>
inline void idxn_gather_v1(
    device const XT* x,
    device const uint32_t* weight,
    device const uint16_t* scales,
    device const uint16_t* biases,
    device const uint32_t* token_indices,
    device const uint32_t* offsets,
    device const uint32_t* counts,
    device const uint2* tiles,
    device const uint* tile_total,
    device OT* y,
    threadgroup bfloat* sx,   // [64][IDXN_S]
    threadgroup bfloat* sw,   // [128][IDXN_S]; também estágio [64][128 + 8]
    uint K,
    uint N,
    uint group_size,
    uint3 tgid,
    uint tid) {
    if (tgid.y >= tile_total[0]) return;
    const uint2 tile = tiles[tgid.y];
    const uint expert = tile.x;
    const uint m0 = tile.y;
    const uint count = counts[expert];
    const uint valid = min(IDXN_BM, count - m0);
    const uint offset = offsets[expert];
    const uint n0 = tgid.x * 128u;
    const uint kpacked = K / (32u / BITS);
    const uint groups = K / group_size;
    device const uint32_t* e_w = weight + size_t(expert) * N * kpacked;
    device const uint16_t* e_s = scales + size_t(expert) * N * groups;
    device const uint16_t* e_b = biases + size_t(expert) * N * groups;

    const uint sg = tid / PREFILL_SIMD;
    const uint sg_m = sg / 2u;          // 0..3 -> 16 linhas
    const uint sg_n = sg % 2u;          // 0..1 -> 64 colunas
    const bool active = sg_m * 16u < valid;
    const bool full = sg_m * 16u + 8u < valid;
    const uint ld_row = tid / 4u;       // 0..63
    const uint ld_col = (tid % 4u) * 8u;
    const bool x_ok = ld_row < valid;
    const uint src = x_ok ? token_indices[offset + m0 + ld_row] : 0u;

    simdgroup_matrix<float, 8, 8> acc[2][8];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            acc[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint k = 0u; k < K; k += IDXN_BK) {
        idxn_load_x8(x, x_ok, src, K, k + ld_col, sx + ld_row * IDXN_S + ld_col);
        idxn_dequant8<BITS>(e_w, e_s, e_b, n0 + ld_row, k + ld_col, kpacked, groups, group_size,
                            sw + ld_row * IDXN_S + ld_col);
        idxn_dequant8<BITS>(e_w, e_s, e_b, n0 + 64u + ld_row, k + ld_col, kpacked, groups, group_size,
                            sw + (64u + ld_row) * IDXN_S + ld_col);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (full) {
            #pragma unroll
            for (uint ks = 0u; ks < IDXN_BK; ks += 8u) {
                simdgroup_matrix<bfloat, 8, 8> a[2];
                simdgroup_load(a[0], sx + (sg_m * 16u) * IDXN_S + ks, IDXN_S);
                simdgroup_load(a[1], sx + (sg_m * 16u + 8u) * IDXN_S + ks, IDXN_S);
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    simdgroup_matrix<bfloat, 8, 8> b;
                    simdgroup_load(b, sw + (sg_n * 64u + j * 8u) * IDXN_S + ks, IDXN_S, ulong2(0), true);
                    simdgroup_multiply_accumulate(acc[0][j], a[0], b, acc[0][j]);
                    simdgroup_multiply_accumulate(acc[1][j], a[1], b, acc[1][j]);
                }
            }
        } else if (active) {
            #pragma unroll
            for (uint ks = 0u; ks < IDXN_BK; ks += 8u) {
                simdgroup_matrix<bfloat, 8, 8> a0;
                simdgroup_load(a0, sx + (sg_m * 16u) * IDXN_S + ks, IDXN_S);
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    simdgroup_matrix<bfloat, 8, 8> b;
                    simdgroup_load(b, sw + (sg_n * 64u + j * 8u) * IDXN_S + ks, IDXN_S, ulong2(0), true);
                    simdgroup_multiply_accumulate(acc[0][j], a0, b, acc[0][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    constexpr uint OS = 128u + 8u;
    threadgroup bfloat* stage = sx;   // sx e sw contíguos; smem tem 64*136 >= 64*36 + 128*36
    if (active) {
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i) {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                simdgroup_matrix<bfloat, 8, 8> o;
                o.thread_elements()[0] = bfloat(acc[i][j].thread_elements()[0]);
                o.thread_elements()[1] = bfloat(acc[i][j].thread_elements()[1]);
                simdgroup_store(o, stage + (sg_m * 16u + i * 8u) * OS + sg_n * 64u + j * 8u, OS);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint out_row = tid / 4u;
    const uint out_col = (tid % 4u) * 32u;
    if (out_row < valid) {
        device OT* dst = y + size_t(offset + m0 + out_row) * N + n0 + out_col;
        threadgroup const bfloat* s = stage + out_row * OS + out_col;
        #pragma unroll
        for (uint c = 0u; c < 32u; c += 4u) {
            idxn_store4(dst + c, s + c);
        }
    }
}

#define IDXN_GATHER_V1_KERNEL(NAME, BITS, XT, OT)                                 \
kernel void NAME(                                                                 \
    device const XT* x [[buffer(0)]],                                             \
    device const uint32_t* weight [[buffer(1)]],                                  \
    device const uint16_t* scales [[buffer(2)]],                                  \
    device const uint16_t* biases [[buffer(3)]],                                  \
    device const uint32_t* token_indices [[buffer(4)]],                           \
    device const uint32_t* offsets [[buffer(5)]],                                 \
    device const uint32_t* counts [[buffer(6)]],                                  \
    device const uint2* tiles [[buffer(7)]],                                      \
    device const uint* tile_total [[buffer(8)]],                                  \
    device OT* y [[buffer(9)]],                                                   \
    constant uint& K [[buffer(10)]],                                              \
    constant uint& N [[buffer(11)]],                                              \
    constant uint& GS [[buffer(12)]],                                             \
    uint3 tgid [[threadgroup_position_in_grid]],                                  \
    uint3 tid [[thread_position_in_threadgroup]]) {                               \
    threadgroup bfloat smem[64 * (128 + 8)]; /* >= 64*IDXN_S + 128*IDXN_S */     \
    idxn_gather_v1<BITS, XT, OT>(                                                 \
        x, weight, scales, biases, token_indices, offsets, counts, tiles,         \
        tile_total, y, smem, smem + 64 * IDXN_S, K, N, GS, tgid, tid.x);          \
}

IDXN_GATHER_V1_KERNEL(k_prefill_idxn_gather_v1_q4, 4u, float, float)
IDXN_GATHER_V1_KERNEL(k_prefill_idxn_gather_v1_q8, 8u, float, float)
IDXN_GATHER_V1_KERNEL(k_prefill_idxr_gather_bf16_q4, 4u, bfloat, bfloat)
IDXN_GATHER_V1_KERNEL(k_prefill_idxr_gather_bf16_q8, 8u, bfloat, bfloat)
#undef IDXN_GATHER_V1_KERNEL

// ------------------------------------------------ qmm denso v1 (BM = 128)

/// Coordenadas (linha, coluna) do primeiro dos 2 elementos que cada lane
/// guarda num `simdgroup_matrix` 8x8 (layout do Apple GPU, como no MLX
/// `steel/gemm/mma.h`); o segundo fica na coluna seguinte.
inline uint2 idxn_frag_coord(uint lane) {
    const uint qid = lane / 4u;
    const uint fm = (qid & 4u) + ((lane / 2u) % 4u);
    const uint fn = (qid & 2u) * 2u + (lane % 2u) * 2u;
    return uint2(fm, fn);
}

/// `qmm_t` com BM=128, BN=64, BK=32: 8 simdgroups 4x2, cada um 32x32.
/// Mesma sequência de MMAs por elemento de `prefill_qmm_main` (K crescente
/// em passos de 8 a partir de 0, sem split-k), mesma desquantização e o
/// mesmo arredondamento acc→bf16→f32 na saída. Exige N % 64 == 0, K % 32 == 0.
template <uint BITS>
inline void idxn_qmm_v1(
    device const float* x,
    device const uint32_t* weight,
    device const uint16_t* scales,
    device const uint16_t* biases,
    device float* y,
    threadgroup bfloat* sx,   // [128][IDXN_S]
    threadgroup bfloat* sw,   // [64][IDXN_S]
    uint K,
    uint N,
    uint M,
    uint group_size,
    uint3 tgid,
    uint tid,
    uint lane) {
    const uint m0 = tgid.y * 128u;
    const uint n0 = tgid.x * 64u;
    const uint kpacked = K / (32u / BITS);
    const uint groups = K / group_size;
    const uint sg = tid / PREFILL_SIMD;
    const uint sg_m = sg / 2u;          // 0..3 -> 32 linhas
    const uint sg_n = sg % 2u;          // 0..1 -> 32 colunas
    const uint ld_row = tid / 4u;       // 0..63
    const uint ld_col = (tid % 4u) * 8u;
    const bool active = m0 + sg_m * 32u < M;
    const bool x0_ok = m0 + ld_row < M;
    const bool x1_ok = m0 + 64u + ld_row < M;

    simdgroup_matrix<float, 8, 8> acc[4][4];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            acc[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint k = 0u; k < K; k += IDXN_BK) {
        idxn_load_x8(x, x0_ok, m0 + ld_row, K, k + ld_col, sx + ld_row * IDXN_S + ld_col);
        idxn_load_x8(x, x1_ok, m0 + 64u + ld_row, K, k + ld_col, sx + (64u + ld_row) * IDXN_S + ld_col);
        idxn_dequant8<BITS>(weight, scales, biases, n0 + ld_row, k + ld_col, kpacked, groups,
                            group_size, sw + ld_row * IDXN_S + ld_col);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            #pragma unroll
            for (uint ks = 0u; ks < IDXN_BK; ks += 8u) {
                simdgroup_matrix<bfloat, 8, 8> a[4];
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    simdgroup_load(a[i], sx + (sg_m * 32u + i * 8u) * IDXN_S + ks, IDXN_S);
                }
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_matrix<bfloat, 8, 8> b;
                    simdgroup_load(b, sw + (sg_n * 32u + j * 8u) * IDXN_S + ks, IDXN_S, ulong2(0), true);
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) {
                        simdgroup_multiply_accumulate(acc[i][j], a[i], b, acc[i][j]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!active) return;
    const uint2 fc = idxn_frag_coord(lane);
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const uint m = m0 + sg_m * 32u + i * 8u + fc.x;
        if (m < M) {
            device float* row = y + size_t(m) * N + n0 + sg_n * 32u + fc.y;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                *((device float2*)(row + j * 8u)) = float2(
                    float(bfloat(acc[i][j].thread_elements()[0])),
                    float(bfloat(acc[i][j].thread_elements()[1])));
            }
        }
    }
}

#define IDXN_QMM_V1_KERNEL(NAME, BITS)                                            \
kernel void NAME(                                                                 \
    device const float* x [[buffer(0)]],                                          \
    device const uint32_t* weight [[buffer(1)]],                                  \
    device const uint16_t* scales [[buffer(2)]],                                  \
    device const uint16_t* biases [[buffer(3)]],                                  \
    device float* y [[buffer(4)]],                                                \
    constant uint& K [[buffer(5)]],                                               \
    constant uint& N [[buffer(6)]],                                               \
    constant uint& M [[buffer(7)]],                                               \
    constant uint& GS [[buffer(8)]],                                              \
    uint3 tgid [[threadgroup_position_in_grid]],                                  \
    uint3 tid [[thread_position_in_threadgroup]],                                 \
    uint lane [[thread_index_in_simdgroup]]) {                                    \
    threadgroup bfloat sx[128 * IDXN_S];                                          \
    threadgroup bfloat sw[64 * IDXN_S];                                           \
    idxn_qmm_v1<BITS>(x, weight, scales, biases, y, sx, sw, K, N, M, GS,          \
                      tgid, tid.x, lane);                                         \
}

IDXN_QMM_V1_KERNEL(k_prefill_idxn_qmm_v1_q4, 4u)
IDXN_QMM_V1_KERNEL(k_prefill_idxn_qmm_v1_q8, 8u)
#undef IDXN_QMM_V1_KERNEL

// ------------------------- GEMM denso BF16 split-k em duas passadas (hc.down)

/// Parcial de uma partição de K de `k_prefill_dense_steel`: tile 64x32, 8
/// simdgroups 4x2 de 16x16, cadeia de MMAs da faixa `[begin, end)` a partir
/// de zero (idêntica ao `part` do kernel original). Escreve f32 exato em
/// `partials[p][m][n]`.
kernel void k_prefill_idxn_dense_part(
    device const bfloat* w [[buffer(0)]],
    device const float*  x [[buffer(1)]],
    device float*        partials [[buffer(2)]],
    constant uint&       K [[buffer(3)]],
    constant uint&       N [[buffer(4)]],
    constant uint&       M [[buffer(5)]],
    constant uint&       partitions [[buffer(6)]],
    constant uint&       partition [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup bfloat sx[64 * IDXN_S];
    threadgroup bfloat sw[32 * IDXN_S];
    const uint tid = tid3.x;
    const uint m0 = tgid.y * 64u;
    const uint n0 = tgid.x * 32u;
    const uint p = tgid.z;
    const uint begin = p * partition;
    const uint end = (p + 1u == partitions) ? K : begin + partition;
    const uint sg = tid / PREFILL_SIMD;
    const uint sg_m = sg / 2u;     // 0..3 -> 16 linhas
    const uint sg_n = sg % 2u;     // 0..1 -> 16 colunas
    const uint ld_row = tid / 4u;  // 0..63
    const uint ld_col = (tid % 4u) * 8u;
    const bool x_ok = m0 + ld_row < M;
    const bool active = m0 + sg_m * 16u < M;

    simdgroup_matrix<float, 8, 8> acc[2][2];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        acc[i][0] = simdgroup_matrix<float, 8, 8>(0.0f);
        acc[i][1] = simdgroup_matrix<float, 8, 8>(0.0f);
    }
    for (uint k = begin; k < end; k += IDXN_BK) {
        idxn_load_x8(x, x_ok, m0 + ld_row, K, k + ld_col, sx + ld_row * IDXN_S + ld_col);
        if (tid < 128u) {
            const uint wr = tid / 4u;   // 0..31
            const device bfloat* wp = w + size_t(n0 + wr) * K + k + ld_col;
            *((threadgroup bfloat4*)(sw + wr * IDXN_S + ld_col)) = *((device const bfloat4*)(wp));
            *((threadgroup bfloat4*)(sw + wr * IDXN_S + ld_col + 4u)) = *((device const bfloat4*)(wp + 4u));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            #pragma unroll
            for (uint ks = 0u; ks < IDXN_BK; ks += 8u) {
                simdgroup_matrix<bfloat, 8, 8> a[2];
                simdgroup_load(a[0], sx + (sg_m * 16u) * IDXN_S + ks, IDXN_S);
                simdgroup_load(a[1], sx + (sg_m * 16u + 8u) * IDXN_S + ks, IDXN_S);
                #pragma unroll
                for (uint j = 0u; j < 2u; ++j) {
                    simdgroup_matrix<bfloat, 8, 8> b;
                    simdgroup_load(b, sw + (sg_n * 16u + j * 8u) * IDXN_S + ks, IDXN_S, ulong2(0), true);
                    simdgroup_multiply_accumulate(acc[0][j], a[0], b, acc[0][j]);
                    simdgroup_multiply_accumulate(acc[1][j], a[1], b, acc[1][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!active) return;
    const uint2 fc = idxn_frag_coord(lane);
    device float* base = partials + size_t(p) * M * N;
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        const uint m = m0 + sg_m * 16u + i * 8u + fc.x;
        if (m < M) {
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                *((device float2*)(base + size_t(m) * N + n0 + sg_n * 16u + j * 8u + fc.y)) =
                    float2(acc[i][j].thread_elements()[0], acc[i][j].thread_elements()[1]);
            }
        }
    }
}

/// `total = 0; total += part[p]` em ordem p = 0..partitions-1, depois
/// acc→bf16→f32, como o epílogo de `k_prefill_dense_steel`.
kernel void k_prefill_idxn_dense_sum(
    device const float* partials [[buffer(0)]],
    device float*       y [[buffer(1)]],
    constant uint&      count [[buffer(2)]],
    constant uint&      partitions [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    float total = 0.0f;
    for (uint p = 0u; p < partitions; ++p) {
        total += partials[size_t(p) * count + gid];
    }
    y[gid] = float(bfloat(total));
}

// ------------------------------------------ hc.up + gate_mean fundidos

/// `up` (Steel sem split-k, K = lowrank) seguido de `k_prefill_hc_gate_mean`
/// sem escrever/reler `gates`: cada threadgroup calcula 64 linhas × 16
/// colunas ocultas dos 4 streams (64 linhas de W_up), estagia os gates em
/// BF16 e faz a média dos streams no epílogo. Mesma cadeia de MMAs por
/// elemento (K crescente em passos de 8 a partir de 0) e mesma aritmética do
/// `gate_mean` (sigmóide BF16, produtos e somas arredondados em ordem s=0..3).
kernel void k_prefill_idxn_hc_up_mean(
    device const bfloat* w [[buffer(0)]],        // [streams*hidden][K]
    device const float*  mix [[buffer(1)]],      // [M][K]
    device const float*  normed [[buffer(2)]],   // [M][streams*hidden]
    device float*        mixed [[buffer(3)]],    // [M][hidden]
    constant uint&       K [[buffer(4)]],
    constant uint&       hidden [[buffer(5)]],
    constant uint&       M [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]]) {
    constexpr uint STREAMS = 4u;
    threadgroup bfloat smem[2 * 64 * IDXN_S];   // sx | sw; depois estágio [64][72]
    threadgroup bfloat* sx = smem;
    threadgroup bfloat* sw = smem + 64 * IDXN_S;
    const uint tid = tid3.x;
    const uint m0 = tgid.y * 64u;
    const uint c0 = tgid.x * 16u;
    const uint flat = STREAMS * hidden;
    const uint sg = tid / PREFILL_SIMD;
    const uint sg_m = sg / 2u;     // 0..3 -> 16 linhas
    const uint sg_n = sg % 2u;     // 0..1 -> 32 linhas de W (2 streams)
    const uint ld_row = tid / 4u;  // 0..63
    const uint ld_col = (tid % 4u) * 8u;
    const bool x_ok = m0 + ld_row < M;
    const bool active = m0 + sg_m * 16u < M;
    const uint w_row = (ld_row / 16u) * hidden + c0 + (ld_row % 16u);

    simdgroup_matrix<float, 8, 8> acc[2][4];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            acc[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    for (uint k = 0u; k < K; k += IDXN_BK) {
        idxn_load_x8(mix, x_ok, m0 + ld_row, K, k + ld_col, sx + ld_row * IDXN_S + ld_col);
        const device bfloat* wp = w + size_t(w_row) * K + k + ld_col;
        *((threadgroup bfloat4*)(sw + ld_row * IDXN_S + ld_col)) = *((device const bfloat4*)(wp));
        *((threadgroup bfloat4*)(sw + ld_row * IDXN_S + ld_col + 4u)) = *((device const bfloat4*)(wp + 4u));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            #pragma unroll
            for (uint ks = 0u; ks < IDXN_BK; ks += 8u) {
                simdgroup_matrix<bfloat, 8, 8> a[2];
                simdgroup_load(a[0], sx + (sg_m * 16u) * IDXN_S + ks, IDXN_S);
                simdgroup_load(a[1], sx + (sg_m * 16u + 8u) * IDXN_S + ks, IDXN_S);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_matrix<bfloat, 8, 8> b;
                    simdgroup_load(b, sw + (sg_n * 32u + j * 8u) * IDXN_S + ks, IDXN_S, ulong2(0), true);
                    simdgroup_multiply_accumulate(acc[0][j], a[0], b, acc[0][j]);
                    simdgroup_multiply_accumulate(acc[1][j], a[1], b, acc[1][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    constexpr uint OS = 64u + 8u;
    threadgroup bfloat* stage = smem;   // [64 linhas][64 = 4 streams x 16]
    if (active) {
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i) {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_matrix<bfloat, 8, 8> o;
                o.thread_elements()[0] = bfloat(acc[i][j].thread_elements()[0]);
                o.thread_elements()[1] = bfloat(acc[i][j].thread_elements()[1]);
                simdgroup_store(o, stage + (sg_m * 16u + i * 8u) * OS + sg_n * 32u + j * 8u, OS);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row = tid / 4u;
    const uint col = (tid % 4u) * 4u;
    const uint m = m0 + row;
    if (m >= M) return;
    device const float* nrow = normed + size_t(m) * flat + c0 + col;
    float4 out_v;
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        float acc_v = prefill_round_bf16(
            prefill_hc_sigmoid_bf16(float(stage[row * OS + col + c])) * nrow[c]);
        #pragma unroll
        for (uint s = 1u; s < STREAMS; ++s) {
            const float g = float(stage[row * OS + s * 16u + col + c]);
            const float prod = prefill_round_bf16(prefill_hc_sigmoid_bf16(g) * nrow[s * hidden + c]);
            acc_v = prefill_round_bf16(acc_v + prod);
        }
        out_v[c] = prefill_round_bf16(acc_v / float(STREAMS));
    }
    *((device float4*)(mixed + size_t(m) * hidden + c0 + col)) = out_v;
}

// ------------- atenção densa GQA8 com até 1264 chaves (cópia do kernel V12)

/// `k_prefill_attention_gqa8` com o buffer de scores maior: 8 x 1268 bf16
/// (20,3 KB) + q_tile (4,2 KB) + kv_tile (8,3 KB) = 32 KB exatos. Cobre o
/// prompt de 1K num chunk só (1025 chaves). Corpo idêntico ao original (só o
/// stride dos scores muda), então a saída é bit a bit igual.
constant constexpr uint IDXN_ATTN8_MAX_KV = 1264;
constant constexpr uint IDXN_ATTN8_SCORE_STRIDE = IDXN_ATTN8_MAX_KV + 4;

kernel void k_prefill_idxn_attention_gqa8x(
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
    threadgroup bfloat scores[PREFILL_ATTN_GQA][IDXN_ATTN8_SCORE_STRIDE];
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
                IDXN_ATTN8_SCORE_STRIDE);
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
            simdgroup_load(p_mat, scores_data + aligned + ks, IDXN_ATTN8_SCORE_STRIDE);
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
            simdgroup_load(p_mat, scores_data + k0 + ks, IDXN_ATTN8_SCORE_STRIDE);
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

// ------- atenção densa GQA8 até 2048 chaves: Q em registradores, K/V direto

/// Mesma aritmética de `k_prefill_attention_gqa8` (8 query heads por
/// threadgroup) para `kv_len <= 2048`: a threadgroup memory guarda só os
/// scores BF16 (8 x 2048 = 32 KB); Q fica em fragmentos nos registradores e
/// K/V são lidos do cache direto para os fragmentos (com máscara de zeros
/// fora da faixa, como o `kv_tile` zerado do original). Os passos de MMA de
/// P·V são os mesmos (blocos de 16 chaves, cauda primeiro), então cada
/// elemento tem a mesma cadeia de somas.
constant constexpr uint IDXN_ATTND_MAX_KV = 2048;

/// Fragmento 8x8 (bf16) de `base[r * stride + c]` para r, c < 8; linhas
/// `r >= valid_rows` viram zero. `transpose`: elemento (i, j) = base[j * stride + i].
inline simdgroup_matrix<bfloat, 8, 8> idxn_frag_masked(
    device const bfloat* base, uint stride, uint valid_rows, bool transpose, uint2 fc) {
    simdgroup_matrix<bfloat, 8, 8> m;
    #pragma unroll
    for (uint e = 0u; e < 2u; ++e) {
        const uint i = fc.x;
        const uint j = fc.y + e;
        const uint r = transpose ? j : i;
        const uint c = transpose ? i : j;
        m.thread_elements()[e] = (r < valid_rows) ? base[r * stride + c] : bfloat(0.0bf);
    }
    return m;
}

kernel void k_prefill_idxn_attention_gqa8d(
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
    const uint row = group / kv_heads;
    const uint kv_head = group - row * kv_heads;
    const uint head0 = kv_head * PREFILL_ATTN_GQA;
    const uint offset = kv_len - rows;
    const uint visible = offset + row + 1u;
    const uint kv_offset = kv_head * PREFILL_HEAD_DIM;
    const uint kv_stride = kv_heads * PREFILL_HEAD_DIM;
    const uint sg = tid / PREFILL_SIMD;
    const uint lane = tid % PREFILL_SIMD;
    const uint2 fc = idxn_frag_coord(lane);

    threadgroup bfloat scores[PREFILL_ATTN_GQA][IDXN_ATTND_MAX_KV];
    threadgroup bfloat* scores_data = &scores[0][0];

    device const bfloat* k_bf16 = (device const bfloat*)kcache + kv_offset;
    device const bfloat* v_bf16 = (device const bfloat*)vcache + kv_offset;

    // 1. Scores: bloco de 32 chaves por iteração, 8 por simdgroup; Q[8][256]
    // escalado (BF16) em 32 fragmentos por lane.
    {
        const float scale_bf16 = prefill_round_bf16(scale);
        simdgroup_matrix<bfloat, 8, 8> qf[PREFILL_HEAD_DIM / 8u];
        device const float* qrow = q + size_t(row * heads + head0 + fc.x) * PREFILL_HEAD_DIM;
        #pragma unroll
        for (uint d = 0u; d < PREFILL_HEAD_DIM / 8u; ++d) {
            qf[d].thread_elements()[0] = bfloat(prefill_round_bf16(scale_bf16 * qrow[d * 8u + fc.y]));
            qf[d].thread_elements()[1] = bfloat(prefill_round_bf16(scale_bf16 * qrow[d * 8u + fc.y + 1u]));
        }
        for (uint kb = sg * 8u; kb < visible; kb += 32u) {
            const uint valid = min(8u, visible - kb);
            device const bfloat* kp = k_bf16 + size_t(kb) * kv_stride;
            simdgroup_matrix<float, 8, 8> acc(0.0f);
            if (valid == 8u) {
                #pragma unroll
                for (uint d = 0u; d < PREFILL_HEAD_DIM / 8u; ++d) {
                    simdgroup_matrix<bfloat, 8, 8> b;
                    simdgroup_load(b, kp + d * 8u, kv_stride, ulong2(0), true);
                    simdgroup_multiply_accumulate(acc, qf[d], b, acc);
                }
            } else {
                #pragma unroll
                for (uint d = 0u; d < PREFILL_HEAD_DIM / 8u; ++d) {
                    simdgroup_matrix<bfloat, 8, 8> b = idxn_frag_masked(kp + d * 8u, kv_stride, valid, true, fc);
                    simdgroup_multiply_accumulate(acc, qf[d], b, acc);
                }
            }
            simdgroup_matrix<bfloat, 8, 8> rounded;
            rounded.thread_elements()[0] = bfloat(acc.thread_elements()[0]);
            rounded.thread_elements()[1] = bfloat(acc.thread_elements()[1]);
            simdgroup_store(rounded, scores_data + kb, IDXN_ATTND_MAX_KV);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Softmax: idêntico ao kernel GQA8 (2 heads por simdgroup).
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
        const uint pad_end = ((visible + 15u) / 16u) * 16u;
        for (uint t = visible + lane; t < pad_end; t += PREFILL_SIMD) {
            scores[h][t] = bfloat(0.0bf);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. P·V: mesmos passos do GQA8 (cauda de kv_len % 16 primeiro, depois
    // blocos de 16 até head_end, dois passos de 8 chaves por bloco); V fora
    // da faixa do bloco vira zero.
    simdgroup_matrix<float, 8, 8> out_acc[8];
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        out_acc[j] = simdgroup_matrix<float, 8, 8>(0.0f);
    }
    const uint aligned = kv_len - (kv_len % 16u);
    const uint tail_end = min(kv_len, visible);
    if (aligned < tail_end) {
        for (uint ks = 0u; ks < 16u; ks += 8u) {
            if (aligned + ks >= tail_end) break;
            simdgroup_matrix<bfloat, 8, 8> p_mat;
            simdgroup_load(p_mat, scores_data + aligned + ks, IDXN_ATTND_MAX_KV);
            const uint kb = aligned + ks;
            const uint valid = min(8u, tail_end - kb);
            device const bfloat* vp = v_bf16 + size_t(kb) * kv_stride + sg * 64u;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                simdgroup_matrix<bfloat, 8, 8> v_mat;
                if (valid == 8u) {
                    simdgroup_load(v_mat, vp + j * 8u, kv_stride);
                } else {
                    v_mat = idxn_frag_masked(vp + j * 8u, kv_stride, valid, false, fc);
                }
                simdgroup_multiply_accumulate(out_acc[j], p_mat, v_mat, out_acc[j]);
            }
        }
    }
    const uint head_end = min(aligned, visible);
    for (uint k0 = 0u; k0 < head_end; k0 += PREFILL_ATTN_BK) {
        #pragma unroll
        for (uint ks = 0u; ks < PREFILL_ATTN_BK; ks += 8u) {
            simdgroup_matrix<bfloat, 8, 8> p_mat;
            simdgroup_load(p_mat, scores_data + k0 + ks, IDXN_ATTND_MAX_KV);
            const uint kb = k0 + ks;
            const uint valid = (kb < head_end) ? min(8u, head_end - kb) : 0u;
            device const bfloat* vp = v_bf16 + size_t(kb) * kv_stride + sg * 64u;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                simdgroup_matrix<bfloat, 8, 8> v_mat;
                if (valid == 8u) {
                    simdgroup_load(v_mat, vp + j * 8u, kv_stride);
                } else {
                    v_mat = idxn_frag_masked(vp + j * 8u, kv_stride, valid, false, fc);
                }
                simdgroup_multiply_accumulate(out_acc[j], p_mat, v_mat, out_acc[j]);
            }
        }
    }

    // 4. Saída: acc→bf16→f32, direto dos fragmentos (linha = head).
    device float* orow = out + size_t(row * heads + head0 + fc.x) * PREFILL_HEAD_DIM + sg * 64u + fc.y;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        *((device float2*)(orow + j * 8u)) = float2(
            float(bfloat(out_acc[j].thread_elements()[0])),
            float(bfloat(out_acc[j].thread_elements()[1])));
    }
}

// --------------------------------- scan GDN do prefill (estado em registradores)

/// `k_gdn_recurrence` sem checkpoints, para o prefill em lote: o estado da
/// coluna `(head, dv)` (4 floats por lane) fica em registradores durante as
/// `rows` linhas e volta à memória no fim; as entradas da linha seguinte são
/// lidas antes da conta da linha atual. Mesmas operações, na mesma ordem
/// (`s * g`, `fma(s, k, kv)`, `simd_sum`, `(v - kv) * beta`, `fma(k, delta, s)`,
/// `fma(s, q, out)`, `simd_sum`, `gdn_round_bf16`), então a saída e o estado
/// final são bit a bit iguais. Usa as constantes `GDN_*` e `gdn_round_bf16`
/// de `k_gdn_pre.metal` (mesma translation unit).
kernel void k_prefill_idxn_gdn_scan(
    device const float* q       [[buffer(0)]],
    device const float* k       [[buffer(1)]],
    device const float* v       [[buffer(2)]],
    device const float* g       [[buffer(3)]],
    device const float* beta    [[buffer(4)]],
    device float*       state   [[buffer(5)]],
    device float*       y       [[buffer(6)]],
    constant uint&      rows    [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg_index [[simdgroup_index_in_threadgroup]],
    uint sg_count [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint column = tgid * sg_count + sg_index;   // (head, dv)
    const uint head = column / GDN_HEAD_DIM;
    const uint dv = column % GDN_HEAD_DIM;
    const uint qk_head = head / 2u;
    const uint start = lane * 4u;
    const uint state_base = (head * GDN_HEAD_DIM + dv) * GDN_HEAD_DIM + start;

    float4 s = *((device const float4*)(state + state_base));
    if (rows == 0u) return;

    uint qk_base = qk_head * GDN_HEAD_DIM + start;
    float4 kk = *((device const float4*)(k + qk_base));
    float4 qq = *((device const float4*)(q + qk_base));
    float decay = g[head];
    float b = beta[head];
    float vv = v[head * GDN_HEAD_DIM + dv];
    for (uint row = 0u; row < rows; ++row) {
        // Entradas da próxima linha (independentes do estado).
        const uint nrow = min(row + 1u, rows - 1u);
        const uint nqk = nrow * GDN_KEY_DIM + qk_head * GDN_HEAD_DIM + start;
        const float4 nk = *((device const float4*)(k + nqk));
        const float4 nq = *((device const float4*)(q + nqk));
        const float ndecay = g[nrow * GDN_VALUE_HEADS + head];
        const float nb = beta[nrow * GDN_VALUE_HEADS + head];
        const float nv = v[nrow * GDN_VALUE_DIM + head * GDN_HEAD_DIM + dv];

        float kv = 0.0f;
        s[0] = s[0] * decay; kv = fma(s[0], kk[0], kv);
        s[1] = s[1] * decay; kv = fma(s[1], kk[1], kv);
        s[2] = s[2] * decay; kv = fma(s[2], kk[2], kv);
        s[3] = s[3] * decay; kv = fma(s[3], kk[3], kv);
        const float kv_sum = simd_sum(kv);
        const float delta = (vv - kv_sum) * b;
        float out = 0.0f;
        s[0] = fma(kk[0], delta, s[0]); out = fma(s[0], qq[0], out);
        s[1] = fma(kk[1], delta, s[1]); out = fma(s[1], qq[1], out);
        s[2] = fma(kk[2], delta, s[2]); out = fma(s[2], qq[2], out);
        s[3] = fma(kk[3], delta, s[3]); out = fma(s[3], qq[3], out);
        y[row * GDN_VALUE_DIM + head * GDN_HEAD_DIM + dv] = gdn_round_bf16(simd_sum(out));

        kk = nk; qq = nq; decay = ndecay; b = nb; vv = nv;
    }
    *((device float4*)(state + state_base)) = s;
}

// ------------------------------------- conv1d GDN do prefill (paralela em T)

/// `k_gdn_conv1d` com um thread por `(linha, canal)`: a saída da linha `r`
/// depende só das entradas `r-3..r` (estado do chunk anterior para r < 3),
/// com os 4 taps somados na mesma ordem. O estado novo (3 últimas entradas)
/// é escrito depois por `k_prefill_idxn_gdn_conv_state`. Constantes e
/// helpers de `k_gdn_pre.metal` (mesma translation unit).
kernel void k_prefill_idxn_gdn_conv_rows(
    device const float*    qkv    [[buffer(0)]],
    device const uint32_t* weight [[buffer(1)]],
    device const float*    state  [[buffer(2)]],
    device float*          out    [[buffer(3)]],
    constant uint&         rows   [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint channel = gid.x;
    const uint row = gid.y;
    if (channel >= GDN_CONV_DIM || row >= rows) return;
    float acc = 0.0f;
    #pragma unroll
    for (uint tap = 0u; tap < GDN_CONV_KERNEL; ++tap) {
        const uint source = row + tap;
        const float input = source < GDN_CONV_KERNEL - 1u
            ? state[source * GDN_CONV_DIM + channel]
            : qkv[(source - (GDN_CONV_KERNEL - 1u)) * GDN_CONV_DIM + channel];
        const float w = gdn_bf16_element(weight, channel * GDN_CONV_KERNEL + tap);
        acc += input * w;
    }
    out[row * GDN_CONV_DIM + channel] = gdn_round_bf16(acc);
}

/// Últimas três linhas de concat(estado antigo, qkv), como o fim do
/// `k_gdn_conv1d` (rows >= 3 no prefill em lote: só cópia de `qkv`).
kernel void k_prefill_idxn_gdn_conv_state(
    device const float* qkv   [[buffer(0)]],
    device float*       state [[buffer(1)]],
    constant uint&      rows  [[buffer(2)]],
    uint channel [[thread_position_in_grid]])
{
    if (channel >= GDN_CONV_DIM) return;
    #pragma unroll
    for (uint target = 0u; target < GDN_CONV_KERNEL - 1u; ++target) {
        const uint source = rows + target;
        state[target * GDN_CONV_DIM + channel] = source < GDN_CONV_KERNEL - 1u
            ? state[source * GDN_CONV_DIM + channel]
            : qkv[(source - (GDN_CONV_KERNEL - 1u)) * GDN_CONV_DIM + channel];
    }
}

// ------------------------------------------- IDXr: ativações bf16 no MoE

/// `x` (f32) -> bf16, `bfloat(float)` (RNE), o mesmo arredondamento que a
/// carga de `x` dentro dos kernels IDXn faz. 4 elementos por thread.
kernel void k_prefill_idxr_f32_to_bf16(
    device const float* x [[buffer(0)]],
    device bfloat* y [[buffer(1)]],
    constant uint& n4 [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= n4) return;
    const float4 v = ((device const float4*)x)[gid];
    ((device bfloat4*)y)[gid] = bfloat4(bfloat(v.x), bfloat(v.y), bfloat(v.z), bfloat(v.w));
}

/// `k_prefill_moe_combine` com as saídas dos experts em bf16 (o valor é o
/// mesmo `float(bfloat(acc))` que o caminho f32 grava).
kernel void k_prefill_idxr_moe_combine_bf16(
    device const bfloat* experts [[buffer(0)]],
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
            weights[output * top_k + slot] * float(experts[size_t(pair) * hidden + column]));
        accumulator = prefill_round_bf16(accumulator + term);
    }
    const float shared_term = prefill_round_bf16(
        gain[output] * shared[size_t(output) * hidden + column]);
    y[size_t(output) * hidden + column] = prefill_round_bf16(accumulator + shared_term);
}

// ------------------------------- IDXr: scan GDN do prefill em blocos de lanes

/// Scan GDN com `32 / LPC` colunas `(head, dv)` por simdgroup e `LPC` lanes
/// por coluna (`EPL = 128 / LPC` elementos do estado por lane). Em vez de duas
/// `simd_sum` de 32 lanes por linha (10 shuffles), cada lane soma os seus
/// grupos de 4 elementos numa árvore local e só `log2(LPC)` shuffles cruzam
/// lanes. A árvore reproduz a borboleta xor 1, 2, 4, 8, 16 do `simd_sum`
/// (achado da IDXq: `simd_sum` == borboleta xor no M3 Max): o grupo `j` da
/// lane `l` é a antiga lane `l * NG + j`, os níveis xor 1..NG/2 viram somas
/// locais em pares e os demais viram `simd_shuffle_xor` 1..LPC/2. Cada soma
/// tem os mesmos operandos na mesma ordem (a adição é comutativa), então a
/// saída deve ser bit a bit igual ao `k_prefill_idxn_gdn_scan`; o teste de
/// identidade do motor confere.
template <uint LPC>
inline float idxr_lane_tree(thread const float* c) {
    constexpr uint NG = GDN_HEAD_DIM / LPC / 4u;
    if (NG == 1u) {
        return c[0];
    } else if (NG == 2u) {
        return c[0] + c[1];
    } else if (NG == 4u) {
        return (c[0] + c[1]) + (c[2] + c[3]);
    } else {
        return ((c[0] + c[1]) + (c[2] + c[3])) + ((c[4] + c[5]) + (c[6] + c[7]));
    }
}

template <uint LPC>
inline float idxr_cross_sum(float r) {
    #pragma unroll
    for (uint m = 1u; m < LPC; m <<= 1u) {
        r = r + simd_shuffle_xor(r, ushort(m));
    }
    return r;
}

template <uint LPC>
inline void idxr_gdn_scan(
    device const float* q,
    device const float* k,
    device const float* v,
    device const float* g,
    device const float* beta,
    device float* state,
    device float* y,
    uint rows,
    uint simd_global,
    uint lane) {
    constexpr uint EPL = GDN_HEAD_DIM / LPC;
    constexpr uint NG = EPL / 4u;
    constexpr uint CPS = 32u / LPC;
    const uint sub = lane / LPC;
    const uint l = lane % LPC;
    const uint column = simd_global * CPS + sub;     // (head, dv); CPS | 128
    const uint head = column / GDN_HEAD_DIM;
    const uint dv = column % GDN_HEAD_DIM;
    const uint qk_head = head / 2u;
    const uint start = l * EPL;
    const uint state_base = (head * GDN_HEAD_DIM + dv) * GDN_HEAD_DIM + start;

    float4 s[NG];
    #pragma unroll
    for (uint j = 0u; j < NG; ++j) {
        s[j] = *((device const float4*)(state + state_base + 4u * j));
    }
    if (rows == 0u) return;

    float4 kk[NG];
    float4 qq[NG];
    const uint qk0 = qk_head * GDN_HEAD_DIM + start;
    #pragma unroll
    for (uint j = 0u; j < NG; ++j) {
        kk[j] = *((device const float4*)(k + qk0 + 4u * j));
        qq[j] = *((device const float4*)(q + qk0 + 4u * j));
    }
    float decay = g[head];
    float b = beta[head];
    float vv = v[head * GDN_HEAD_DIM + dv];
    for (uint row = 0u; row < rows; ++row) {
        const uint nrow = min(row + 1u, rows - 1u);
        const uint nqk = nrow * GDN_KEY_DIM + qk0;
        float4 nk[NG];
        float4 nq[NG];
        #pragma unroll
        for (uint j = 0u; j < NG; ++j) {
            nk[j] = *((device const float4*)(k + nqk + 4u * j));
            nq[j] = *((device const float4*)(q + nqk + 4u * j));
        }
        const float ndecay = g[nrow * GDN_VALUE_HEADS + head];
        const float nb = beta[nrow * GDN_VALUE_HEADS + head];
        const float nv = v[nrow * GDN_VALUE_DIM + head * GDN_HEAD_DIM + dv];

        float c[NG];
        #pragma unroll
        for (uint j = 0u; j < NG; ++j) {
            float kv = 0.0f;
            s[j][0] = s[j][0] * decay; kv = fma(s[j][0], kk[j][0], kv);
            s[j][1] = s[j][1] * decay; kv = fma(s[j][1], kk[j][1], kv);
            s[j][2] = s[j][2] * decay; kv = fma(s[j][2], kk[j][2], kv);
            s[j][3] = s[j][3] * decay; kv = fma(s[j][3], kk[j][3], kv);
            c[j] = kv;
        }
        const float kv_sum = idxr_cross_sum<LPC>(idxr_lane_tree<LPC>(c));
        const float delta = (vv - kv_sum) * b;
        #pragma unroll
        for (uint j = 0u; j < NG; ++j) {
            float out = 0.0f;
            s[j][0] = fma(kk[j][0], delta, s[j][0]); out = fma(s[j][0], qq[j][0], out);
            s[j][1] = fma(kk[j][1], delta, s[j][1]); out = fma(s[j][1], qq[j][1], out);
            s[j][2] = fma(kk[j][2], delta, s[j][2]); out = fma(s[j][2], qq[j][2], out);
            s[j][3] = fma(kk[j][3], delta, s[j][3]); out = fma(s[j][3], qq[j][3], out);
            c[j] = out;
        }
        const float o = idxr_cross_sum<LPC>(idxr_lane_tree<LPC>(c));
        if (l == 0u) {
            y[row * GDN_VALUE_DIM + head * GDN_HEAD_DIM + dv] = gdn_round_bf16(o);
        }
        #pragma unroll
        for (uint j = 0u; j < NG; ++j) {
            kk[j] = nk[j];
            qq[j] = nq[j];
        }
        decay = ndecay; b = nb; vv = nv;
    }
    #pragma unroll
    for (uint j = 0u; j < NG; ++j) {
        *((device float4*)(state + state_base + 4u * j)) = s[j];
    }
}

#define IDXR_GDN_SCAN_KERNEL(NAME, LPC)                                           \
kernel void NAME(                                                                 \
    device const float* q       [[buffer(0)]],                                    \
    device const float* k       [[buffer(1)]],                                    \
    device const float* v       [[buffer(2)]],                                    \
    device const float* g       [[buffer(3)]],                                    \
    device const float* beta    [[buffer(4)]],                                    \
    device float*       state   [[buffer(5)]],                                    \
    device float*       y       [[buffer(6)]],                                    \
    constant uint&      rows    [[buffer(7)]],                                    \
    uint tgid [[threadgroup_position_in_grid]],                                   \
    uint sg_index [[simdgroup_index_in_threadgroup]],                             \
    uint sg_count [[simdgroups_per_threadgroup]],                                 \
    uint lane [[thread_index_in_simdgroup]]) {                                    \
    idxr_gdn_scan<LPC>(q, k, v, g, beta, state, y, rows,                          \
                       tgid * sg_count + sg_index, lane);                         \
}

IDXR_GDN_SCAN_KERNEL(k_prefill_idxr_gdn_scan_l8, 8u)
IDXR_GDN_SCAN_KERNEL(k_prefill_idxr_gdn_scan_l16, 16u)
IDXR_GDN_SCAN_KERNEL(k_prefill_idxr_gdn_scan_l4, 4u)
#undef IDXR_GDN_SCAN_KERNEL
