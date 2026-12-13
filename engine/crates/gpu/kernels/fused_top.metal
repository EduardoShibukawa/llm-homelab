// V11b — Profile-guided Top Head fusions:
//   1. `k_fused_lm_head_argmax`: fuses q8/g64 `lm_head` qmv_fast + argmax block
//      pass 1 (eliminates re-reading the 1 MB logits buffer from DRAM while still
//      materializing full logits for `LmEngine`).
//   2. `k_fused_lm_head_topk` + `k_fused_topk_reduce`: deterministic fused top-k
//      directly inside `lm_head` (zero atomics).
// Owner: V11b (plan V1 §V11b).

#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)

constant constexpr uint FTOP_SIMD = 32;
constant constexpr uint FTOP_NSG = 4;
constant constexpr uint FTOP_ROWS_PER_SG = 4;
constant constexpr uint FTOP_SUBTILE_ROWS = FTOP_NSG * FTOP_ROWS_PER_SG; // 16
constant constexpr uint FTOP_SUBTILES = 64;
constant constexpr uint FTOP_ROWS_PER_TG = FTOP_SUBTILE_ROWS * FTOP_SUBTILES; // 1024
constant constexpr uint FTOP_SENTINEL = 0xFFFFFFFFu;
constant constexpr uint FTOP_MAX_K = 32;

inline float ftop_round_bf16(float value) {
    if (isnan(value)) return value;
    const uint bits = as_type<uint>(value);
    const uint lsb = (bits >> 16) & 1u;
    return as_type<float>((bits + (0x7FFFu + lsb)) & 0xFFFF0000u);
}

inline float ftop_bf16_at(device const uint32_t* packed, size_t index) {
    const uint word = packed[index >> 1];
    return (index & 1u) != 0u ? as_type<float>(word & 0xFFFF0000u)
                              : as_type<float>(word << 16);
}

/// Exact total order matching `blk_top::top_argmax_better` / `greedy_token`.
inline bool ftop_better(float v, uint i, float bv, uint bi) {
    const bool v_nan0 = (i == 0u) && isnan(v);
    const bool bv_nan0 = (bi == 0u) && isnan(bv);
    if (bv_nan0) return false;
    if (v_nan0) return true;
    if (isnan(v)) return false;
    if (isnan(bv)) return true;
    if (v > bv) return true;
    if (v < bv) return false;
    return i < bi;
}

/// Fused q8/g64 `lm_head` + argmax pass 1 (writes full `logits[vocab]` AND
/// per-chunk `(cand_val[tgid], cand_idx[tgid])` for `k_argmax_reduce`).
///
/// Grid: `ceil(vocab / 1024)` = 243 threadgroups (<= 256 chunks!), 128 threads
/// (4 simdgroups). Caches `x[2048]` in threadgroup memory (8 KB) once per TG.
kernel void k_fused_lm_head_argmax(
    device const float*    x          [[buffer(0)]],
    device const uint32_t* w          [[buffer(1)]],
    device const uint32_t* scales     [[buffer(2)]],
    device const uint32_t* biases     [[buffer(3)]],
    device float*          logits     [[buffer(4)]],
    device float*          cand_val   [[buffer(5)]],
    device uint32_t*       cand_idx   [[buffer(6)]],
    constant uint32_t&     in_size    [[buffer(7)]],
    constant uint32_t&     vocab      [[buffer(8)]],
    constant uint32_t&     group_size [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sl [[thread_index_in_simdgroup]]) {
    constexpr uint VPT = 8;
    constexpr uint BLOCK = VPT * FTOP_SIMD;    // 256
    constexpr uint BLOCK_WORDS = BLOCK / 4u;   // 64

    const uint tid = sg * FTOP_SIMD + sl;
    const uint words_per_row = in_size / 4u;
    const uint groups_per_row = in_size / group_size;
    const uint scale_step = group_size / VPT;
    const uint lane_group = sl / scale_step;

    threadgroup float tg_best_val[FTOP_NSG];
    threadgroup uint  tg_best_idx[FTOP_NSG];

    const uint tg_row0 = tgid * FTOP_ROWS_PER_TG;
    float best_val = -INFINITY;
    uint best_idx = FTOP_SENTINEL;

    for (uint sub = 0u; sub < FTOP_SUBTILES; ++sub) {
        const uint out_row = tg_row0 + sub * FTOP_SUBTILE_ROWS + sg * FTOP_ROWS_PER_SG;
        if (out_row >= vocab) break;
        const uint valid_rows = min(FTOP_ROWS_PER_SG, vocab - out_row);
        device const uint32_t* wl =
            w + size_t(out_row) * words_per_row + size_t(sl) * 2u;
        device const float* xv = x + size_t(sl) * VPT;

        float res[FTOP_ROWS_PER_SG] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint k = 0u; k < in_size; k += BLOCK) {
            float x_thread[VPT];
            float sum = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < VPT; ++i) {
                const float v = ftop_round_bf16(xv[i]);
                x_thread[i] = v;
                sum += v;
            }
            const uint g_pass = k / group_size;
            if (valid_rows == FTOP_ROWS_PER_SG) {
                #pragma unroll
                for (uint row = 0u; row < FTOP_ROWS_PER_SG; ++row) {
                    const device uint32_t* wr = wl + size_t(row) * words_per_row;
                    const size_t g_idx = size_t(out_row + row) * groups_per_row + g_pass + lane_group;
                    const float s = ftop_bf16_at(scales, g_idx);
                    const float b = ftop_bf16_at(biases, g_idx);
                    const uint w0 = wr[0];
                    const uint w1 = wr[1];
                    float accum = 0.0f;
                    accum = fma(x_thread[0], float(w0 & 0xFFu), accum);
                    accum = fma(x_thread[1], float((w0 >> 8u) & 0xFFu), accum);
                    accum = fma(x_thread[2], float((w0 >> 16u) & 0xFFu), accum);
                    accum = fma(x_thread[3], float((w0 >> 24u) & 0xFFu), accum);
                    accum = fma(x_thread[4], float(w1 & 0xFFu), accum);
                    accum = fma(x_thread[5], float((w1 >> 8u) & 0xFFu), accum);
                    accum = fma(x_thread[6], float((w1 >> 16u) & 0xFFu), accum);
                    accum = fma(x_thread[7], float((w1 >> 24u) & 0xFFu), accum);
                    res[row] += fma(s, accum, sum * b);
                }
            } else {
                for (uint row = 0u; row < valid_rows; ++row) {
                    const device uint32_t* wr = wl + size_t(row) * words_per_row;
                    const size_t g_idx = size_t(out_row + row) * groups_per_row + g_pass + lane_group;
                    const float s = ftop_bf16_at(scales, g_idx);
                    const float b = ftop_bf16_at(biases, g_idx);
                    const uint w0 = wr[0];
                    const uint w1 = wr[1];
                    float accum = 0.0f;
                    accum = fma(x_thread[0], float(w0 & 0xFFu), accum);
                    accum = fma(x_thread[1], float((w0 >> 8u) & 0xFFu), accum);
                    accum = fma(x_thread[2], float((w0 >> 16u) & 0xFFu), accum);
                    accum = fma(x_thread[3], float((w0 >> 24u) & 0xFFu), accum);
                    accum = fma(x_thread[4], float(w1 & 0xFFu), accum);
                    accum = fma(x_thread[5], float((w1 >> 8u) & 0xFFu), accum);
                    accum = fma(x_thread[6], float((w1 >> 16u) & 0xFFu), accum);
                    accum = fma(x_thread[7], float((w1 >> 24u) & 0xFFu), accum);
                    res[row] += fma(s, accum, sum * b);
                }
            }
            xv += BLOCK;
            wl += BLOCK_WORDS;
        }

        #pragma unroll
        for (uint row = 0u; row < FTOP_ROWS_PER_SG; ++row) {
            const float total = simd_sum(res[row]);
            if (sl == 0u && row < valid_rows) {
                const uint idx = out_row + row;
                const float val = ftop_round_bf16(total);
                logits[idx] = val;
                if (ftop_better(val, idx, best_val, best_idx)) {
                    best_val = val;
                    best_idx = idx;
                }
            }
        }
    }

    if (sl == 0u) {
        tg_best_val[sg] = best_val;
        tg_best_idx[sg] = best_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float win_val = tg_best_val[0];
        uint win_idx = tg_best_idx[0];
        #pragma unroll
        for (uint s = 1u; s < FTOP_NSG; ++s) {
            if (ftop_better(tg_best_val[s], tg_best_idx[s], win_val, win_idx)) {
                win_val = tg_best_val[s];
                win_idx = tg_best_idx[s];
            }
        }
        cand_val[tgid] = win_val;
        cand_idx[tgid] = win_idx;
    }
}

/// Fused q8/g64 `lm_head` + deterministic top-k pass 1 (k <= 32, zero atomics).
/// Optionally writes full `logits` when `write_logits != 0`.
kernel void k_fused_lm_head_topk(
    device const float*    x            [[buffer(0)]],
    device const uint32_t* w            [[buffer(1)]],
    device const uint32_t* scales       [[buffer(2)]],
    device const uint32_t* biases       [[buffer(3)]],
    device float*          logits       [[buffer(4)]],
    device float*          tile_vals    [[buffer(5)]],
    device uint32_t*       tile_idxs    [[buffer(6)]],
    constant uint32_t&     in_size      [[buffer(7)]],
    constant uint32_t&     vocab        [[buffer(8)]],
    constant uint32_t&     group_size   [[buffer(9)]],
    constant uint32_t&     top_k        [[buffer(10)]],
    constant uint32_t&     write_logits [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sl [[thread_index_in_simdgroup]]) {
    constexpr uint VPT = 8;
    constexpr uint BLOCK = VPT * FTOP_SIMD;
    constexpr uint BLOCK_WORDS = BLOCK / 4u;

    const uint tid = sg * FTOP_SIMD + sl;
    const uint words_per_row = in_size / 4u;
    const uint groups_per_row = in_size / group_size;
    const uint scale_step = group_size / VPT;
    const uint lane_group = sl / scale_step;

    threadgroup float x_sh[2048];
    threadgroup float sg_vals[FTOP_NSG][FTOP_MAX_K];
    threadgroup uint  sg_idxs[FTOP_NSG][FTOP_MAX_K];

    for (uint i = tid; i < in_size; i += FTOP_NSG * FTOP_SIMD) {
        x_sh[i] = ftop_round_bf16(x[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_vals[FTOP_MAX_K];
    uint  local_idxs[FTOP_MAX_K];
    if (sl == 0u) {
        for (uint i = 0u; i < top_k; ++i) {
            local_vals[i] = -INFINITY;
            local_idxs[i] = FTOP_SENTINEL;
        }
    }

    const uint tg_row0 = tgid * FTOP_ROWS_PER_TG;
    for (uint sub = 0u; sub < FTOP_SUBTILES; ++sub) {
        const uint out_row = tg_row0 + sub * FTOP_SUBTILE_ROWS + sg * FTOP_ROWS_PER_SG;
        if (out_row >= vocab) break;
        const uint valid_rows = min(FTOP_ROWS_PER_SG, vocab - out_row);
        device const uint32_t* wl =
            w + size_t(out_row) * words_per_row + size_t(sl) * 2u;

        float res[FTOP_ROWS_PER_SG] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint k = 0u; k < in_size; k += BLOCK) {
            const uint xbase = k + sl * VPT;
            float x_thread[VPT];
            float sum = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < VPT; ++i) {
                const float xv = x_sh[xbase + i];
                x_thread[i] = xv;
                sum += xv;
            }
            const uint g_pass = k / group_size;
            #pragma unroll
            for (uint row = 0u; row < FTOP_ROWS_PER_SG; ++row) {
                if (row < valid_rows) {
                    const device uint32_t* wr = wl + size_t(row) * words_per_row;
                    const size_t g_idx = size_t(out_row + row) * groups_per_row + g_pass + lane_group;
                    const float s = ftop_bf16_at(scales, g_idx);
                    const float b = ftop_bf16_at(biases, g_idx);
                    const uint w0 = wr[0];
                    const uint w1 = wr[1];
                    float accum = 0.0f;
                    accum = fma(x_thread[0], float(w0 & 0xFFu), accum);
                    accum = fma(x_thread[1], float((w0 >> 8u) & 0xFFu), accum);
                    accum = fma(x_thread[2], float((w0 >> 16u) & 0xFFu), accum);
                    accum = fma(x_thread[3], float((w0 >> 24u) & 0xFFu), accum);
                    accum = fma(x_thread[4], float(w1 & 0xFFu), accum);
                    accum = fma(x_thread[5], float((w1 >> 8u) & 0xFFu), accum);
                    accum = fma(x_thread[6], float((w1 >> 16u) & 0xFFu), accum);
                    accum = fma(x_thread[7], float((w1 >> 24u) & 0xFFu), accum);
                    res[row] += fma(s, accum, sum * b);
                }
            }
            wl += BLOCK_WORDS;
        }

        #pragma unroll
        for (uint row = 0u; row < FTOP_ROWS_PER_SG; ++row) {
            const float total = simd_sum(res[row]);
            if (sl == 0u && row < valid_rows) {
                const uint idx = out_row + row;
                const float val = ftop_round_bf16(total);
                if (write_logits != 0u) logits[idx] = val;
                if (ftop_better(val, idx, local_vals[top_k - 1u], local_idxs[top_k - 1u])) {
                    uint pos = top_k - 1u;
                    while (pos > 0u && ftop_better(val, idx, local_vals[pos - 1u], local_idxs[pos - 1u])) {
                        local_vals[pos] = local_vals[pos - 1u];
                        local_idxs[pos] = local_idxs[pos - 1u];
                        --pos;
                    }
                    local_vals[pos] = val;
                    local_idxs[pos] = idx;
                }
            }
        }
    }

    if (sl == 0u) {
        for (uint i = 0u; i < top_k; ++i) {
            sg_vals[sg][i] = local_vals[i];
            sg_idxs[sg][i] = local_idxs[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint ptr[FTOP_NSG] = {0u, 0u, 0u, 0u};
        const size_t out_base = size_t(tgid) * top_k;
        for (uint out_i = 0u; out_i < top_k; ++out_i) {
            uint best_s = 0u;
            float bv = -INFINITY;
            uint bi = FTOP_SENTINEL;
            #pragma unroll
            for (uint s = 0u; s < FTOP_NSG; ++s) {
                if (ptr[s] < top_k) {
                    const float v = sg_vals[s][ptr[s]];
                    const uint idx = sg_idxs[s][ptr[s]];
                    if (ftop_better(v, idx, bv, bi)) {
                        bv = v;
                        bi = idx;
                        best_s = s;
                    }
                }
            }
            tile_vals[out_base + out_i] = bv;
            tile_idxs[out_base + out_i] = bi;
            ptr[best_s] += 1u;
        }
    }
}

/// Deterministic top-k pass 2: merges `chunks * top_k` candidates into final
/// sorted `top_k` `(out_vals, out_idxs)` (1 threadgroup of 32 threads, zero atomics).
kernel void k_fused_topk_reduce(
    device const float*    tile_vals [[buffer(0)]],
    device const uint32_t* tile_idxs [[buffer(1)]],
    device float*          out_vals  [[buffer(2)]],
    device uint32_t*       out_idxs  [[buffer(3)]],
    constant uint32_t&     chunks    [[buffer(4)]],
    constant uint32_t&     top_k     [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]]) {
    float best_v[FTOP_MAX_K];
    uint  best_i[FTOP_MAX_K];
    for (uint i = 0u; i < top_k; ++i) {
        best_v[i] = -INFINITY;
        best_i[i] = FTOP_SENTINEL;
    }

    const uint total = chunks * top_k;
    for (uint idx = lane; idx < total; idx += FTOP_SIMD) {
        const float v = tile_vals[idx];
        const uint tok = tile_idxs[idx];
        if (tok == FTOP_SENTINEL) continue;
        if (ftop_better(v, tok, best_v[top_k - 1u], best_i[top_k - 1u])) {
            uint pos = top_k - 1u;
            while (pos > 0u && ftop_better(v, tok, best_v[pos - 1u], best_i[pos - 1u])) {
                best_v[pos] = best_v[pos - 1u];
                best_i[pos] = best_i[pos - 1u];
                --pos;
            }
            best_v[pos] = v;
            best_i[pos] = tok;
        }
    }

    threadgroup float tg_v[FTOP_SIMD][FTOP_MAX_K];
    threadgroup uint  tg_i[FTOP_SIMD][FTOP_MAX_K];
    for (uint i = 0u; i < top_k; ++i) {
        tg_v[lane][i] = best_v[i];
        tg_i[lane][i] = best_i[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lane == 0u) {
        uint ptr[FTOP_SIMD];
        for (uint l = 0u; l < FTOP_SIMD; ++l) ptr[l] = 0u;
        for (uint out_pos = 0u; out_pos < top_k; ++out_pos) {
            uint best_l = 0u;
            float bv = -INFINITY;
            uint bi = FTOP_SENTINEL;
            for (uint l = 0u; l < FTOP_SIMD; ++l) {
                if (ptr[l] < top_k) {
                    const float v = tg_v[l][ptr[l]];
                    const uint tok = tg_i[l][ptr[l]];
                    if (ftop_better(v, tok, bv, bi)) {
                        bv = v;
                        bi = tok;
                        best_l = l;
                    }
                }
            }
            out_vals[out_pos] = bv;
            out_idxs[out_pos] = bi;
            ptr[best_l] += 1u;
        }
    }
}
