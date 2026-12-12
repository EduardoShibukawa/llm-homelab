// V8a — qmv_wide (2 <= M < VL) and per-pair gather_qmv (R < 64).
// Arithmetic port of MLX 0.32.2 quantized.h: qmv_wide_impl (:988) and the
// qmv_fast_impl/qmv_impl pair used by affine_gather_qmv (:2088/:2150).
// Activations are f32 views in the arena and are rounded to BF16 on load,
// exactly like the quantized op's astype(x, bfloat16) and the V1 kernels.
//
// Floating-point contraction is disabled for the whole file. The qmv_wide
// sub-block sum `acc += x*w` must be a rounded multiply followed by a rounded
// add (the approved CPU oracle `mlx_emu::qk::qmv_wide_decoded`): x is BF16 but
// w = f32(s*q + b) can carry up to 24 significant bits, so x*w is not exact
// and a fused multiply-add changes the last bit (seen on the synthetic
// wide_q4_g64 M=12 case). Every fma() below is explicit and only used where
// the product is exact (s*q in the dequantization; the gather group term is
// the MLX `fma(scale, accum, sum*bias)`), so it is bit-identical to the
// unfused form or to MLX respectively.
#include <metal_stdlib>
using namespace metal;

#pragma METAL fp contract(off)

constant uint V8A_GROUP_SIZE [[function_constant(0)]];

constant constexpr uint V8A_SIMD_WIDTH = 32;
constant constexpr uint V8A_K_LANES = 8;
constant constexpr uint V8A_NUM_SIMDGROUPS = 2;
constant constexpr uint V8A_QMV_RESULTS_PER_SIMDGROUP = 4;
constant constexpr uint V8A_QMV_ROWS_PER_TG =
    V8A_QMV_RESULTS_PER_SIMDGROUP * V8A_NUM_SIMDGROUPS;

// qmv_wide geometry. Eight consecutive lanes ("k-lanes") share one output row
// slot; lane l owns the groups g = l (mod 8) of that row, exactly as MLX's
// k_lanes = 8. Unlike MLX, each lane carries V8A_WIDE_ROWS_PER_LANE output
// rows and ALL M input vectors at once, so every quantized weight is read from
// memory once per dispatch and every staged input value is reused for several
// rows. Neither choice changes the per-(row, vector) arithmetic.
constant constexpr uint V8A_WIDE_SIMDGROUPS = 4;
constant constexpr uint V8A_WIDE_ROWS_PER_LANE = 2;
constant constexpr uint V8A_WIDE_SLOTS_PER_SIMDGROUP = V8A_SIMD_WIDTH / V8A_K_LANES;
constant constexpr uint V8A_WIDE_ROWS_PER_TG =
    V8A_WIDE_SIMDGROUPS * V8A_WIDE_SLOTS_PER_SIMDGROUP * V8A_WIDE_ROWS_PER_LANE;
// Input elements staged per threadgroup pass (eight groups of 64 or sixteen
// groups of 32): a multiple of 8*group_size keeps "g mod 8 == lane" aligned.
constant constexpr uint V8A_WIDE_CHUNK = 512;

inline float v8a_round_to_bf16(float value) {
    const uint bits = as_type<uint>(value);
    const uint lsb = (bits >> 16) & 1u;
    return as_type<float>(((bits + 0x7FFFu + lsb) >> 16) << 16);
}

// BF16 values are packed two per uint32 in safetensors (low element first).
inline float v8a_bf16_element(device const uint32_t* packed, size_t index) {
    const uint word = packed[index >> 1];
    return (index & 1u) != 0u ? as_type<float>(word & 0xFFFF0000u)
                              : as_type<float>(word << 16);
}

// dequantize<float, 8, bits> for one eight-value sub-block: raw f32
// scale*q + bias, never BF16-rounded. scale*q is exact (BF16 times an integer
// of at most 8 bits), so fma(scale, q, bias) == round(scale*q + bias), the
// oracle's `q*s + b`. For 4 bits the nibble is masked in place and the scale
// pre-divided by a power of two (scale_shift[j] = scale / 16^j, exact), which
// keeps every product exact.
template <uint BITS>
inline void v8a_dequantize_8(
    const thread uint* words,
    const thread float* scale_shift,
    float bias,
    thread float* w_dq) {
    if (BITS == 4u) {
        const uint packed = words[0];
        #pragma unroll
        for (uint i = 0; i < 8u; ++i) {
            const float q_shifted = float(packed & (0xFu << (4u * i)));
            w_dq[i] = fma(scale_shift[i], q_shifted, bias);
        }
    } else {
        #pragma unroll
        for (uint i = 0; i < 8u; ++i) {
            const uint word = words[i >> 2];
            const float q = float((word >> (8u * (i & 3u))) & 0xFFu);
            w_dq[i] = fma(scale_shift[0], q, bias);
        }
    }
}

// ---------------------------------------------------------------------------
// Exact-product test (bit-identity argument for the fused MAC).
//
// For a group with BF16 scale s and bias b, every dequantized weight is
// w = s*q + b, q in [0, qmax]. Let e0 be the smaller exponent of the last
// significand bit of s and b. If |s|*qmax + |b| < 2^(e0+16), every w is an
// integer multiple of 2^e0 with fewer than 16 significant bits, held exactly
// by f32. A BF16 input x has at most 8 significant bits and its last bit is
// at least 2^-133, so x*w has fewer than 24 significant bits and its last bit
// is at least 2^(e0-133): it is exactly representable in f32 when e0 >= -16
// and |x*w| < 2^128 (checked with the largest staged input exponent). An exact
// product makes fma(x, w, acc) == round(round(x*w) + acc) for every acc, i.e.
// the fused form is BIT-IDENTICAL to the oracle's rounded mul followed by a
// rounded add. Groups that fail the test (never on the real pack, but present
// in the synthetic test) run the literal mul+add path.

// Exponent field of an f32 that holds a BF16 value.
inline int v8a_exp_field(float value) {
    return int((as_type<uint>(value) >> 23) & 0xFFu);
}

inline bool v8a_group_products_exact(float scale, float bias, float qmax, int x_max_field) {
    if (v8a_exp_field(scale) == 255 || v8a_exp_field(bias) == 255 || x_max_field == 255) {
        return false;  // inf/nan anywhere: keep the literal mul+add
    }
    // Last-significand-bit exponent of a nonzero BF16: max(E,1) - 127 - 7.
    const int e_s = scale == 0.0f ? 1000 : max(v8a_exp_field(scale), 1) - 134;
    const int e_b = bias == 0.0f ? 1000 : max(v8a_exp_field(bias), 1) - 134;
    const int e0 = min(e_s, e_b);
    if (e0 == 1000) {
        return true;  // every weight of the group is exactly zero
    }
    if (e0 < -16 || e0 > 100) {
        return false;
    }
    // A rounded bound below a power of two implies the exact bound is too.
    const float bound = fma(fabs(scale), qmax, fabs(bias));
    if (!(bound < ldexp(1.0f, e0 + 16))) {
        return false;
    }
    // |x| < 2^(E-126) for the largest staged exponent field E (-1: no input).
    return x_max_field < 0 || (x_max_field - 126) + (e0 + 16) <= 127;
}

// One group (GROUP_SIZE/8 sequential sub-blocks) of RPL rows for all VECS
// inputs. FUSED selects fma(x, w, acc); it is only taken for groups whose
// products were proven exact, where it equals mul+add bit for bit.
template <uint BITS, uint VECS, uint RPL, bool FUSED>
inline void v8a_wide_group(
    thread device const uint32_t* const* wg,
    thread const float (*scale_shift)[8],
    thread const float* bias,
    threadgroup const float* xs,
    uint lg,
    thread float (*result)[VECS]) {
    #pragma unroll
    for (uint sc = 0; sc < V8A_GROUP_SIZE / 8u; ++sc) {
        float w_dq[RPL][8];
        #pragma unroll
        for (uint r = 0; r < RPL; ++r) {
            uint words[2];
            if (BITS == 4u) {
                words[0] = wg[r][sc];
                words[1] = 0u;
            } else {
                const uint2 q = *(device const uint2*)(wg[r] + 2u * sc);
                words[0] = q.x;
                words[1] = q.y;
            }
            v8a_dequantize_8<BITS>(words, scale_shift[r], bias[r], w_dq[r]);
        }
        const uint xoff = lg * V8A_GROUP_SIZE + sc * 8u;
        #pragma unroll
        for (uint v = 0; v < VECS; ++v) {
            threadgroup const float4* xp =
                (threadgroup const float4*)(xs + v * V8A_WIDE_CHUNK + xoff);
            const float4 xa = xp[0];
            const float4 xb = xp[1];
            #pragma unroll
            for (uint r = 0; r < RPL; ++r) {
                // Sequential sub-block sum (oracle: acc += x*w with a rounded
                // mul and a rounded add), then result += acc.
                float acc;
                if (FUSED) {
                    acc = xa.x * w_dq[r][0];
                    acc = fma(xa.y, w_dq[r][1], acc);
                    acc = fma(xa.z, w_dq[r][2], acc);
                    acc = fma(xa.w, w_dq[r][3], acc);
                    acc = fma(xb.x, w_dq[r][4], acc);
                    acc = fma(xb.y, w_dq[r][5], acc);
                    acc = fma(xb.z, w_dq[r][6], acc);
                    acc = fma(xb.w, w_dq[r][7], acc);
                } else {
                    acc = 0.0f;
                    acc += xa.x * w_dq[r][0];
                    acc += xa.y * w_dq[r][1];
                    acc += xa.z * w_dq[r][2];
                    acc += xa.w * w_dq[r][3];
                    acc += xb.x * w_dq[r][4];
                    acc += xb.y * w_dq[r][5];
                    acc += xb.z * w_dq[r][6];
                    acc += xb.w * w_dq[r][7];
                }
                result[r][v] += acc;
            }
        }
    }
}

// Input staging buffers: two (double buffering, one barrier per chunk) while
// 2*M*CHUNK floats fit comfortably in threadgroup memory, else one.
constexpr uint v8a_wide_buffers(uint vecs) {
    return 2u * vecs * V8A_WIDE_CHUNK * 4u <= 28u * 1024u ? 2u : 1u;
}

// Registers per thread that carry the next chunk of inputs (float4 units).
constant constexpr uint V8A_WIDE_TG_THREADS = V8A_WIDE_SIMDGROUPS * V8A_SIMD_WIDTH;
constant constexpr uint V8A_WIDE_X4_PER_THREAD =
    (V8A_WIDE_CHUNK / 4u + V8A_WIDE_TG_THREADS - 1u) / V8A_WIDE_TG_THREADS;

// Loads this thread's share of one input chunk (all M vectors) into registers.
template <uint VECS>
inline void v8a_load_x_chunk(
    device const float* x,
    uint in_vec_size,
    uint rows,
    uint chunk,
    uint tg_lid,
    thread float4 (*xr)[V8A_WIDE_X4_PER_THREAD]) {
    #pragma unroll
    for (uint v = 0; v < VECS; ++v) {
        device const float4* xv = (device const float4*)(
            x + size_t(min(v, rows - 1u)) * in_vec_size);
        #pragma unroll
        for (uint j = 0; j < V8A_WIDE_X4_PER_THREAD; ++j) {
            const uint unit = tg_lid + j * V8A_WIDE_TG_THREADS;
            const uint k = chunk + 4u * unit;
            // K is a multiple of 4, so a float4 is either fully inside or out.
            xr[v][j] = (unit < V8A_WIDE_CHUNK / 4u && k < in_vec_size)
                ? xv[k / 4u] : float4(0.0f);
        }
    }
}

// Rounds the prefetched chunk to BF16, stores it, and returns the largest
// exponent field among its nonzero values (-1 if all zero).
template <uint VECS>
inline int v8a_store_x_chunk(
    thread const float4 (*xr)[V8A_WIDE_X4_PER_THREAD],
    uint tg_lid,
    threadgroup float* xs) {
    int max_field = -1;
    #pragma unroll
    for (uint v = 0; v < VECS; ++v) {
        #pragma unroll
        for (uint j = 0; j < V8A_WIDE_X4_PER_THREAD; ++j) {
            const float4 raw = xr[v][j];
            const float4 value = float4(
                v8a_round_to_bf16(raw.x), v8a_round_to_bf16(raw.y),
                v8a_round_to_bf16(raw.z), v8a_round_to_bf16(raw.w));
            const uint unit = tg_lid + j * V8A_WIDE_TG_THREADS;
            if (unit < V8A_WIDE_CHUNK / 4u) {
                ((threadgroup float4*)(xs + v * V8A_WIDE_CHUNK))[unit] = value;
            }
            #pragma unroll
            for (uint c = 0; c < 4u; ++c) {
                if ((as_type<uint>(value[c]) & 0x7FFFFFFFu) != 0u) {
                    max_field = max(max_field, v8a_exp_field(value[c]));
                }
            }
        }
    }
    return max_field;
}

template <uint BITS, uint VECS>
METAL_FUNC void v8a_qmv_wide_impl(
    device const float* x,
    device const uint32_t* w,
    device const uint32_t* scales,
    device const uint32_t* biases,
    device float* y,
    threadgroup float* x_shared,
    threadgroup int* x_fields,
    const constant uint32_t& in_vec_size,
    const constant uint32_t& out_vec_size,
    const constant uint32_t& rows,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
    constexpr uint RPL = V8A_WIDE_ROWS_PER_LANE;
    const uint k_lane = simd_lid % V8A_K_LANES;
    const uint slot = simd_lid / V8A_K_LANES;
    const uint row0 = tid.y * V8A_WIDE_ROWS_PER_TG
        + (simd_gid * V8A_WIDE_SLOTS_PER_SIMDGROUP + slot) * RPL;
    const uint groups_per_row = in_vec_size / V8A_GROUP_SIZE;
    const uint words_per_row = in_vec_size * BITS / 32u;
    const uint group_words = V8A_GROUP_SIZE * BITS / 32u;
    const uint chunk_groups = V8A_WIDE_CHUNK / V8A_GROUP_SIZE;
    const uint tg_lid = simd_gid * V8A_SIMD_WIDTH + simd_lid;
    const float qmax = float((1u << BITS) - 1u);

    // Rows past N are clamped for the loads (all lanes stay in the shuffle
    // ladder, as in MLX) and masked at the store.
    uint row_index[RPL];
    #pragma unroll
    for (uint r = 0; r < RPL; ++r) {
        row_index[r] = min(row0 + r, out_vec_size - 1u);
    }

    float result[RPL][VECS];
    #pragma unroll
    for (uint r = 0; r < RPL; ++r) {
        #pragma unroll
        for (uint v = 0; v < VECS; ++v) {
            result[r][v] = 0.0f;
        }
    }

    // Input staging: the next chunk is fetched into registers before the
    // current one is computed, so the global-memory latency of the inputs
    // overlaps the arithmetic instead of stalling at every barrier.
    constexpr uint NBUF = v8a_wide_buffers(VECS);
    float4 xr[VECS][V8A_WIDE_X4_PER_THREAD];
    v8a_load_x_chunk<VECS>(x, in_vec_size, rows, 0u, tg_lid, xr);
    int field = simd_max(v8a_store_x_chunk<VECS>(xr, tg_lid, x_shared));
    if (simd_lid == 0u) {
        x_fields[simd_gid] = field;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint buffer = 0;
    for (uint chunk = 0; chunk < in_vec_size; chunk += V8A_WIDE_CHUNK) {
        const uint next = chunk + V8A_WIDE_CHUNK;
        if (next < in_vec_size) {
            v8a_load_x_chunk<VECS>(x, in_vec_size, rows, next, tg_lid, xr);
        }
        threadgroup const float* xs = x_shared + buffer * VECS * V8A_WIDE_CHUNK;
        int x_max_field = x_fields[buffer * V8A_WIDE_SIMDGROUPS];
        #pragma unroll
        for (uint sg = 1; sg < V8A_WIDE_SIMDGROUPS; ++sg) {
            x_max_field = max(x_max_field, x_fields[buffer * V8A_WIDE_SIMDGROUPS + sg]);
        }

        const uint g_base = chunk / V8A_GROUP_SIZE;
        for (uint lg = k_lane; lg < chunk_groups; lg += V8A_K_LANES) {
            const uint g = g_base + lg;
            if (g >= groups_per_row) {
                break;
            }
            // Per-row group pointers, scale and bias (loaded once per group).
            device const uint32_t* wg[RPL];
            float scale_shift[RPL][8];
            float bias[RPL];
            bool exact = true;
            #pragma unroll
            for (uint r = 0; r < RPL; ++r) {
                wg[r] = w + size_t(row_index[r]) * words_per_row + size_t(g) * group_words;
                const size_t sb = size_t(row_index[r]) * groups_per_row + g;
                const float scale = v8a_bf16_element(scales, sb);
                bias[r] = v8a_bf16_element(biases, sb);
                exact = exact && v8a_group_products_exact(scale, bias[r], qmax, x_max_field);
                float s = scale;
                #pragma unroll
                for (uint i = 0; i < 8u; ++i) {
                    scale_shift[r][i] = s;
                    s = s * 0.0625f;  // exact: power-of-two scaling
                }
            }
            // Uniform in practice (the real pack always passes), so the branch
            // is taken once per group, outside the hot loop.
            if (exact) {
                v8a_wide_group<BITS, VECS, RPL, true>(wg, scale_shift, bias, xs, lg, result);
            } else {
                v8a_wide_group<BITS, VECS, RPL, false>(wg, scale_shift, bias, xs, lg, result);
            }
        }

        if (NBUF == 1u) {
            // Single buffer: everyone must finish reading before it is reused.
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (next < in_vec_size) {
            // With two buffers the other one was last read in the previous
            // iteration, which ended with a barrier, so it is free now.
            const uint other = NBUF == 2u ? (buffer ^ 1u) : 0u;
            field = simd_max(v8a_store_x_chunk<VECS>(
                xr, tg_lid, x_shared + other * VECS * V8A_WIDE_CHUNK));
            if (simd_lid == 0u) {
                x_fields[other * V8A_WIDE_SIMDGROUPS + simd_gid] = field;
            }
            buffer = other;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // k_lanes=8 shuffle ladder: ((l0+l4)+(l2+l6)) + ((l1+l5)+(l3+l7)),
    // not simd_sum (which would mix output row slots).
    #pragma unroll
    for (uint r = 0; r < RPL; ++r) {
        #pragma unroll
        for (uint v = 0; v < VECS; ++v) {
            result[r][v] += simd_shuffle_down(result[r][v], 4);
            result[r][v] += simd_shuffle_down(result[r][v], 2);
            result[r][v] += simd_shuffle_down(result[r][v], 1);
        }
    }
    if (k_lane == 0u) {
        #pragma unroll
        for (uint r = 0; r < RPL; ++r) {
            if (row0 + r < out_vec_size) {
                #pragma unroll
                for (uint v = 0; v < VECS; ++v) {
                    if (v < rows) {
                        y[size_t(v) * out_vec_size + row0 + r] =
                            v8a_round_to_bf16(result[r][v]);
                    }
                }
            }
        }
    }
}

#define V8A_WIDE_KERNEL(NAME, BITS, VECS)                                       \
kernel void NAME(                                                                \
    device const float* x [[buffer(0)]],                                         \
    device const uint32_t* w [[buffer(1)]],                                      \
    device const uint32_t* scales [[buffer(2)]],                                 \
    device const uint32_t* biases [[buffer(3)]],                                 \
    device float* y [[buffer(4)]],                                               \
    constant uint32_t& in_vec_size [[buffer(5)]],                                \
    constant uint32_t& out_vec_size [[buffer(6)]],                               \
    constant uint32_t& rows [[buffer(7)]],                                       \
    uint3 tid [[threadgroup_position_in_grid]],                                  \
    uint simd_gid [[simdgroup_index_in_threadgroup]],                            \
    uint simd_lid [[thread_index_in_simdgroup]]) {                               \
    threadgroup float x_shared[v8a_wide_buffers(VECS) * VECS * V8A_WIDE_CHUNK]; \
    threadgroup int x_fields[2 * V8A_WIDE_SIMDGROUPS];                           \
    v8a_qmv_wide_impl<BITS, VECS>(                                               \
        x, w, scales, biases, y, x_shared, x_fields, in_vec_size, out_vec_size,  \
        rows, tid, simd_gid, simd_lid);                                          \
}

V8A_WIDE_KERNEL(k_qmv_wide_q4_m2, 4, 2)
V8A_WIDE_KERNEL(k_qmv_wide_q4_m3, 4, 3)
V8A_WIDE_KERNEL(k_qmv_wide_q4_m4, 4, 4)
V8A_WIDE_KERNEL(k_qmv_wide_q4_m5, 4, 5)
V8A_WIDE_KERNEL(k_qmv_wide_q4_m6, 4, 6)
V8A_WIDE_KERNEL(k_qmv_wide_q4_m7, 4, 7)
V8A_WIDE_KERNEL(k_qmv_wide_q4_m8, 4, 8)
V8A_WIDE_KERNEL(k_qmv_wide_q4_m9, 4, 9)
V8A_WIDE_KERNEL(k_qmv_wide_q4_m10, 4, 10)
V8A_WIDE_KERNEL(k_qmv_wide_q4_m11, 4, 11)
V8A_WIDE_KERNEL(k_qmv_wide_q4_m12, 4, 12)
V8A_WIDE_KERNEL(k_qmv_wide_q4_m13, 4, 13)
V8A_WIDE_KERNEL(k_qmv_wide_q4_m14, 4, 14)
V8A_WIDE_KERNEL(k_qmv_wide_q8_m2, 8, 2)
V8A_WIDE_KERNEL(k_qmv_wide_q8_m3, 8, 3)
V8A_WIDE_KERNEL(k_qmv_wide_q8_m4, 8, 4)
V8A_WIDE_KERNEL(k_qmv_wide_q8_m5, 8, 5)
V8A_WIDE_KERNEL(k_qmv_wide_q8_m6, 8, 6)
V8A_WIDE_KERNEL(k_qmv_wide_q8_m7, 8, 7)
V8A_WIDE_KERNEL(k_qmv_wide_q8_m8, 8, 8)
V8A_WIDE_KERNEL(k_qmv_wide_q8_m9, 8, 9)
V8A_WIDE_KERNEL(k_qmv_wide_q8_m10, 8, 10)
V8A_WIDE_KERNEL(k_qmv_wide_q8_m11, 8, 11)
V8A_WIDE_KERNEL(k_qmv_wide_q8_m12, 8, 12)
V8A_WIDE_KERNEL(k_qmv_wide_q8_m13, 8, 13)
V8A_WIDE_KERNEL(k_qmv_wide_q8_m14, 8, 14)

#undef V8A_WIDE_KERNEL

// -------------------------------------------------------------------------
// gather_qmv: one (token, expert) pair per tid.z, always arithmetic M=1.
// The helpers below mirror V1/MLX qmv_fast_impl and qmv_impl exactly.

inline uint v8a_word_half(const device uint32_t* wl, uint g) {
    const uint word = wl[g >> 1];
    return (g & 1u) != 0u ? (word >> 16) : (word & 0xFFFFu);
}

inline float v8a_nibble_at(uint byte, uint position) {
    return float((byte >> (4u * position)) & 0xFu);
}

template <uint BITS, uint VPT>
inline void v8a_load_qmv_x(
    device const float* xv,
    thread float* x_thread,
    thread float& sum) {
    #pragma unroll
    for (uint i = 0; i < VPT; ++i) {
        x_thread[i] = v8a_round_to_bf16(xv[i]);
    }
    sum = 0.0f;
    if (BITS == 4u) {
        #pragma unroll
        for (uint i = 0; i < VPT; i += 4u) {
            const float partial = v8a_round_to_bf16(v8a_round_to_bf16(
                v8a_round_to_bf16(x_thread[i] + x_thread[i + 1])
                + x_thread[i + 2]) + x_thread[i + 3]);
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

template <uint BITS, uint VPT>
inline void v8a_load_qmv_x_safe(
    device const float* xv,
    thread float* x_thread,
    thread float& sum,
    uint remaining) {
    #pragma unroll
    for (uint i = 0; i < VPT; ++i) {
        x_thread[i] = (i < remaining) ? v8a_round_to_bf16(xv[i]) : 0.0f;
    }
    sum = 0.0f;
    if (BITS == 4u) {
        for (uint g = 0; g < remaining / 4u; ++g) {
            const float partial = v8a_round_to_bf16(v8a_round_to_bf16(
                v8a_round_to_bf16(x_thread[4 * g] + x_thread[4 * g + 1])
                + x_thread[4 * g + 2]) + x_thread[4 * g + 3]);
            sum += partial;
        }
    } else {
        for (uint i = 0; i < remaining; ++i) {
            sum += x_thread[i];
        }
    }
}

template <uint BITS, uint VPT>
inline float v8a_qdot_full(
    const device uint32_t* wl,
    const thread float* x_thread,
    float scale,
    float bias,
    float sum) {
    float accum = 0.0f;
    if (BITS == 4u) {
        #pragma unroll
        for (uint g = 0; g < VPT / 4u; ++g) {
            const uint packed = v8a_word_half(wl, g);
            const float p = x_thread[4 * g] * float(packed & 0x000Fu)
                + x_thread[4 * g + 1] * float(packed & 0x00F0u)
                + x_thread[4 * g + 2] * float(packed & 0x0F00u)
                + x_thread[4 * g + 3] * float(packed & 0xF000u);
            accum += p;
        }
    } else {
        #pragma unroll
        for (uint i = 0; i < VPT; ++i) {
            const uint word = wl[i >> 2];
            const uint q = (word >> (8u * (i & 3u))) & 0xFFu;
            accum += x_thread[i] * float(q);
        }
    }
    return fma(scale, accum, sum * bias);
}

template <uint BITS>
inline float v8a_qdot_partial(
    const device uint8_t* wb,
    const thread float* x_thread,
    float scale,
    float bias,
    float sum,
    uint remaining) {
    float accum = 0.0f;
    if (BITS == 4u) {
        for (uint g = 0; g < remaining / 4u; ++g) {
            const uint lo = wb[2 * g];
            const uint hi = wb[2 * g + 1];
            const float p = x_thread[4 * g] * v8a_nibble_at(lo, 0)
                + x_thread[4 * g + 1] * v8a_nibble_at(lo, 1)
                + x_thread[4 * g + 2] * v8a_nibble_at(hi, 0)
                + x_thread[4 * g + 3] * v8a_nibble_at(hi, 1);
            accum += p;
        }
    } else {
        for (uint i = 0; i < remaining; ++i) {
            accum += x_thread[i] * float(wb[i]);
        }
    }
    return fma(scale, accum, sum * bias);
}

template <uint BITS>
METAL_FUNC void v8a_gather_qmv_fast_impl(
    device const float* x,
    device const uint32_t* w,
    device const uint32_t* scales,
    device const uint32_t* biases,
    device const uint32_t* token_indices,
    device const uint32_t* expert_indices,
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
    constexpr uint BLOCK = VALUES_PER_THREAD * V8A_SIMD_WIDTH;
    constexpr uint BLOCK_WORDS = BLOCK * BITS / 32;

    const uint token = token_indices[tid.z];
    const uint expert = expert_indices[tid.z];
    const uint out_row = tid.y * V8A_QMV_ROWS_PER_TG
        + simd_gid * V8A_QMV_RESULTS_PER_SIMDGROUP;
    const uint words_per_row = in_vec_size * BITS / 32;
    const uint groups_per_row = in_vec_size / group_size;
    const uint scale_step = group_size / VALUES_PER_THREAD;
    const uint lane_group = simd_lid / scale_step;
    const size_t expert_weight = size_t(expert) * out_vec_size * words_per_row;
    const size_t expert_scales = size_t(expert) * out_vec_size * groups_per_row;

    device float* yv = y + size_t(tid.z) * out_vec_size + out_row;
    device const uint32_t* wl = w + expert_weight + size_t(out_row) * words_per_row
        + size_t(simd_lid) * PACKS_PER_THREAD;
    device const float* xv = x + size_t(token) * in_vec_size
        + size_t(simd_lid) * VALUES_PER_THREAD;

    thread float x_thread[VALUES_PER_THREAD];
    float result[V8A_QMV_RESULTS_PER_SIMDGROUP] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0; k < in_vec_size; k += BLOCK) {
        float sum = 0.0f;
        v8a_load_qmv_x<BITS, VALUES_PER_THREAD>(xv, x_thread, sum);
        const uint g_pass = k / group_size;
        #pragma unroll
        for (uint row = 0; row < V8A_QMV_RESULTS_PER_SIMDGROUP; ++row) {
            const device uint32_t* wr = wl + size_t(row) * words_per_row;
            const size_t scale_index = expert_scales
                + size_t(out_row + row) * groups_per_row + g_pass + lane_group;
            result[row] += v8a_qdot_full<BITS, VALUES_PER_THREAD>(
                wr, x_thread, v8a_bf16_element(scales, scale_index),
                v8a_bf16_element(biases, scale_index), sum);
        }
        xv += BLOCK;
        wl += BLOCK_WORDS;
    }
    #pragma unroll
    for (uint row = 0; row < V8A_QMV_RESULTS_PER_SIMDGROUP; ++row) {
        result[row] = simd_sum(result[row]);
        if (simd_lid == 0u) {
            yv[row] = v8a_round_to_bf16(result[row]);
        }
    }
}

template <uint BITS>
METAL_FUNC void v8a_gather_qmv_slow_impl(
    device const float* x,
    device const uint32_t* w,
    device const uint32_t* scales,
    device const uint32_t* biases,
    device const uint32_t* token_indices,
    device const uint32_t* expert_indices,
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
    constexpr uint BLOCK = VALUES_PER_THREAD * V8A_SIMD_WIDTH;
    constexpr uint BLOCK_WORDS = BLOCK * BITS / 32;

    const uint token = token_indices[tid.z];
    const uint expert = expert_indices[tid.z];
    const uint out_row = tid.y * V8A_QMV_ROWS_PER_TG
        + simd_gid * V8A_QMV_RESULTS_PER_SIMDGROUP;
    if (int(out_row) >= int(out_vec_size)) {
        return;
    }
    const uint words_per_row = in_vec_size * BITS / 32;
    const uint groups_per_row = in_vec_size / group_size;
    const uint scale_step = group_size / VALUES_PER_THREAD;
    const uint lane_group = simd_lid / scale_step;
    const size_t expert_weight = size_t(expert) * out_vec_size * words_per_row;
    const size_t expert_scales = size_t(expert) * out_vec_size * groups_per_row;

    const bool guarded_rows = out_vec_size < V8A_QMV_ROWS_PER_TG;
    const uint base_row = guarded_rows ? out_row
        : uint(min(int(out_vec_size) - int(V8A_QMV_RESULTS_PER_SIMDGROUP), int(out_row)));
    const uint row_limit = guarded_rows
        ? min(V8A_QMV_RESULTS_PER_SIMDGROUP, out_vec_size - out_row)
        : V8A_QMV_RESULTS_PER_SIMDGROUP;

    device float* yv = y + size_t(tid.z) * out_vec_size + base_row;
    device const uint32_t* wl = w + expert_weight + size_t(base_row) * words_per_row
        + size_t(simd_lid) * PACKS_PER_THREAD;
    device const float* xv = x + size_t(token) * in_vec_size
        + size_t(simd_lid) * VALUES_PER_THREAD;
    thread float x_thread[VALUES_PER_THREAD];
    float result[V8A_QMV_RESULTS_PER_SIMDGROUP] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int full_limit = int(in_vec_size) - int(BLOCK);
    int k = 0;
    for (; k < full_limit; k += int(BLOCK)) {
        float sum = 0.0f;
        v8a_load_qmv_x<BITS, VALUES_PER_THREAD>(xv, x_thread, sum);
        const uint g_pass = uint(k) / group_size;
        for (uint row = 0; row < row_limit; ++row) {
            const device uint32_t* wr = wl + size_t(row) * words_per_row;
            const size_t scale_index = expert_scales
                + size_t(base_row + row) * groups_per_row + g_pass + lane_group;
            result[row] += v8a_qdot_full<BITS, VALUES_PER_THREAD>(
                wr, x_thread, v8a_bf16_element(scales, scale_index),
                v8a_bf16_element(biases, scale_index), sum);
        }
        xv += BLOCK;
        wl += BLOCK_WORDS;
    }
    const int available = int(in_vec_size) - k - int(simd_lid) * int(VALUES_PER_THREAD);
    const uint remaining = uint(min(max(available, 0), int(VALUES_PER_THREAD)));
    if (remaining > 0u) {
        float sum = 0.0f;
        v8a_load_qmv_x_safe<BITS, VALUES_PER_THREAD>(xv, x_thread, sum, remaining);
        const uint g_pass = uint(k) / group_size;
        for (uint row = 0; row < row_limit; ++row) {
            const device uint8_t* wb = (device const uint8_t*)(wl + size_t(row) * words_per_row);
            const size_t scale_index = expert_scales
                + size_t(base_row + row) * groups_per_row + g_pass + lane_group;
            result[row] += v8a_qdot_partial<BITS>(
                wb, x_thread, v8a_bf16_element(scales, scale_index),
                v8a_bf16_element(biases, scale_index), sum, remaining);
        }
    }
    for (uint row = 0; row < row_limit; ++row) {
        result[row] = simd_sum(result[row]);
        if (simd_lid == 0u) {
            yv[row] = v8a_round_to_bf16(result[row]);
        }
    }
}

#define V8A_GATHER_KERNEL(NAME, IMPL, BITS)                                      \
kernel void NAME(                                                                \
    device const float* x [[buffer(0)]],                                         \
    device const uint32_t* w [[buffer(1)]],                                      \
    device const uint32_t* scales [[buffer(2)]],                                 \
    device const uint32_t* biases [[buffer(3)]],                                 \
    device const uint32_t* token_indices [[buffer(4)]],                          \
    device const uint32_t* expert_indices [[buffer(5)]],                         \
    device float* y [[buffer(6)]],                                               \
    constant uint32_t& in_vec_size [[buffer(7)]],                                \
    constant uint32_t& out_vec_size [[buffer(8)]],                               \
    constant uint32_t& group_size [[buffer(9)]],                                 \
    uint3 tid [[threadgroup_position_in_grid]],                                  \
    uint simd_gid [[simdgroup_index_in_threadgroup]],                            \
    uint simd_lid [[thread_index_in_simdgroup]]) {                               \
    IMPL<BITS>(x, w, scales, biases, token_indices, expert_indices, y,            \
        in_vec_size, out_vec_size, group_size, tid, simd_gid, simd_lid);         \
}

V8A_GATHER_KERNEL(k_gather_qmv_fast_q4, v8a_gather_qmv_fast_impl, 4)
V8A_GATHER_KERNEL(k_gather_qmv_fast_q8, v8a_gather_qmv_fast_impl, 8)
V8A_GATHER_KERNEL(k_gather_qmv_slow_q4, v8a_gather_qmv_slow_impl, 4)
V8A_GATHER_KERNEL(k_gather_qmv_slow_q8, v8a_gather_qmv_slow_impl, 8)
