// V8a — qmv_wide (2 <= M < VL) and per-pair gather_qmv (R < 64).
// Exact port of MLX 0.32.2 quantized.h: qmv_wide_impl (:988) and the
// qmv_fast_impl/qmv_impl pair used by affine_gather_qmv (:2088/:2150).
// Activations are f32 views in the arena and are rounded to BF16 on load,
// exactly like the quantized op's astype(x, bfloat16) and the V1 kernels.

#include <metal_stdlib>
using namespace metal;

// Dequantization below uses separate f32 multiply/add operations, matching
// the approved CPU oracle. Explicit fma() in gather remains intentional.

constant uint V8A_GROUP_SIZE [[function_constant(0)]];

constant constexpr uint V8A_SIMD_WIDTH = 32;
constant constexpr uint V8A_K_LANES = 8;
constant constexpr uint V8A_NUM_SIMDGROUPS = 2;
constant constexpr uint V8A_ROWS_PER_SIMDGROUP = V8A_SIMD_WIDTH / V8A_K_LANES;
constant constexpr uint V8A_WIDE_ROWS_PER_TG =
    V8A_ROWS_PER_SIMDGROUP * V8A_NUM_SIMDGROUPS;
constant constexpr uint V8A_QMV_RESULTS_PER_SIMDGROUP = 4;
constant constexpr uint V8A_QMV_ROWS_PER_TG =
    V8A_QMV_RESULTS_PER_SIMDGROUP * V8A_NUM_SIMDGROUPS;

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

// dequantize<float, 8, bits>: raw f32 scale*q+bias, never BF16-rounded.
#pragma METAL fp contract(off)
template <uint BITS>
inline void v8a_dequantize_8(
    const device uint8_t* w,
    float scale,
    float bias,
    thread float* w_dq) {
    if (BITS == 4u) {
        const float scales[2] = {scale, scale / 16.0f};
        const uint packed = *(device const uint32_t*)w;
        #pragma unroll
        for (uint i = 0; i < 4u; ++i) {
            const uint byte = (packed >> (8u * i)) & 0xFFu;
            w_dq[2 * i] = scales[0] * float(byte & 0x0Fu) + bias;
            w_dq[2 * i + 1] = scales[1] * float(byte & 0xF0u) + bias;
        }
    } else {
        const uint2 packed = *(device const uint2*)w;
        #pragma unroll
        for (uint i = 0; i < 8u; ++i) {
            const uint word = i < 4u ? packed.x : packed.y;
            w_dq[i] = scale * float((word >> (8u * (i & 3u))) & 0xFFu) + bias;
        }
    }
}
#pragma METAL fp contract(on)

// qmv_wide_impl<T, group_size, bits, vecs_per_tg, 8>. VECS is a template
// parameter, as in MLX: result and input pointers stay in registers and every
// vector loop is fully unrolled. Group size remains a function constant.
template <uint BITS, uint VECS>
METAL_FUNC void v8a_qmv_wide_impl(
    device const float* x,
    device const uint32_t* w,
    device const uint32_t* scales,
    device const uint32_t* biases,
    device float* y,
    threadgroup ushort* x_shared,
    const constant uint32_t& in_vec_size,
    const constant uint32_t& out_vec_size,
    const constant uint32_t& rows,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
    const uint k_lane = simd_lid % V8A_K_LANES;
    const uint sg_row = simd_lid / V8A_K_LANES;
    const uint out_row = tid.y * V8A_WIDE_ROWS_PER_TG
        + V8A_ROWS_PER_SIMDGROUP * simd_gid + sg_row;
    const uint vec0 = tid.x * VECS;

    // The clamp is intentional: MLX keeps all lanes in the collective loop
    // and only guards the final store for the last output-row/vector tile.
    const uint row = min(out_row, out_vec_size - 1u);
    const uint groups_per_row = in_vec_size / V8A_GROUP_SIZE;
    const device uint8_t* wrow = (device const uint8_t*)w
        + size_t(row) * in_vec_size * BITS / 8u;

    device const float* xv[VECS];
    #pragma unroll
    for (uint v = 0; v < VECS; ++v) {
        xv[v] = x + size_t(min(vec0 + v, rows - 1u)) * in_vec_size;
    }
    float result[VECS];
    #pragma unroll
    for (uint v = 0; v < VECS; ++v) {
        result[v] = 0.0f;
    }

    // Convert each eight-group input tile once per threadgroup instead of
    // repeating the same f32->BF16 conversion for all eight output rows.
    // The tile is small (at most VECS*8*64 BF16 values) and preserves the
    // original lane/group order exactly: lane l still owns l, l+8, ...
    const uint tg_lid = simd_gid * V8A_SIMD_WIDTH + simd_lid;
    for (uint group_base = 0; group_base < groups_per_row;
         group_base += V8A_K_LANES) {
        #pragma unroll
        for (uint v = 0; v < VECS; ++v) {
            for (uint i = tg_lid; i < V8A_K_LANES * V8A_GROUP_SIZE;
                 i += V8A_SIMD_WIDTH * V8A_NUM_SIMDGROUPS) {
                const uint k = group_base * V8A_GROUP_SIZE + i;
                const float value = k < in_vec_size ? xv[v][k] : 0.0f;
                x_shared[v * V8A_K_LANES * V8A_GROUP_SIZE + i] =
                    ushort(as_type<uint>(v8a_round_to_bf16(value)) >> 16);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint g = group_base + k_lane;
        if (g < groups_per_row) {
            const float scale = v8a_bf16_element(
                scales, size_t(row) * groups_per_row + g);
            const float bias = v8a_bf16_element(
                biases, size_t(row) * groups_per_row + g);
            #pragma unroll
            for (uint sc = 0; sc < V8A_GROUP_SIZE / 8u; ++sc) {
                const uint k0 = g * V8A_GROUP_SIZE + sc * 8u;
                const device uint8_t* wc = wrow + size_t(k0) * BITS / 8u;
                float w_dq[8];
                v8a_dequantize_8<BITS>(wc, scale, bias, w_dq);
                #pragma unroll
                for (uint v = 0; v < VECS; ++v) {
                    float acc = 0.0f;
                    #pragma unroll
                    for (uint i = 0; i < 8u; ++i) {
                        const uint shared_index =
                            v * V8A_K_LANES * V8A_GROUP_SIZE
                            + k_lane * V8A_GROUP_SIZE + sc * 8u + i;
                        const float x_value = as_type<float>(
                            uint(x_shared[shared_index]) << 16);
                        acc += x_value * w_dq[i];
                    }
                    result[v] += acc;
                }
            }
        }
        // Do not overwrite a tile while another simdgroup is still reading it.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // k_lanes=8 shuffle ladder: ((l0+l4)+(l2+l6)) +
    // ((l1+l5)+(l3+l7)), not simd_sum (which would mix output rows).
    #pragma unroll
    for (uint v = 0; v < VECS; ++v) {
        result[v] += simd_shuffle_down(result[v], 4);
        result[v] += simd_shuffle_down(result[v], 2);
        result[v] += simd_shuffle_down(result[v], 1);
    }
    if (k_lane == 0u && out_row < out_vec_size) {
        #pragma unroll
        for (uint v = 0; v < VECS; ++v) {
            if (vec0 + v < rows) {
                y[size_t(vec0 + v) * out_vec_size + out_row] =
                    v8a_round_to_bf16(result[v]);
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
    threadgroup ushort x_shared[VECS * V8A_K_LANES * 64];                       \
    v8a_qmv_wide_impl<BITS, VECS>(                                               \
        x, w, scales, biases, y, x_shared, in_vec_size, out_vec_size, rows, tid, \
        simd_gid, simd_lid);                                                     \
}

V8A_WIDE_KERNEL(k_qmv_wide_q4_v2, 4, 2)
V8A_WIDE_KERNEL(k_qmv_wide_q4_v3, 4, 3)
V8A_WIDE_KERNEL(k_qmv_wide_q4_v4, 4, 4)
V8A_WIDE_KERNEL(k_qmv_wide_q4_v5, 4, 5)
V8A_WIDE_KERNEL(k_qmv_wide_q8_v2, 8, 2)
V8A_WIDE_KERNEL(k_qmv_wide_q8_v3, 8, 3)
V8A_WIDE_KERNEL(k_qmv_wide_q8_v4, 8, 4)
V8A_WIDE_KERNEL(k_qmv_wide_q8_v5, 8, 5)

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
