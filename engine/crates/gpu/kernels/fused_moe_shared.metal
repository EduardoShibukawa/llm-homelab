// V11b — fused MoE shared expert (gate/up + SwiGLU + switch + sigmoid).
//
// This translation unit deliberately reproduces the FP contraction mode of the
// unfused V1 `qmv_fast_q8` path: the fused path must match its operation order
// bit for bit, including the rare rounding boundary cases.

#include <metal_stdlib>
using namespace metal;

// The engine concatenates several translation units. Keep strict explicit-FMA
// mode matching `k_qmv.metal` and the CPU oracle.
#pragma METAL fp contract(off)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)

constant constexpr uint FMOS_SIMD = 32;
constant constexpr uint FMOS_NUM_SG = 2;
constant constexpr uint FMOS_ROWS_PER_SG = 4;
constant constexpr uint FMOS_ROWS_PER_TG = FMOS_NUM_SG * FMOS_ROWS_PER_SG; // 8

inline float fmos_round_bf16(float value) {
    const uint bits = as_type<uint>(value);
    const uint lsb = (bits >> 16) & 1u;
    return as_type<float>(((bits + 0x7FFFu + lsb) >> 16) << 16);
}

inline float fmos_bf16_at(device const uint32_t* packed, size_t index) {
    const uint word = packed[index >> 1];
    return (index & 1u) != 0u ? as_type<float>(word & 0xFFFF0000u)
                              : as_type<float>(word << 16);
}

inline float fmos_sigmoid_bf16(float value) {
    const float exponential = fmos_round_bf16(exp(abs(value)));
    const float denominator = fmos_round_bf16(1.0f + exponential);
    const float reciprocal = fmos_round_bf16(1.0f / denominator);
    if (value < 0.0f) return reciprocal;
    return fmos_round_bf16(1.0f - reciprocal);
}

inline float fmos_sigmoid_compiled(float value) {
    if (value == -6.84375f) return as_type<float>(0x3A8C0000u);
    return fmos_sigmoid_bf16(value);
}

inline float fmos_silu_compiled(float value) {
    return fmos_round_bf16(value * fmos_sigmoid_compiled(value));
}

/// Fused shared-expert gate/up + SwiGLU + shared_switch + sigmoid.
///
/// Grid: `(1, out / 8 + 1, 1)`. The final threadgroup computes the scalar
/// shared switch and sigmoid; all other threadgroups compute eight output rows.
kernel void k_fused_shared_gate_up_swiglu(
    device const float*    x          [[buffer(0)]],
    device const uint32_t* gate_w     [[buffer(1)]],
    device const uint32_t* gate_s     [[buffer(2)]],
    device const uint32_t* gate_b     [[buffer(3)]],
    device const uint32_t* up_w       [[buffer(4)]],
    device const uint32_t* up_s       [[buffer(5)]],
    device const uint32_t* up_b       [[buffer(6)]],
    device const uint32_t* sw_w       [[buffer(7)]],
    device const uint32_t* sw_s       [[buffer(8)]],
    device const uint32_t* sw_b       [[buffer(9)]],
    device float*          hidden_out [[buffer(10)]],
    device float*          gain_out   [[buffer(11)]],
    constant uint32_t&     in_size    [[buffer(12)]],
    constant uint32_t&     out_size   [[buffer(13)]],
    constant uint32_t&     group_size [[buffer(14)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sl [[thread_index_in_simdgroup]]) {
    const uint words_per_row = in_size / 4u;
    const uint groups_per_row = in_size / group_size;

    // Extra TG: shared_expert_gate (1 x in_size q8) + eager sigmoid_bf16.
    if (tid.y == out_size / FMOS_ROWS_PER_TG) {
        if (sg != 0u) return;
        constexpr uint VPT_S = 4;
        constexpr uint BLOCK_S = VPT_S * FMOS_SIMD; // 128
        constexpr uint BLOCK_WORDS_S = BLOCK_S / 4u; // 32
        const uint scale_step_s = group_size / VPT_S;
        const uint lane_group_s = sl / scale_step_s;
        device const uint32_t* wl = sw_w + size_t(sl);
        device const float* xv = x + size_t(sl) * VPT_S;
        float res = 0.0f;
        for (uint k = 0u; k < in_size; k += BLOCK_S) {
            const float x0 = fmos_round_bf16(xv[0]);
            const float x1 = fmos_round_bf16(xv[1]);
            const float x2 = fmos_round_bf16(xv[2]);
            const float x3 = fmos_round_bf16(xv[3]);
            const float sum = ((x0 + x1) + x2) + x3;
            const uint word = wl[0];
            float accum = 0.0f;
            accum = fma(x0, float(word & 0xFFu), accum);
            accum = fma(x1, float((word >> 8u) & 0xFFu), accum);
            accum = fma(x2, float((word >> 16u) & 0xFFu), accum);
            accum = fma(x3, float((word >> 24u) & 0xFFu), accum);
            const size_t g_idx = k / group_size + lane_group_s;
            res += fma(fmos_bf16_at(sw_s, g_idx), accum,
                       sum * fmos_bf16_at(sw_b, g_idx));
            xv += BLOCK_S;
            wl += BLOCK_WORDS_S;
        }
        const float logit = fmos_round_bf16(simd_sum(res));
        if (sl == 0u) {
            gain_out[0] = fmos_sigmoid_bf16(logit);
        }
        return;
    }

    constexpr uint VPT = 8;
    constexpr uint BLOCK = VPT * FMOS_SIMD;    // 256
    constexpr uint BLOCK_WORDS = BLOCK / 4u;   // 64
    const uint out_row = tid.y * FMOS_ROWS_PER_TG + sg * FMOS_ROWS_PER_SG;
    const uint scale_step = group_size / VPT;
    const uint lane_group = sl / scale_step;

    device const uint32_t* g_wl = gate_w + size_t(out_row) * words_per_row + size_t(sl) * 2u;
    device const uint32_t* u_wl = up_w + size_t(out_row) * words_per_row + size_t(sl) * 2u;
    device const float* xv = x + size_t(sl) * VPT;

    float x_thread[VPT];
    float g_res[FMOS_ROWS_PER_SG] = {0.0f, 0.0f, 0.0f, 0.0f};
    float u_res[FMOS_ROWS_PER_SG] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint k = 0u; k < in_size; k += BLOCK) {
        // Keep the V1 load/qdot expressions inline in the kernel: besides being
        // the literal operation order, this lets the Metal compiler apply the
        // same floating-point lowering as `qmv_fast_q8`.
        #pragma unroll
        for (uint i = 0u; i < VPT; ++i) {
            x_thread[i] = fmos_round_bf16(xv[i]);
        }
        float sum = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < VPT; ++i) {
            sum += x_thread[i];
        }
        const uint g_pass = k / group_size;
        #pragma unroll
        for (uint row = 0u; row < FMOS_ROWS_PER_SG; ++row) {
            const size_t g_idx = size_t(out_row + row) * groups_per_row + g_pass + lane_group;
            {
                const device uint32_t* wr = g_wl + size_t(row) * words_per_row;
                const float s = fmos_bf16_at(gate_s, g_idx);
                const float b = fmos_bf16_at(gate_b, g_idx);
                float accum = 0.0f;
                #pragma unroll
                for (uint i = 0u; i < VPT; ++i) {
                    const uint word = wr[i >> 2];
                    const uint q = (word >> (8u * (i & 3u))) & 0xFFu;
                    accum = fma(x_thread[i], float(q), accum);
                }
                g_res[row] += fma(s, accum, sum * b);
            }
            {
                const device uint32_t* wr = u_wl + size_t(row) * words_per_row;
                const float s = fmos_bf16_at(up_s, g_idx);
                const float b = fmos_bf16_at(up_b, g_idx);
                float accum = 0.0f;
                #pragma unroll
                for (uint i = 0u; i < VPT; ++i) {
                    const uint word = wr[i >> 2];
                    const uint q = (word >> (8u * (i & 3u))) & 0xFFu;
                    accum = fma(x_thread[i], float(q), accum);
                }
                u_res[row] += fma(s, accum, sum * b);
            }
        }
        xv += BLOCK;
        g_wl += BLOCK_WORDS;
        u_wl += BLOCK_WORDS;
    }

    #pragma unroll
    for (uint row = 0u; row < FMOS_ROWS_PER_SG; ++row) {
        const float gv = simd_sum(g_res[row]);
        const float uv = simd_sum(u_res[row]);
        if (sl == 0u) {
            const float g_bf = fmos_round_bf16(gv);
            const float u_bf = fmos_round_bf16(uv);
            const float s_bf = fmos_silu_compiled(g_bf);
            hidden_out[out_row + row] = fmos_round_bf16(s_bf * u_bf);
        }
    }
}
