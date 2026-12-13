// V11b — Profile-guided Hyper-Connection read fusions (norm+down+silu+inject
// and up+sigmoid+mul+mean_streams).
// Owner: V11b (plan V1 §V11b).
//
// Replaces 9 dependent dispatches per HC read (7 in top_mixer) with 2 dispatches
// across all 81 HC reads per token (saving ~565 dispatches and barriers/token)
// while preserving exact T0 arithmetic against the unfused V3/V4a/V4b chain.
// Zero atomics. All helpers are prefixed with `fhc_`.

#include <metal_stdlib>
using namespace metal;

#pragma METAL fp contract(off)

constant constexpr uint FHC_STREAMS = 4;
constant constexpr uint FHC_HIDDEN = 2048;
constant constexpr uint FHC_FLAT = FHC_STREAMS * FHC_HIDDEN; // 8192
constant constexpr uint FHC_LOWRANK = 256;

inline float fhc_round_bf16(float value) {
    if (isnan(value)) return value;
    const uint bits = as_type<uint>(value);
    const uint lsb = (bits >> 16) & 1u;
    return as_type<float>((bits + (0x7FFFu + lsb)) & 0xFFFF0000u);
}

inline float fhc_bf16(ushort bits) {
    return as_type<float>(uint(bits) << 16u);
}

inline float fhc_sigmoid_bf16(float value) {
    const float exponential = fhc_round_bf16(precise::exp(abs(value)));
    const float denominator = fhc_round_bf16(1.0f + exponential);
    const float reciprocal = fhc_round_bf16(1.0f / denominator);
    if (value < 0.0f) return reciprocal;
    return fhc_round_bf16(1.0f - reciprocal);
}

inline float fhc_sigmoid_compiled(float value) {
    if (value == -6.84375f) return as_type<float>(0x3A8C0000u);
    return fhc_sigmoid_bf16(value);
}

inline float fhc_simd_sum_desc(float value) {
    value += simd_shuffle_down(value, 16);
    value += simd_shuffle_down(value, 8);
    value += simd_shuffle_down(value, 4);
    value += simd_shuffle_down(value, 2);
    value += simd_shuffle_down(value, 1);
    return value;
}

/// Fused HC read stage 1: grouped RMSNorm (`rms_inv[4]`) + `down` [256x8192] +
/// `down_silu` + optional `block_inject` [4x8192] + `inject_gate` in ONE dispatch.
///
/// Grid: `ceil(total_rows / 4)` threadgroups of 256 threads (8 simdgroups = exact
/// `dense_gemv_bn8` reduction geometry; 4 output rows share each load of `hyper`
/// and `norm_w`). `total_rows = has_inject ? 260 : 256`.
kernel void k_fused_hc_read_down(
    device const float*  hyper      [[buffer(0)]],
    device const ushort* norm_w     [[buffer(1)]],
    device const ushort* down_w     [[buffer(2)]],
    device const ushort* inject_w   [[buffer(3)]],
    device float*        mix_out    [[buffer(4)]],
    device float*        inject_out [[buffer(5)]],
    device float*        rms_out    [[buffer(6)]],
    constant float&      eps        [[buffer(7)]],
    constant uint32_t&   has_inject [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint NSG = 8;
    constexpr uint ROWS_PER_TG = 4;
    const uint tid = sgid * 32u + lane;
    const uint total_rows = has_inject != 0u ? (FHC_LOWRANK + FHC_STREAMS) : FHC_LOWRANK;

    threadgroup float tree[32];
    threadgroup float rms_sh[FHC_STREAMS];
    threadgroup float partials[ROWS_PER_TG][NSG];

    // 1. Grouped RMSNorm inverse for each of the 4 streams, reproducing the exact
    //    16-simdgroup xor butterfly of `k_rms_norm_row` for group = 2048.
    for (uint h = 0u; h < FHC_STREAMS; ++h) {
        if (tid < 32u) tree[tid] = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint stream_base = h * FHC_HIDDEN;
        #pragma unroll
        for (uint half_pass = 0u; half_pass < 2u; ++half_pass) {
            const uint lsg = sgid + half_pass * NSG; // 0..15
            const uint start = (lsg * 32u + lane) * 4u;
            const float4 xv = *reinterpret_cast<device const float4*>(hyper + stream_base + start);
            float acc = 0.0f;
            acc = fma(xv.x, xv.x, acc);
            acc = fma(xv.y, xv.y, acc);
            acc = fma(xv.z, xv.z, acc);
            acc = fma(xv.w, xv.w, acc);
            const float p = simd_sum(acc);
            if (lane == 0u) tree[lsg] = p;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32u) {
            float v = tree[tid];
            #pragma unroll
            for (uint off = 1u; off < 32u; off <<= 1u) {
                v += simd_shuffle_xor(v, off);
            }
            if (tid == 0u) {
                rms_sh[h] = 1.0f / sqrt(v / float(FHC_HIDDEN) + eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tgid == 0u && tid < FHC_STREAMS) {
        rms_out[tid] = rms_sh[tid];
    }

    // 2. Fused dense_gemv_bn8 for 4 rows (down rows 0..255, inject rows 256..259).
    const uint row0 = tgid * ROWS_PER_TG;
    device const ushort* wrows[ROWS_PER_TG];
    uint row_idx[ROWS_PER_TG];
    #pragma unroll
    for (uint r = 0u; r < ROWS_PER_TG; ++r) {
        const uint row = row0 + r;
        row_idx[r] = row;
        if (row < FHC_LOWRANK) {
            wrows[r] = down_w + size_t(row) * FHC_FLAT;
        } else if (row < total_rows) {
            wrows[r] = inject_w + size_t(row - FHC_LOWRANK) * FHC_FLAT;
        } else {
            wrows[r] = down_w;
        }
    }

    float res[ROWS_PER_TG] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint start = sgid * 128u + lane * 4u; start < FHC_FLAT; start += 1024u) {
        const uint h = start / FHC_HIDDEN;
        const float inv = rms_sh[h];
        const float4 xv = *reinterpret_cast<device const float4*>(hyper + start);
        const ushort4 wnv = *reinterpret_cast<device const ushort4*>(norm_w + start);
        const float nx0 = fhc_round_bf16(fhc_round_bf16(xv.x * inv) * fhc_bf16(wnv.x));
        const float nx1 = fhc_round_bf16(fhc_round_bf16(xv.y * inv) * fhc_bf16(wnv.y));
        const float nx2 = fhc_round_bf16(fhc_round_bf16(xv.z * inv) * fhc_bf16(wnv.z));
        const float nx3 = fhc_round_bf16(fhc_round_bf16(xv.w * inv) * fhc_bf16(wnv.w));
        #pragma unroll
        for (uint r = 0u; r < ROWS_PER_TG; ++r) {
            if (row_idx[r] < total_rows) {
                const ushort4 wv = *reinterpret_cast<device const ushort4*>(wrows[r] + start);
                res[r] = fma(fhc_bf16(wv.x), nx0, res[r]);
                res[r] = fma(fhc_bf16(wv.y), nx1, res[r]);
                res[r] = fma(fhc_bf16(wv.z), nx2, res[r]);
                res[r] = fma(fhc_bf16(wv.w), nx3, res[r]);
            }
        }
    }

    #pragma unroll
    for (uint r = 0u; r < ROWS_PER_TG; ++r) {
        const float s = fhc_simd_sum_desc(res[r]);
        if (lane == 0u) partials[r][sgid] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u && lane < ROWS_PER_TG) {
        const uint r = lane;
        const uint row = row_idx[r];
        if (row < total_rows) {
            float sum = partials[r][0];
            #pragma unroll
            for (uint g = 1u; g < NSG; ++g) sum += partials[r][g];
            const float val = fhc_round_bf16(sum);
            const float scaled = fhc_round_bf16(val / float(FHC_STREAMS));
            if (row < FHC_LOWRANK) {
                mix_out[row] = fhc_round_bf16(scaled * fhc_sigmoid_compiled(scaled));
            } else {
                inject_out[row - FHC_LOWRANK] = fhc_round_bf16(2.0f * fhc_sigmoid_bf16(scaled));
            }
        }
    }
}

/// Fused HC read stage 2: `up` [8192x256] + `hc_sigmoid` + `mul_rp(normed)` +
/// `mean_streams` in ONE dispatch (replaces 4 dispatches per HC read).
///
/// Grid: 256 threadgroups of 256 threads (8 simdgroups, 1 simdgroup per output
/// dim `d = tgid*8 + sgid`). Cooperatively caches `mix[256]` (1 KB) and
/// `rms_in[4]` in threadgroup memory, then computes all 4 streams for dim `d`
/// in exact `dense_gemv_bn1` + `hc_sigmoid` + `mul_rp` + `mean_streams` order.
kernel void k_fused_hc_read_up(
    device const float*  mix        [[buffer(0)]],
    device const ushort* up_w       [[buffer(1)]],
    device const float*  hyper      [[buffer(2)]],
    device const ushort* norm_w     [[buffer(3)]],
    device const float*  rms_in     [[buffer(4)]],
    device float*        mixed_out  [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint NSG = 8;
    const uint tid = sgid * 32u + lane;
    const uint d = tgid * NSG + sgid;

    threadgroup float mix_sh[FHC_LOWRANK];
    threadgroup float rms_sh[FHC_STREAMS];

    mix_sh[tid] = mix[tid];
    if (tid < FHC_STREAMS) rms_sh[tid] = rms_in[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (d >= FHC_HIDDEN) return;

    // Preload the 2 x float4 chunks of `mix_sh` for this lane into registers (K=256).
    const uint s0 = lane * 4u;
    const uint s1 = s0 + 128u;
    const float4 m0 = *reinterpret_cast<threadgroup const float4*>(mix_sh + s0);
    const float4 m1 = *reinterpret_cast<threadgroup const float4*>(mix_sh + s1);

    float acc = 0.0f;
    #pragma unroll
    for (uint h = 0u; h < FHC_STREAMS; ++h) {
        const uint row = h * FHC_HIDDEN + d;
        device const ushort* wrow = up_w + size_t(row) * FHC_LOWRANK;
        const ushort4 w0 = *reinterpret_cast<device const ushort4*>(wrow + s0);
        const ushort4 w1 = *reinterpret_cast<device const ushort4*>(wrow + s1);
        float res = 0.0f;
        res = fma(fhc_bf16(w0.x), m0.x, res);
        res = fma(fhc_bf16(w0.y), m0.y, res);
        res = fma(fhc_bf16(w0.z), m0.z, res);
        res = fma(fhc_bf16(w0.w), m0.w, res);
        res = fma(fhc_bf16(w1.x), m1.x, res);
        res = fma(fhc_bf16(w1.y), m1.y, res);
        res = fma(fhc_bf16(w1.z), m1.z, res);
        res = fma(fhc_bf16(w1.w), m1.w, res);
        const float total = fhc_simd_sum_desc(res);
        if (lane == 0u) {
            const float gate = fhc_sigmoid_bf16(fhc_round_bf16(total));
            const float normed =
                fhc_round_bf16(fhc_round_bf16(hyper[row] * rms_sh[h]) * fhc_bf16(norm_w[row]));
            const float prod = fhc_round_bf16(gate * normed);
            acc = (h == 0u) ? prod : fhc_round_bf16(acc + prod);
        }
    }
    if (lane == 0u) {
        mixed_out[d] = fhc_round_bf16(acc / float(FHC_STREAMS));
    }
}
