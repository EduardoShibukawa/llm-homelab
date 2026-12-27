// ----------------------------------------- 3. Wide Fused HC Read (down / up)

template <uint VECS>
METAL_FUNC void v14_hc_read_down_impl(
    device const float*  hyper,
    device const ushort* norm_w,
    device const ushort* down_w,
    device const ushort* inject_w,
    device float*        mix_out,
    device float*        inject_out,
    device float*        rms_out,
    float eps,
    uint has_inject,
    uint tgid,
    uint sgid,
    uint lane,
    threadgroup float* tree,
    threadgroup float* rms_sh,
    threadgroup float* partials) {
    constexpr uint NSG = 8;
    constexpr uint ROWS_PER_TG = 2;
    const uint tid = sgid * 32u + lane;
    const uint total_rows = has_inject != 0u ? (V14_HC_LOWRANK + V14_HC_STREAMS) : V14_HC_LOWRANK;

    // Parallel 4-stream RMSNorm (exact 16-SG xor tree in 2 barriers instead of 3*4*VECS).
    {
        const uint h = sgid >> 1;          // 0..3 (2 SGs per stream)
        const uint half_idx = sgid & 1u;   // 0..1 (8 logical SGs per half)
        const uint stream_base = h * V14_HC_HIDDEN;
        for (uint v = 0u; v < VECS; ++v) {
            device const float* hrow = hyper + size_t(v) * V14_HC_FLAT + stream_base;
            #pragma unroll
            for (uint p = 0u; p < 8u; ++p) {
                const uint lsg = half_idx * 8u + p; // 0..15
                const uint start = (lsg * 32u + lane) * 4u;
                const float4 xv = *reinterpret_cast<device const float4*>(hrow + start);
                float acc = 0.0f;
                acc = fma(xv.x, xv.x, acc);
                acc = fma(xv.y, xv.y, acc);
                acc = fma(xv.z, xv.z, acc);
                acc = fma(xv.w, xv.w, acc);
                const float s = simd_sum(acc);
                if (lane == 0u) tree[(v * V14_HC_STREAMS + h) * 16u + lsg] = s;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgid < V14_HC_STREAMS) {
            for (uint v = 0u; v < VECS; ++v) {
                float val = (lane < 16u) ? tree[(v * V14_HC_STREAMS + sgid) * 16u + lane] : 0.0f;
                #pragma unroll
                for (uint off = 1u; off < 32u; off <<= 1u) {
                    val += simd_shuffle_xor(val, off);
                }
                if (lane == 0u) {
                    const float inv = 1.0f / sqrt(val / float(V14_HC_HIDDEN) + eps);
                    rms_sh[v * V14_HC_STREAMS + sgid] = inv;
                    if (tgid == 0u) rms_out[v * V14_HC_STREAMS + sgid] = inv;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint row0 = tgid * ROWS_PER_TG;
    device const ushort* wrows[ROWS_PER_TG];
    uint row_idx[ROWS_PER_TG];
    #pragma unroll
    for (uint r = 0u; r < ROWS_PER_TG; ++r) {
        const uint row = row0 + r;
        row_idx[r] = row;
        if (row < V14_HC_LOWRANK) {
            wrows[r] = down_w + size_t(row) * V14_HC_FLAT;
        } else if (row < total_rows) {
            wrows[r] = inject_w + size_t(row - V14_HC_LOWRANK) * V14_HC_FLAT;
        } else {
            wrows[r] = down_w;
        }
    }

    float res[ROWS_PER_TG][VECS];
    #pragma unroll
    for (uint r = 0u; r < ROWS_PER_TG; ++r) {
        #pragma unroll
        for (uint v = 0u; v < VECS; ++v) res[r][v] = 0.0f;
    }

    for (uint start = sgid * 128u + lane * 4u; start < V14_HC_FLAT; start += 1024u) {
        const uint h = start / V14_HC_HIDDEN;
        const ushort4 wnv = *reinterpret_cast<device const ushort4*>(norm_w + start);
        const float wn0 = v14_bf16_u16(wnv.x);
        const float wn1 = v14_bf16_u16(wnv.y);
        const float wn2 = v14_bf16_u16(wnv.z);
        const float wn3 = v14_bf16_u16(wnv.w);

        float w0[ROWS_PER_TG], w1[ROWS_PER_TG], w2[ROWS_PER_TG], w3[ROWS_PER_TG];
        #pragma unroll
        for (uint r = 0u; r < ROWS_PER_TG; ++r) {
            if (row_idx[r] < total_rows) {
                const ushort4 wv = *reinterpret_cast<device const ushort4*>(wrows[r] + start);
                w0[r] = v14_bf16_u16(wv.x);
                w1[r] = v14_bf16_u16(wv.y);
                w2[r] = v14_bf16_u16(wv.z);
                w3[r] = v14_bf16_u16(wv.w);
            } else {
                w0[r] = 0.0f; w1[r] = 0.0f; w2[r] = 0.0f; w3[r] = 0.0f;
            }
        }

        #pragma unroll
        for (uint v = 0u; v < VECS; ++v) {
            const float inv = rms_sh[v * V14_HC_STREAMS + h];
            const float4 xv = *reinterpret_cast<device const float4*>(
                hyper + size_t(v) * V14_HC_FLAT + start);
            const float nx0 = v14_round_bf16(v14_round_bf16(xv.x * inv) * wn0);
            const float nx1 = v14_round_bf16(v14_round_bf16(xv.y * inv) * wn1);
            const float nx2 = v14_round_bf16(v14_round_bf16(xv.z * inv) * wn2);
            const float nx3 = v14_round_bf16(v14_round_bf16(xv.w * inv) * wn3);
            #pragma unroll
            for (uint r = 0u; r < ROWS_PER_TG; ++r) {
                res[r][v] = fma(w0[r], nx0, res[r][v]);
                res[r][v] = fma(w1[r], nx1, res[r][v]);
                res[r][v] = fma(w2[r], nx2, res[r][v]);
                res[r][v] = fma(w3[r], nx3, res[r][v]);
            }
        }
    }

    #pragma unroll
    for (uint r = 0u; r < ROWS_PER_TG; ++r) {
        #pragma unroll
        for (uint v = 0u; v < VECS; ++v) {
            const float s = v14_simd_sum_desc(res[r][v]);
            if (lane == 0u) partials[(r * VECS + v) * NSG + sgid] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u && lane < ROWS_PER_TG * VECS) {
        const uint r = lane / VECS;
        const uint v = lane % VECS;
        const uint row = row_idx[r];
        if (row < total_rows) {
            const uint pbase = (r * VECS + v) * NSG;
            float sum = partials[pbase];
            #pragma unroll
            for (uint g = 1u; g < NSG; ++g) sum += partials[pbase + g];
            const float val = v14_round_bf16(sum);
            const float scaled = v14_round_bf16(val / float(V14_HC_STREAMS));
            if (row < V14_HC_LOWRANK) {
                mix_out[size_t(v) * V14_HC_LOWRANK + row] =
                    v14_round_bf16(scaled * v14_sigmoid_compiled_precise(scaled));
            } else {
                inject_out[size_t(v) * V14_HC_STREAMS + (row - V14_HC_LOWRANK)] =
                    v14_round_bf16(2.0f * v14_sigmoid_bf16_precise(scaled));
            }
        }
    }
}

template <uint VECS>
METAL_FUNC void v14_hc_read_up_impl(
    device const float*  mix,
    device const ushort* up_w,
    device const float*  hyper,
    device const ushort* norm_w,
    device const float*  rms_in,
    device float*        mixed_out,
    uint tgid,
    uint sgid,
    uint lane,
    threadgroup float* mix_sh,
    threadgroup float* rms_sh) {
    constexpr uint NSG = 8;
    const uint tid = sgid * 32u + lane;
    const uint d = tgid * NSG + sgid;

    #pragma unroll
    for (uint v = 0u; v < VECS; ++v) {
        mix_sh[v * V14_HC_LOWRANK + tid] = mix[size_t(v) * V14_HC_LOWRANK + tid];
    }
    if (tid < VECS * V14_HC_STREAMS) {
        rms_sh[tid] = rms_in[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (d >= V14_HC_HIDDEN) return;

    const uint s0 = lane * 4u;
    const uint s1 = s0 + 128u;
    float my_acc = 0.0f;

    #pragma unroll
    for (uint h = 0u; h < V14_HC_STREAMS; ++h) {
        const uint row = h * V14_HC_HIDDEN + d;
        device const ushort* wrow = up_w + size_t(row) * V14_HC_LOWRANK;
        const ushort4 w0 = *reinterpret_cast<device const ushort4*>(wrow + s0);
        const ushort4 w1 = *reinterpret_cast<device const ushort4*>(wrow + s1);
        const float f0 = v14_bf16_u16(w0.x);
        const float f1 = v14_bf16_u16(w0.y);
        const float f2 = v14_bf16_u16(w0.z);
        const float f3 = v14_bf16_u16(w0.w);
        const float f4 = v14_bf16_u16(w1.x);
        const float f5 = v14_bf16_u16(w1.y);
        const float f6 = v14_bf16_u16(w1.z);
        const float f7 = v14_bf16_u16(w1.w);
        const float nw = (lane < VECS) ? v14_bf16_u16(norm_w[row]) : 0.0f;

        float my_total = 0.0f;
        #pragma unroll
        for (uint v = 0u; v < VECS; ++v) {
            const float4 m0v = *reinterpret_cast<threadgroup const float4*>(mix_sh + v * V14_HC_LOWRANK + s0);
            const float4 m1v = *reinterpret_cast<threadgroup const float4*>(mix_sh + v * V14_HC_LOWRANK + s1);
            float res = 0.0f;
            res = fma(f0, m0v.x, res);
            res = fma(f1, m0v.y, res);
            res = fma(f2, m0v.z, res);
            res = fma(f3, m0v.w, res);
            res = fma(f4, m1v.x, res);
            res = fma(f5, m1v.y, res);
            res = fma(f6, m1v.z, res);
            res = fma(f7, m1v.w, res);
            const float total = v14_simd_sum_desc(res);
            const float tv = simd_broadcast(total, 0);
            if (lane == v) my_total = tv;
        }
        // Compute all VECS sigmoids and hyper reads in parallel across lanes 0..VECS-1.
        if (lane < VECS) {
            const float gate = v14_sigmoid_bf16_precise(v14_round_bf16(my_total));
            const float normed = v14_round_bf16(
                v14_round_bf16(hyper[size_t(lane) * V14_HC_FLAT + row] * rms_sh[lane * V14_HC_STREAMS + h]) * nw);
            const float prod = v14_round_bf16(gate * normed);
            my_acc = (h == 0u) ? prod : v14_round_bf16(my_acc + prod);
        }
    }
    if (lane < VECS) {
        mixed_out[size_t(lane) * V14_HC_HIDDEN + d] =
            v14_round_bf16(my_acc / float(V14_HC_STREAMS));
    }
}

#define V14_HC_KERNELS(M) \
kernel void k_verify_hc_read_down_m##M( \
    device const float*  hyper      [[buffer(0)]], \
    device const ushort* norm_w     [[buffer(1)]], \
    device const ushort* down_w     [[buffer(2)]], \
    device const ushort* inject_w   [[buffer(3)]], \
    device float*        mix_out    [[buffer(4)]], \
    device float*        inject_out [[buffer(5)]], \
    device float*        rms_out    [[buffer(6)]], \
    constant float&      eps        [[buffer(7)]], \
    constant uint32_t&   has_inject [[buffer(8)]], \
    uint tgid [[threadgroup_position_in_grid]], \
    uint sgid [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float tree[(M) * V14_HC_STREAMS * 16]; \
    threadgroup float rms_sh[(M) * V14_HC_STREAMS]; \
    threadgroup float partials[2 * (M) * 8]; \
    v14_hc_read_down_impl<M>(hyper, norm_w, down_w, inject_w, mix_out, inject_out, rms_out, eps, has_inject, tgid, sgid, lane, tree, rms_sh, partials); \
} \
kernel void k_verify_hc_read_up_m##M( \
    device const float*  mix        [[buffer(0)]], \
    device const ushort* up_w       [[buffer(1)]], \
    device const float*  hyper      [[buffer(2)]], \
    device const ushort* norm_w     [[buffer(3)]], \
    device const float*  rms_in     [[buffer(4)]], \
    device float*        mixed_out  [[buffer(5)]], \
    uint tgid [[threadgroup_position_in_grid]], \
    uint sgid [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float mix_sh[(M) * V14_HC_LOWRANK]; \
    threadgroup float rms_sh[(M) * V14_HC_STREAMS]; \
    v14_hc_read_up_impl<M>(mix, up_w, hyper, norm_w, rms_in, mixed_out, tgid, sgid, lane, mix_sh, rms_sh); \
}

V14_HC_KERNELS(2)
V14_HC_KERNELS(3)
V14_HC_KERNELS(4)
#undef V14_HC_KERNELS

