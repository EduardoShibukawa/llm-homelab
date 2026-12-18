
kernel void k_idxm_mtp_rms_norm_shifted_rows(
    device const float*    x_all     [[buffer(0)]],
    device const uint32_t* weight    [[buffer(1)]],
    device float*          y_all     [[buffer(2)]],
    constant uint&         width     [[buffer(3)]],
    constant uint&         n_threads [[buffer(4)]],
    constant float&        eps       [[buffer(5)]],
    uint row  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    device const float* x = x_all + (size_t)row * width;
    device float* y = y_all + (size_t)row * width;
    threadgroup float tree[32];
    if (tid < 32u) tree[tid] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc = 0.0f;
    for (uint start = tid * 4u; start < width; start += n_threads * 4u) {
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint index = start + i;
            if (index < width) {
                const float value = x[index];
                acc = fma(value, value, acc);
            }
        }
    }
    const float partial = simd_sum(acc);
    if (lane == 0u) tree[sgid] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float value = tree[tid];
        #pragma unroll
        for (uint offset = 1u; offset < 32u; offset <<= 1) {
            value += simd_shuffle_xor(value, offset);
        }
        if (tid == 0u) tree[0] = value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inverse = 1.0f / sqrt(tree[0] / (float)width + eps);
    for (uint i = tid; i < width; i += n_threads) {
        const float scaled = mtp_round_bf16(x[i] * inverse);
        const float shifted = mtp_round_bf16(mtp_bf16_element(weight, i) + 1.0f);
        y[i] = mtp_round_bf16(scaled * shifted);
    }
}
