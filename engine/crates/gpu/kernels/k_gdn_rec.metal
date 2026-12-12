// V5b — GDN delta-rule recurrence, per-row checkpoints and output gate.
// Owner: V5b. Concatenated after k_gdn_pre.metal by blk_gdn::kernel_source;
// its GDN constants and gdn_* BF16 helpers are deliberately reused.
//
// CPU oracle: model::gdn::emu_stages::{recurrence,sigmoid_gate}. The recurrent
// state is always f32 [32,128,128]. One simdgroup owns one (value head,dv)
// row for the whole call and loops over time, so no cross-time parallelism,
// atomics or global barrier is needed. Each lane owns four contiguous dk.

#pragma clang fp contract(off)

constant constexpr uint GDN_REC_CONV_STATE_LEN = (GDN_CONV_KERNEL - 1u) * GDN_CONV_DIM;

/// Optional checkpoint layout, in f32 elements, per input row:
///   [conv: 3*8192 | recurrent: 32*128*128].
/// This kernel writes the recurrent part after each row. The convolution part
/// is emitted by k_gdn_conv_checkpoints before the V5a conv updates its state.
kernel void k_gdn_recurrence(
    device const float* q       [[buffer(0)]],
    device const float* k       [[buffer(1)]],
    device const float* v       [[buffer(2)]],
    device const float* g       [[buffer(3)]],
    device const float* beta    [[buffer(4)]],
    device float*       state   [[buffer(5)]],
    device float*       y       [[buffer(6)]],
    device float*       ckpt    [[buffer(7)]],
    constant uint&      rows    [[buffer(8)]],
    constant uint&      ckpt_stride [[buffer(9)]],
    constant uint&      has_ckpt [[buffer(10)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint head = tgid / GDN_HEAD_DIM;
    const uint dv = tgid % GDN_HEAD_DIM;
    const uint qk_head = head / 2u;
    const uint start = lane * 4u;
    const uint state_base = (head * GDN_HEAD_DIM + dv) * GDN_HEAD_DIM + start;

    for (uint row = 0u; row < rows; ++row) {
        const uint qk_base = row * GDN_KEY_DIM + qk_head * GDN_HEAD_DIM + start;
        const float decay = g[row * GDN_VALUE_HEADS + head];
        const float b = beta[row * GDN_VALUE_HEADS + head];

        // S *= g, then kv = S.k. Four contiguous values per lane, explicit
        // FMA in the same order as emu_stages::recurrence, then simd_sum xor.
        float kv = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint index = state_base + i;
            const float decayed = state[index] * decay;
            state[index] = decayed;
            kv = fma(decayed, k[qk_base + i], kv);
        }
        const float kv_sum = simd_sum(kv);
        const uint value_index = row * GDN_VALUE_DIM + head * GDN_HEAD_DIM + dv;
        const float delta = (v[value_index] - kv_sum) * b;

        // S += delta ⊗ k, then y = S.q. The state update and output product
        // are separate explicit FMAs, exactly as in the approved CPU oracle.
        float out = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint index = state_base + i;
            const float updated = fma(k[qk_base + i], delta, state[index]);
            state[index] = updated;
            out = fma(updated, q[qk_base + i], out);
        }
        y[value_index] = gdn_round_bf16(simd_sum(out));

        if (has_ckpt != 0u) {
            const uint destination = row * ckpt_stride + GDN_REC_CONV_STATE_LEN + state_base;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                ckpt[destination + i] = state[state_base + i];
            }
        }
    }
}

/// Reconstruct the convolution tail after every prefix row without mutating
/// the live state. Dispatch before k_gdn_conv1d. For prefix length row+1, the
/// tail is the final three rows of concat(initial_conv, qkv[0..=row]).
kernel void k_gdn_conv_checkpoints(
    device const float* qkv          [[buffer(0)]],
    device const float* initial_conv [[buffer(1)]],
    device float*       ckpt         [[buffer(2)]],
    constant uint&      rows         [[buffer(3)]],
    constant uint&      ckpt_stride  [[buffer(4)]],
    uint channel [[thread_position_in_grid]])
{
    if (channel >= GDN_CONV_DIM) return;
    for (uint row = 0u; row < rows; ++row) {
        #pragma unroll
        for (uint target = 0u; target < GDN_CONV_KERNEL - 1u; ++target) {
            const uint source = row + 1u + target;
            const float value = source < GDN_CONV_KERNEL - 1u
                ? initial_conv[source * GDN_CONV_DIM + channel]
                : qkv[(source - (GDN_CONV_KERNEL - 1u)) * GDN_CONV_DIM + channel];
            ckpt[row * ckpt_stride + target * GDN_CONV_DIM + channel] = value;
        }
    }
}

/// `(sigmoid(z.astype(f32)) * normed.astype(f32)).astype(bf16)`.
/// Unlike the scalar beta gate, this sigmoid is the eager f32 path: no BF16
/// rounding of exp/denominator/reciprocal; only the final product is rounded.
kernel void k_gdn_sigmoid_gate(
    device const float* normed [[buffer(0)]],
    device const float* z      [[buffer(1)]],
    device float*       out    [[buffer(2)]],
    constant uint&      n      [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= n) return;
    const float gate = z[tid];
    const float reciprocal = 1.0f / (1.0f + exp(abs(gate)));
    const float sigmoid = gate < 0.0f ? reciprocal : 1.0f - reciprocal;
    out[tid] = gdn_round_bf16(sigmoid * normed[tid]);
}
