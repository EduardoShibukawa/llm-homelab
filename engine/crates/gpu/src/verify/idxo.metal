
kernel void k_idxo_verify_copy_tokens(
    device uint*       dst [[buffer(0)]],
    device const uint* d1  [[buffer(1)]],
    device const uint* d2  [[buffer(2)]],
    device const uint* d3  [[buffer(3)]],
    constant uint&     k   [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid == 0) {
        if (k >= 1u) { dst[1] = d1[0]; }
        if (k >= 2u) { dst[2] = d2[0]; }
        if (k >= 3u) { dst[3] = d3[0]; }
    }
}
