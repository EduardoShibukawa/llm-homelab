
kernel void k_idxp_resolve(
    device const uint* argmax   [[buffer(0)]],
    device const uint* d1       [[buffer(1)]],
    device const uint* d2       [[buffer(2)]],
    device const uint* d3       [[buffer(3)]],
    device uint*       hist0    [[buffer(4)]],
    device uint*       hist1    [[buffer(5)]],
    device uint*       hist2    [[buffer(6)]],
    device uint*       last_out [[buffer(7)]],
    device uint*       sel      [[buffer(8)]],
    constant uint&     k_prev   [[buffer(9)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid != 0u) return;
    const uint d[3] = { d1[0], d2[0], d3[0] };
    uint h = 0u;
    while (h < k_prev && argmax[h] == d[h]) { h += 1u; }
    if (k_prev > 0u) hist0[0] = d[0];
    if (k_prev > 1u) hist1[0] = d[1];
    if (k_prev > 2u) hist2[0] = d[2];
    last_out[0] = argmax[h];
    sel[0] = h;
}

kernel void k_idxp_copy_sel(
    device const uint* src        [[buffer(0)]],
    device const uint* sel        [[buffer(1)]],
    device uint*       dst        [[buffer(2)]],
    constant uint&     n_words    [[buffer(3)]],
    constant uint&     sel_mul    [[buffer(4)]],
    constant uint&     add        [[buffer(5)]],
    constant uint&     dst_stride [[buffer(6)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= n_words) return;
    const uint row = sel[0] * sel_mul + add;
    dst[tid * dst_stride] = src[row * n_words + tid];
}
