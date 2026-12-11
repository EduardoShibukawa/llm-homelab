---
id: REF-METAL-PERF
title: "Metal & MSL Performance Reference on Apple Silicon"
type: reference
status: active
layer: "10. Research, Explorations & Tooling References"
updated: 2026-12-10
---

# Metal & MSL Performance Reference on Apple Silicon

Engineering reference for low-level MSL kernels and Metal runtime orchestration on Apple Silicon (M3 Max, 400 GB/s unified memory architecture). Targets token decode (GEMV) and prefill (GEMM).

---

## 1. Roofline & Bandwidth-Bound Decode (4-bit GEMV)

Auto-regressive token generation (batch size = 1) is strictly memory-bandwidth bound. Compute intensity is negligible ($O(1)$ FLOPs per byte loaded):

$$\text{Max Throughput (tok/s)} \approx \frac{\text{Memory Bandwidth (GB/s)}}{\text{Active Model Memory Footprint (GB)}}$$

- **M3 Max Ceiling**: 400 GB/s unified memory bandwidth.
- **Qwen4-35B-A3B (MoE 8-of-256 active, ~17 GB loaded / ~4.5 GB active parameters)**:
  - If MoE weights must be streamed: token generation speed is constrained by active weight bytes loaded per step.
  - Practical ceiling without cache reuse: $\sim 300\text{--}350\text{ GB/s}$ sustained (75–88% bus efficiency).
- **Golden Rule**: Never compute what does not save bandwidth; dequantize 4-bit weights on-the-fly in registers/ALU. Never write dequantized weights back to VRAM.

---

## 2. Memory Coalescing & Vectorized Loads

Apple Silicon cache lines are **128 bytes**. Memory controller channels saturate only when SIMD lanes issue aligned, coalesced loads.

- **Vectorized Types**: Load quantized weights using `uint4` (16 bytes = 32 4-bit weights) or `ulong2` (16 bytes).
- **Coalesced Stride**: Consecutive threads in a `simdgroup` (32 threads) should load adjacent contiguous chunks:
  $$\text{SIMD Lane } i \text{ reads } \text{base} + i \times 16 \text{ bytes (512 bytes total per read burst)}.$$
- **Alignment**: Ensure all buffer offsets are aligned to at least 16 bytes (preferably 64/128-byte aligned).

```metal
// Example: Coalesced 16-byte packed 4-bit load across 32 threads
kernel void gemv_q4_kernel(
    device const uchar* weights   [[buffer(0)]], // packed 4-bit
    device const half*  scales    [[buffer(1)]],
    device const half*  input_vec [[buffer(2)]],
    device half*        output    [[buffer(3)]],
    uint  simd_lane               [[thread_index_in_simdgroup]],
    uint  simd_group_id           [[simdgroup_index_in_threadgroup]],
    uint2 group_id                [[threadgroup_position_in_grid]])
{
    // Coalesced 128-bit load: 32 lanes load 512 bytes (1024 4-bit weights) per burst
    uint global_offset = (group_id.x * 1024) + (simd_lane * 16);
    device const uint4* w_ptr = (device const uint4*)(weights + global_offset);
    uint4 packed_raw = *w_ptr; 
    // Unpack in register ALU: no memory spill
}
```

---

## 3. SIMDgroup Operations & Reductions

Apple Silicon executes threads in 32-wide warps (`simdgroup`). Avoid threadgroup barrier synchronization (`threadgroup_barrier`) whenever possible.

- **Primitives**: Use `simd_sum(val)`, `simd_max(val)`, `simd_shuffle(val, lane_id)`.
- **Latency**: `simd_sum` executes in 1–2 GPU cycles without memory access.
- **Cross-SIMD Reductions**: Keep threadgroup size small (e.g., 128 to 256 threads = 4 to 8 simdgroups). Perform local `simd_sum`, store results to a small `threadgroup half shared_scratch[8]`, and let simdgroup 0 do the final reduction.

---

## 4. Occupancy & Avoiding Register Spill

Apple GPU cores dynamically allocate registers per SIMDgroup. High register pressure cuts warp occupancy or triggers spilling to device memory (catastrophic for GEMV).

- **Attribute Qualifier**: Always mark kernels with `[[max_total_threads_per_threadgroup(N)]]` where $N \in \{128, 256, 512\}$.
- **Spill Check**: Compile with `-Rpass=metal` / `xcrun metal -c -frecord-sources` or inspect in Metal System Trace (Instruments).
- **Register Budget**: Keep kernel local variables under 64 32-bit registers per thread to maintain full occupancy (up to 1024 concurrent threads per core on M-series).

---

## 5. Command Buffer & Encoder Batching

Metal driver CPU overhead (`objc_msgSend` + state encoding) can easily surpass kernel execution time (a 50 µs kernel will starve if CPU encoding takes 150 µs).

1. **One Encoder for Multiple Dispatches**: Keep the `MTLComputeCommandEncoder` open. Dispatch layer after layer or parallel experts with `setComputePipelineState` and `dispatchThreadgroups` without calling `endEncoding()`.
2. **One Command Buffer per Token**: Encode the entire forward pass (all 40 layers, GDN, QSA, MoE gating) in **1 single `MTLCommandBuffer`**.
3. **No Per-Layer Sync**: NEVER call `waitUntilCompleted()` or `waitUntilScheduled()` per layer. Only wait or register a completion handler at the end of the full token decode pass.
4. **Pipelining**: While the GPU executes token $N$, the CPU should already be tokenizing or encoding token $N+1$.

---

## 6. Zero-Copy with `MTLStorageModeShared`

On Apple Silicon Unified Memory Architecture (UMA), CPU and GPU access the same physical LPDDR5X DRAM.

- **Storage Mode**: Allocate all model weights, activation buffers, and KV/hybrid state buffers with `MTLResourceStorageModeShared`.
- **Zero-Copy Host Access**:
  - Direct pointer: `buffer.contents()` returns a valid host virtual address.
  - Safe tensors loading: `mmap` the file, create an `MTLBuffer` with `newBufferWithBytesNoCopy:length:options:deallocator:`, avoiding double allocation. Page-align offsets to 4096 (or 16384) bytes.
- **Cache Coherency**: `MTLStorageModeShared` is coherent on Apple Silicon; CPU writes are visible to GPU once the command buffer is committed without explicit flush calls.
