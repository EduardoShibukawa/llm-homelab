---
id: REF-ANTI-SLOP
type: research
status: active
layer: "Layer 10 - Research, Explorations & Tooling References"
updated: 2026-12-10
---

# Anti-Slop Engineering Discipline & Systems Architecture References

Authoritative engineering references and architectural principles to prevent AI-generated complexity ("slop"), shallow abstractions, and performance regressions in our native Apple Silicon LLM inference engine (Rust/Zig + Metal/MSL).

---

## 1. Anti-Slop & Systems Discipline

### TigerStyle (TigerBeetle Systems Guild)
- **Explicit Limits Everywhere**: Every dynamic dimension must have a hard compile-time or startup bound (`MAX_BATCH_SIZE`, `MAX_SEQ_LEN`, bounded ring buffers). Unbounded dynamic collections (`Vec::new()`, resizing buffers, heap-allocated maps) are strictly forbidden in hot paths.
- **Aggressive Assertions on Invariants**: Document and verify all assumptions at runtime (`assert!`, `debug_assert!`). Crash immediately upon invariant violation rather than allowing silent memory corruption or numerical drift:
  ```rust
  debug_assert!(kv_len < MAX_SEQ_LEN, "KV cache overflow: {kv_len} >= {MAX_SEQ_LEN}");
  debug_assert_eq!(dim % 32, 0, "Dimension must align with Metal simdgroup width");
  ```
- **Zero Hidden Allocations**: All weights, intermediate activations, KV caches, and scratchpads are preallocated during engine initialization. Per-token forward passes must perform zero allocations (`malloc`, `free`, `realloc`, hidden cloning, string formatting).
- **Pairing Allocation & Deallocation**: Every allocation must have an explicit, symmetrical deallocation or statically verified lifetime scope (e.g., arena lifetimes, RAII guards, or explicit free pairing):
  ```zig
  // Arena scratchpad discipline: reset offset per token without heap round-trips
  scratch_arena.reset(.retain_capacity);
  ```
- **Simplicity Over Cleverness**: Prefer flat structs, static dispatch, and linear control flow over deeply nested trait hierarchies, macro DSLs, and speculative extensibility hooks.

### A Philosophy of Software Design (John Ousterhout)
- **Deep Modules**: Strive for modules that present a minimal, ergonomic interface while hiding massive implementation complexity. For example, an opaque `EngineContext` or `KVCache` interface exposes simple `step(token) -> Token` or `append(layer, k, v)` methods, entirely concealing Metal encoders, buffer ring offsets, and residency sets.
- **Eliminate Shallow Wrapper Slop**: Reject "pass-through" structs, single-method trait indirection, and trivial adapter classes that merely forward arguments. Every abstraction layer must pull its cognitive weight.
- **Define Errors Out of Existence**: Structure APIs and internal state representations such that error conditions are impossible to represent, rather than littering every inner function with boilerplate error branching.

### Parse, Don't Validate (Alexis King)
- **Type-Safe Domain Boundaries**: Ingest untrusted input at API boundaries (`SPEC-001` HTTP JSON payloads, CLI arguments) and parse immediately into validated algebraic types:
  ```rust
  pub enum SamplingConfig {
      Greedy,
      Stochastic { temperature: PositiveF32, top_p: UnitInterval, top_k: NonZeroU32 },
  }
  ```
- **Infallible Inner Core**: Once data passes the boundary, downstream tensor engines, samplers, and Metal dispatchers operate solely on valid domain types—eliminating defensive assertions, fallback unwraps, and boolean flag proliferation in performance-critical code.

---

## 2. Inference Engine & GPU Architecture References

### Making Deep Learning Go Brrrr (Horace He)
- **Execution Regimes**:
  - *Compute-Bound*: Arithmetic intensity (FLOPs/byte) is high enough to saturate GPU ALUs (e.g., prompt prefill at large batch sizes).
  - *Memory-Bandwidth-Bound*: Arithmetic intensity is low; throughput is throttled by memory bus transfer speed (e.g., single-batch autoregressive decode, reading 35B model weights per token).
  - *Overhead-Bound*: Execution is dominated by CPU driver encode latency, kernel launch overhead, or OS thread scheduling.
- **Apple Silicon Decode Reality**: Single-stream decode on M3 Max (300–400 GB/s unified memory) is fundamentally bandwidth-bound. Any CPU-side driver overhead, excessive command buffer commits, or synchronization blocks will push the engine into the overhead-bound regime, severely degrading tok/s.

### llama.cpp (Metal Backend) & Apple MLX
- **Quantized GEMV Kernels**: Matrix-vector operations read block-quantized weights (Q4_0, Q4_K, Q8_0) directly into GPU simdgroups, dequantizing on-the-fly in registers to maximize memory bus saturation.
- **Aggressive Kernel Fusion**: Combine sequential memory-bandwidth-bound operations (e.g., RMSNorm + QKV projection + RoPE; SwiGLU activation + elementwise scaling) into single fused MSL kernels to avoid intermediate round-trips to VRAM.
- **Unified Memory Architecture (UMA) Zero-Copy**: Leverage `MTLStorageModeShared` with `memmap2`. Weights mapped from disk are directly accessible by both CPU and Metal GPU without host-to-device PCIe copies or duplicate buffer allocations.

### vLLM & PagedAttention (Kwon et al.)
- **Paged KV Management**: Allocate KV caches in fixed-size physical blocks (e.g., 16 or 32 tokens) rather than contiguous memory chunks, preventing memory fragmentation and out-of-memory stalls.
- **Prefix-Cache Isolation & Virtual Mapping**: Map logical sequence positions to physical block IDs through a block table. Enables zero-copy prompt sharing across concurrent streams, clean prefix cache reuse, and trivial rollbacks for speculative decoding.

---

## 3. Rust & Metal Best Practices

### Rust API Guidelines & The Rustonomicon
- **Minimal, Audited `unsafe` Surface**: Encapsulate all raw FFI pointers and Objective-C runtimes (`objc2-metal`, `objc2-foundation`) behind safe, sound interfaces. Every `unsafe` block must state clear preconditions via explicit `// SAFETY:` invariant annotations.
- **Sound `Send`/`Sync` Engine Threading**: Objective-C objects like `Retained<MTLCommandQueue>` must be isolated on a dedicated OS worker thread or wrapped in sound synchronization abstractions, avoiding raw pointer leaking across Tokio async task boundaries:
  ```rust
  // Confine non-Send/Sync Metal handles to a dedicated engine thread
  pub struct MetalWorkerHandle {
      tx: tokio::sync::mpsc::Sender<StepCommand>,
  }
  ```
- **Enforced Usage with `#[must_use]`**: Tag all command tokens, allocation receipts, and `Result` types with `#[must_use]` so callers cannot inadvertently discard GPU synchronization status or buffer ownership.

### Apple Metal Best Practices Guide
- **Explicit Resource Residency**: Pre-register model weights and persistent activation heaps using `useResource:usage:` or Metal Heaps (`MTLHeap`). Avoid creating or releasing `MTLBuffer` instances inside the decode loop.
- **Command Buffer Batching**: Encode all layers of a transformer forward pass into a single `MTLCommandBuffer` per token. Minimize encoder switches and avoid splitting passes across multiple separate command buffers.
- **Zero CPU-GPU Synchronization Stalls**: Never call `waitUntilCompleted()` synchronously in the decode loop. Employ double-buffering or triple-buffering rings for output logits/tokens and register asynchronous completion callbacks (`addCompletedHandler:`) to overlap CPU sampling with GPU forward execution.

---

## 4. Anti-Slop Checklist for Agents & Reviewers (Opus 5.5)

Before submitting or approving code changes, verify against this strict quality rubric:

| Dimension | Audit Question | Gate Criteria |
|---|---|---|
| **Zero-Alloc Hot Loop** | Does the decode path invoke `malloc`, `Vec`, `Box`, `String`, or formatting macros? | **FAIL** if any heap allocation occurs during per-token execution. |
| **Static Bounds** | Are all buffers, batch sizes, sequence lengths, and queues bounded? | **FAIL** if unbounded growth or dynamic map insertions exist. |
| **Deep Abstraction** | Does each struct/module hide substantial complexity behind a clean API? | **FAIL** if shallow 1-to-1 wrapper structs or pass-through traits are added. |
| **Parse Boundaries** | Are inputs (`SPEC-001`) parsed into strong domain types at the entry boundary? | **FAIL** if unvalidated primitives, raw strings, or sentinel values penetrate inner layers. |
| **GPU Dispatch** | Is the entire transformer pass batched into a single command buffer? | **FAIL** if per-layer sync calls (`waitUntilCompleted`) or multi-buffer spam occur. |
| **Kernel Fusion** | Are memory-bandwidth-bound elementwise operations fused? | **FAIL** if separate kernels are dispatched for consecutive unfused elementwise ops. |
| **FFI Safety** | Does every `unsafe` block have an explicit, rigorous `// SAFETY:` comment? | **FAIL** if raw pointers or FFI calls lack documented safety invariants. |
