---
id: ADR-002
title: "ADR 002: Language Choice"
type: adr
status: accepted
layer: "2. Architectural Decision Records (ADRs)"
updated: 2026-12-10
---

# ADR 002: Language Choice

## Status
Accepted after Phase -1 (decision spike with real measurements)

## Context
We need to choose the language for the inference engine. We analyzed:
- Zig (zero hidden allocations, but async/await removed, unstable std, AI generates it with difficulty)
- Rust (safety, ML ecosystem, mature async, AI generates it well)
- Python (rich ecosystem, but GC/overhead)
- C++ (maximum performance, complex build)
- Clojure/Elixir/Haskell (functional, GC pauses/JVM overhead)

## Corrected facts (Opus 5.5 validation)

1. **Zig does not compile to Metal**: Zig does not generate MSL or AIR. The shaders are MSL compiled with `xcrun metal` or at runtime. The Metal API is Objective-C: in Zig you call it via `objc_msgSend` (zig-objc) or through a C/ObjC shim. **Rust and Zig are tied on this point** (Rust uses objc2-metal).
2. **async/await removed in Zig 0.11**: It does not exist in 0.13/0.14/0.15. The new `std.Io` interface is arriving and is still unstable. The server/scheduler layer needs threads + kqueue/libxev, or a language with mature async.
3. **Zig 0.13 outdated**: Every minor version breaks the std (ArrayList, std.Io, build API). The exact version must be pinned, with an upgrade policy.
4. **"Zero hidden allocations via comptime"**: This has nothing to do with comptime. Allocations are explicit (allocators). For the inference hot path it matters little: decode is limited by memory bandwidth on the GPU.
5. **AI generates Zig with difficulty**: Little Zig in the training data, and the std changes every version. The model mixes APIs from 0.11 to 0.15.
6. **MTPLX is Apache 2.0**: Not proprietary. Porting code is allowed (keep the notice and NOTICE).

## Decision
- **Main language: Rust**
- **Kernels**: Metal (MSL shaders) + Rust (via objc2-metal)
- **API**: OpenAI-compatible (Rust + Axum/tokio)
- **Concurrency**: tokio (async server) + dedicated Metal worker thread
- **No Python in the engine**: Python only for external tools

## Rationale for Rust
1. **AI generates Rust better**: more training data, mature ecosystem
2. **Mature async**: tokio for the server/scheduler
3. **ML ecosystem**: candle, mistral.rs, tiktoken-rs, tokenizers, minijinja
4. **Safety**: the borrow checker prevents memory bugs
5. **Metal via objc2-metal**: same FFI cost as Zig

## Consequences
- **Rust**: rich ecosystem, mature async, AI generates it well, more complex build (Cargo)
- **Zig**: not selected: unstable std, async removed, AI generates unreliable code

## Alternatives considered
- **Python + MLX (oMLX)**: fast, 98 tok/s, but depends on Python and MLX
- **mlx-c (hybrid route)**: own engine on top of mlx-c, MVP in weeks — **default hypothesis, to be validated at the start of Phase 0**
- **llama.cpp (GGUF)**: maximum support, but not MLX-native
- **Clojure/Elixir/Haskell**: GC pauses/JVM overhead, no native Metal

## Phase -1: Decision spike (1-1.5 weeks)

Measure 4-bit GEMV + Metal dispatch in Zig, Rust and mlx-c against MLX:
1. 4-bit quantized GEMV kernel in Zig (via zig-objc)
2. 4-bit quantized GEMV kernel in Rust (via objc2-metal)
3. mlx-c arm: the same GEMV via mlx_quantized_matmul called from Rust and Zig
4. Measure effective GB/s on the M3 Max
5. Measure dispatch overhead (synthetic decode tokens/s with N kernels per layer)
6. Decide the language (Zig or Rust): if the difference in effective GB/s between the arms is ≤ 10%, decide on productivity (Rust)
7. Check the mlx-c C API header for the presence of `mlx_fast_metal_kernel` and `gather_qmm`
8. Decide the route (from scratch vs mlx-c): mlx-c as the default; from scratch only if mlx-c is unviable (`metal_kernel`/`gather_qmm` missing in the C API, or mlx-c arm dispatch overhead > 2× that of the direct Metal arm)
9. Record the result in ADR-002

## Phase -1 results (2026-12-10) — Final validation

### Spike configuration (common to all arms)
- **Hardware**: MacBook Pro M3 Max (48 GB unified)
- **Single source kernel**: `spike/phase_minus_1/shared/gemv_4bit.metal`
- **Kernel SHA256**: `257d4656b56dd1108cb9070d28771f21d6cffd4515dcd9e03bbe628ec41e5767` (all direct Metal arms)
- **Kernel function**: `gemv_4bit_opt` (optimized: 512 threadgroups × 64 threads, 2 simdgroups/TG, 4 rows/simdgroup, uint2 loads, bias factoring, simd_sum)
- **GEMV configuration**: K=4096, N=4096, group_size=64, bits=4 (affine, MLX format: w uint32 [N,K/8], scales/biases half [N,K/gs])
- **Data protocol**: documented in `shared/README.md`. (Note: the arms do not all use the same data generator: Zig/Obj-C use splitmix64; Rust chained_v2 uses ChaCha8 with a different distribution; so `max_abs_err` is not comparable between Rust and Zig/Obj-C, only `max_rel_err`/correctness.)
- **Iterations**: 10 warmup (full chain) + 50 measurements (Rust/Obj-C) / 100 measurements (Zig)
- **Kernels per eval**: 80 (simulates ~40 layers × 2 GEMV/layer)
- **Distinct matrices**: 80 (~756 MB total, > SLC)
- **Real chaining**: the output of kernel i feeds the input of kernel i+1
- **GPU time**: measured via the command buffer's GPUStartTime/GPUEndTime
- **Measured roofline**: 354.24 GB/s (3 streams: 1 read + 2 writes, `spike/phase_minus_1/results/roofline.json`)

### Unified results table (Direct Metal)

| Metric | Zig + Metal | Rust + Metal | Obj-C + Metal |
|---|---|---|---|
| **Result file** | `zig_metal_opt.json` | `rust_metal_chained_v2.json` (valid; `rust_metal_gemv_opt.json` marked `invalid=true`) | `objc_metal_gemv_opt.json` |
| **kernel_sha256** | `257d4656b56dd1108cb9070d28771f21d6cffd4515dcd9e03bbe628ec41e5767` | `257d4656b56dd1108cb9070d28771f21d6cffd4515dcd9e03bbe628ec41e5767` | `257d4656b56dd1108cb9070d28771f21d6cffd4515dcd9e03bbe628ec41e5767` |
| **correctness_passed** | true | true | true |
| **max_abs_err** | 6.73e-04 | 2.50e-01 | 6.01e-04 |
| **max_rel_err** | 2.93e-04 | 3.20e-04 | 2.63e-04 |
| **Chained (80 kernels) GPU p50** | 2364.9 µs | 2404.8 µs | 2365.3 µs |
| **Chained (80 kernels) GB/s (GPU p50)** | **319.8 GB/s** | **314.5 GB/s** | **319.7 GB/s** |
| **Chained (80 kernels) wall p50** | 2708.0 µs | 4792.2 µs | 2634.7 µs |
| **% Roofline (GPU p50)** | **90.3%** | **88.8%** | **90.3%** |
| **Single kernel GPU p50** | 17.8 µs | 17.6 µs | 17.2 µs |
| **Single kernel GB/s (GPU p50)** | 531 GB/s* | 536 GB/s* | 549 GB/s* |
| **Encode/host CPU p50 (80 dispatches)** | 49.1 µs | 1718 µs | N/A** |
| **Iterations** | 100 | 50 | 50 |

*Single-kernel reuses the same matrix (9.45 MB) and probably stays in the SLC; do not use it as DRAM bandwidth.
**Obj-C does not measure encode/commit separately.
Note: `rust_metal_gemv_opt.json` (574 GB/s, 162% roofline) is marked `invalid=true` on disk (wrong dispatch 512/4096 rows, correctness inserted by hand). The valid Rust result is `rust_metal_chained_v2.json`.

### MLX Python arm (reference, not mlx-c)
- **Chained (80 kernels, 80 distinct matrices, ~756 MB)**: 278 GB/s (78.5% roofline), `mlx_c_proper_v2.json` (Python script using `mlx.core`, not the mlx-c C API).
- **Single kernel**: 44.6 GB/s
- Note: The file name is historical/misleading; the script uses Python `mlx.core`.

### Rust + mlx-c arm
- **Status**: The binary links and compiles, but fails at runtime with **SIGSEGV** when calling `mlx_matmul`/`mlx_quantized_matmul` (exit 139). No valid benchmark was produced. See `spike/phase_minus_1/results/rust_mlx_c_gemv_4bit.json` (error recorded) and `spike/phase_minus_1/mlx_c/BUILD.md`.
- **Next**: Isolate the cause with a minimal mlx-c C example (`mlx_array_new()` as output, valid shapes/dtypes, `mlx.metallib` on the path) before attributing it to an MLX bug.

### mlx-c C API check (headers in `third_party/mlx-c/mlx/c/`)
- ✅ `mlx_fast_metal_kernel_new` in `fast.h:161` — custom Metal kernels
- ✅ `mlx_gather_qmm` in `ops.h:539` — MoE with gather
- ✅ `mlx_quantized_matmul` in `ops.h:925` — 4-bit quantized GEMV/GEMM
- ✅ The API is **pure C** (extern "C") — usable via FFI from Rust/Zig

### Decisions

**Language: Rust** (accepted)
- Performance reason: Zig and Obj-C reach ~90% of the roofline (320 GB/s) and Rust chained_v2 reaches 88.8% (314.5 GB/s) with the **same optimized kernel**. The difference between direct Metal arms is < 10% when the kernel is identical.
- Productivity reason: mature async/await (tokio), rich ML ecosystem (candle, tokenizers, tiktoken-rs), AI generates Rust code with high reliability.
- Zig 0.17.1 fixed the incompatibility with macOS 27 (libSystem symbols), but was not selected because of: async/await removed, smaller ML ecosystem, AI generates less reliable code.

**Route: mlx-c (hybrid) — default hypothesis, to be validated at the start of Phase 0**
- The MLX C API exposes all required primitives in pure C.
- Mandatory next step: fix the mlx-c SIGSEGV (the binary compiles but fails at runtime when calling `mlx_matmul`/`mlx_quantized_matmul`, exit 139), then compile mlx-c, generate Rust bindings via `bindgen`, and measure FFI overhead vs direct MLX Python.
- If FFI overhead < 10%, confirm mlx-c + Rust as the default; otherwise, re-evaluate the "from scratch" route (direct Metal with optimized kernels).

**Next steps (start of Phase 0)**
1. Fix the mlx-c SIGSEGV (minimal C example with `mlx_array_new()`, valid shapes/dtypes, `mlx.metallib` on the path); compile mlx-c pinned at commit `3a68346`.
2. Generate Rust bindings (`mlx-sys`) via `bindgen` over the `mlx/c/*.h` headers.
3. Measure mlx-c FFI overhead vs direct MLX Python with chained 4-bit GEMV (80 kernels).
4. If FFI overhead < 10%, confirm the mlx-c + Rust route as the default.
5. Start Phase 0 (forward pass + parity + tokenizer/encoder + OpenAI-compatible API).

### Experiments (parallel, they do not block Phase 0)
10. Test in MTPLX: top-k 8 vs 16 on math (N ≥ 3 seeds)
11. Test in MTPLX: default indexer_budget vs 4× vs dense (N ≥ 3 seeds)