---
id: ADR-003
title: "ADR 003: Production CPU mode and GPU route for the MVP"
type: adr
status: accepted
layer: "2. Architectural Decision Records (ADRs)"
updated: 2026-12-12
---

# ADR 003: Production CPU mode and GPU route for the MVP

## Status

Accepted for the CPU MVP-α and as the direction for Phase 4. No Metal kernel was implemented in S8.

## Context

S8 measured the full engine in Rust release, on the real pack and under an exclusive lock. The protocol used N=3 fresh processes per mode, P3 with 156 tokens, one warmup decode and 64 timed decodes; all numbers below are medians. The breakdown and the raw data are in:

- `docs/benchmarks/2026-12-1x-engine-cpu-baseline.md`
- `docs/tasks/TASK-002-artifacts/dumps/v2/compare_S8.json`

| Measure | Bf16Emu | F32 |
|---|---:|---:|
| Decode, tok/s | 1.578166 | **2.055977** |
| Prefill P3, tok/s | **4.080347** | 2.276620 |
| Startup (open/mmap), s | **0.006049** | 0.006617 |
| Startup+prefill+first decode, s | **38.857388** | 69.004030 |
| Peak RSS, decimal GB | **13.724369** | 13.812498 |

The informative CPU target of 3 tok/s was not reached. The MTPLX reference has already measured 101.1 tok/s with thinking off (`docs/benchmarks/2026-12-10-decode-referencia.md`), while the ≥40 tok/s target belongs to the MVP-β/GPU route, not to the MVP-α.

Amendment E1 §4 allows choosing F32 when it is more precise **and there is no relevant performance cost**. After optimization, F32 is 30.28% faster in decode, but 44.21% slower in P3 prefill and takes 77.58% longer to the first token. That cost is relevant for interactive use. In addition, the comparison against an f64 oracle is S9, still deferred: F32 must not be presented as the precision winner based on the mode's name alone.

## Decision

### 1. Default production CPU mode: Bf16Emu

Keep `Precision::Bf16Emu` as the MVP-α production default.

Reasons:

1. prefill 4.080 versus 2.277 tok/s and time to first token of 38.857 versus 69.004 s;
2. slightly lower RSS and startup equivalent in practice;
3. official S5a parity unchanged and S5b greedy of 32/32 tokens with no divergence;
4. the “no relevant cost” condition for switching the default to F32 is not met.

F32 remains available as an explicit mode for experiments and decode-dominated workloads, where it measured 2.056 versus 1.578 tok/s. The batch-versus-incremental invariance of Bf16Emu remains covered empirically by the S5b greedy; the F32 structural invariance of the cache is bit-exact. The informational F32 diagnostics of S5a changed with the reduction into four accumulators and are not promoted to a gate.

### 2. Recommended GPU route: direct Metal in Rust

For Phase 4, recommend **direct Metal in Rust (MSL via objc2-metal)** as the main route, keeping mlx-c as an alternative conditional on a new valid measurement.

| Evidence | Direct Metal in Rust | mlx-c |
|---|---|---|
| Status | Valid benchmark | Binary compiles/links, but ends in SIGSEGV (exit 139) |
| Chained GEMV, 80 kernels | **314.5 GB/s** | Not measured |
| Roofline measured in the spike | **88.8% of 354.24 GB/s** | Not measured |
| Kernel/correctness | Shared MSL, SHA and correctness recorded | No valid benchmark |
| Required C primitives | Not applicable | `mlx_fast_metal_kernel_new`, `mlx_gather_qmm`, `mlx_quantized_matmul` present in the headers |

Sources: ADR-002 and `spike/phase_minus_1/results/{rust_metal_chained_v2.json,rust_mlx_c_gemv_4bit.json}`. The 278 GB/s result obtained via MLX Python is a useful reference, but **it is not an mlx-c benchmark**.

The spike shows that Rust does not prevent reaching high bandwidth when the MSL is adequate. With mlx-c still lacking a valid run, there is no evidence to pay the integration cost or to apply the >2× overhead rule. Direct Metal also avoids making the SIGSEGV a blocker for the GPU route.

### 3. Conditions for reopening the choice

Re-evaluate mlx-c only after:

1. isolating the SIGSEGV with a minimal C example, pinning commit `3a68346` or another explicitly recorded one;
2. calling `mlx_quantized_matmul` from Rust with valid shapes/dtypes and a locatable `mlx.metallib`;
3. measuring 80 chained kernels, distinct matrices, same geometry and same protocol as the spike;
4. recording GPU and wall GB/s, FFI/dispatch overhead and correctness;
5. demonstrating per-block parity before replacing the validated CPU backend.

If mlx-c produces a valid benchmark and its integration substantially reduces the timeline without relevant loss of performance/parity, this decision may be revised.

## Consequences

- The MVP-α keeps the CPU backend and Bf16Emu as the default; no server or file from another slice needs to change.
- The next bottleneck is compute, not startup: the mmap opens in milliseconds, but the first token pays for the full forward. Health metrics must distinguish bind/`health` from time to first token.
- The 314.5 GB/s result is not a promise of end-to-end tok/s. GDN/QSA/PLE/HC/MoE kernels, dispatch, caches and synchronization still need to be implemented and measured.
- GPU work is left to Phase 4/S11. Do not start Metal kernels within S8.
- The ≥40 tok/s targets and parity with MTPLX performance remain in the MVP-β; S8 provides the baseline and the ratchet, it does not close those targets.
