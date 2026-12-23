---
id: PRD-006
title: "Verification hardening for the Rust engine (Kani, Miri, fuzz/proptest) — Lean not adopted"
status: proposed (post-MVP-α)
date: 2026-12-11
owner: Shibuka
---

# PRD-006 — Verification hardening

## Question
Is it worth using Lean (formal proofs) for the Rust engine's tests?

## Decision: do not adopt Lean now
- The dominant risk is **numerical/empirical**: reproducing MLX's behavior in bf16 (reduction order, `qmm` that dequantizes weights to bf16, P in bf16 in the steel SDPA). The reference is another program's behavior, verifiable only by differential tests with dumps — not by mathematical proof.
- Proofs about floating point in Lean are expensive; they would require remodeling the code in Lean (or Aeneas, still research, with no practical support for rayon/mmap/`unsafe`), and the model would drift from the code with every refactor.
- None of the real MVP failures (the bf16 of `qmm`, the SDPA P, PLE) would have been prevented by a formal proof.
- Re-evaluate Lean only if we want a formal specification of the API/sampler contract.

## What to adopt (post-MVP-α, 1–2 days)

| Area | Tool | Property |
|---|---|---|
| PLE n-gram hash (`wrapping_mul`, `rem_euclid`), q4/q8 unpack, 3D expert offsets | **Kani** | Equivalence with a simple reference implementation; no overflow/panic for bounded inputs |
| Loader `unsafe` (mmap, safetensors, slices) | **Miri** | No UB (tests with small synthetic safetensors) |
| Parsers: tool-call, pyjson, SSE, incremental UTF-8 detok | **cargo-fuzz** + **proptest** | No panic on arbitrary input; render→parse round-trip; never emits partial UTF-8 |
| Sampler | **proptest** | `top_k=1` ≡ argmax; normalized mass; determinism per seed; monotonic penalties |
| Forward | Differential tests vs MTPLX (already in place) | Per-block parity and end-to-end KL/top-1 |

## Acceptance
- Kani harnesses running in local CI (`cargo kani`) for PLE/dequant, all verified.
- `cargo +nightly miri test -p loader` green.
- Fuzz ≥ 10 min per target with no crash; corpus saved.
- No parity regression (S5a/S5b unchanged).
