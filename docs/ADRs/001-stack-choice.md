---
id: ADR-001
title: "ADR 001: Stack Choice"
type: adr
status: proposed
layer: "2. Architectural Decision Records (ADRs)"
updated: 2026-12-10
---

# ADR 001: Stack Choice

## Status
Proposed (corrected after Opus 5.5 validation)

## Context
We need to choose the stack for the inference engine. We analyzed:
- MTPLX (local fork, Apache 2.0, optimized Metal kernels, a layer on top of MLX)
- oMLX (open-source, Apache 2.0, native sampling, 25k+ stars)
- Strata (MIT, multi-platform, KV quantization, expert cache, session files, unverified commits)
- vLLM (Linux only, does not run on the Mac)
- llama.cpp (C++, fast, Metal kernels, GGUF)
- Rust + Metal (candle, mistral.rs, uzu)
- mlx-c (official MLX C API)
- Zig + Metal (zig-objc for ObjC interop)

## Decision
- **Runtime**: To be decided after Phase -1 (decision spike): Zig or Rust
- **Compute**: Metal (MSL shaders) + the chosen language
- **Code base**: Hybrid route (own engine on top of mlx-c) OR from scratch (to be decided in the spike)
- **API**: OpenAI-compatible (chosen language)
- **Model format**: Safetensors (mmap, zero-copy)
- **Tokenizer**: tiktoken BPE (Qwen4 uses tiktoken) + chat encoder (814 + 351 = 1,165 lines of Python → port to Zig/Rust, with golden tests)
- **Speculative decoding**: MTP head (port from MTPLX, with rollback of GDN + PLE + QSA + MTP head)
- **KV cache**: Paged (chosen language), with a snapshot of GDN + PLE + QSA + MTP head for the prefix cache

## Rationale

1. **Hybrid model**: Qwen4-35B-A3B uses GDN (linear attention) + QSA (sparse attention) + PLE (per-layer embeddings) + HC (hyper-connections) + MoE (256 experts, top-8). This requires snapshot/rollback of recurrent state (GDN, conv, QSA cache) for MTP and the prefix cache.
2. **Metal kernels**: They are not directly "portable" from MTPLX. MTPLX's 184 metal_kernel depend on MLX's buffer layout and quantization format. Once we leave MLX, we rewrite dispatch, memory management and command buffers.
3. **Hybrid route (mlx-c)**: Own engine (scheduler, KV/GDN state, MTP, API, policy) on top of mlx-c. Allows an MVP in weeks and swapping the compute later.
4. **Phase -1 (Spike)**: Measure 4-bit GEMV + Metal dispatch in Zig and Rust against MLX. Decide on evidence.
5. **MTPLX license**: Apache 2.0 (not proprietary). Porting code is allowed, but requires keeping the notice and NOTICE.

## Consequences

- Positive: evidence-based decision (spike), the hybrid route allows a fast MVP
- Negative: more decision time (1-1.5 weeks of spike), more complexity (mlx-c + own kernels)
- Risks: own kernels may be 2-5x slower than MLX for months

## Alternatives considered

- **Pure Zig/Rust from scratch**: maximum performance, but 20-30 weeks (MVP), AI generates Zig with difficulty
- **Rust + candle/mistral.rs**: safety, ML ecosystem, AI generates it well, but FFI to Metal (same cost as Zig)
- **Python + MLX (oMLX)**: fast, 98 tok/s, but depends on Python and MLX
- **mlx-c (hybrid route)**: own engine on top of mlx-c, MVP in weeks, swap compute later
- **llama.cpp (GGUF)**: maximum hardware support, but not MLX-native

## Note on language

The final language decision (Zig vs Rust) will be made after Phase -1 (decision spike), based on real measurements of 4-bit GEMV + Metal dispatch.

## Route rule (decision)

- mlx-c as the default to reach the MVP.
- From scratch only if mlx-c is unviable: missing metal_kernel or gather_qmm in the C API, or dispatch overhead > 2×.

## References

- MTPLX: ~/Projetos/mtplx (Apache 2.0, Metal kernels, GDN state-capture)
- oMLX: ~/Projetos/omlx (Apache 2.0, native sampling)
- mlx-c: official MLX C API
- candle: Rust + Metal backend
- mistral.rs: Rust LLM inference
- uzu: Rust inference for Apple Silicon
- llama.cpp: ggml-metal kernels