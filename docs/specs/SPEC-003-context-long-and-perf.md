---
id: SPEC-003
title: "SPEC-003: Long Context (32K) and Performance to Reach MTPLX Speed"
type: spec
status: superseded
layer: "5. Technical Specifications (Specs)"
updated: 2026-12-21
---

# SPEC-003: Long Context (32K) and Performance to Reach MTPLX Speed

> **Status: SUPERSEDED (2026-12-21)** — this spec is historical; the body below is kept only as context.
> The current truth is in [`docs/architecture/llm-homelab-engine-guide.md`](../architecture/llm-homelab-engine-guide.md):
> context ceiling **256K** with the QSA indexer, `LLMH_PREFIX_CACHE_MAX_MB=6144`, warm `8K→17K` decode med
> `95.5 tok/s`, warm `32K→46K` decode med `95.8 tok/s` / TTFT med `1.586s`, non-greedy `T=0.2`: `97.96 tok/s`,
> `T=0.6`: `99.97 tok/s`. The corresponding optimization plan is closed in
> [`docs/specs/2026-12-21-coding-agent-optimization-plan.md`](2026-12-21-coding-agent-optimization-plan.md).

## Current state (14/12/2026)

- Context: 8K with the indexer on (LONG_CONTEXT=8192, MAX_KV_CAP=8192).
- Decode 8K: 38.61 tok/s (IDXc-fix + optimization). MTPLX: ~97.9 tok/s (oMLX warm) / ~110 tok/s (microbench). Stretch goal: 130 tok/s.
- Prefill 8K: 115.6 s (vs 408 s original, -71.6% total).
- Fused plan active with the indexer (PlanConcurrent), bit-exact vs LegacySerial.
- 79 suites ok, ratchet OK.

## Goal

1. Raise context to 32K (LONG_CONTEXT=32768).
2. Reduce cost per token to reach ~100+ tok/s in decode (parity with MTPLX).
3. Optimize memory (MoE) to support 32K without blowing RAM.

## Known blockers

- MoE memory (256 experts, top-8) grows with context. "Cortar memória do MoE fica para a trilha de contexto longo" (owner decision in V18).
- 32K KV cache = 4x the memory of 8K.
- k_attn_sparse and k_index_score are still a bottleneck (reduced but not eliminated).

## Proposed stages

### Stage A: MoE memory optimization
- Reduce the MoE footprint (expert caching, eviction of unused experts).
- Goal: phys_footprint_peak < 2.5 GiB with 8K before raising to 32K.

### Stage B: Raise to 32K
- LONG_CONTEXT = 32768, MAX_KV_CAP = 32768.
- Validate k_attn_sparse with 32K (top_k=512, ratio=4 → 8192 blocks).
- Measure 32K prefill and decode tok/s.

### Stage C: Performance for MTPLX parity
- Fuse k_index_score + k_index_pool (already started).
- Reduce dispatch overhead (956 dispatches → fewer).
- Evaluate MTP depth 2/3 for a tok/s gain (stretch 130).
- Measure with the ratchet protocol.

## HF→pack converter (optional, non-blocking)
- Convert Qwen/Qwen4-35B-A3B (HF) to the pack format (q4/g64 + mixed q8 + MTP + ngram).
- Effort: 2-4 weeks (Python).
- Not planned; the MTPLX pack is already the optimized conversion.

## Success criteria

- cargo test --workspace green
- ratchet.py check OK
- Decode >= 95 tok/s (MTPLX parity) at 1K/8K
- 32K prefill with no NaN, coherent text
- phys_footprint_peak within budget
