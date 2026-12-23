---
id: PRD-005
title: "Speculative KV coding for the KV cache of the QSA layers"
status: proposed (Phase 3 backlog)
date: 2026-12-11
owner: Shibuka
---

# PRD-005 — Speculative KV coding

## Idea
Compress the KV cache by encoding each K/V entry as a **residual** relative to a prediction (e.g. the previous token/position, the block mean, or a cheap projection), storing the residual with fewer bits. The exact definition of the technique is still open: attach the reference/paper once there is one.

## Qwen4-35B-A3B context (why it is not a priority in the MVP)
- Only **10 of 40 layers** have KV (QSA, GQA 2 KV heads × 256). The 30 GDN layers keep a fixed `[32,128,128]` state per layer, which does not grow with the context.
- bf16 KV ≈ 10 layers × (K+V) × 2 × 256 × 2 B ≈ **20 KB/token**, which gives ~40 MB at 2K and ~1.3 GB at 65K tokens.
- The decode bottleneck is the **weights** (~3 GB read/token; J1 §1). KV is <1% of that until long contexts.
- Lossy coding breaks the exact parity required up to S5b (MVP-α).

## When it makes sense
Phase 3 (paged/quantized KV), with context ≥ 32K, when the QSA indexer (S10) is active and the KV/raw_keys/pooled memory starts to matter (ASR-001: peak ≤ MTPLX at 65,536 tokens).

## Proposed plan
1. **Spike (cheap, no engine):** use the P3 dumps (and a P4 > 2048 tokens, to be captured) to measure K/V entropy/predictability per layer/head: residual variance with each predictor vs. raw variance; effective bits.
2. **Compare** against baselines: int8 and fp8 KV per block (g64), and bf16 KV (reference).
3. **Acceptance metrics:** KL vs. MTPLX ≤ 1e-3 and top-1 ≥ 99.5% on P3/P4, KV memory, encode/decode cost per token (CPU and Metal), no tok/s regression.
4. **Decision:** the KV cache ADR (Phase 3) chooses between bf16 / int8 / fp8 / speculative coding based on the numbers.

## Higher-impact alternative for tok/s
The pack already ships the **MTP** head (58 tensors). Speculative decoding with MTP (Phase 5) attacks the real bottleneck (weight bandwidth) and should yield more tok/s than any KV compression.
