---
id: SPEC-CHORO-INTERLEAVED-PREFILL
title: "Interleaved Chunked-Prefill in the BatchEngine"
type: spec
status: draft
layer: "5. Technical Specifications (Specs)"
updated: 2026-12-21
---

# Spec — Interleaved Chunked-Prefill (`choro`)

Inspired by the overlap scheduler / chunked-prefill of `sgl-project/sglang`.

## Problem
In the `BatchEngine` (`gpu/src/batch_engine/` + `server/src/batch_rt.rs`), admitting a new agent runs a blocking cold prefill (`n=4` cold: `4 × ~0.7s`) that dominates wall-time and causes TPOT spikes in the slots that are already decoding.

## Scope (2 small slices)
1. **IP1 — Chunk budget at admission (`server/src/batch_rt.rs`):**
   - Introduce a configurable `PrefillBudget` (`LLMH_BATCH_PREFILL_CHUNK`, conservative default e.g. `256` or `512` tokens, opt-in `0` = current behavior).
   - Instead of prefilling the whole cold prompt at once before returning to the decode wave, advance **1 chunk** of the slot under admission every `N` decode steps (or alternating).
2. **IP2 — Telemetry and multi-agent A/B (`bench_coding_agent.py --mode batch`):**
   - Log `tpot_p95_ms` and `ttft_admit_ms` during the admission of a 4th agent while 3 are already decoding.
   - Compare `interleaved` vs `blocking` on the same M3 Max (AC power, `lockf`).

## Acceptance criteria
- Measurable reduction of the **TPOT p95** of the active slots while a new agent enters, without degrading aggregate throughput (`agg tok/s`) by more than `3%`.
- `cargo check --release --workspace --tests` → **0 warnings, 0 errors**.
- `gpu --lib` + `server --lib` **100% PASS**.
