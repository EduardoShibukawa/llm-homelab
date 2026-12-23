---
kind: draft
spec: LH-I001-S05
updated: 2026-12-22
---

# DRAFT of LH-I001-S05

Engine PRs stay drafts until the Mac gates and the A/B pass (the automatic merge does not
run the GPU tests). One slice is one worker brief and one or more commits.

| # | Task | Acceptance | Size (diff lines) | Where | Depends on |
|---|---|---|---|---|---|
| 1 | `scripts/ab_gate.py` and its unittest file, wired into the `bench-scripts` CI job | AC-1 | ~230 | cloud | — |
| 2 | `engine pack gate (Mac GPU)` workflow: one pack test with `--ignored` and the pack, under the GPU lock, printing `LLMH_PACK_GATE` | one green dispatch on `main` with an existing pack test | ~90 | cloud, mac | — |
| 3 | Interleaved admission stores the prompt's prefix in the cache, as the blocking path does, for the Plain engine and the Spec engine under Exact (item 6), with its unit tests | AC-9 | ~150 | cloud, mac | — |
| 4 | Config sweep, after slice 3 and with no other code change: `LLMH_BATCH_PREFILL_CHUNK` 0/256/1024/2048 and `LLMH_BATCH_ADMISSION_STRIDE` 1/4 on batch8x8k, batch4x8k, session8k (cap 65536), 3 reps; table with `run:<id>` per row and "Sweep decision:" in the S01 report follow-up | AC-4 | ~60 | mac | 1, 3 |
| 5 | Prefill metrics: tok/s per mode, decode steps lost, first decoded token per slot; `batch.prefill_tok_s` in the bench | AC-2 | ~200 | cloud | — |
| 6 | Adaptive chunk while no slot decodes (`LLMH_PREFILL_ADAPTIVE_CHUNK=1`), bounded by 100 ms between tokens (Q2), with its lib tests and the `prefill_identity_adaptive_chunk` pack test | AC-5, BC-1 | ~260 | cloud, mac | 2, 4 |
| 7 | Multi-sequence prefill entry in the trunk engine (`prefill_api.rs`, `prefill/pipeline.rs`), only if 4 and 6 fall short | lib tests | ~280 | mac | 6 |
| 8 | `LLMH_PREFILL_MULTI=1` scheduling of up to N pending prompts on that entry, with the `prefill_identity_multi_prompt` pack test | AC-5, BC-1 | ~200 | cloud, mac | 7 |
| 9 | Fair first-token order among pending prompts: a bounded wait for the first token of each prompt, then shortest-first (Q3) | AC-3 | ~150 | cloud | — |
| 10 | A/B 3x per scenario, run ids in the PR body, decision in the INTENT | AC-6, AC-7, AC-8 | ~40 | mac | 1–9 |

If the sweep (slice 4) or the adaptive chunk (slice 6) already meets AC-6 to AC-8, slices 7
and 8 are not built and the PR says so; `RUN_GATE_MULTI` stays empty. Slice 3 comes before the
sweep so its warm-cache numbers measure the fixed path.

## Touch files per task

- **1:** `scripts/ab_gate.py`, `scripts/test_ab_gate.py`, `.github/workflows/bench-scripts.yml`
- **2:** `.github/workflows/engine-pack-gate.yml`
- **3:** `engine/crates/server/src/batch_rt.rs`
- **4:** `docs/benchmarks/2026-12-22-m2b-s01-baseline.md`, `scripts/serve.ts` (only if the preset changes)
- **5:** `engine/crates/server/src/batch_rt.rs`, `engine/crates/server/src/metrics.rs`, `scripts/bench_ab.py`, `scripts/bench_coding_agent.py`
- **6:** `engine/crates/server/src/batch_rt.rs`, `engine/crates/gpu/tests/batch_engine_smoke.rs`
- **7:** `engine/crates/gpu/src/metal_engine/prefill_api.rs`, `engine/crates/gpu/src/prefill/pipeline.rs`
- **8:** `engine/crates/server/src/batch_rt.rs`, `engine/crates/gpu/tests/batch_engine_smoke.rs`
- **9:** `engine/crates/server/src/batch_rt.rs`
- **10:** `intents/2026-12-22-m2b-prod-readiness/INTENT.md`, `intents/2026-12-22-m2b-prod-readiness/S05-concurrent-prefill.spec.md`
