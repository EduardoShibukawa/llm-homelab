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
| 1 | Interleaved admission stores the prompt's prefix in the cache, as the blocking path does, with the off switch and unit tests | AC-9 | ~170 | cloud, mac | — |
| 2 | Config sweep, after slice 1 and with no other code change: chunk 0/256/1024/2048 and stride 1/4 on batch8x8k, batch4x8k, session8k (cap 65536), 3 reps; table and "Sweep decision:" in the S01 report | AC-4 | ~60 | mac | 1 |
| 3 | Prefill metrics: tok/s per mode, decode steps lost, first decoded token per slot; `batch.prefill_tok_s` in the bench | AC-2 | ~200 | cloud, mac | — |
| 4 | Adaptive chunk while no slot decodes, bounded by 100 ms between tokens, with lib tests and the pack test | AC-5, BC-1 | ~260 | cloud, mac | 2 |
| 5 | Fair first-token order: at most 80 s of wait, then shortest-first (Q3) | AC-3 (fake engine) | ~150 | cloud, mac | — |
| 6 | A/B 3x per scenario, run ids in the PR body, the 8x8k line in the report, decision in the INTENT | AC-3, AC-6, AC-7, AC-8, AC-11 | ~40 | mac | 1–5 |

Slice 1 comes before the sweep so its warm-cache numbers measure the fixed path.

## Touch files per task

- **1:** `engine/crates/server/src/batch_rt.rs`
- **2:** `docs/benchmarks/2026-12-22-m2b-s01-baseline.md`, `scripts/serve.ts` (only if the preset changes)
- **3:** `engine/crates/server/src/batch_rt.rs`, `engine/crates/server/src/metrics.rs`, `scripts/bench_ab.py`, `scripts/bench_coding_agent.py`
- **4:** `engine/crates/server/src/batch_rt.rs`, `engine/crates/gpu/tests/batch_engine_smoke.rs`
- **5:** `engine/crates/server/src/batch_rt.rs`
- **6:** `docs/benchmarks/2026-12-22-m2b-s01-baseline.md`, `intents/2026-12-22-m2b-prod-readiness/INTENT.md`, `intents/2026-12-22-m2b-prod-readiness/S05-concurrent-prefill.spec.md`
