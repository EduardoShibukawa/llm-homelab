---
kind: draft
spec: LH-I001-S03
updated: 2026-12-22
---

# DRAFT of LH-I001-S03

Engine PRs stay drafts until the Mac gates and the A/B pass. One slice is one worker brief
and one or more commits.

| # | Task | Acceptance | Size (diff lines) | Where | Depends on |
|---|---|---|---|---|---|
| 1 | Cached prefix as shared pages, forked on the next turn (`LLMH_PREFIX_PAGES=1`), with the restore identity unit test and the `prefix_pages_restore_identity` pack test | AC-1, AC-4, BC-1 | ~260 | cloud, mac | S02 `done` |
| 2 | Cache inside the budget; LRU prefixes reclaimed before any preempt | AC-2 | ~180 | cloud | 1 |
| 3 | Metrics: cache pages, hits by kind, evictions by slots; bench fields | AC-3 | ~150 | cloud | 1 |
| 4 | A/B 3x (`pi-real3`, `pi-real8` reported, session8k at cap 65536, quality), pack gate; run ids and the `pi-real8` row in the PR body | AC-5, AC-6, AC-7, BC-1 | ~20 | mac | 1–3 |
| 5 | Decision recorded in the INTENT | flag promoted or the reason it stays off | ~20 | cloud | 4 |

The SSD spill is not a slice while Q2 is open or answered "RAM only".

## Touch files per task

- **1:** `engine/crates/server/src/prefix_cache.rs`, `engine/crates/server/src/radix_cache.rs`, `engine/crates/gpu/src/paged_kv.rs`, `engine/crates/gpu/tests/batch_engine_smoke.rs`
- **2:** `engine/crates/gpu/src/batch_engine/pool.rs`, `engine/crates/server/src/batch_rt.rs`
- **3:** `engine/crates/server/src/metrics.rs`, `scripts/bench_ab.py`, `scripts/test_bench_ab.py`
- **4:** none (runs and the PR body)
- **5:** `intents/2026-12-22-m2b-prod-readiness/INTENT.md`
