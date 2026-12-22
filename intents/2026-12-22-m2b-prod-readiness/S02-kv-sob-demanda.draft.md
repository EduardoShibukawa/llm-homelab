---
kind: draft
spec: LH-I001-S02
updated: 2026-12-22
---

# DRAFT of LH-I001-S02

Engine PRs stay drafts until the Mac gates and the A/B pass (the automatic merge does not
run the GPU tests). One slice is one worker brief and one or more commits.

| # | Task | Acceptance | Size (diff lines) | Where | Depends on |
|---|---|---|---|---|---|
| 1 | `/metrics`: `phys_footprint` and the per-store memory ledger (trunk KV, pool contiguous and pages, prefix cache, prefill workspace, snapshot copies); the bench records their peaks | AC-1 | ~250 | cloud, mac | — |
| 2 | Multi-session bench (`--mode sessions --sessions N`), the `sessions.summary.*` fields and the `pi-real3` / `pi-real8` scenarios in `bench_ab.py` | AC-2 | ~240 | cloud | — |
| 3 | `pi-real3` baseline of `main`, 3 reps, row with `run:<id>` in the S01 report | AC-3 | ~20 | mac | 1, 2 on `main`; S05 slice 1 |
| 4 | `context_cap_exceeded` message states the prompt size and the cap | AC-4 | ~40 | cloud | — |
| 5 | Global KV budget (`LLMH_KV_GLOBAL_BUDGET_MB`) with today's reserve rule as default (Q1), in `engine/crates/gpu` unless Q5 says to move it | AC-5 | ~220 | cloud | Q5 |
| 6 | Trunk KV cap follows the batch cap (`LLMH_TRUNK_KV_FOLLOWS_BATCH=1`) | AC-6 | ~120 | mac | 1, 5 |
| 7 | Paged split-K GQA kernel with page-table lookup, and its parity test against the contiguous split-K kernel | AC-6 | ~280 | mac | — |
| 8 | Batched paged append, one dispatch per layer, and its parity test against the per-row append | AC-6 | ~150 | mac | 7 |
| 9 | Pool without the contiguous cache under `LLMH_KV_ONDEMAND=1`; pages from the budget | AC-6, BC-1 | ~250 | mac | 5, 8 |
| 10 | Preempt that requeues on page shortage, resuming without an extra stream event (Q3) | AC-7 | ~280 | cloud, mac | 9, Q3 |
| 11 | Flags-off regression against `main`, A/B 3x with flags on (`pi-real3`, `pi-real8`, long44kx2), pack gate; run ids and the `pi-real8` row in the PR body | AC-8, AC-9, AC-10, BC-1 | ~30 | mac | 3, 6, 10; S05 slice 2 |
| 12 | Decision recorded in the S01 report's follow-up and the INTENT | flags promoted or the reason they stay off | ~30 | cloud | 11 |

## Touch files per task

- **1:** `engine/crates/server/src/metrics.rs`, `engine/crates/gpu/src/batch_engine/pool.rs`, `scripts/bench_ab.py`, `scripts/test_bench_ab.py`
- **2:** `scripts/bench_coding_agent.py`, `scripts/bench_ab.py`, `scripts/test_bench_ab.py`
- **3:** `docs/benchmarks/2026-12-22-m2b-s01-baseline.md`
- **4:** `engine/crates/server/src/batch_rt.rs`
- **5:** `engine/crates/gpu/src/paged_kv.rs`, `engine/crates/gpu/src/batch_engine/pool.rs`
- **6:** `engine/crates/gpu/src/plan/mod.rs`, `engine/crates/server/src/batch_rt.rs`
- **7:** `engine/crates/gpu/kernels/batch_slots.metal`, `engine/crates/gpu/src/paged_kv.rs`
- **8:** `engine/crates/gpu/kernels/paged_kv.metal`, `engine/crates/gpu/src/paged_kv.rs`
- **9:** `engine/crates/gpu/src/batch_engine/pool.rs`, `engine/crates/gpu/src/paged_kv.rs`
- **10:** `engine/crates/server/src/batch_rt.rs`, `engine/crates/server/src/metrics.rs`
- **11:** none (runs and the PR body)
- **12:** `docs/benchmarks/2026-12-22-m2b-s01-baseline.md`, `intents/2026-12-22-m2b-prod-readiness/INTENT.md`
