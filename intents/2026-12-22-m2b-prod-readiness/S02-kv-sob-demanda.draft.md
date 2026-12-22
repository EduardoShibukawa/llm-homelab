---
kind: draft
spec: LH-I001-S02
updated: 2026-12-22
---

# DRAFT of LH-I001-S02

Engine PRs stay drafts until the Mac gates and the A/B pass (the automatic merge does not
run the GPU tests).

| # | Task | Acceptance | Where | Depends on |
|---|---|---|---|---|
| 1 | `/metrics`: `phys_footprint` and the per-store memory ledger (trunk KV, pool contiguous and pages, prefix cache, prefill workspace, snapshot copies) | fields present; unit test of the ledger sums; the bench records their peaks | cloud, mac | — |
| 2 | Multi-session bench (`--mode sessions --sessions N`) and the `pi-real3` / `pi-real8` scenarios in `bench_ab.py` | fake-server test runs N growing sessions; `--list` shows the scenarios | cloud | — |
| 3 | `pi-real3` baseline of `main`, 3 reps | runs green; numbers added to the S01 report | mac | 1, 2 on `main` |
| 4 | `context_cap_exceeded` message states the prompt size and the cap | `server` unit test | cloud | — |
| 5 | Global KV budget (`LLMH_KV_GLOBAL_BUDGET_MB`) and the backend-neutral allocator if Q5 says so | unit tests of the budget accounting | cloud | Q1, Q5 |
| 6 | Trunk KV cap follows the batch cap (`LLMH_TRUNK_KV_FOLLOWS_BATCH=1`) | ledger shows the trunk KV at the batch cap; lib tests green | mac | 1, 5, Q2 |
| 7 | Paged split-K GQA kernel with page-table lookup and a batched paged append | kernel parity test bit-identical; pack parity test within limits | mac | — |
| 8 | Pool without the contiguous cache under `LLMH_KV_ONDEMAND=1`; pages from the budget | lib tests green with the flag on and off | mac | 5, 7 |
| 9 | Preempt that requeues on page shortage | 2-page-budget test completes every request; no 429 with room in the queue | cloud, mac | 8 |
| 10 | Regression with flags off and A/B 3x with flags on (`pi-real3`, long44kx2, batch4x8k, batch8x2k, session8k at cap 65536, quality) | rules of "Done when"; A/B table in the PR | mac | 3, 6, 9 |
| 11 | Decision recorded in the S01 report's follow-up and the INTENT | flags promoted or the reason they stay off | cloud | 10 |
