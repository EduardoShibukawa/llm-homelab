---
kind: draft
spec: LH-I001-S04
updated: 2026-12-22
---

# DRAFT of LH-I001-S04

| # | Task | Acceptance | Where | Depends on |
|---|---|---|---|---|
| 1 | Version the 20-task gate if Q1 says so, and add runner jobs for it, greenfield and `ab_ttft.py` | jobs run on the runner | cloud, mac | Q1 |
| 2 | Final A/B, 3 reps, all scenarios of item 1 | runs green; table against the targets | mac | S02, S03, S05 done |
| 3 | AGENTS.md gates on the runner | all green | mac | 1 |
| 4 | Session limit measured and enforced by the budget | `pi-real` at N+1 sessions queues instead of swapping | mac | 2 |
| 5 | Production preset (`serve.ts`, `bench_ab.py`) with the promoted flags | `pi-real3` with the preset: no 400 under the cap, no OOM, no stream error | cloud, mac | 2 |
| 6 | Report in `docs/benchmarks/`, INTENT criteria checked, decision | report merged; INTENT updated | cloud | 2–5 |
