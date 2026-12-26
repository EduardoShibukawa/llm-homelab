---
kind: draft
spec: LH-I001-S04
updated: 2026-12-22
---

# DRAFT of LH-I001-S04

One slice is one worker brief and one or more commits.

| # | Task | Acceptance | Size (diff lines) | Where | Depends on |
|---|---|---|---|---|---|
| 1 | Version `bench/run_llmh.py` and its task files (Q1), with `!/bench/` in `.gitignore`; split into 1a and 1b by file if it passes 300 lines | the files are in git and run with `--help` | ~300 | mac | Q1 |
| 2 | `llmh agent gates (Mac GPU)` job: builds the workflow and its `LLMH_AGENT_GATE` result lines; it runs no gate (task 6 does) | the workflow lints and its result lines parse | ~200 | cloud, mac | 1 |
| 3 | Session limit: measured on the promoted flags, enforced by the budget, its unit test, `queued_total` in the bench, and the run over the limit | AC-3, AC-5 | ~200 | cloud, mac | S02, S03, S05 `done` |
| 4 | Production preset (`serve.ts`, `bench_ab.py`) with the promoted flags and the session limit, its unittest and the `pi-real3` run with the base preset | AC-4 | ~80 | cloud, mac | 3 |
| 5 | Final A/B, 3 reps, all scenarios of item 1, side B on the production preset; report with one `final` row per scenario | AC-1 | ~80 | mac | 4 |
| 6 | The only gate runs: one dispatch per gate, with the production preset | AC-2, BC-1 | ~10 | mac | 2, 4 |
| 7 | Report in `docs/benchmarks/`, session limit line, INTENT criteria checked, `M2b decision:` line | AC-1, AC-3, AC-6 | ~120 | cloud | 3–6 |

## Touch files per task

- **1:** `bench/run_llmh.py`, `bench/run_llmh/` (task files), `.gitignore`
- **2:** `.github/workflows/llmh-agent-gates.yml`
- **3:** `engine/crates/server/src/batch_rt.rs`, `scripts/bench_ab.py`, `scripts/test_bench_ab.py`
- **4:** `scripts/serve.ts`, `scripts/bench_ab.py`, `scripts/test_bench_ab.py`
- **5:** `docs/benchmarks/2026-12-XX-m2b-s04-final.md`
- **6:** none (runs and the PR body)
- **7:** `docs/benchmarks/2026-12-XX-m2b-s04-final.md`, `intents/2026-12-22-m2b-prod-readiness/INTENT.md`
