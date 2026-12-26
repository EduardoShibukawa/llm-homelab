---
kind: draft
spec: LH-I003-S01
updated: 2026-12-22
---

# DRAFT of LH-I003-S01

| # | Task | Acceptance | Size (diff lines) | Where | Depends on |
|---|---|---|---|---|---|
| 1 | Workflow `autoresearch calibrate (Mac GPU)`: inputs, checks, build, probe rebuild, gates with per-gate seconds, A/A `make ab` with clock and thermal readings, `LLMH_CALIBRATE` line and artifact | AC-1, AC-2 | ~180 | cloud (file), mac (first dispatch) | — |
| 2 | Two dispatches on `main`, `ctx=1k`, `ab_runs=9`, the first with `rebuild_probe` | AC-3, BC-1 | ~0 | mac | 1 merged |
| 3 | Report with noise floor, `min_gain`, `reps`, budget, gate times, target list; INTENT decisions updated; index line | AC-4, AC-5 | ~120 | cloud | 2 |
