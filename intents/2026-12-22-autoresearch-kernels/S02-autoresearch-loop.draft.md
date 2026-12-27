---
kind: draft
spec: LH-I003-S02
updated: 2026-12-26
---

# DRAFT of LH-I003-S02

| # | Task | Acceptance | Size (diff lines) | Where | Depends on |
|---|---|---|---|---|---|
| 1 | Add opt-in `LLMH_GATE_PARITY_ONLY=1` toggle to `v11b_fused` and `v15_spec` (skips only absolute tok/s floors; default unset keeps `make gates-pack` unchanged) | AC-1 | ~30 | cloud (code), mac (verify) | — |
| 2 | Add `bench/autoresearch/program.md` (matching `AH-I011-S01` schema, calibrated from S01) and `bench/autoresearch/paired_bench.sh` (`make ab` two-binary wrapper + `gpufreq.py` clock guard) | AC-2 | ~130 | cloud | S01 |
| 3 | Add `.github/workflows/autoresearch.yml` (`workflow_dispatch`, `llmh-gpu`, read-only token, `$HOME` mask, `machine_state.sh`, calls `hkit autoresearch run`, uploads `results.tsv` + `kept/*.patch`) | AC-3 | ~180 | cloud (file), mac (dispatch) | 1, 2 |
| 4 | Add 4-candidate deterministic replay suite (`01-gain`, `02-neutral`, `03-broken`, `04-scope`) and run workflow twice on Mac runner confirming identical `KEEP`, `REVERT`, `REVERT`, `SCOPE` | AC-4, AC-5, BC-1 | ~120 | cloud (patches), mac (2 runs) | 3 merged |
