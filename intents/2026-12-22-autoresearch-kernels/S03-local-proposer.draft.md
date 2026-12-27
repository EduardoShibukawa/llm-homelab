---
kind: draft
spec: LH-I003-S03
updated: 2026-12-26
---

# DRAFT of LH-I003-S03

| # | Task | Acceptance | Size (diff lines) | Where | Depends on |
|---|---|---|---|---|---|
| 1 | Add `bench/autoresearch/proposer_start.sh` and `bench/autoresearch/proposer_stop.sh` (loopback-only local `serve` on `127.0.0.1:18099`, exclusive `/tmp/llmh-pack.lock`, clean teardown verifying port closed and lock free before gates/bench start — enforcing E1 / AH-I011 Q2) | AC-1 | ~90 | cloud | — |
| 2 | Add `bench/autoresearch/program-llm.md` matching `AH-I011-S02` (`kind: openai_compatible`, `base_url: http://127.0.0.1:18099/v1`, `max_context_tokens: 32768`, `max_output_tokens: 6144`, `timeout_s: 300`, `reps: 3`, `min_gain: 0.0503`, `iteration_budget_s: 760`, `job_budget_s: 7200`, `max_iterations: 12`, frozen globs, target `k_elem.metal`, MSL/parity prose) | AC-2 | ~95 | cloud | 1 |
| 3 | Extend `.github/workflows/autoresearch.yml` with `mode` (`patches` \| `local_proposer`) and bounded `max_iterations` (`1..20`), keeping `contents: read`, `persist-credentials: false`, `$HOME` mask, `machine_state.sh pre/post`, `--require-isolation`, and sanitized artifact upload (`results.tsv`, `kept/*.patch`, `prompts/*.json`, `stdout.log`, `summary.json`) | AC-3 | ~80 | cloud (file), mac (dispatch) | 1, 2 |
| 4 | Run one bounded `local_proposer` dispatch on the Mac GPU runner (>= 10 ledger rows), publish sanitized report; if >= 1 `KEEP`, run fresh confirmation (`main` vs branch, full `PACK_GATES`, `quality_gate.py` if lossy), write `ratchet_pending/<slug>.json`, and open owner-only draft PR `autoresearch/<slug>-<date>` | AC-4, AC-5, AC-6, BC-1 | ~60 (report) | mac | 3 merged |
