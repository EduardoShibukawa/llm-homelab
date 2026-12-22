---
kind: draft
spec: LH-I002-S01
updated: 2026-12-22
---

# DRAFT of LH-I002-S01

Tasks in order. Each becomes one or more commits on the `spec/lh-i002-s01` PR; the PR repeats
this list as a checklist. Every task that produces a number adds a `LOG.md` entry (intent,
run link, result, why, decision) in the same commit.

| # | Task | Acceptance | Where | Depends on |
|---|---|---|---|---|
| 1 | `job` input on `cuda (Colab T4)` (`tests` default, `probe`, `ref`), per-job timeout, `LLMH_COLAB_RESULT {json}` in the log and as an annotation; `run.sh` passes the job to the runtime | a dispatch with `job=tests` gives the same result as before; `probe` and `ref` dispatch | cloud | PR #10 on `main` |
| 2 | `scripts/colab/probe.py` (fields of SPEC scope item 2); unit test of the JSON shape with the GPU calls faked | `python3 -m unittest` green | cloud | 1 |
| 3 | Run `job=probe` twice, at different times of day | G1: all fields non-null in both; results and spread in the results doc | colab (via Mac runner) | 2 |
| 4 | `scripts/colab/prompts/` (code-edit and prose prompts, 512 and 4096 tokens, sha256 in a manifest) | manifest checked by a `unittest` | cloud | — |
| 5 | `scripts/colab/ref_llamacpp.py`: pinned llama.cpp build for `sm_75`, the two GGUF candidates, engram on disk, bench + MTP decode + perplexity + peaks; timeout from task 3's download speed | dry run with fake binaries passes (`unittest`) | cloud | 1, 3, 4 |
| 6 | Run `job=ref` (2 candidates × 3 reps in one session); name R1 by the SPEC's rule | G2 met, or the failure recorded with its log excerpt | colab (via Mac runner) | 5 |
| 7 | `scripts/byte_budget.py`: expert and trunk bit widths, VRAM fit report; test on a copy of the official `config.json` | G3 green | cloud | — |
| 8 | Results doc `docs/benchmarks/<date>-colab-t4-baseline.md`: probe, R1, fit table F1/F2/F3 with the probe's numbers, weight-source times (INTENT question 1), S02 recommendation and its rule | every number links to its run or to the script output | cloud | 3, 6, 7 |
| 9 | ADR 007 `proposed`: options A/B/C, patterns with the problem and the second user each one serves, recommendation; contention map of every LH-I002 SPEC against the open M2b SPECs and PRs, with the refactor for each overlap | owner reads it in the PR; every overlap has a SPEC that removes it before it bites | cloud | 8 |
| 10 | CUDA spec §1 and §6 point to LH-I002, if the owner said yes to INTENT question 6 | link present, no other change | cloud | — |
| 11 | Close: SPEC `done`, INTENT table updated, Decision section of the PR names R1 | G4 green | cloud | 1–10 |
