---
kind: draft
spec: LH-I002-S01
updated: 2026-12-25
---

# DRAFT of LH-I002-S01

Tasks in order. Each becomes one or more commits on the `spec/lh-i002-s01` PR; the PR repeats
this list as a checklist. Sizes include tests; a slice over 300 lines is split before it is
written. Every task that produces a number adds a `LOG.md` entry (intent, run link, result,
why, decision) in the same commit.

| # | Task | Acceptance | Size (diff lines) | Where | Depends on |
|---|---|---|---|---|---|
| 1 | `job` input on `cuda (Colab T4)` (`tests` default, `probe`, `ref-strata`, `ref-llamacpp`), per-job timeout, `LLMH_COLAB_RESULT {json}` in the log and as an annotation; `run.sh` passes the job to the runtime; `colab_job.py`, `common.py` | AC-1 | ~250 | cloud | PR #10 on `main` |
| 2a | `probe.py` machine specs (scope item 2) | AC-2 tests of the GPU, host and disk parts | ~200 | cloud | 1 |
| 2b | `probe.py` weight source (scope item 3): checkpoint listing, shard download, `hf2pack` timing | AC-2 tests of the shard and weight-source parts | ~180 | cloud | 2a |
| 3 | Run `job=probe` twice, at different times of day | AC-2 and BC-1 on the real logs; G1 | ~0 | colab (via Mac runner) | 2b |
| 4 | `scripts/colab/prompts/` (code-edit and prose prompts, 512 and 4096 tokens, sha256 in a manifest) | AC-3 | ~80 | cloud | — |
| 5a | `ref_strata.py` build and discover modes: pinned Strata `v0.2.40` for `sm_75`, real CMake targets only, the engine's help and the build layout recorded; its discover run says what Strata builds on the T4 | AC-4 tests `test_build_picks_only_real_qwen4_targets`, `test_discover_mode_downloads_nothing`, `test_build_failure_keeps_the_output_tail` | ~150 | cloud | 1, 3, 4 |
| 5a2 | `ref_strata.py` inspect mode: clone without building and dump the setup, engine-argument, conversion and install code; its inspect runs say how Strata starts a Qwen4 tier | AC-4 tests `test_inspect_mode_returns_the_qwen4_setup_code_without_building`, `test_inspect_mode_dumps_the_engine_argument_code`, `test_inspect_mode_dumps_the_tier_conversion_code`, `test_inspect_mode_dumps_the_whole_main_install` | ~230 | cloud | 5a |
| 5b | `ref_strata.py` measure mode: the tier converted as Strata's install does, prefill and decode (MTP on and off if exposed), perplexity if it has a tool, peaks; on a start failure, the error and Strata's stated requirement | AC-4 tests `test_prepare_extracts_an_archive_pack`, `test_measure_mode_times_generate_runs` | ~250 | cloud | 5a2 |
| 5c | `ref_llamacpp.py` build, bench and perplexity: pinned llama.cpp for `sm_75`, the two GGUF candidates, engram on disk, `llama-bench`, `llama-perplexity`, peaks | AC-5 tests of the parsers, the CPU-layer rule and the dry run | ~250 | cloud | 1, 3, 4 |
| 5d | `ref_llamacpp.py` MTP decode through a loopback `llama-server`, the GPU expert-cache side, R2's greedy text | AC-5 test of the loopback server | ~180 | cloud | 5c |
| 6a | Run `job=ref-strata`: inspect runs, then the measure run (3 reps in one session) | AC-4 and BC-1 on the real log; G2, or the failure recorded and told to the owner | ~0 | colab (via Mac runner) | 5b |
| 6b | Run `job=ref-llamacpp` (candidates × 3 reps in one session, a fourth repetition when a decode spread passes 5%); name R2 by the SPEC's rule | AC-5 and BC-1 on the real log; G2 | ~0 | colab (via Mac runner) | 5d |
| 7 | `scripts/byte_budget.py`: expert and trunk bit widths, FLOPs per token, VRAM fit report; test on a copy of the official `config.json` | AC-6; G3 | ~280 | cloud | — |
| 8 | Results doc `docs/benchmarks/2026-12-23-colab-t4-baseline.md`: machine specs, T4 ceiling (decode and prefill), R1, R2, fit table F1/F2/F3, per-session weight time, S02 recommendation and its rule | AC-7 | ~150 | cloud | 3, 6a, 6b, 7 |
| 9 | ADR 007 `proposed`: options A/B/C, patterns with the problem and the second user each one serves, recommendation; contention map of every LH-I002 SPEC against the open M2b SPECs and PRs | AC-8 | ~120 | cloud | 8 |
| 10 | CUDA spec §1 and §6 point to LH-I002 (owner said yes to INTENT question 6) | AC-10 | ~10 | cloud | — |
| 11a | The full Verifier run on the head, its output published as the PR's `Verification` artifact pinned to the SHA | AC-1 to AC-11 and BC-1, with the run ids from `LOG.md`; G4 | ~0 | cloud | 1–10 |
| 11b | The PR body's Result and Decision name R1, R2 and the T4 ceiling, linked to the results doc | the PR body links the doc and states the three numbers | ~0 | cloud | 11a |
| 11c | Close the SPEC after the Verifier passed: state `done`, the INTENT's SPEC table row | the INTENT row reads `done` and the SPEC's front matter agrees | ~10 | cloud | 11a, 11b |
