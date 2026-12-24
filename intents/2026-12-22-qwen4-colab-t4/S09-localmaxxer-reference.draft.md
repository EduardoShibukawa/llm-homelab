---
kind: draft
spec: LH-I002-S09
updated: 2026-12-24
---

# DRAFT of LH-I002-S09

Tasks in order, on a `spec/lh-i002-s09` branch cut from `main` after PR #26 (S01) merges. Each
task becomes one or more commits; the PR repeats this list as a checklist. Sizes include tests. Every run adds a
`LOG.md` entry (intent, run link, result, why, decision) in the same commit as its numbers.

| # | Task | Acceptance | Size (diff lines) | Where | Depends on |
|---|---|---|---|---|---|
| 1 | `ref-localmaxxer` in `cuda (Colab T4)` (choice, 240-minute timeout) and `run.sh`; `colab_job.py` maps it to `ref_localmaxxer.py`; the result skeleton (`status`, `stage`, `error`, `log_tail`, `pin`, `gpu`) and its exit paths | `test_localmaxxer_job_map`, `test_localmaxxer_result_line_on_every_exit_path`; AC-1 greps | ~90 | cloud | #26 merged |
| 2 | Inspect mode: `PIN`, runtime guard, clone at the pin without building, `vulkaninfo` check and runtime-only install, README and source scan for `build_cmds`, `entry_points`, `headless`, `ppl_tool`; `--plan` for both modes | `test_localmaxxer_pin_is_a_full_sha`, `test_localmaxxer_refuses_outside_the_runtime`, `test_localmaxxer_commands_stay_in_the_runtime`, `test_localmaxxer_vulkan_install_then_fail`, `test_localmaxxer_inspect_does_not_build` | ~220 | cloud | 1 |
| 3 | Run `job=ref-localmaxxer` in inspect mode | AC-5 and BC-1 on the real log; G3 | ~0 | colab (via Mac runner) | 2 |
| 4 | Measure mode with the inspect run's commands: disk check, build at the pin with per-step limits, download of the Compact build, prompts cut with the official tokenizer, prefill 512/4096, decode with and without the drafter, 4 reps after a warm-up, peaks, quality (`ppl` when `ppl_tool` is set, otherwise agreement with R2's greedy text from S01); the measure mode's `--plan` entries | `test_localmaxxer_prompts_cut_to_exact_tokens`, `test_localmaxxer_measure_dry_run_records_four_reps`, `test_localmaxxer_agreement_with_r2` | ~250 | cloud | 3 |
| 5 | Run `job=ref-localmaxxer` in measure mode | AC-3 and BC-1 on the real log; G2; G3 | ~0 | colab (via Mac runner) | 4 |
| 6 | `### R3: LocalMaxxer` table in the baseline doc and the LOG entries; SPEC `done` | AC-4; the full Verifier; G1 and G3 green | ~60 | cloud | 5 |
