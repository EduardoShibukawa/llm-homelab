---
kind: draft
spec: LH-I002-S09
updated: 2026-12-24
---

# DRAFT of LH-I002-S09

Tasks in order, on a `spec/lh-i002-s09` branch cut from `main` after PR #26 (S01) merges. Each
slice becomes one or more commits and ends in a result someone can use; the PR repeats this list
as a checklist. Sizes include tests. Every run adds a `LOG.md` entry (intent, run link, result,
why, decision) in the same commit as its numbers.

| # | Task | Acceptance | Size (diff lines) | Where | Depends on |
|---|---|---|---|---|---|
| 1 | Slice A, the inspect job end to end: `ref-localmaxxer` in `cuda (Colab T4)` (choice, 240-minute timeout) and `run.sh`; `colab_job.py` maps it; result skeleton and every exit path; `PIN`, runtime guard and `--plan`; clone at the pin without building, `vulkaninfo` check, README and source scan for `build_cmds`, `entry_points`, `headless`, `ppl_tool` | `test_localmaxxer_job_map`, `test_localmaxxer_result_line_on_every_exit_path`, `test_localmaxxer_pin_is_a_full_sha`, `test_localmaxxer_refuses_outside_the_runtime`, `test_localmaxxer_commands_stay_in_the_runtime`, `test_localmaxxer_inspect_does_not_build`; AC-1 and AC-2 checks | ~280 | cloud | #26 merged |
| 2 | Run `job=ref-localmaxxer` in inspect mode: whether LocalMaxxer runs headless on the free T4, and with which commands | AC-5, AC-7, BC-1 (inspect half); a `failed` result sends the SPEC to `blocked` | ~0 | colab (via Mac runner) | 1 |
| 3 | Slice B, the measure mode with the inspect run's commands: Vulkan install if needed, disk check, build at the pin with per-step limits, download of the Compact build, prompts cut with the official tokenizer, prefill 512/4096, decode with and without the drafter, 4 reps after a warm-up, peaks, quality (`ppl` when `ppl_tool` is set, otherwise agreement with R2's greedy text from S01), and its `--plan` entries | `test_localmaxxer_vulkan_install_then_fail`, `test_localmaxxer_prompts_cut_to_exact_tokens`, `test_localmaxxer_measure_dry_run_records_four_reps`, `test_localmaxxer_agreement_with_r2`; AC-2 checks | ~280 | cloud | 2 |
| 4 | Run `job=ref-localmaxxer` in measure mode: the R3 numbers | AC-3, AC-6, AC-7, BC-1 (measure half); a `failed` result sends the SPEC to `blocked` | ~0 | colab (via Mac runner) | 3 |
| 5 | Slice C: `### R3: LocalMaxxer` table in the baseline doc and the LOG entries; SPEC `done` | AC-4; the full Verifier | ~60 | cloud | 4 |
