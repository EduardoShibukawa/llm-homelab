---
kind: draft
spec: LH-I002-S09
updated: 2026-12-24
---

# DRAFT of LH-I002-S09

Tasks in order. Each becomes one or more commits in the `spec/lh-i002-s09` PR, which repeats
this list as a checklist. Every run adds a `LOG.md` entry (intent, run link, result, why,
decision) in the same commit as its numbers.

| # | Task | Acceptance | Size (diff lines) | Where | Depends on |
|---|---|---|---|---|---|
| 1 | `job=ref-localmaxxer` in `cuda (Colab T4)` (choice, timeout) and `run.sh`; `colab_job.py` maps it to `ref_localmaxxer.py` | a dispatch with `job=tests` gives the same result as before; unit test of the job map | ~40 | cloud | S01 on `main` |
| 2 | `ref_localmaxxer.py` inspect mode: clone at a pinned commit without building, print the README's run and build sections and the engine entry points; Vulkan check | unit test with a fake clone; the commands touch only the runtime (AC-2 test) | ~180 | cloud | 1 |
| 3 | Run `job=ref-localmaxxer` in inspect mode | the result names the build commands, the headless entry point and the Vulkan state, or why there is none | ~0 | colab (via Mac runner) | 2 |
| 4 | Measure mode with the project's own commands: install Vulkan if needed (question 5), build or install at the pin, download the Compact build, cut the fixed prompts with the official tokenizer, prefill 512/4096, 256-token greedy decode with and without the drafter, 4 reps after a warm-up, peaks, quality (question 3) | dry run with a fake engine passes (`unittest`) | ~250 | cloud | 3 |
| 5 | Run `job=ref-localmaxxer` in measure mode | G2 met, or the failure recorded | ~0 | colab (via Mac runner) | 4 |
| 6 | R3 row in the baseline doc and LOG entries; SPEC `done` | AC-4; G1 and G3 green | ~60 | cloud | 5 |
