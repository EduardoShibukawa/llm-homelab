---
kind: spec
id: LH-I002-S09
intent: LH-I002
milestone: M1
title: "Measure LocalMaxxer on the free T4 as a third reference (R3)"
state: judging         # draft | questions | judging | aligned | approved | running | blocked | done | dropped
exec: duet
priority: 2
depends_on: [LH-I002-S01]
needs_mac: true        # the Colab job is dispatched by the Mac runner; the Mac GPU is not used
draft: S09-localmaxxer-reference.draft.md
source: null
approval:
  by: null
  at: null
  spec_hash: null
  evidence: null
  quote: null
  rule: null
judge:
  verdict: null
  family: null
  model: null
  rubric: null
  spec_hash: null
  at: null
  findings: null
owner_only: true   # adds a job to a workflow; dispatched through the owner's Mac runner
pr: null
updated: 2026-12-24
---

# LH-I002-S09 — Measure LocalMaxxer on the free T4 as a third reference (R3)

## Why

The owner sent [LocalMaxxer](https://github.com/LocalMaxxer/LocalMaxxer) as one more
reference and asked for a SPEC to measure it on the free T4, after Strata (chat, 2026-12-24).
It is a Rust + Vulkan engine for Qwen4-35B-A3B whose README reports 70 tok/s decode and
240 tok/s prefill on an RTX 3050 8 GB (224 GB/s), self-reported, without prompt length,
context or settings ([research doc §3.5](../../docs/benchmarks/2026-12-22-qwen4-t4-references-and-research.md)).
The free T4 measured 238 GB/s ([baseline](../../docs/benchmarks/2026-12-23-colab-t4-baseline.md)).
If the README's number holds there, LocalMaxxer decodes well above R2 (llama.cpp, 38.9 and
42.8 tok/s with MTP) and the bar of the INTENT's "bar measured, not copied" moves up. This
SPEC measures it on the same box, with the same prompts, as R1 and R2. It changes no engine code.

## Scope

In:

1. **Colab job `ref-localmaxxer`.** A new value of the `job` input of `cuda (Colab T4)`,
   run by `scripts/colab/ref_localmaxxer.py` through `colab_job.py`, with its own timeout and
   the same `LLMH_COLAB_RESULT {json}` line as the other reference jobs.
2. **Third-party code runs only in the Colab runtime.** LocalMaxxer is cloned at a pinned
   commit (or a pinned release asset with its sha256) and built or installed inside the
   runtime, which is discarded at the end of the job. Nothing of it runs on the Mac, on the
   Mac runner's host, or in GitHub CI; the runner only drives the Colab CLI, as for R1 and
   R2. The job passes no secret, token or account to the runtime; the weights come from
   public downloads.
3. **Vulkan in the runtime.** The job checks for a Vulkan device (`vulkaninfo --summary`)
   and, if missing, installs the Vulkan loader and the NVIDIA ICD inside the runtime only.
   If no Vulkan device appears, the job records the error and stops (no other route).
4. **Headless engine.** The job finds a way to run LocalMaxxer's engine without its Electron
   interface (a CLI, a bench command, or a loopback API bound to 127.0.0.1 that the job calls
   and stops). A first `inspect` run clones the repo without building and prints its README
   and engine entry points, as for Strata, so the measure run uses the project's own
   commands. If the engine only runs inside the interface, the job records that and stops.
5. **Measurement, as R1 and R2:** the Compact 2-bit build (the README's 23.4 GB; question 2),
   the fixed prompts of `scripts/colab/prompts/` cut to exactly 512 and 4096 tokens with the
   official tokenizer; prefill at 512 and 4096; 256 greedy decode tokens on the code-edit
   and prose prompts, with and without its DFlash2 drafter ("Turbo") if the engine exposes
   the switch; 4 repetitions after one discarded warm-up; VRAM and host RAM peaks; quality
   by perplexity on the WikiText-2 slice R2 used if the engine has a tool for it, otherwise
   greedy token agreement with R2 on the fixed prompts (question 3).
6. **Results:** the baseline doc gains an R3 row and the iteration log an entry per run.

Out: any engine change; the Mac (LocalMaxxer has no Apple Silicon build); LocalMaxxer's
image, video, voice and agent features.

## Done when

- [ ] **AC-1** `job=ref-localmaxxer` dispatches from the runner and prints `LLMH_COLAB_RESULT` on every exit path; `ref_localmaxxer.py` has unit tests with the GPU, network, Vulkan and engine faked, green in CI.
- [ ] **AC-2** The SPEC's rule on third-party code holds: the job's commands run LocalMaxxer only inside the Colab runtime, at a pinned commit or a pinned asset with its sha256, and the job passes no secret to the runtime (a unit test asserts the commands and the job JSON).
- [ ] **AC-3** R3 is measured with 4 repetitions, or its failure (no Vulkan device, no headless engine, out of memory, disk) is recorded with the log excerpt and the project's stated requirement.
- [ ] **AC-4** The baseline doc has an R3 row (prefill 512/4096, decode with and without the drafter, quality, peaks) next to R1 and R2, and `LOG.md` has one entry per run.
- [ ] **BC-1** One real dispatch of `cuda (Colab T4)` with `job=ref-localmaxxer` on the free T4, read through the API (`LLMH_COLAB_RESULT` in the job log).

## Verifier

```sh
# AC-1, AC-2
python3 -m unittest -v scripts/colab/test_colab_jobs.py 2>&1 | tee "$TMPDIR/ut.log"
grep -E "test_localmaxxer_.* ok$" "$TMPDIR/ut.log"
! grep -E "skipped|ERROR|FAIL" "$TMPDIR/ut.log"
# AC-3, BC-1
gh api repos/EduardoShibukawa/llm-homelab/actions/jobs/<job id>/logs | grep -m1 "LLMH_COLAB_RESULT {"
# AC-4
grep -n "R3" docs/benchmarks/2026-12-23-colab-t4-baseline.md
grep -n "LH-I002-S09" intents/2026-12-22-qwen4-colab-t4/LOG.md
```

## Gates

| Gate | Command or job | Where | Passes when |
|---|---|---|---|
| G1 | unit tests in `bench scripts` | cloud | green, no skipped test |
| G2 | `cuda (Colab T4)` with `job=ref-localmaxxer`, 4 reps | Colab via Mac runner | decode spread (max − min) / median ≤ 5%, or the spread recorded with the 4 reps; or the failure recorded |
| G3 | `secret-scan`, and a read of every Colab job log | cloud | green; no secret, host, IP, port, e-mail or home path |

## Decision (A/B)

No A/B. R3 joins R1 and R2 as a bar. Which one becomes the speed bar for S07 and S08 is the
owner's call (question 4); the recommendation is the fastest at equal or better quality.

## Dependencies and order

Front matter: depends_on: LH-I002-S01; needs_mac: true; priority: 2.

After S01, as the owner asked (Strata first), because S01 owns the reference jobs, the prompts
and the baseline doc that this SPEC extends. It shares the Mac runner's single job slot with
M2b (priority 1 wins) and uses one or two of the free Colab's 4 sessions a day.

## Size and risk

- Risk class: **medium** (runs third-party code, inside the Colab runtime only).
- 4 slices, the largest about 250 diff lines (limit 300, tests included).

Touch files:

- `scripts/colab/ref_localmaxxer.py`
- `scripts/colab/test_colab_jobs.py`
- `scripts/colab/colab_job.py`
- `scripts/colab/run.sh`
- `.github/workflows/cuda-colab.yml`
- `docs/benchmarks/2026-12-23-colab-t4-baseline.md`
- `intents/2026-12-22-qwen4-colab-t4/LOG.md`

## Risks and rollback

| Risk | What limits it |
|---|---|
| Third-party code does something unexpected | it runs only in the discarded Colab runtime, with no secret, token or account; pinned commit or asset hash; nothing runs on the Mac or in CI |
| No Vulkan device on the free T4 | the job checks first and records the failure; no other route |
| The engine has no headless path | the inspect run finds out without building; recorded as a result |
| The README's numbers do not reproduce | that is a result; the bar is what we measure |
| The download is large (23.4 GB) | one session, the 600 s silence limit of `run.sh`; deleted at the end |

Rollback: revert the PR; the workflow keeps `tests` as the default job.

## Questions for the owner

| # | Question | Options | Recommendation | Answer | Evidence | Incorporated in |
|---|---|---|---|---|---|---|
| 1 | Is running LocalMaxxer's code (a third-party project, 14 commits) inside the free Colab runtime OK, under the rule in Scope 2 (runtime only, pinned, no secrets, nothing on the Mac or CI)? | (a) yes, as written; (b) only a release binary with its hash, never a build from source; (c) no | (a): the runtime is discarded and holds nothing of yours; a source build lets us pin a commit we can read | (a), the recommendation (owner, 2026-12-24) | chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEQipu9Ru5dUrnYEk5at3XSr, "Sim" | Scope 2 |
| 2 | Which LocalMaxxer build to measure? | (a) Compact 2-bit (23.4 GB) only; (b) Compact and Standard 4-bit (32.9 GB) | (a): it is the one sized for small GPUs, like R2's UD-IQ2_M; one session | (a), the recommendation (owner, 2026-12-24) | chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEQipu9Ru5dUrnYEk5at3XSr, "Sim" | Scope 5 |
| 3 | Quality when LocalMaxxer has no perplexity tool: greedy token agreement with R2 on the fixed prompts, or no quality number? | (a) token agreement with R2; (b) record "no quality number" | (a): a speed bar without a quality check could be a lossier model | (a), the recommendation (owner, 2026-12-24) | chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEQipu9Ru5dUrnYEk5at3XSr, "Sim" | Scope 5 |
| 4 | If R3 is faster than R2 at equal or better quality, does it become the speed bar for S07 and S08? | (a) yes, the fastest at equal or better quality; (b) keep R1/R2 as the bar, R3 for information | (a): "beat the references" means the best one we can reproduce | (a), the recommendation (owner, 2026-12-24) | chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEQipu9Ru5dUrnYEk5at3XSr, "Sim" | Decision (A/B) |
| 5 | May the job install the Vulkan loader and NVIDIA ICD inside the runtime when the free T4 lacks them? | (a) yes, runtime only; (b) no, record the failure | (a): it is part of running the engine, and the runtime is discarded | (a), the recommendation (owner, 2026-12-24) | chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEQipu9Ru5dUrnYEk5at3XSr, "Sim" | Scope 3 |
