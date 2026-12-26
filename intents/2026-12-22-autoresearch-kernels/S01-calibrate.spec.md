---
kind: spec
id: LH-I003-S01
intent: LH-I003
milestone: K1
title: "Calibrate the autoresearch loop on the runner: A/A noise, clock per sample, rebuild and gate times, target list"
state: running
exec: antigravity
priority: 4
depends_on: []
needs_mac: true
draft: S01-calibrate.draft.md
source: null
approval:
  by: owner
  at: 2026-12-23T20:02:39Z
  spec_hash: 726fa98e05ec8ad3cc1c1941fafe4d95ff4568b8d08087f4ffdb796eeed09885
  evidence: chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEPwSd7hjf4fsfUQDJ6ytjib
  quote: "Aprovo a LH-I003-S01"
judge:
  verdict: ready
  family: nvidia
  model: nvidia/nemotron-3-ultra-550b-a55b
  rubric: "RUBRIC v3 §C"
  spec_hash: 726fa98e05ec8ad3cc1c1941fafe4d95ff4568b8d08087f4ffdb796eeed09885
  at: 2026-12-23T19:56:17Z
  findings: https://github.com/EduardoShibukawa/llm-homelab/actions/runs/51422443957
owner_only: true   # its jobs run on the owner's Mac GPU runner
pr: https://github.com/EduardoShibukawa/llm-homelab/pull/68
updated: 2026-12-26
---

# LH-I003-S01 — Calibrate on the runner

## Why

Covers the first two done criteria of LH-I003: the noise floor that sets `min_gain` and `reps`,
and the real time of one iteration that sets `iteration_budget_s`. The owner's draft assumed a
0.5% bar and 300 s; neither was measured, and the runner's `session8k` decode already moved
49 / 49 / 40 tok/s on the same `main`. Nothing here edits a kernel or uses a model: it measures
`main` against itself.

## Scope

In:

1. **Workflow `autoresearch calibrate (Mac GPU)`** (`.github/workflows/autoresearch-calibrate.yml`),
   `workflow_dispatch` only, on `[self-hosted, macOS, ARM64, llmh-gpu]`, with the same input
   checks, home-path mask, read-only token, `persist-credentials: false` and
   `machine_state.sh pre`/`post` steps as `llmh bench (Mac GPU)`. Inputs: `ref` (a branch of this
   repo), `ab_runs` (1 to 9), `ctx` (`1k`, `8k` or both), `rebuild_probe` (empty, or a path
   matching `engine/crates/gpu/kernels/[a-z0-9_]+\.metal`). Steps, each timed:
   1. release build of `serve`;
   2. if `rebuild_probe` is set: append one comment line to that file in the job's checkout,
      rebuild `serve`, record the seconds, restore the file with `git checkout --`;
   3. `make gates-pack` (every gate in `PACK_GATES`, `--ignored` where the runner says so),
      with the seconds of each gate taken from its `=== ARQ0c G-pack: <name> ===` marker;
   4. `make ab REF_BASE=<ref> REF_NEW=<ref> CTX=<ctx>` with `AB_RUNS=<ab_runs>` (A/A, two
      builds of the same commit), with `bench/tools/gpufreq.py` sampling the GPU clock during
      the step and `pmset -g therm` read before and after each sample where the runner allows,
      otherwise before and after the step.
   It prints one `LLMH_CALIBRATE {json}` line and annotation (rebuild seconds, per-gate seconds
   and result, per-sample `decode_tok_s`, per-pair gain, clock mean per sample or for the step,
   thermal readings, machine state summary), and uploads the same JSON plus logs with the home
   path replaced by `~`.
2. **Runs.** Two dispatches on `main`, at different times of day: `ctx=1k`, `ab_runs=9`, the
   first with `rebuild_probe` on one 4–15 KB decode-path kernel file. Each waits behind any
   LH-I001 or LH-I002 job; none is dispatched while one of theirs is queued.
3. **Report** `docs/benchmarks/2026-12-2x-autoresearch-calibration.md` with: the per-pair gain
   distribution (both runs), `min_gain` = max(0.02, largest absolute A/A pair gain),
   `reps` (smallest count whose median-and-every-pair rule kept no A/A pair), the clock range per
   run, the thermal readings, the rebuild seconds, the seconds and result of each pack gate,
   the resulting `iteration_budget_s` = 1.25 × (rebuild + gates + 2 × `reps` × seconds per
   sample), and how many iterations fit a 60-minute job (AH-I011 Q3). Links to the two runs.
4. **Target list** in the report: the kernel files of 4–15 KB on the decode path, each with
   the gates that run for it (the whole `PACK_GATES` list, per LH-I003 D5) and whether an open
   LH-I001 PR touches it.
5. **INTENT update**: LH-I003's decisions table gets the measured `min_gain`, `reps`,
   `iteration_budget_s` and the target list (linking the report). If fewer than 3 iterations fit
   the 60-minute job, the INTENT says so and S02 stays a sketch until the owner reads it.

Out:

- The two-binary keep-or-revert job and the replay check: LH-I003-S02.
- Any kernel edit, any model, any change to `scripts/bench_ab.py`, `ratchet.json` or the parity
  tiers.
- Narrowing the gate list per kernel file: only with evidence, in a later SPEC.

## Done when

- [ ] **AC-1** The workflow file exists, runs only on `workflow_dispatch` and the `llmh-gpu`
      labels, has `contents: read` and `persist-credentials: false`, masks `$HOME` in its first
      step, validates `ref` as a branch and `rebuild_probe` against the pattern, and calls
      `machine_state.sh pre` before the build and `post` with `if: always()`.
- [ ] **AC-2** The probe step leaves the checkout clean: `git status --porcelain` is empty after
      it, in the job log.
- [ ] **AC-3** Both runs on `main` succeed, every `PACK_GATES` gate passes in the first, and each
      run's `LLMH_CALIBRATE` line holds 9 pairs, a clock reading and the gate seconds.
- [ ] **AC-4** The report holds every item of Scope 3 and 4, with links to both runs, and no
      raw JSON, home path, machine name, address or port.
- [ ] **AC-5** LH-I003's decisions table holds `min_gain`, `reps`, `iteration_budget_s` and a
      link to the target list, matching the report.
- [ ] **BC-1** Boundary check: the numbers come from the two runner jobs on `main`'s SHA (run
      links in the report and in the PR's `Verification` artifact), not from a local run.

## Verifier

Run from the repo root in bash. Every command must exit 0. The Mac runs are checked through
their run links (Gates).

```sh
W=.github/workflows/autoresearch-calibrate.yml
# AC-1
python3 - "$W" <<'PY' || exit 1
import sys, yaml
w = yaml.safe_load(open(sys.argv[1]))
on = w.get(True) or w.get("on")
assert list(on) == ["workflow_dispatch"], on
assert w["permissions"] == {"contents": "read"}, w["permissions"]
job = next(iter(w["jobs"].values()))
assert job["runs-on"] == ["self-hosted", "macOS", "ARM64", "llmh-gpu"], job["runs-on"]
steps = job["steps"]
assert "add-mask" in steps[0]["run"], steps[0]
text = yaml.safe_dump(w)
assert "persist-credentials: false" in text
assert "machine_state.sh pre" in text and "machine_state.sh post" in text
assert any(s.get("if") == "always()" and "machine_state.sh post" in s.get("run", "") for s in steps)
assert "engine/crates/gpu/kernels/[a-z0-9_]+" in text and "ls-remote" in text
PY
# AC-2
grep -q 'git status --porcelain' "$W" || exit 1
# AC-4 BC-1
R=$(ls docs/benchmarks/*-autoresearch-calibration.md | head -1); test -n "$R" || exit 1
for k in min_gain reps iteration_budget_s 'per-pair' 'clock' 'therm' 'PACK_GATES'; do grep -qi -- "$k" "$R" || exit 1; done
test "$(grep -Eo 'github.com/EduardoShibukawa/llm-homelab/actions/runs/[0-9]+' "$R" | sort -u | wc -l)" -ge 2 || exit 1
! grep -Eq '/Users/|/home/[a-z]' "$R" || exit 1
# AC-3
grep -Eq '9 pairs|pairs: 9|9 pairs per run' "$R" || exit 1
# AC-5
I=intents/2026-12-22-autoresearch-kernels/INTENT.md
for k in min_gain reps iteration_budget_s autoresearch-calibration; do grep -q -- "$k" "$I" || exit 1; done
```

## Gates

| Gate | Command or job | Where | Passes when |
|---|---|---|---|
| AC verifier | block above | cloud | every command exits 0 |
| Secret scan | `Secret Scan (gitleaks)` on the PR | cloud | pass |
| Calibration runs | `autoresearch calibrate (Mac GPU)` on `main`, twice | mac | both succeed; AC-3 |
| Lib tests | `engine (Mac GPU)` | mac | not triggered (no `engine/**` change) |

## Dependencies and order

Front matter: depends_on: none; needs_mac: true; priority: 4.

- The workflow can be dispatched only after it is on `main`, so the PR lands in two steps:
  the workflow first (merged by the usual rule, docs and CI only), then the runs, the report
  and the INTENT update on a second PR.
- Yields to every LH-I001 and LH-I002 job on the runner.

## Size and risk

- Risk class: **medium** (a new job on the owner's Mac; it runs `main`'s own code and the
  existing runner recipes, with no new inputs that reach a shell unchecked).
- 3 slices, the largest about 180 diff lines.

Touch files:

- `.github/workflows/autoresearch-calibrate.yml`
- `docs/benchmarks/2026-12-2x-autoresearch-calibration.md` (date set by the run)
- `docs/README.md` (one index line for the report)
- `intents/2026-12-22-autoresearch-kernels/INTENT.md`

## Risks and rollback

| Risk | What limits it |
|---|---|
| The job holds the runner for long | `ab_runs` at most 9 and `ctx=1k`; two runs in total; it never starts while an LH-I001 or LH-I002 job is queued |
| `gates-pack` fails on `main` | that is a finding for the report and for M2b, not a reason to skip a gate; the run is kept as evidence |
| The probe edit leaks into the build used by `make ab` | the probe runs before `make ab`, which extracts the ref into its own source dirs; AC-2 checks the checkout is clean |
| `gpufreq.py` or `pmset -g therm` does not work under the runner service | the job records "unavailable" and the report says so; D5 of AH-I011 then rests on alternation alone |

Rollback: revert the PRs; the workflow and report disappear, nothing else calls them.

## Questions for the owner

None. Architecture questions were answered on 2026-12-22 (AH-I011 Q1 to Q3, LH-I003 Q1).
