---
id: ITERATION-REPORTS
title: "Iteration reports: one file per bench round"
type: reference
updated: 2026-12-24
---

# Iteration reports

One file per bench round, so a later run can see what was tried, why, what was expected and
what happened (SPEC LH-I004-S01). The file is `<date>-<spec id>-<n>.md` in this folder.
`scripts/iteration_report.py` checks every file here, and `iteration-report.yml` runs it on
every PR.

## Before the run

1. Look for earlier work: `python3 scripts/iteration_report.py find --scenario <s> --sha <commit>
   [--env-a ...] [--env-b ...]`. An identical bench (same scenario, commit and env) is not
   dispatched again: cite that report in the new one.
2. Write the report with its "Expected" section filled in, and set `expected_hash`
   (the last part of `iteration_report.py hash <file>`).
3. `llmh bench`: dispatch with the `label` that `hash` prints. The run title is public and cannot
   be edited, so an expectation changed afterwards no longer matches.
   A runner with no `label` input (Colab): commit and push the report before the dispatch.

## After the run

Fill in "Results", `runs`, `outcome` and `decision`. A discarded change keeps its report: the
PR merges it with the code reverted, or it goes in a docs-only PR when that PR is closed.

## Fields and sections

- Front matter: `kind: iteration`, `spec`, `n`, `date`, `scenario`, `env_a`, `env_b`, `git_sha`
  (the commit measured), `runs` (run ids), `expected_hash`, `outcome`
  (`met | partly | missed | invalid`), `decision`
  (`promote | keep_behind_flag | discard | repeat`).
- "Expected": `Metric | Expected`, each row `>= +N%` or `<= -N%` (change of B over A).
- "Results": `Metric | A | B | Delta`. `outcome` follows from the two tables: every row met is
  `met`, some `partly`, none `missed`. A run that failed is `invalid`, decided as `repeat`.
- With `n` above 1, "Change and why" links an earlier report of the same SPEC.
- No home paths or non-loopback addresses: the repo is public.

## Example (numbers are made up)

```md
---
kind: iteration
spec: LH-I001-S02
n: 1
date: 2027-01-05
scenario: batch8x8k
env_a: ""
env_b: "LLMH_KV_ONDEMAND=1"
git_sha: 0000000
runs: [51000000000]
expected_hash: cebb94f0
outcome: partly
decision: keep_behind_flag
---

## Change and why
KV pages on demand: memory, not decode, is the limit at 8 sessions.

## Expected
| Metric | Expected |
|---|---|
| peak_memory_mb | <= -30% |
| agg_tok_s | >= -2% |

## Results
| Metric | A | B | Delta |
|---|---|---|---|
| peak_memory_mb | 20000 | 12000 | -40% |
| agg_tok_s | 100 | 92 | -8% |

## Expected vs got
Memory met; throughput missed: the paged kernel is slower than the contiguous one.

## Decision and why
Keep behind the flag until the paged kernel matches throughput.

## Next
Batch the append dispatch per layer and run the same scenario again.
```
