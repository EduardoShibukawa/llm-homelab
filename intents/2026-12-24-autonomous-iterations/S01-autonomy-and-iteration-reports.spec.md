---
kind: spec
id: LH-I004-S01
intent: LH-I004
milestone: M1
title: "Autonomy rule, iteration report and its CI check"
state: done             # draft | questions | judging | aligned | approved | running | blocked | done | dropped
exec: claude           # duet | claude | opencode | antigravity | any (who may run it)
priority: 2
depends_on: []
needs_mac: false
draft: S01-autonomy-and-iteration-reports.draft.md
source: null
approval:
  by: owner
  at: 2026-12-24T22:23:40Z
  spec_hash: 6dd1368a5a4eb8c98612b67ba782d76763831f41613de1894475fc21280ef328
  evidence: chat:cmsg_01UxSukBWj4nVfUtqr2oC2zE9QThBVYRR5FXnk1b2D9bwA
  quote: "Aprovo a LH-I004-S01"
judge:
  verdict: ready_with_caveats
  family: qwen
  model: qwen/qwen4-35b-a3b
  rubric: "RUBRIC v3 §C"
  spec_hash: 6dd1368a5a4eb8c98612b67ba782d76763831f41613de1894475fc21280ef328
  at: 2026-12-24T22:20:05Z
  findings: https://github.com/EduardoShibukawa/llm-homelab/pull/59#issuecomment-8048033591
owner_only: true       # changes the merge and approval rules and adds a workflow
pr: https://github.com/EduardoShibukawa/llm-homelab/pull/60
updated: 2026-12-24
---

# LH-I004-S01 — Autonomy rule, iteration report and its CI check

## Why

Covers the three "Done when" criteria of [LH-I004](INTENT.md): no waiting for the owner on
steps that are not the owner's, one reusable report per iteration, and CI that refuses a PR
without it.

## Scope

In:

1. **Autonomy rule** in `docs/INTENT.md`, a new section "Autonomy":
   - A SPEC of this repo has `owner_only: false` when its work only edits code and docs,
     dispatches workflows that already are on `main`, or uses free Colab. The judge rule then
     approves it and the executor runs it with no step waiting for the owner.
   - `owner_only: true` stays for work that spends money, changes secrets or repo configuration
     (settings, branch protection, variables, environments, a workflow that runs on the owner's
     runners), needs a login, install or service on the owner's Mac, or runs third-party code
     outside Colab.
   - One GPU job at a time. `pause: true` still stops everything.
2. **Merge when CI passes.** The "Merge" section states what CI passing means for a PR opened by
   Claude: it is not a draft; every check run and status on the head SHA has completed; none
   failed, except one that also fails on `main`; `pr-artifacts` is `success`; the rubric review
   is not "Blocked". The review is done by an agent, so the owner is not waited for. Merging
   needs no change to branch protection or to the review.
3. **Iteration report**, one Markdown file per bench round at
   `docs/benchmarks/iterations/<date>-<spec id>-<n>.md`, format in the folder's `README.md`:
   - front matter: `kind: iteration`, `spec`, `n`, `date`, `scenario`, `env_a`, `env_b`,
     `git_sha`, `runs` (run ids), `expected_hash`, `outcome`
     (`met | partly | missed | invalid`), `decision`
     (`promote | keep_behind_flag | discard | repeat`);
   - sections: "Change and why", "Expected", "Results", "Expected vs got", "Decision and why",
     "Next";
   - "Expected" is a table `Metric | Expected` (`>= +10%`, `<= +2%`: change of B over A);
     "Results" is a table `Metric | A | B | Delta`. `outcome` is computed from them: every row
     met is `met`, some `partly`, none `missed`; a run that failed is `invalid`.
4. **Expected before run.** For `llmh bench`, the dispatch `label` is
   `<spec id>-<n>-<first 8 hex of the sha256 of the Expected section>`. The run title is public
   and cannot be edited, so an expectation changed after the run no longer matches. For a runner
   with no `label` input (Colab), the report with its "Expected" section is committed and
   pushed before the dispatch, and `check-run` compares that section as it is at the run's
   head commit with `expected_hash`.
5. **Reuse, to go faster.** `scripts/iteration_report.py find --scenario S --sha X` lists valid
   reports of the same scenario, commit and env. An identical bench is not dispatched again; the
   new report cites the old one. A report with `n` above 1 links an earlier report of the same
   SPEC in "Change and why".
6. **CI check.** `iteration-report.yml` (hosted runner, every PR, `labeled` included) runs the
   checker on every report file, and fails a PR that has no report when it has the `bench` label
   or changes a `.spec.md` that has a "Decision (A/B)" section and `state: done`. PRs created
   before this SPEC merged are exempt.
7. **A discarded change keeps its report:** the PR merges the report with the code reverted, or
   the report goes in a docs-only PR when that PR is closed.

Out:

- The rules of agent-harness and other repos.
- Changing existing approved SPECs, and PRs #26, #51 and #58.
- Who merges `autoresearch/*` PRs (still the owner, LH-I003 Q1).
- A parity gate with the pack in CI (still open item 2 of `docs/INTENT.md`): as today, a kernel
  PR can merge without it.

## Done when

- [x] **AC-1** `docs/INTENT.md` has the "Autonomy" section and the CI definition of item 2.
- [x] **AC-2** `intents/README.md` says, under "What belongs to this repo", that `owner_only`
  here follows the "Autonomy" section.
- [x] **AC-3** The checker rejects a report with a missing field or section, a wrong `outcome`,
  an `Expected` section that does not match `expected_hash`, a home path or non-loopback IPv4,
  or `n` above 1 with no link to an earlier report.
- [x] **AC-4** The checker's `pr` mode fails a `bench` PR with no report, passes one with a valid
  report, and passes a PR created before the cutoff.
- [x] **AC-5** `find` returns a report only for the same scenario, commit and env.
- [x] **AC-6** The workflow runs the checker on every PR, including on `labeled`.
- [x] **BC-1** Against the real GitHub API, `check-run` accepts run 51106486871 with its label
  `s01-base-log3` and rejects it with any other label.
- [x] **AC-7** The format README says that a discarded change keeps its report (item 7).
- [x] **AC-8** For a run with no label input, `check-run` rejects a report whose "Expected"
  section at the run's head commit differs from `expected_hash`.

## Verifier

```sh
set -euo pipefail
export TMPDIR="$(mktemp -d)"
# AC-1: the section and each part of the CI definition
autonomy="$(awk '/^## Autonomy/{f=1;next} /^## /{f=0} f' docs/INTENT.md)"
for w in owner_only 'judge rule' 'One GPU job'; do grep -q "$w" <<<"$autonomy"; done
merge="$(awk '/^## Merge/{f=1;next} /^## /{f=0} f' docs/INTENT.md | tr '\n' ' ' | tr -s ' ')"
for w in 'not a draft' 'every check run and status on the head SHA has completed' 'also fails on `main`' \
  '`pr-artifacts`' 'Blocked'; do grep -qF "$w" <<<"$merge"; done
# AC-2: inside the named section only
belongs="$(awk '/^## What belongs to this repo/{f=1;next} /^## /{f=0} f' intents/README.md)"
grep -q 'owner_only.*Autonomy' <<<"$(tr '\n' ' ' <<<"$belongs")"
# AC-3 AC-4 AC-5 AC-8: each named test must run and pass
out="$(python3 -m unittest -v scripts/test_iteration_report.py 2>&1)"; echo "$out"
if grep -Eq 'skipped|FAIL|ERROR' <<<"$out"; then exit 1; fi
for t in test_rejects_missing_field test_rejects_wrong_outcome test_rejects_changed_expected \
  test_rejects_leak test_rejects_missing_earlier_link test_pr_bench_without_report_fails \
  test_pr_with_report_passes test_pr_before_cutoff_passes test_find_matches_scenario_sha_env \
  test_check_run_rejects_expected_changed_at_head; do
  grep -q "^$t .* ok$" <<<"$out" || { echo "missing $t"; exit 1; }
done
# AC-6: a pull_request trigger with no path or branch filter, labeled included
python3 - <<'PY'
import re
t = open('.github/workflows/iteration-report.yml').read()
on = re.search(r'^on:\n((?:[ \t].*\n|\n)+)', t, re.M).group(1)
assert 'pull_request:' in on and 'labeled' in on and not re.search(r'(paths|branches)', on)
assert 'iteration_report.py pr' in t
PY
# AC-7
grep -qi 'discarded change keeps its report' docs/benchmarks/iterations/README.md
# BC-1
python3 scripts/iteration_report.py check-run --run 51106486871 --label s01-base-log3
if python3 scripts/iteration_report.py check-run --run 51106486871 --label s01-other; then exit 1; fi
```

## Gates

| Gate | Command or job | Where | Passes when |
|---|---|---|---|
| Verifier | the block above, on the PR head | cloud | exit 0 |
| Checks on the PR | GitHub checks | cloud | none failed |

## Dependencies and order

Front matter: depends_on: none; needs_mac: false; priority: 2.

No SPEC or open PR is needed. PRs #26, #51 and #58 are not touched and are exempt by the cutoff.
The rule holds only after this SPEC is approved and merged; nothing is approved by it before.

## Size and risk

- Risk class: **high** (it removes a manual step and changes the merge wording).
- 3 slices, the largest about 290 diff lines (limit 300, tests included).

Touch files:

- `docs/INTENT.md`
- `intents/README.md`
- `docs/benchmarks/iterations/README.md`
- `scripts/iteration_report.py`
- `scripts/test_iteration_report.py`
- `.github/workflows/iteration-report.yml`

## Risks and rollback

| Risk | What limits it |
|---|---|
| A SPEC that should wait for the owner is marked `owner_only: false` | The list in "Autonomy"; the judge reads it; the runner, secrets and repo settings stay out of an agent's reach |
| A kernel regression merges, since pack parity gates are not in CI | Same as today; the SPEC's A/B rule and the report's `outcome` show it; revert the PR |
| The expectation is written to fit the result | The hash in the run title is fixed at dispatch |
| Numbers measured on a bad machine state | `machine_state.sh` gates the job; `outcome: invalid` |
| Home path or address in a public report | The checker and `secret-scan` |

Rollback: revert the PR; `owner_only` and the merge section go back to the previous text, and
`pause: true` stops the routines at once.

## Questions for the owner

None.
