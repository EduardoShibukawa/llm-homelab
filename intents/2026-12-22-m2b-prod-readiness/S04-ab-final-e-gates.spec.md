---
kind: spec
id: LH-I001-S04
intent: LH-I001
milestone: M2b
title: "Real pi sessions: final A/B, the AGENTS.md gates and the decision"
state: aligned         # draft | aligned | approved | running | blocked | done | dropped
priority: 1
depends_on: [LH-I001-S02, LH-I001-S03, LH-I001-S05]
needs_mac: true
draft: S04-ab-final-e-gates.draft.md
approval:
  by: null
  at: null
  spec_hash: null
  evidence: null
  quote: null
pr: null
updated: 2026-12-22
---

# LH-I001-S04 — Real pi sessions: final A/B, the AGENTS.md gates and the decision

## Why

S02, S03 and S05 each promote or reject their own flags. M2b is ready for production only
when the combination holds on the scenario the owner cares about (`pi-real`, from S01) and
on the AGENTS.md gates, against the target table from S01, which the owner confirmed on 2026-12-22.
This SPEC runs that final check, writes the session limit the budget enforces, and decides.

## Scope

In:
1. **Final A/B on the runner**, `main` before S02 against `main` with the promoted flags,
   3 reps: `pi-real3` (gate), `pi-real8` (stretch), session8k and session32k at cap 65536,
   batch8x8k, batch4x8k, batch8x2k, long44k, long44kx2, quality. Each row against the
   confirmed target table.
2. **AGENTS.md gates** on the runner: session 8192 and 32768 and quality (through
   `bench_ab.py`); 20-task coding run (`bench/run_llmh.py`, Q1); greenfield web with local
   vision (`scripts/greenfield_visual.py`, Q1); cold TTFT micro A/B (`scripts/ab_ttft.py`);
   `/metrics` telemetry checked against the bench (requests, admissions, memory ledger).
3. **The session limit:** how many `pi-real` sessions at 64K run without swap growth, and
   the budget setting that enforces it (new sessions wait in the queue instead of pushing
   the machine into swap). Written in the INTENT and in `docs/`.
4. **Production preset:** `scripts/serve.ts` and the `bench_ab.py` base preset get the
   promoted flags; one source for the preset if the review of #14 still asks for it.
5. **Report and decision:** `docs/benchmarks/` report with every row, the INTENT's criteria
   checked, and the decision: M2b ready, or the remaining gap with its reason.

Out: new engine features; any change that has not passed its own SPEC.

## Done when

- [ ] Every row of item 1 meets the confirmed target, or the gap is written with the
      measured reason (hardware limit with its arithmetic, or a follow-up SPEC).
- [ ] Every AGENTS.md gate in item 2 green on the runner.
- [ ] Session limit measured, enforced by the budget, and written down.
- [ ] Production preset updated; `pi` with the preset gets no 400 under the cap, no OOM
      and no stream error over the `pi-real3` run.
- [ ] INTENT LH-I001 criteria checked; M2b marked done or its gap recorded.

## Gates

| Gate | Command or job | Where | Passes when |
|---|---|---|---|
| Final A/B | `llmh bench (Mac GPU)`, scenarios of item 1, 3 reps | mac | targets met or gaps explained |
| AGENTS.md gates | item 2 commands, as runner jobs | mac | all green |
| Lib tests | `engine (Mac GPU)` | mac | all pass |

## Decision (A/B)

Ready when every gate passes and `pi-real3` meets its targets. If only the stretch
(`pi-real8`) misses, M2b is ready with the documented limit of sessions.

## Risks and rollback

- `bench/run_llmh.py` is not in the repo today (only `scripts/ab_ttft.py` and
  `scripts/greenfield_visual.py` are), so the runner cannot run the 20-task gate until it
  is versioned (Q1).
- The greenfield gate needs the local vision model on the Mac; the job checks for it and
  fails with a clear message when it is missing.
- Rollback: the preset change is one commit; the flags stay switchable.

## Questions for the owner

| # | Question | Blocking | Answer |
|---|---|---|---|
| Q1 | May `bench/run_llmh.py` and its task files be versioned so the runner can run the 20-task gate, or does that gate stay manual on your Mac? | yes | Yes: version `bench/run_llmh.py` and its task files so the runner runs the 20-task gate (owner, 2026-12-22, "Ok para tudo" in the project chat, 16:29 UTC, to the list of questions; yes/no question) |
| Q2 | If `pi-real8` misses its targets but `pi-real3` meets them, is M2b ready with "3 sessions at 64K" as the documented limit? | yes | Yes: M2b is ready with "3 sessions at 64K" as the documented limit if only `pi-real8` misses (owner, 2026-12-22, "Ok para tudo" in the project chat, 16:29 UTC, to the list of questions; yes/no question) |
