---
kind: intent
id: LH-I004
title: "llm-homelab iterates on its own, with one report per iteration"
state: active          # open | aligning | active | done | dropped
priority: 2            # 1 (highest) to 4
requested_at: 2026-12-24
source: "owner chat, 2026-12-24 (cmsg_01UxSukBWj4nVfUtqr2oC2zEPTyPNc31pUCJBPNegWCXAa)"
milestones:
  - id: M1
    title: "Autonomy rule and iteration reports"
    specs: [LH-I004-S01]
updated: 2026-12-24
---

# LH-I004 — llm-homelab iterates on its own, with one report per iteration

> Read with the repo's general intent, [`docs/INTENT.md`](../../docs/INTENT.md) (direction,
> merge, `pause`, secrets), and [`intents/README.md`](../README.md).

## Goal

The owner's words: “Para a llm homelab em específico nao quero ficar aprovando tudo na mao, ele pode rodar automaticamente, só precisamos do relatório por iteração,  que roda o bwnch resultados, o potque da escolha do que foi feito, e se o resultado foi igual o esperado, assim pode ser usado até para análises futuras e roda mais rápido. O merge pode ser feito se o ci passar”

In English: llm-homelab should not wait for the owner at each step; each iteration leaves a
report with the bench that ran, its results, why that choice was made and whether the result
matched what was expected; the reports serve later analyses and make work faster; a PR may
merge when CI passes. This applies to llm-homelab only.

## For whom

The owner, who reads the reports instead of approving steps, and the agents that pick the next
experiment from earlier reports.

## Context

- A SPEC whose `owner_only` is `false` and that passes the judge is already approved without the
  owner ([agent-harness README](https://github.com/EduardoShibukawa/agent-harness/blob/main/intents/README.md#approval)).
  The bench and Colab SPECs here were marked `owner_only: true` because their jobs run on the
  owner's Mac runner, which keeps them waiting for the owner.
- PRs opened by Claude already merge without the owner under the rule in `docs/INTENT.md`.
- Bench results live in job annotations and PR artifacts; the choice and the expectation behind
  a run are not recorded in a form a later run can search.

## Done when

- [ ] A SPEC that only dispatches existing runner workflows or uses free Colab is approved by the
  judge rule, without the owner (LH-I004-S01).
- [ ] Every bench iteration of a SPEC leaves a report on `main`, with the expectation fixed
  before the run (LH-I004-S01).
- [ ] A PR that needs a report cannot pass CI without a valid one (LH-I004-S01).

## Gates

| Gate | Command or job | Where | Limit |
|---|---|---|---|
| Report tool tests | `python3 -m unittest -v scripts/test_iteration_report.py` | cloud | 0 failed, 0 skipped |

## Constraints

The owner's request does not cover these, which stay the owner's:

- spending money (paid Colab, paid APIs);
- secrets, and repo configuration (settings, branch protection, variables, environments, a
  workflow that runs on the owner's runners);
- logins, installs and services on the owner's Mac;
- running third-party code outside Colab;
- the ratchet, `pause` and this repo's general intent.

One GPU job at a time, under the existing runner queue and `/tmp/llmh-pack.lock`.

## Non-goals

- Changing the rule for agent-harness or any other repo.
- Changing who merges `autoresearch/*` PRs (the owner, LH-I003 Q1).
- Loosening parity, a gate or the ratchet.

## Assumptions

- Dispatching an existing workflow on the owner's runner is not a change to the owner's Mac.

## Open questions

None.

## SPECs

| SPEC | Title | State | Depends on |
|---|---|---|---|
| LH-I004-S01 | Autonomy rule, iteration report and its CI check | approved | none |
