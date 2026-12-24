---
pause: false  # true = no routine merges until the owner sets it back to false
id: INTENT
title: "Project intent — llm-homelab"
type: vision
status: active
layer: "1. Vision & Master Architecture"
updated: 2026-12-22
---

# Project intent — llm-homelab

> **This file belongs to the owner.** Every routine, task and review reads this file before
> acting and follows what it says. When a spec, a task or a request contradicts the intent,
> whoever is acting stops and asks the owner instead of choosing alone.
>
> The content below is a **starting point**, put together on 2026-12-22 from the repo's
> docs, for the owner to adjust. Each line says where it came from.

## How to use it

- The owner edits it directly, in a commit or PR. A new direction holds from that commit.
- Short lines; the detail lives in the docs linked.
- The review rubric ([`review/RUBRIC.md`](review/RUBRIC.md)) uses this file as the vision
  reference (V1, V4) and for each PR's alignment (E4).
- The owner reviews the work as it goes and corrects course here; whoever is working
  rereads this file every round.

## Direction

- Our own inference engine, in Rust + Metal, to run Qwen4-35B-A3B on the Mac (M3 Max,
  48 GB), documenting every decision and lesson. *([PLANO_ENGINE](PLANO_ENGINE.md),
  [final vision](vision/FINAL.md))*
- Real use: serve local coding agents (`pi`, `opencode`) with long context and a reused
  prefix. *([agent optimization plan, 2026-12-21](specs/2026-12-21-coding-agent-optimization-plan.md))*
- Idea under study: split the engine into a public repo, `choro`, with educational docs.
  *([split plan](specs/2026-12-21-choro-repo-split-and-readme-plan.md), draft)*

## Priority now (owner decision, 2026-12-22)

- **The fronts move in parallel:** M2b, Qwen4 on Colab (CUDA backend) and the agent-harness
  dogfood on the runner advance at the same time.
- **M2b is priority 1** ([LH-I001](../intents/2026-12-22-m2b-prod-readiness/INTENT.md)):
  it only decides when the fronts compete for the same thing, such as the Mac runner's
  queue (one job at a time) or the same part of the engine.
- **If the engine does not let work go in parallel without conflict, that is a sign it
  needs refactoring**, without losing performance (measured as in "How we measure").

## How we measure

- Decode: ≥ MTPLX in `decode_bench` (firm V1 target); ≥ 130 tok/s without thinking is the
  final vision's stretch target. *([V1](vision/V1.md), [FINAL](vision/FINAL.md))*
- Quality: parity against the CPU oracle in tiers T0/T1/T2; a lossy change passes the
  KL/top1 check. *([`CONTRIBUTING.md`](../CONTRIBUTING.md) §2.1 and §2.3)*
- Tool calling and grading: non-inferiority on the LiveBench matrix. *(V1)*
- A change becomes the default only with a gain measured on real agent load. *(`CONTRIBUTING.md` §2.2)*

## Non-goals and invariants

- Parity is not negotiable; the oracle (`model`) is not edited by Metal slices.
  *(`CONTRIBUTING.md` §2.1, [`AGENTS.md`](../AGENTS.md))*
- The ratchet belongs to the owner. *(`AGENTS.md`, rule 5)*
- No benchmark artifacts, weights or dumps in git. *(`CONTRIBUTING.md` §2.6)*
- **Secrets and infrastructure (the owner's rule for every repo, private ones too,
  2026-12-22):** no key, token or password in the code or in git history; no IP (private
  or public network), hostname or port of a real homelab machine in the files or in the
  job logs. `localhost` and `127.0.0.1` with a port are excluded, because they reveal
  nothing about the network. A leaked secret is revoked first; rewriting history does not
  remove the copies in clones and forks.
  **Exception decided by the owner (2026-12-22, in the chat):** the self-hosted runner
  writes the `Machine name` line with the Mac's real name in the job logs, which are
  public; it stays that way. It applies only to that runner line.

## Merge (owner decision, 2026-12-22)

- **A PR opened by Claude** (routine or task) merges by itself when, on the current SHA:
  it was reviewed with the [rubric](review/RUBRIC.md), with the comment on the PR, and the
  verdict is not "Blocked" ("Bloqueado" in rubric v2); it is not a draft; and no check
  fails, except one that also fails on `main`. This holds for any area of the repo, kernels
  and parity included.
- **Every PR comes with its artifacts** (owner, 2026-12-22): before a merge, the PR has the
  `Review` and `Fixes and decisions` artifacts pinned to the reviewed SHA, and a PR that
  adds or changes a SPEC also has `Intent`. Names and content:
  [SPEC-H80 §4](https://github.com/EduardoShibukawa/agent-harness/blob/main/docs/apps/hkit/specs/SPEC-H80-pr-intent-result-and-artifacts.md).
  This is checked by the `pr-artifacts` status, which must be `success` (agent-harness
  AH-I010-S01; the workflow runs agent-harness's rule).
- **CI passing** (owner, 2026-12-24, LH-I004-S01) means, for a PR opened by Claude: it is
  not a draft; every check run and status on the head SHA has completed; none failed, except
  one that also fails on `main`; `pr-artifacts` is `success`; and the rubric review is not
  "Blocked". The review is done by an agent, so the owner is not waited for. This needs no
  change to branch protection or to the review.
- **A PR opened by the owner** gets only a review and a comment; the owner merges it.
- **`autoresearch/*` PRs** (owner, 2026-12-22, [LH-I003](../intents/2026-12-22-autoresearch-kernels/INTENT.md)
  Q1): the first rule does not apply to them. They are merged only by the owner, after the
  confirmation run on the head SHA (`main` against the branch, paired, and the target's pack
  gates).
- **Pause:** with `pause: true` at the top of this file, no routine merges until the owner
  sets it back to `pause: false`.
- "Opened by Claude" = commits authored or co-authored by Claude and a description with
  the Claude Code mark (every PR shows the owner's account on GitHub).
- The engine's lib tests run on the Mac through the self-hosted runner (`engine (Mac GPU)`,
  only for PRs that touch `engine/**`), but the parity gates with the pack do not run in
  CI yet: a kernel PR can merge by itself without them. The parity gates stay on the Mac.

## Autonomy (owner decision, 2026-12-24)

llm-homelab iterates without waiting for the owner at each step
([LH-I004](../intents/2026-12-24-autonomous-iterations/INTENT.md)).

- A SPEC of this repo has `owner_only: false` when its work only edits code and docs,
  dispatches workflows that already are on `main`, or uses free Colab. The judge rule then
  approves it and the executor runs it with no step waiting for the owner.
- `owner_only: true` stays for work that spends money, changes secrets or repo configuration
  (settings, branch protection, variables, environments, a workflow that runs on the owner's
  runners), needs a login, install or service on the owner's Mac, runs third-party code
  outside Colab, or edits the ratchet, `pause` or this file.
- One GPU job at a time. `pause: true` still stops everything.
- Each bench round leaves a report in [`benchmarks/iterations/`](benchmarks/iterations/README.md),
  with the expectation fixed before the run.

## Open for the owner to decide here

1. **Order between the other fronts.** M2b settles the contests ("Priority now" section);
   the order between the other fronts, when they compete for something, is the owner's call.
2. **Kernels without a GPU gate in CI.** Under the rule above, a kernel PR merges without
   running parity. If you want, a line here can require the gate run on the Mac before
   those PRs merge.
3. **What else you want every routine to know before acting.**
