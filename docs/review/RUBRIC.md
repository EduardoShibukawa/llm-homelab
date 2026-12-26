---
id: REVIEW-RUBRIC
title: "Review rubric: repository audit and PR review (version 3)"
type: reference
status: proposed
layer: "Layer 7 - Reviews, Audits & Model Validations"
updated: 2026-12-22
---

# Review rubric: llm-homelab (version 3)

One rubric for two uses, with the same IDs in both repositories (`agent-harness` and
`llm-homelab`) so rounds can be compared:

- **Part A, repository audit** (daily): the six dimensions and 30 criteria of version 1,
  used in the 2026-12-22 audit (`docs/reviews/2026-12-22-repo-audit.md`, in PR #1).
  Version 2 kept the criteria and added a reference for each one.
- **Part B, PR review**: what a reviewer looks at in a diff, with explicit questions about
  what can be deleted, unused abstractions and duplication.

The rubric **does not replace** the gates this repo already has. It is the layer that
becomes a readable review on the PR. Section 6 says what came from each local source, what
is new and what I suggest changing.

**What changed in version 3** ([SPEC-H80](https://github.com/EduardoShibukawa/agent-harness/blob/main/docs/apps/hkit/specs/SPEC-H80-pr-intent-result-and-artifacts.md)):
the rubric is in English; the full review goes to the PR artifacts `Review` and
`Fixes and decisions`, and the PR comment is short (section 4); E2 and PAI3 now read the
PR's Intent, Result and Verification; new criteria E5 (language) and PAI4 (artifact pin).

## 1. Scoring rules

1. Each criterion gets **0** (missing or violated), **1** (partial) or **2** (met), or
   **N/A** with the reason in one line.
2. Dimension score = points ÷ (2 × applicable criteria) × 10, rounded to an integer.
   In Part A, with all 5 criteria applicable, it is the sum (same as version 1).
3. **Every score cites the criterion ID and the evidence**: `file:line`, a command with its
   result, or a link. A criterion without evidence counts 0 and is marked `no evidence`
   (the same `UNKNOWN = 0` rule as the `agent-harness` validator rubric).
   External reason: LLM judges have position, verbosity and self-preference biases
   ([Zheng et al., NeurIPS 2023](https://arxiv.org/abs/2306.05685)); requiring citable
   evidence reduces scoring "by impression".
4. **The reviewer says who they are.** The ideal is a clean context and another model
   family (same rule as the `agent-harness` validator rubric).
   When the reviewer is from the author's model family, the review says so.
5. **Deterministic first.** What `fmt`, clippy, the lib tests, the parity gates or the
   ratchet already cover does not become a style comment; the reviewer only cites the
   check's result ([Google, What to look for in a code review](https://google.github.io/eng-practices/review/reviewer/looking-for.html), Style section).
6. Scores hold for the reviewed SHA. A PR that changes after the review is reviewed again.

## 2. Part A: repository audit

The criteria are those of version 1. The "2 when" column says what meeting it looks like;
"Basis" is the reference. Where I found no solid external source, the cell says so and the
criterion stays a local rule.

### 2.1 Architecture

| ID | Criterion | 2 when | Basis |
|---|---|---|---|
| A1 | Documented boundaries | `ARCHITECTURE.md` and ADRs describe modules, dependencies and what is forbidden | [Nygard, Documenting Architecture Decisions (2011)](https://cognitect.com/blog/2011/11/15/documenting-architecture-decisions) |
| A2 | Code respects the boundaries | ADR 006 layers respected; `model` is the oracle and does not depend on Metal | [Functional Core, Imperative Shell (Destroy All Software)](https://www.destroyallsoftware.com/screencasts/catalog/functional-core-imperative-shell); local: [ADR 006](../ADRs/006-engine-layered-runtime.md), [vertical slices assessment](../reference/architecture-vertical-slices.md) (does not apply to the engine) |
| A3 | Modularity and coupling | Deep modules: small interface, rich implementation; no pass-through | [Ousterhout, CS190 Modular Design](https://web.stanford.edu/%7Eouster/cgi-bin/cs190-winter18/lecture.php?topic=modularDesign) |
| A4 | Map matches the tree | Every directory and module named exists, and what exists is on the map | [AGENTS.md](https://agents.md/) (agents read the map as truth); local: [`engine/ARCHITECTURE.md`](../../engine/ARCHITECTURE.md) |
| A5 | Decisions recorded and reversible | ADR with status; a replaced decision is `superseded` with a link | [Nygard (2011)](https://cognitect.com/blog/2011/11/15/documenting-architecture-decisions) |

### 2.2 Code

| ID | Criterion | 2 when | Basis |
|---|---|---|---|
| C1 | Clean format and lint | `cargo fmt --check` and clippy without warnings; `bunx tsc --noEmit` in the UI | [Rust Style Guide](https://doc.rust-lang.org/style-guide), [Rust API Guidelines](https://rust-lang.github.io/api-guidelines/checklist.html); local: `CONTRIBUTING.md` §2, skill `llmh-pr-verify` (0 warnings) |
| C2 | Error and safety discipline | Errors propagated with context; no `unwrap`/panic outside tests; no errors as control flow | [Rust Book, Recoverable Errors](https://doc.rust-lang.org/book/ch09-02-recoverable-errors-with-result.html), [Rust API Guidelines (Dependability, Documentation)](https://rust-lang.github.io/api-guidelines/checklist.html) |
| C3 | Size budget respected | A per-file ceiling exists and is respected | No external source for a number, and this repo has no ceiling yet (the 2026-12-22 audit suggested 1,000 lines in `src/`). Depth, not size, is the criterion in [Ousterhout](https://web.stanford.edu/%7Eouster/cgi-bin/cs190-winter18/lecture.php?topic=modularDesign) |
| C4 | Hygiene | No dead or orphan code, no versioned artifacts | [Google TotT, Eliminate YAGNI Smells (2017)](https://testing.googleblog.com/2017/08/code-health-eliminate-yagni-smells.html), [DORA, Code maintainability](https://dora.dev/devops-capabilities/technical/code-maintainability/) (measures duplicated and unused code) |
| C5 | Consistency | Same patterns across the repo | [PEP 8, "A Foolish Consistency"](https://peps.python.org/pep-0008/), [Rust Style Guide (motivation)](https://doc.rust-lang.org/style-guide) |

### 2.3 Tests

| ID | Criterion | 2 when | Basis |
|---|---|---|---|
| T1 | Volume and stack coverage | Every stack with code has a suite that runs | No solid external source for "volume"; depth is T5 |
| T2 | Green on a clean machine | The suite passes on a fresh checkout with the declared commands | [DORA, Continuous integration](https://dora.dev/capabilities/continuous-integration/) (automatic, repeatable build), [pytest, Good Integration Practices](https://docs.pytest.org/goodpractices.html) |
| T3 | Determinism and isolation | Same result serial and parallel; no network or real clock | [Google, Flaky Tests (Micco, 2016)](https://testing.googleblog.com/2016/05/flaky-tests-at-google-and-how-we.html) |
| T4 | Gates in CI and merge blocking | CI runs on every PR and the merge waits for green | [DORA, Continuous integration](https://dora.dev/capabilities/continuous-integration/) (fix the broken build before anything else) |
| T5 | Depth | Tests of public behavior, negative tests and mutation tests | [Google TotT, Test Behavior Not Implementation (2013)](https://testing.googleblog.com/2013/08/testing-on-toilet-test-behavior-not.html), [Change-Detector Tests (2015)](https://testing.googleblog.com/2015/01/testing-on-toilet-change-detector-tests.html), [Petrović et al., mutation testing at Google](https://arxiv.org/abs/2103.07189v1) |

### 2.4 Vision

| ID | Criterion | 2 when | Basis |
|---|---|---|---|
| V1 | North star and metrics | The owner's intent ([`docs/INTENT.md`](../INTENT.md)) states the goal and how to measure it, and the vision docs agree with it | [Scrum Guide 2020, Product Goal](https://scrumguides.org/docs/scrumguide/v2020/2020-Scrum-Guide-US.pdf); local: [`docs/INTENT.md`](../INTENT.md), the vision reference for this rubric |
| V2 | Milestones with exit criteria | Each milestone has a verifiable "done when" | [Scrum Guide 2020, Definition of Done](https://scrumguides.org/docs/scrumguide/v2020/2020-Scrum-Guide-US.pdf) |
| V3 | Single source without contradiction | Each item's status lives in one place | No solid external source; the closest is "reliability" in [DORA, Documentation quality](https://dora.dev/capabilities/documentation-quality/). Local rule |
| V4 | Honest status | What says "done" has evidence (gate, ratchet, bench) | No solid external source. Local rule |
| V5 | Focus and stability | Little work in progress at once; a milestone closes before the next opens | Partial source: [DORA, Working in small batches](https://dora.dev/capabilities/working-in-small-batches/) |

### 2.5 Docs

| ID | Criterion | 2 when | Basis |
|---|---|---|---|
| D1 | Index and entry point | One entry point that finds any doc | [DORA, Documentation quality](https://dora.dev/capabilities/documentation-quality/) (findability) |
| D2 | Links and paths resolve | 0 broken relative links | Same link above (reliability); the check is mechanical |
| D3 | Docs match the code | No doc describes code that no longer exists | [DORA, Documentation quality](https://dora.dev/capabilities/documentation-quality/) ("actively created and maintained") |
| D4 | Human onboarding | A new person brings the project up with the README alone | [Diátaxis](https://diataxis.fr/) (tutorial and how-to) |
| D5 | Volume and navigation | Each doc has a clear type; nothing duplicated | [Diátaxis](https://diataxis.fr/) (tutorial, how-to, reference, explanation); local: OKF layers in [`docs/README.md`](../README.md) |

### 2.6 AI quality/readiness

| ID | Criterion | 2 when | Basis |
|---|---|---|---|
| R1 | Short agent instructions at the root | Short `AGENTS.md` with commands, rules and map | [AGENTS.md](https://agents.md/), [Claude Code best practices ("Keep CLAUDE.md short")](https://code.claude.com/docs/en/best-practices) |
| R2 | Clear, runnable build and test | One check command the agent runs alone that gives pass/fail | [Claude Code best practices ("Give Claude a check to run")](https://code.claude.com/docs/en/best-practices), [SWE-agent (Yang et al.)](https://arxiv.org/abs/2405.15793v3) |
| R3 | Automatic guardrails with feedback | Hooks and gates that block and explain; risky actions need a human | [Anthropic, Building effective agents (poka-yoke)](https://www.anthropic.com/research/building-effective-agents), [OWASP LLM06 Excessive Agency](https://genai.owasp.org/llmrisk/llm06:2025-excessive-agency/) |
| R4 | Skills, templates and specs for agents | Context on demand, not everything in the prompt | [Anthropic, Effective context engineering (2025)](https://anthropic.com/engineering/effective-context-engineering-for-ai-agents) |
| R5 | Context cost and truthfulness | Docs the agent reads are short and true | [Effective context engineering](https://anthropic.com/engineering/effective-context-engineering-for-ai-agents) (context rot), [Liu et al., Lost in the Middle (TACL)](https://arxiv.org/abs/2307.03172v3) |

## 3. Part B: PR review

### 3.1 Area touched (before the scores)

The review says whether the PR touches one of these areas: kernels and parity
(`engine/crates/gpu/kernels/**`, `gpu/src/k_*`, `gpu/src/harness.rs`), the oracle
(`engine/crates/model/**`), the ratchet (`docs/benchmarks/ratchet.json`), CI (`.github/**`)
and agent instructions (`AGENTS.md`, `CLAUDE.md`, `.claude/**`). The area sets the review
depth and the gates the reviewer asks for (section 7). What merges without the owner is
what [`docs/INTENT.md`](../INTENT.md) says (Merge section): since 2026-12-22, a PR opened
by Claude, reviewed with this rubric and without a "Blocked" verdict.

### 3.2 Criteria

| ID | Criterion | 2 when | Basis |
|---|---|---|---|
| **Scope** | | | |
| E1 | One self-contained change | The PR does one thing; refactoring separate from features | [Google, Small CLs](https://google.github.io/eng-practices/review/developer/small-cls.html) |
| E2 | Intent, Result and Verification match the diff | The PR body follows `.github/pull_request_template.md`: Intent says what the PR is for in one or two sentences; Result (before/after) says what the diff does, no more and no less; Verification is filled | Same source; [GitHub Blog, reviewing agent PRs](https://github.blog/ai-and-ml/generative-ai/agent-pull-requests-are-everywhere-heres-how-to-review-them/) (split a PR whose purpose does not fit one sentence) |
| E3 | Reviewable size | Fits in one reading; a large mechanical change comes in its own PR | [Google, Small CLs](https://google.github.io/eng-practices/review/developer/small-cls.html) (~100 lines fine, ~1000 too large) |
| E4 | Aligned with the intent | The PR serves a priority of the intent ([`docs/INTENT.md`](../INTENT.md)) or says why not | Local: [`docs/INTENT.md`](../INTENT.md). No external source: it is the owner's rule |
| E5 | English | New or rewritten text in the diff, the PR body and the artifacts is English | Local: owner decision in SPEC-H80 §2 |
| **Architecture** | | | |
| PA1 | Respects local boundaries | Nothing violates ADR 006, `engine/ARCHITECTURE.md` or the oracle/Metal split | Basis of A1–A2 |
| PA2 | Boundary change recorded | A new dependency, crate, backend or API contract comes with an ADR or spec | [Nygard (2011)](https://cognitect.com/blog/2011/11/15/documenting-architecture-decisions); local: `docs/ADRs/` |
| PA3 | Conflict with other open PRs | Says which PRs it touches and in which order they merge | [DORA, Continuous integration](https://dora.dev/capabilities/continuous-integration/) (integrate early, short branches) |
| **Design and patterns** | | | |
| PD1 | Deeper module, not shallower | No wrapper that only forwards; interface smaller than implementation | [Ousterhout](https://web.stanford.edu/%7Eouster/cgi-bin/cs190-winter18/lecture.php?topic=modularDesign); local: checklist in [`anti-slop-and-architecture-references.md`](../reference/anti-slop-and-architecture-references.md) §4 ("Deep Abstraction") |
| PD2 | Pure decision, effect at the edge | Policy and plan testable without a GPU; input validated at the boundary | [Functional Core, Imperative Shell](https://www.destroyallsoftware.com/screencasts/catalog/functional-core-imperative-shell); local: §4 "Parse Boundaries" |
| PD3 | Explicit errors | No silent fallback, swallowed error or string as control error | [Rust Book ch. 9](https://doc.rust-lang.org/book/ch09-02-recoverable-errors-with-result.html), [Rust API Guidelines (Dependability)](https://rust-lang.github.io/api-guidelines/checklist.html) |
| PD4 | Language and hardware idiom | Idiomatic Rust; `unsafe` with `// SAFETY:`; hot path without allocation | [Rust API Guidelines](https://rust-lang.github.io/api-guidelines/checklist.html); local: §4 "Zero-Alloc Hot Loop", "FFI Safety", [`rust-perf-conventions.md`](../reference/rust-perf-conventions.md) |
| **Tests** | | | |
| PT1 | Tests public behavior | No test mirrors the implementation | [TotT 2013](https://testing.googleblog.com/2013/08/testing-on-toilet-test-behavior-not.html), [TotT 2015](https://testing.googleblog.com/2015/01/testing-on-toilet-change-detector-tests.html) |
| PT2 | Would fail if the code broke | Inverting the main branch breaks a test | [Google, What to look for](https://google.github.io/eng-practices/review/reviewer/looking-for.html) ("Will the tests actually fail when the code is broken?"), [Petrović et al.](https://arxiv.org/abs/2103.07189v1) |
| PT3 | Nothing weakened | No test deleted, skipped, or with a relaxed parity limit | Local: `CONTRIBUTING.md` §2.1 ("do not relax thresholds"), skill `llmh-pr-verify` |
| PT4 | Evidence on the reviewed SHA | CI green, or the gate run with `--ignored` and the pack, on the review's SHA | [DORA, Continuous integration](https://dora.dev/capabilities/continuous-integration/); local: `CONTRIBUTING.md` §2 |
| **Anti-slop and subtraction** | | | |
| PS1 | Can code or docs be deleted? | The reviewer looked and found nothing to delete, or the PR already deletes it | [Fowler, Yagni](https://www.martinfowler.com/bliki/Yagni.html), [TotT, YAGNI Smells](https://testing.googleblog.com/2017/08/code-health-eliminate-yagni-smells.html); local: skill `llmh-pr-verify` ("remove truly dead ... helpers") |
| PS2 | Unused abstraction? | No trait, interface or helper with a single caller | [TotT, YAGNI Smells](https://testing.googleblog.com/2017/08/code-health-eliminate-yagni-smells.html) (base class with one subclass); local: §4 "Deep Abstraction" |
| PS3 | Duplicates something that exists? | Reuses the canonical kernel, helper or doc (one MSL source per kernel) | [DORA, Code maintainability](https://dora.dev/devops-capabilities/technical/code-maintainability/); local: [`kernel-conventions.md`](../reference/kernel-conventions.md) |
| PS4 | Suppression or masking? | No new `#[allow]`, `#[ignore]` or `--skip` without an accepted reason | Local: skill `llmh-pr-verify` ("Never mask warnings or failures") |
| PS5 | Prose and comments without noise | Comments say why; no banner, narration or "update" pasted into an old doc | [Google, What to look for](https://google.github.io/eng-practices/review/reviewer/looking-for.html) (Comments) |
| **Security** | | | |
| SG1 | No secret or infrastructure data | No key, token or password in the diff, the branch history, the job logs or the PR artifacts; no IP (private or public), hostname or port of a real homelab machine; `localhost` and `127.0.0.1` with a port do not count. A finding scores 0 and blocks, with the advice to revoke the secret first | [OWASP, Secrets Management Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/Secrets_Management_Cheat_Sheet.html) (§8.1 detect before commit; §9.2 revoke what is exposed), [GitHub, Removing sensitive data](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/removing-sensitive-data-from-a-repository) (revoke first; clones and forks keep the copy), [CWE-200](https://cwe.mitre.org/data/definitions/200.html) (network configuration is sensitive information), [GitHub Actions, Secure use](https://docs.github.com/en/actions/reference/security/secure-use) (`::add-mask::` for a sensitive value that is not a secret); local: the owner's rule in the [intent](../INTENT.md) |
| **Docs** | | | |
| PDo1 | Docs the PR makes false were fixed | README, map, index and specs match the diff | [DORA, Documentation quality](https://dora.dev/capabilities/documentation-quality/) |
| PDo2 | New doc has a place and a type | It is in the index and has a type (Diátaxis) | [Diátaxis](https://diataxis.fr/) |
| **Agents** | | | |
| PAI1 | Short, true agent instructions | `AGENTS.md`, skills and briefs stay short and correct | [AGENTS.md](https://agents.md/), [Claude Code best practices](https://code.claude.com/docs/en/best-practices) |
| PAI2 | Does not widen agency without a gate | A new tool, permission or automatic action has a gate and human approval where there is risk | [OWASP LLM06](https://genai.owasp.org/llmrisk/llm06:2025-excessive-agency/), [OWASP LLM01](https://genai.owasp.org/llmrisk/llm01-prompt-injection/) |
| PAI3 | Claims with evidence | Every row of the PR's Verification, and every "passes", "verified" or number, points to a check run on the head SHA, a gate run, a bench JSON, or an artifact pinned to the head SHA | [Addy Osmani, Code review in the age of AI](https://addyosmani.com/blog/code-review-in-the-age-of-ai/) (proof it works); same rule as the `agent-harness` validator rubric |
| PAI4 | Artifacts pinned and clean | Evidence artifacts (`Verification`, `Bench A-B`) are pinned to the head SHA or say they describe an older commit; no artifact holds a secret, a homelab hostname, IP or port, a user name or a home path | [Agent Patterns, PR artifacts](https://agentpatterns.ai/tools/copilot/pull-request-artifacts/) (compare the artifact's commit with the head before reading); local: SPEC-H80 §4.2 |

### 3.3 Mandatory subtraction questions

The review answers all four, even when the answer is "found nothing":

1. What code, test or doc does this PR allow deleting that it did not delete?
2. Is there an abstraction, flag, parameter or trait with a single use?
3. Does this duplicate something that already exists in the repo? Where?
4. What refactor would make the module deeper, and does it fit this PR or a later one?

Reason: coding agents find few refactoring opportunities without guidance
(15.6% with a generic prompt, 86.7% when told the refactoring type) and some of the
refactorings they suggest change behavior
([Liu et al., 2024](https://arxiv.org/html/2411.04444v1)). In projects that adopted an
AI editor, static-analysis warnings and complexity rose persistently
([He et al., MSR 2026](https://arxiv.org/abs/2511.04427)). Asking every time is the cheap
way to compensate.

### 3.4 Overall score and verdict

- **Overall score** = mean of the applicable dimensions, one decimal place.
- **Blocked**, whatever the score: PT3 = 0; PS4 = 0; SG1 = 0 (secret or infrastructure data
  in the diff, history, logs or artifacts); CI red caused by the PR.
- Repo without CI: PT4 counts the command the reviewer or author ran, cited.
- **Ready to merge**: overall score ≥ 8, no dimension below 6, CI green on the SHA (or red
  only from a failure that already exists on the base, with the test cited), and the
  intent allows the requested merge path.
- **Adjust first**: everything else.

A fix to an agent's refactoring only goes in with a test proving the behavior is unchanged
(same reason as [Liu et al.](https://arxiv.org/html/2411.04444v1)).

## 4. Where the review goes

### 4.1 PR artifacts (the full review)

The reviewing session publishes two artifacts on the PR, pinned to the reviewed SHA
(`commit_oid`), with the REST API `PUT /repos/{owner}/{repo}/pulls/{n}/artifacts/{name}`.
One session publishes each name, so a new round updates the same artifact (rules in
SPEC-H80 §4.2).

`Review`:

```markdown
# Review: rubric v3: <verdict>

Reviewed SHA `<sha>` · area touched `<3.1>` · reviewer `<who; same family as the author?>`
Overall **<x.x>** · CI `<state on the SHA>`

| Dimension | Score | Reason (criterion and evidence) |
|---|---|---|
| Scope | n | E1=2 …; E3=1 … `file:line` |
| … | | |

## What can be deleted or simplified
1. … (PS1–PS3, with path)

## Refactoring and design suggestions
1. … (PD/PA, with reason)

## Risks and conflicts with other PRs
- …
```

`Fixes and decisions`: each fix made or decision taken in this round, with the reason and
the criterion, so a later reader does not reopen it. "None in this round" when there are none.

### 4.2 PR comment (the merge signal)

Short, because the full text is in the artifacts. It stays the signal the merge rule reads
(the review on the head SHA).
Publish `Review` and `Fixes and decisions` **before** posting the comment: the comment event
re-runs the `pr-artifacts` status (agent-harness AH-I010-S01), which turns `success` only when
both are pinned to the reviewed SHA.

```markdown
## Review: rubric v3: <verdict>

Reviewed SHA `<sha>` · overall **<x.x>** · CI `<state on the SHA>` · reviewer `<who>`

1. <top finding, with criterion ID>
2. <second>
3. <third>

Full review: Artifacts tab → `Review` and `Fixes and decisions`. Record: `docs/reviews/<date>-pr-<n>.md`
```

### 4.3 Publishing

Publish with the agent-harness scripts, as in
[agent-harness RUBRIC §4.3](https://github.com/EduardoShibukawa/agent-harness/blob/main/docs/review/RUBRIC.md#43-publishing)
(`review_render.ts`, then `pr_artifacts.ts publish --repo EduardoShibukawa/llm-homelab ...`).

## 5. Record in `docs/reviews/`

Artifacts can be deleted and have no stated retention, so a short record stays in git at
`docs/reviews/YYYY-MM-DD-pr-<n>.md`: frontmatter `pr`, `sha`, `rubric_version`,
`overall`, `verdict`, `comment`, `artifact` (link to the PR's Artifacts tab), then the
score table only. A new round of the same PR becomes a new file with another date, so the
history stays in git.

## 6. Alignment with what exists

### 6.1 What came from the repo

| Local source | How it enters here |
|---|---|
| `CONTRIBUTING.md` §2 (parity, bench, quality gate, GPU lock, ratchet) | PT3, PT4 and section 7 cite those gates; the rubric does not repeat them |
| [`anti-slop-and-architecture-references.md`](../reference/anti-slop-and-architecture-references.md) §4 | The 7-line checklist becomes PD1, PD2, PD4 and PS2 |
| [ADR 006](../ADRs/006-engine-layered-runtime.md) and [`architecture-vertical-slices.md`](../reference/architecture-vertical-slices.md) | A2 and PA1 judge by the layers; vertical slicing is not a criterion for the engine, unlike `agent-harness` |
| [`numeric-conventions.md`](../reference/numeric-conventions.md), [`kernel-conventions.md`](../reference/kernel-conventions.md), `gpu/src/harness.rs` | Tiers T0/T1/T2 and one MSL source per kernel (L1, PS3) |
| Skill `llmh-pr-verify` | PS4 (do not mask), C1 (0 warnings), PS1 (delete the dead) |
| 2026-12-22 audit (rubric v1, PR #1) | All of Part A, with the same IDs |
| Root `AGENTS.md` (PR #2) | R1 and PAI1 have a target |

### 6.2 What is new

- [`docs/INTENT.md`](../INTENT.md) as the vision reference (V1) and PR alignment (E4).
- The external reference for each criterion (sections 2, 3 and 7).
- Part B as one list of PR criteria, with the four subtraction questions.
- Version 3: the PR template's Intent/Result/Verification (E2, PAI3), English (E5), PR
  artifacts for the full review and their pinning (section 4, PAI4).

### 6.3 What I suggest changing in what exists

1. **Folder.** Each PR's records stay in `docs/reviews/`, with the validations and the
   audit. Only this rubric stays in `docs/review/`, the path the routines read, same as
   `agent-harness`.
2. **References without links.** The
   [`anti-slop-and-architecture-references.md`](../reference/anti-slop-and-architecture-references.md)
   cites TigerStyle, Ousterhout, "Parse, Don't Validate", Horace He, vLLM and Apple's Metal
   guide without links. I checked and can link two: [Ousterhout, CS190](https://web.stanford.edu/%7Eouster/cgi-bin/cs190-winter18/lecture.php?topic=modularDesign)
   and [Kwon et al., PagedAttention](https://arxiv.org/abs/2309.06180). The others are left
   to check. Reason: a rule cited without a source cannot be verified.
3. **`#[allow]` rule.** `AGENTS.md` forbids `#[allow]` "to make it pass"; PR #3 adds an
   `#[allow(clippy::reversed_empty_ranges, reason = ...)]`. I suggest `AGENTS.md` say
   whether `allow` with a `reason` is accepted, so the rule does not depend on the reader.
4. **Automatic merge without a GPU gate (decided 2026-12-22).** The owner decided that a PR
   opened by Claude merges by itself after this review ([`docs/INTENT.md`](../INTENT.md)).
   CI does not run the parity gates, so a kernel PR can merge with only fmt, clippy and lib
   tests. I suggest requiring the Mac gate cited in the PR for the "kernels and parity"
   area of section 3.1 ([OWASP LLM06](https://genai.owasp.org/llmrisk/llm06:2025-excessive-agency/):
   human approval for high-impact actions).
5. **Required CI.** The merge only waits for green if the owner turns on branch
   protection. It is repository configuration, the owner's decision.
6. **Old doc with a pasted notice.** `HANDOFF.md` and `engine/ARCHITECTURE.md` (PR #1) got an
   "Update 2026-12-22" block instead of being fixed. It works as a notice, but it is the
   pattern PS5 and D3 ask to avoid. I suggest, in a round of its own, deleting `HANDOFF.md`
   or moving it to `docs/handoff/`, and fixing the paths in `ARCHITECTURE.md`.

## 7. Domain: inference engine

Extra criteria when the PR touches a kernel, plan, scheduler, cache or quantization:

| ID | Criterion | 2 when | Basis |
|---|---|---|---|
| L1 | Parity against the oracle | The right tier's gate (T0/T1/T2) ran with `--ignored` and the pack; the limit did not change | Local: `CONTRIBUTING.md` §2.1, `numeric-conventions.md` |
| L2 | Speculation preserves the output | Verify/MTP keeps the normal decode's result (identity gates) | [Leviathan et al., Speculative Decoding](https://arxiv.org/abs/2211.17192v2) (same distribution, identical output) |
| L3 | Determinism under batching | A request's result does not change with batch size, or the difference is measured and accepted | [Thinking Machines, Defeating Nondeterminism in LLM Inference (2025)](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) (batch invariance) |
| L4 | Loss measured beyond accuracy | A lossy change passes the KL/top1 of `quality_gate.py` | [Dutta et al., Accuracy is Not All You Need](https://arxiv.org/abs/2407.09141) (KL and flips); local: `CONTRIBUTING.md` §2.3 |
| L5 | Benchmark without setup bias | Before and after in the same session, lock, AC power, repetitions; the `Bench A-B` artifact is pinned to side B's SHA | [Mytkowicz et al., ASPLOS 2009](https://sape.inf.usi.ch/publications/asplos09); local: `CONTRIBUTING.md` §2.2 and §2.4 |
| L6 | Cache and scheduling compared with the state of the art | KV and admission design cites the reference it follows or departs from | [Kwon et al., PagedAttention (SOSP 2023)](https://arxiv.org/abs/2309.06180), [Yu et al., Orca (OSDI 2022)](https://www.usenix.org/conference/osdi22/presentation/yu) |

## 8. Sources

All opened on 2026-12-22. Papers: [Zheng et al. 2023](https://arxiv.org/abs/2306.05685),
[Liu et al. 2023 (TACL)](https://arxiv.org/abs/2307.03172v3),
[Yang et al. 2024](https://arxiv.org/abs/2405.15793v3),
[Petrović et al. 2021](https://arxiv.org/abs/2103.07189v1),
[Liu et al. 2024](https://arxiv.org/html/2411.04444v1),
[He et al. 2026 (MSR)](https://arxiv.org/abs/2511.04427),
[Kwon et al. 2023](https://arxiv.org/abs/2309.06180), [Yu et al. 2022](https://www.usenix.org/conference/osdi22/presentation/yu),
[Leviathan et al.](https://arxiv.org/abs/2211.17192v2), [Dutta et al. 2024](https://arxiv.org/abs/2407.09141),
[Mytkowicz et al. 2009](https://sape.inf.usi.ch/publications/asplos09).
Guides: Google eng-practices, Google Testing Blog, DORA, Diátaxis, AGENTS.md, Rust (style
guide, API guidelines, Book), Anthropic (context engineering, building effective agents,
Claude Code best practices), OWASP GenAI, Thinking Machines, Scrum Guide 2020, Fowler
(Yagni), Nygard (ADR), Ousterhout (CS190), GitHub Blog (reviewing agent PRs), Addy Osmani
(code review in the age of AI), Agent Patterns (PR artifacts).
