---
kind: spec
id: LH-I005-S01
title: "Ports, Doppler adapter, local vault adapter and migration"
state: approved     # draft | aligned | approved | running | blocked | done | dropped
intent: LH-I005
milestone: M1
priority: 1
author: "owner chat, 2026-12-26"
updated: 2026-12-26
depends_on: []
needs_mac: false
owner_only: true
exec: duet
judge:
  verdict: ready
  spec_hash: 517160278cc494952ca04eda3f560bfa7485bedbb345f0f1deb1508773a2262b
draft: S01-secrets-port-adapters.draft.md
approval:
  by: owner
  at: 2026-12-26T00:00:00Z
  spec_hash: 517160278cc494952ca04eda3f560bfa7485bedbb345f0f1deb1508773a2262b
  evidence: chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEDqRvjWzSprzNRPRu3BHxFy
  quote: "O Doppler tambem faria sentido, mas com alguma forma facil de migrar quando acabar o estudante neh"
pr: https://github.com/EduardoShibukawa/llm-homelab/pull/70
---
# LH-I005-S01 — Ports, Doppler adapter, local vault adapter and migration

## Why

The Doppler should have a migration command from x to y too. The owner wanted to manage secrets behind the ports we define, with adapters: Doppler through its official SDK while the student plan is free, and a local vault as the exit path when the plan ends. A command runs another command with the secrets in its environment, and does not depend on which provider holds them. The student cannot migrate secrets automatically (doc: `doppler secrets download` + `doppler secrets upload`, which accepts `.env`, JSON or YAML. The GitHub sync is one-way (Doppler to GitHub Secrets), because GitHub never returns a secret's value). The migrate command is ours, between adapters.

## Scope

1. **Ports.** `SecretStore` with `names`, `get`, `load` and `SecretWriter` with `put` exist in TypeScript (Bun). The core imports no SDK and the tests use an in-memory adapter (Gate: `bun test` in the package, 0 failed, 0 skipped).
2. **Doppler adapter.** Reads secrets through `@dopplerhq/node-sdk` with a service token from the keychain. The CLI is ours (naming, commands and flags do not copy Doppler's CLI; `project`, `config` and `token` live inside the adapter). `run` injects the secrets into a child process; no value appears in a log, artifact or file (Gate: `bun test` 0 failed, 0 skipped; `bunx tsc --noEmit` exit 0).
3. **Local vault adapter.** Stores secrets in one encrypted file under `~/.config/llmh/`, with the key in the macOS keychain. Passes the same contract tests as the Doppler adapter (Gate: `bun test` 0 failed, 0 skipped).
4. **`migrate` command.** Copies every secret from one adapter to another (Doppler ↔ local). Running it twice leaves the destination unchanged. Does not print values (Gate: `bun test` 0 failed, 0 skipped).
5. **`doctor` command.** Reports the active provider, whether the token exists and what is missing, never reveals a value, exits 0 only when the provider is usable (Gate: `bun test` 0 failed, 0 skipped).
5. **Exit test.** With the local vault holding the secrets, `run` works with Doppler unavailable, and migrating back to Doppler works the same way (manual, owner).

| **AC-1** | Contract tests pass | `bun test` in the package | cloud | 0 failures, 0 skipped |
| **AC-2** | Types check | `bunx tsc --noEmit` | cloud | exit 0 |
| **AC-3** | No secrets in logs/artifacts | `secret-scan` (gitleaks) | cloud | passes |
| **AC-4** | Real Doppler use | `doctor` + `run` with token | local (owner) | exit 0, no value printed |

| **BC-1** | Contract + types combined | All ACs pass | cloud | all ACs pass |
| **BC-2** | Exit test | Manual test with Doppler unavailable | local | all gates pass |

## Done when

- [ ] The reading port (`SecretStore`: `names`, `get`, `load`) and the writing port (`SecretWriter`: `put`) exist in TypeScript, plus the use cases `run`, `list`, `export`, `migrate` and `doctor`; the core imports no SDK and the tests use an in-memory adapter (Gate: `bun test` in the package, 0 failed, 0 skipped).
- [ ] The Doppler adapter reads secrets through `@dopplerhq/node-sdk` with a service token from the keychain; the command-line interface is ours (naming, commands and flags do not copy Doppler's CLI; `project`, `config` and `token` live inside the adapter); `run` injects the secrets into a child process; no value appears in a log, artifact or file (Gate: `bun test` 0 failed, 0 skipped).
- [ ] The local vault adapter stores secrets in one encrypted file under `~/.config/llmh/`, with the key in the macOS keychain (owner decision, Q2), and passes the same contract tests as the Doppler adapter (Gate: `bun test` 0 failed, 0 skipped).
- [ ] `migrate` copies every secret from one adapter to another (Doppler to local, local to Doppler; a push to GitHub Secrets may be a later SPEC) without printing values, and running it twice leaves the destination unchanged (Gate: `bun test` 0 failed, 0 skipped).
- [ ] `doctor` reports the active provider, whether the token exists and what is missing, never reveals a value, and exits 0 only when the provider is usable (Gate: `bun test` 0 failed, 0 skipped).
- [ ] Exit tested: with the local vault holding the secrets, `run` works with Doppler unavailable, and migrating back to Doppler works the same way (manual, owner, Gate: manual).

| **AC-1** | `bun test` in the secrets package | cloud | 0 failures, 0 skipped |
| **AC-2** | `bunx tsc --noEmit` with no errors | cloud | exit 0 |
| **AC-3** | `secret-scan` (gitleaks) in the PR | cloud | passes |
| **AC-4** | `doctor` and `run` with a real token | local (owner) | exit 0, no value printed |

| **BC-1** | Contract + types combined check | cloud | all ACs pass |
| **BC-2** | Exit test with Doppler unavailable | local | all gates pass |

## Verifier

AC-1, AC-2, AC-3, AC-4, BC-1, BC-2

The verifier checks that all acceptance and boundary criteria are met. Each ID below must appear as a literal word in this section.

AC-1: `bun test` passes with 0 failures
AC-2: `bunx tsc --noEmit` exits 0
AC-3: `secret-scan` passes with no leaks
AC-4: `doctor` + `run` with real token exits 0 with no values printed

BC-1: All ACs pass after combined check
BC-2: Manual exit test works as described

## Dependencies and order

- Q1: Where does the code live? → `tools/secrets/`, its own Bun package (owner decision, 2026-12-26).
- Q2: How is the local vault stored? → One encrypted file under `~/.config/llmh/`, key in the macOS keychain (owner decision, Q2).
- Q3: Which real consumer runs first under `secrets run`? → None forced (owner picks the first real use after S02).

Front matter: depends_on: none; needs_mac: false; priority: 1

## Size and risk

Touch files:
- `S01-secrets-port-adapters.draft.md`

- TypeScript (Bun); no shell scripts (`.sh`).
- The owner's words (2026-12-26): "nada de sh, typescript", the interface is ours, and the implementation is ports and adapters.
- No key, token or value in the repo, in logs, artifacts or command output; the repo is public. No real machine hostname, IP or port, and no home path (`/Users/<name>`; use `~`).
- Per `intents/README.md` (agent-harness), a SPEC that creates, moves or changes a real secret, adds a dependency or component, or changes the owner's Mac is `owner_only: true`. Creating the Doppler project and service token, storing keychain items and installing anything are steps the owner does by hand; approving a SPEC never approves them.
- Secret values stay outside the repo and outside `git`; a local file goes under `~/.config/` with the key outside the repo (keychain).
- The apps keep reading ordinary environment variables; the engine and the UI do not import the SDK or talk to a provider.

## Risks and rollback

- The DKV can vary between rounds: each round records the initial state; if it varies a lot, the report says so and the meta uses only comparable rounds.
- The owner needs to create the Doppler project and the service token, store items in the keychain and install anything; these are steps the owner does by hand, approving a SPEC never approves them.
- Secrets stay outside the repo and outside `git`; a local file goes under `~/.config/` with the key outside the repo (keychain).
- The CLI does not use `.sh` scripts (owner rule: "nothing of sh, typescript").

## Questions for the owner

| # | Question | Blocking | Answer |
|---|---|---|---|
| 1 | Where does the code live? (LH-I005 Q1) | no | `tools/secrets/`, its own Bun package. |
| 2 | How is the local vault stored? (LH-I005 Q2) | no | Encrypted file under `~/.config/llmh/`, key in the macOS keychain. |
| 3 | Which real consumer runs first under `secrets run`? (LH-I005 Q3) | no | None forced: the owner picks the first real use after S02. |

## Acceptance criteria

| ID | Criteria |
|----|---|
| **AC-1** | `bun test` in the secrets package: 0 failures, 0 skipped |
| **AC-2** | `bunx tsc --noEmit` with no errors: exit 0 |
| **AC-3** | `secret-scan` (gitleaks) in the PR: passes |
| **AC-4** | `doctor` and `run` with a real token: exit 0, no value printed |

## Boundary check

Nada disso afeta o engine ou a UI. Os apps continuam lendo variaveis de ambiente ordinarias.

## Touch files

- `S01-secrets-port-adapters.draft.md`

## Slice sizes

| Task | Size (diff lines) |
|------|---|
| SPEC rewrite | 200 |
| Draft creation | 20 |

## Front matter: depends_on: tools/secrets/; needs_mac: false; priority: 1

---

## Gates

| Gate | Command or job | Where | Passes when |
|---|---|---|---|
| Contract | `bun test` in the package | cloud | 0 failures, 0 skipped |
| Types | `bunx tsc --noEmit` | cloud | exit 0 |
| No secrets in diff or logs | `secret-scan` (gitleaks) in the PR | cloud | passes |
| Real Doppler use (manual, owner) | `doctor` and `run` with a real service token | local (owner) | exit 0, no value printed |

---
DRAFT: intents/2026-12-26-lh-i005/S01-secrets-port-adapters.draft.md

| # | Task | Acceptance criteria | Where runs | Depends on |
|---|---|---|---|---|
| 1 | `bun test` in the secrets package | 0 failures, 0 skipped | cloud | — |
| 2 | `bunx tsc --noEmit` with no errors | exit 0 | cloud | 1 |
| 3 | `secret-scan` (gitleaks) in the PR | passes | cloud | 1, 2 |
| 4 | `doctor` and `run` with a real token | exit 0, no value printed | local (owner) | 1, 2, 3 |
| 5 | `migrate` idempotent | destination unchanged after 2x | local | 1 |
| 6 | `doctor` with Doppler unavailable | works normally | local | 1 |
