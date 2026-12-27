---
kind: intent
id: LH-I005
title: "Secrets behind our own ports: Doppler now, local vault as the exit path"
state: aligning       # open | aligning | active | done | dropped
priority: 3            # new topic; the owner sets the priority
requested_at: 2026-12-26
source: "owner chat, 2026-12-26"
milestones:            # only group SPECs, for the progress summary
  - id: M1
    title: "Ports, use cases and the command-line contract"
    specs: []
  - id: M2
    title: "Doppler adapter, local vault adapter and migration"
    specs: []
updated: 2026-12-26
---

# LH-I005 — Secrets behind our own ports: Doppler now, local vault as the exit path

> Read with the repo's general intent, [`docs/INTENT.md`](../../docs/INTENT.md) (direction,
> merge, `pause`, secrets), and [`intents/README.md`](../README.md) (format, approval,
> executor).

## Goal

The owner's words (2026-12-26): “o doppler tambem faria sentido eu acho, mas com alguma
forma facil de migrar quando acabar o estudante neh” and “o doppler deveria ter um comando
para migrar de x para y tambem”.

In English: manage llm-homelab's secrets behind ports that we define, in TypeScript (Bun),
with adapters: Doppler through its official SDK while the student plan is free, and a local
vault as the exit path when the plan ends. A command runs another command with the secrets
in its environment, does not depend on which provider holds them, and migrates every secret
from one provider to another.

## For whom

The owner, who runs local commands that need secrets and must leave Doppler without
rewriting code when the student plan ends; and the agents and sessions that run those
commands.

## Context

- **Secrets today.** In CI, secrets live in GitHub: `OPENAI_API_KEY` in the
  `openai-integration` environment, read only by the `Spec judge` workflow
  (`.github/workflows/spec-judge.yml`); `.github/models.yaml` holds the secret's name, never
  its value. Locally, a secret is in the shell environment or the macOS keychain (the Colab
  CLI login goes through gcloud ADC). The repo does not use Doppler yet.
- **Where the code lives.** `tools/secrets/`, decided by the owner (2026-12-26): its own
  Bun package, separate from the dashboard. `.gitignore` is an allowlist (`!/docs/`,
  `!/ui/`, `!/intents/`, `!/engine/`, `!/bench/`); `tools/` is not in it yet, so S01 adds a
  `!/tools/` line before the folder enters git (`AGENTS.md`).
- **What the providers give.**
  - Doppler: the student plan is free while the owner is a student (Team), paid after. No
    native "migrate" command: the docs copy between configs with `doppler secrets download`
    + `doppler secrets upload` (the upload accepts `.env`, JSON or YAML). The GitHub sync is
    one-way (Doppler to GitHub Secrets), because GitHub never returns a secret's value.
  - SDK: `@dopplerhq/node-sdk` is the official Node/TypeScript SDK (MIT, zero dependencies,
    typed); the last npm publish is 1.3.0 (April 2024). S01 confirms it works under Bun.
  - 1Password is for the owner's personal items (owner, 2026-12-26) and is not part of this
    INTENT.
- **Out of scope here (owner, 2026-12-26).** Observability with Datadog and using MongoDB to
  store the agent-harness base (intents, epics, specs, tasks) are separate topics.

## Done when

Each item names the SPEC that covers it.

- [ ] The reading port (`SecretStore`: `names`, `get`, `load`) and the writing port
      (`SecretWriter`: `put`) exist in TypeScript, plus the use cases `run`, `list`,
      `export`, `migrate` and `doctor`; the core imports no SDK and the tests use an
      in-memory adapter (S01).
- [ ] The Doppler adapter reads secrets through `@dopplerhq/node-sdk` with a service token
      from the keychain; the command-line interface is ours (naming, commands and flags do
      not copy Doppler's CLI; `project`, `config` and `token` live inside the adapter);
      `run` injects the secrets into a child process; no value appears in a log, artifact or
      file (S01).
- [ ] The local vault adapter stores secrets in one encrypted file under `~/.config/llmh/`,
      with the key in the macOS keychain (owner decision, Q2), and passes the same
      contract tests as the Doppler adapter (S01).
- [ ] `migrate` copies every secret from one adapter to another (Doppler to local, local to
      Doppler; a push to GitHub Secrets may be a later SPEC) without printing values, and
      running it twice leaves the destination unchanged (S01).
- [ ] `doctor` reports the active provider, whether the token exists and what is missing,
      never reveals a value, and exits 0 only when the provider is usable (S01).
- [ ] Exit tested: with the local vault holding the secrets, `run` works with Doppler
      unavailable, and migrating back to Doppler works the same way (S01).

## Gates

| Gate | Command or job | Where | Limit |
|---|---|---|---|
| Contract tests | `bun test` in the package | cloud | 0 failed, 0 skipped |
| Types | `bunx tsc --noEmit` | cloud | exit 0 |
| No secrets in the diff or logs | `secret-scan` (gitleaks) on the PR | cloud | pass |
| Real Doppler use (manual, owner) | `doctor` and `run` with a real service token | local (owner) | exit 0, no value printed |

## Constraints

- TypeScript (Bun); no shell scripts (`.sh`).
- The owner's words (2026-12-26): “nada de sh, typescript”, the interface is ours, and the
  implementation is ports and adapters.
- No key, token or value in the repo, in logs, artifacts or command output; the repo is
  public. No real machine hostname, IP or port, and no home path (`/Users/<name>`; use `~`).
- First real use: none is forced in S01 or S02 (owner decision, Q3); the owner picks the
  first real consumer of `secrets run` after S02.
- Secret values stay outside the repo and outside `git`; a local file goes under `~/.config/`
  with the key outside the repo (keychain).
- Per `intents/README.md` (agent-harness), a SPEC that creates, moves or changes a real
  secret, adds a dependency or component, or changes the owner's Mac is `owner_only: true`.
  Creating the Doppler project and service token, storing keychain items and installing
  anything are steps the owner does by hand; approving a SPEC never approves them.
- The apps keep reading ordinary environment variables; the engine and the UI do not import
  the SDK or talk to a provider.

## Non-goals

- Datadog, telemetry or any observability tool (separate topic; another INTENT if the owner
  asks).
- MongoDB, or storing intents, epics, specs and tasks: that belongs to agent-harness, not
  this repo.
- 1Password for the repo's secrets (personal use only).
- Moving the CI secret (`OPENAI_API_KEY` in `openai-integration`) or syncing Doppler to
  GitHub Secrets now; both can be later SPECs of this INTENT.
- Installing or depending on the Doppler CLI.
- Changing how the engine or the UI read secrets.

## Assumptions

- The Doppler student plan can be redeemed; after it ends, the local vault takes over with
  one `migrate` command.
- `@dopplerhq/node-sdk` works under Bun (plain HTTP client, zero dependencies); S01 checks
  it with a manual run.
- The macOS keychain is available to store the vault key and the Doppler service token.
- `~/.config/llmh/` is outside the repo and is never committed.

## Open questions

| # | Question | Options | Recommendation | Answer | Evidence | Incorporated in |
|---|---|---|---|---|---|---|
| Q1 | Where does the code live? | `tools/secrets/` as its own Bun package with a new `!/tools/` line in `.gitignore`; inside `ui/`; another path | `tools/secrets/` (separate from the dashboard, still versioned by the allowlist) | `tools/secrets/`, its own Bun package | owner chat, 2026-12-26 (chat choice) | Context, "Where the code lives"; S01 |
| Q2 | How is the local vault stored? | (a) one encrypted file under `~/.config/llmh/`, key in the macOS keychain; (b) only the macOS keychain, one item per secret; (c) another format | (a): one file to copy or export, key outside the repo | (a): one encrypted file under `~/.config/llmh/`, key in the macOS keychain | owner chat, 2026-12-26 (chat choice) | Done when (local vault); S02 |
| Q3 | Which real consumer runs first under `secrets run`? | the local `Spec judge` with the NVIDIA key; agent CLIs with cloud keys; none forced (only the smoke tests of S01 and S02) | none forced: the owner picks the first real use after S02 | none forced; owner picks the first real use after S02 | owner chat, 2026-12-26 (chat choice) | Constraints ("First real use"); S01, S02 |

## SPECs

One SPEC (state `aligning`).

| SPEC | Title | State | Depends on |
|---|---|---|---|
| LH-I005-S01 | [Ports, Doppler adapter, local vault adapter and migration](S01-secrets-port-adapters.spec.md) | aligned | — |
