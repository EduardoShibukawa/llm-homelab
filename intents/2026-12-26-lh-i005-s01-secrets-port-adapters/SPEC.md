---
kind: spec
id: LH-I005-S01
title: "Ports, Doppler adapter, local vault adapter and migration"
state: aligning      # draft | aligning | active | done | dropped
intent: LH-I005      # linked intent
author: "owner chat, 2026-12-26"
updated: 2026-12-26
---

# LH-I005-S01 — Ports, Doppler adapter, local vault adapter and migration

> Read with the repo's general intent, [`docs/INTENT.md`](../../docs/INTENT.md) (direction,
> merge, `pause`, secrets), and [`intents/README.md`](../README.md) (format, approval,
> executor).

## Goal

Implement the ports and adapters for llm-homelab secrets behind our own interfaces:
Doppler through its official Node.js SDK while the student plan is free, and a local
encrypted vault as the exit path when the plan ends. A command-line tool injects secrets
into a child process and can migrate between providers.

## For whom

The owner, who runs local commands that need secrets and must leave Doppler without
rewriting code when the student plan ends. Agents and sessions that run those commands.

## Context

- **Secrets today.** In CI, secrets live in GitHub (`OPENAI_API_KEY` in the
  `openai-integration` environment). Locally, a secret is in the shell environment or
  the macOS keychain. The repo does not use Doppler yet.
- **Providers.** Doppler: student plan is free while the owner is a student (Team),
  paid after. No native "migrate" command: docs copy between configs with
  `doppler secrets download` + `doppler secrets upload` (accepts `.env`, JSON, YAML).
  SDK: `@dopplerhq/node-sdk` is the official Node/TypeScript SDK (MIT, zero deps,
  last publish 1.3.0 April 2024). 1Password is for personal items only, out of scope.
- **Vault local.** One encrypted file under `~/.config/llmh/`, key in the macOS
  keychain. The file is never committed to git.
- **Allowlist.** `.gitignore` is `/*` then `!/engine/`, `!/docs/`, `!/ui/`,
  `!/bench/`, `!/intents/`. A new `!/tools/` line is needed for the `tools/secrets/`
  package (owner decision, Q1 of LH-I005).

## Done when

Each item names the gate that will verify it; no gate exists yet.

- [ ] **Ports.** `SecretStore` with `names`, `get`, `load` and `SecretWriter` with `put`
      exist in TypeScript (Bun). The core imports no SDK and the tests use an in-memory
      adapter (Gate: `bun test` in the package, 0 failed, 0 skipped).
- [ ] **Doppler adapter.** Reads secrets through `@dopplerhq/node-sdk` with a service
      token from the keychain. The CLI is ours (naming, commands and flags do not copy
      Doppler's CLI; `project`, `config` and `token` live inside the adapter). `run`
      injects the secrets into a child process; no value appears in a log, artifact or
      file (Gate: `bun test` 0 failed, 0 skipped; `bunx tsc --noEmit` exit 0).
- [ ] **Local vault adapter.** Stores secrets in one encrypted file under
      `~/.config/llmh/`, with the key in the macOS keychain. Passes the same contract
      tests as the Doppler adapter (Gate: `bun test` 0 failed, 0 skipped).
- [ ] **`migrate` command.** Copies every secret from one adapter to another
      (Doppler ↔ local). Running it twice leaves the destination unchanged. Does not
      print values (Gate: `bun test` 0 failed, 0 skipped).
- [ ] **`doctor` command.** Reports the active provider, whether the token exists and
      what is missing, never reveals a value, exits 0 only when the provider is usable
      (Gate: `bun test` 0 failed, 0 skipped).
- [ ] **Exit test.** With the local vault holding the secrets, `run` works with
      Doppler unavailable, and migrating back to Doppler works the same way (manual,
      owner).

## Gates

| Gate | Command or job | Where | Limit |
|---|---|---|---|
| Contract tests | `bun test` in the package | cloud | 0 failed, 0 skipped |
| Types | `bunx tsc --noEmit` | cloud | exit 0 |
| No secrets in the diff or logs | `secret-scan` (gitleaks) on the PR | cloud | pass |
| Real Doppler use (manual, owner) | `doctor` and `run` with a real service token | local (owner) | exit 0, no value printed |

## Constraints

- TypeScript (Bun); no shell scripts (`.sh`).
- The owner's words (2026-12-26): "nada de sh, typescript", the interface is ours, and
  the implementation is ports and adapters.
- No key, token or value in the repo, in logs, artifacts or command output; the repo is
  public. No real machine hostname, IP or port, and no home path (`/Users/<name>`; use `~`).
- Per `intents/README.md` (agent-harness), a SPEC that creates, moves or changes a real
  secret, adds a dependency or component, or changes the owner's Mac is `owner_only: true`.
  Creating the Doppler project and service token, storing keychain items and installing
  anything are steps the owner does by hand; approving a SPEC never approves them.
- Secret values stay outside the repo and outside `git`; a local file goes under `~/.config/`
  with the key outside the repo (keychain).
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
| Q1 | Where does the code live? | `tools/secrets/` as its own Bun package; inside `ui/`; another path | `tools/secrets/` (separate from the dashboard, still versioned by the allowlist) | — | — | — |
| Q2 | How is the local vault stored? | (a) one encrypted file under `~/.config/llmh/`, key in the macOS keychain; (b) only the macOS keychain, one item per secret; (c) another format | (a): one file to copy or export, key outside the repo | — | — | — |
| Q3 | Which real consumer runs first under `secrets run`? | the local `Spec judge` with the NVIDIA key; agent CLIs with cloud keys; none forced (only the smoke tests of S01 and S02) | none forced: the owner picks the first real use after S02 | — | — | — |

## SPECs

| SPEC | Title | State | Depends on |
|---|---|---|---|
| LH-I005-S01 | Ports, Doppler adapter, local vault adapter and migration | draft | — |
| LH-I005-S02 | Doppler→local migration, `doctor`, `migrate` idempotence | pending | LH-I005-S01 approved |
| LH-I005-S03 | Optional: GitHub Secrets sync, 1Password import | pending | LH-I005-S01 approved |
