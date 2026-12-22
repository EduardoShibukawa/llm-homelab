---
name: llmh-pr-verify
description: PR verification checklist for llm-homelab — root-cause rule (no masking), cargo check/test gates with zero warnings, ratchet rule, and no-push policy. Use before reporting any slice done.
---

# llmh-pr-verify — verifying a slice before reporting

## Root-cause rule (no shortcuts)

- Never mask warnings or failures with gratuitous `#[allow(...)]`, `#[ignore]`, or `--skip`.
- Always fix the root cause: remove truly dead `mut`/variables/helpers/fields, fix the test/oracle, or start validating/using the value.

## Mandatory gates

```bash
# 1 + 2 in one command, from the repo root: fmt check, cargo check, lib tests, UI
mise run verify

# 1. Zero warnings, zero errors — non-negotiable
cargo check --release --workspace --tests

# 2. All lib tests passing (`#[ignore]` pack tests do not run without --ignored)
cargo test --release --workspace --lib

# 3. Ratchet
make ratchet
```

- `cargo check --release --workspace --tests` must have **0 warnings, 0 errors**.
- `cargo test --release --workspace --lib` — all passing.
- `make ratchet` — `docs/benchmarks/ratchet.json` must **NEVER** be edited without owner decision. New metrics go to `docs/tasks/TASK-003-artifacts/ratchet_pending/<SLICE>.json`.

## Never

- No push/deploy. Workers do not commit — the coordinator integrates.
- No edits to `docs/benchmarks/ratchet.json` or `docs/tasks/TASK-003-artifacts/compare_V12.json`.
- No `cargo clean`.

GPU parity gates (when the change touches kernels) are covered by the `llmh-kernel-parity` skill.
