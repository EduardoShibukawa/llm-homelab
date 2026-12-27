---
kind: draft
spec: LH-I005-S01
updated: 2026-12-27
---

# DRAFT of LH-I005-S01

| # | Task | Acceptance criteria | Where runs | Depends on | Size (diff lines) |
|---|---|---|---|---|---|
| 1 | Package scaffold, ports (`SecretStore`, `SecretWriter`, `KeyProvider`, `DopplerClient`) and core use cases (`list`, `exportEnv`, `run`, `migrate`, `doctor`) with the in-memory adapter and tests; add `!/tools/` to `.gitignore` | AC-1, AC-4, AC-5, AC-6, AC-7, BC-1 | cloud | — | 270 |
| 2 | Local vault adapter (AES-256-GCM, `~/.config/llmh/secrets.vault`, mode 0600, atomic write) and key provider (keychain in production, fake in tests) with contract and tamper tests | AC-3, AC-7 | cloud | 1 | 200 |
| 3 | Doppler adapter over `@dopplerhq/node-sdk` 1.3.0 with the keychain token provider and contract tests with a fake SDK client | AC-2, AC-7 | cloud | 1 | 180 |
| 4 | CLI (`list`, `run`, `export`, `migrate`, `doctor`) and package README with the keychain items, environment variables and owner gates | AC-1, AC-4, AC-5, AC-6, AC-7 | cloud | 1, 2, 3 | 250 |
