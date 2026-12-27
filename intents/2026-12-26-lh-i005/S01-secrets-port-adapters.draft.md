---
kind: draft
spec: LH-I005-S01
updated: 2026-12-26
---

# DRAFT of LH-I005-S01

| # | Task | Acceptance criteria | Where runs | Depends on | Size (diff lines) |
|---|---|---|---|---|---|
| 1 | `bun test` in the secrets package | 0 failures, 0 skipped | cloud | — | 200 |
| 2 | `bunx tsc --noEmit` with no errors | exit 0 | cloud | 1 | 50 |
| 3 | `secret-scan` (gitleaks) in the PR | passes | cloud | 1, 2 | 10 |
| 4 | `doctor` and `run` with a real token | exit 0, no value printed | local (owner) | 1, 2, 3 | 100 |
| 5 | `migrate` idempotent | destination unchanged after 2x | local | 1 | 80 |
| 6 | `doctor` with Doppler unavailable | works normally | local | 1 | 30 |
