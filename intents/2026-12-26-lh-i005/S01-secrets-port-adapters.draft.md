---
kind: draft
spec: LH-I005-S01
updated: 2026-12-26
---

# DRAFT de LH-I005-S01

| # | Tarefa | Critério de aceite | Onde roda | Depende de |
|---|---|---|---|---|
| 1 | `bun test` no pacote de portas | 0 falhas, 0 pulados | cloud | — |
| 2 | `bunx tsc --noEmit` sem erros | exit 0 | cloud | 1 |
| 3 | `secret-scan` (gitleaks) no PR | passa | cloud | 1, 2 |
| 4 | `doctor` e `run` com token real | exit 0, nenhum valor impresso | local (dono) | 1, 2, 3 |
| 5 | `migrate` idempotente | dest. inalterado após 2x | local | 1 |
| 6 | `doctor` com Doppler indisponível | funciona normally | local | 1 |
