# ARQ2 — Dividir `verify.rs` e `spec.rs` em módulos

Leia `ARQ-COMMON.md`. Recurso: **janela exclusiva + GPU**. Depende de ARQ1 e ARQ0c.

## Alvo (movimento mecânico)
- `gpu/src/verify.rs` →
  - `verify/mod.rs` (re-exports da API pública atual, sem mudar caminhos de uso);
  - `verify/kernels.rs` (fonte MSL; ou `.metal` via `include_str!`, com o mesmo texto byte a byte);
  - `verify/weights.rs`;
  - `verify/state.rs`;
  - `verify/result.rs`.
- `gpu/src/spec.rs` → `spec/{mod, math, policy, depth, frspec, fast_mtp, engine}.rs`.
- `//!` em cada módulo novo: camada, responsabilidade, quem pode depender, teste de paridade.
- Alvo de ~800 linhas por arquivo; se algum passar disso, explique no relatório.

A API pública (`pub use`) não muda; os chamadores não são editados. Se precisar mudar algum, liste no relatório.

## Prova de que foi mecânico
- Fonte MSL concatenada byte a byte igual (hash).
- `cargo test --workspace` com a mesma contagem de testes.
- `git diff --stat` mostrando só movimento.

## Posse
`verify.rs`, `spec.rs`, os diretórios novos.

## Gates
G-build, G-ident, G-pack, G-perf, ratchet.
