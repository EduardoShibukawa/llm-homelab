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

## Adendo do coordenador (2026-12-18)
- Base: commit `daeec5c`. Janela exclusiva confirmada: nenhuma outra fatia aberta. Sem commit, reset, checkout ou stash; o coordenador integra.
- Use as receitas do `Makefile` (`make test`, `make gates-pack`, `make gate TEST=...`, `make ab REF_BASE=daeec5c ...`, `make ratchet`); `just` não está instalado.
- G-perf: A/B na mesma janela contra `daeec5c` (decode 1K/8K, N ≥ 5 por braço, A/A ≤ 1%, clock gravado). Movimento mecânico não deve mudar nada; diferença além do A/A é achado a explicar.
- Hashes intactos: `f3fdf74321a79fb7` / `f33bb1fa13d4e76b` (padrão); legados `78efbe36f8e3ef38` / `b95de5c0ea1713b7`.
- Não regrave `bench_V*.json` em janela < 1,2 GHz. Relatório `docs/tasks/_worker_reports/ARQ2.md`, brutos em `/tmp/arq2/`.
