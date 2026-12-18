# ARQ7 — Testes de propriedade (sampler e aceite especulativo)

Leia `ARQ-COMMON.md`. Recurso: compila (CPU).

## Alvo
`proptest` (dev-dependency) com seed fixa e casos regressivos versionados:
- `model/src/sampler.rs`: o greedy rápido é igual ao caminho de referência para logits arbitrários, com empates, penalidades e `NaN`/`-inf` se aceitos.
- `gpu/src/spec.rs` (funções puras): `acceptance_probability`, `residual_distribution`, `speculative_output_marginal`. A marginal especulativa é igual à distribuição alvo, dentro da tolerância f64.
- `DepthController`: escolhe só k em `1..=max_k` e nunca fica sem sondar.

## Posse
Testes novos e o `Cargo.toml` (dev-deps) dos crates afetados.

## Gates
G-build. Rodar com 10× o número padrão de casos uma vez e reportar.

## Adendo do coordenador (2026-12-18)
- Base: HEAD atual (depois da ARQ2: as funções puras estão em `engine/crates/gpu/src/spec/math.rs` e `spec/depth.rs`). Sem commit, reset, checkout ou stash.
- Não use GPU. Rode só testes de CPU (`cargo test -p model` e os testes unitários puros de `gpu` que não abrem Metal; se precisar compilar `gpu`, use `--release` e não execute testes `#[ignore]`).
- Se a função alvo não for acessível, adicione o teste dentro do módulo (`#[cfg(test)] mod proptests`) sem mudar a lógica nem a visibilidade pública.
- Relatório `docs/tasks/_worker_reports/ARQ7.md`, com a contagem de casos e o tempo da rodada de 10×.
