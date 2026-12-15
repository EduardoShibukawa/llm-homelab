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
