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

## Rodada 2 (2026-12-18) — a rodada 1 (DeepSeek) foi rejeitada pelo coordenador
Defeitos da rodada 1 (diff em `/tmp/arq7-rejected/diff.patch`), que não podem se repetir:
- blocos `proptest!` sem `#[test]` nas funções: nenhuma propriedade rodava;
- o teste "greedy" usava `SamplerConfig::default()` (temperatura 1.0), então a comparação com o greedy nunca acontecia;
- entradas `Vec<f64>` arbitrárias (negativas, NaN, sem normalização) para funções que esperam distribuições: gere distribuições válidas (pesos positivos normalizados) com estratégias próprias;
- marginal especulativa comparada com tolerância 1e-6 sem justificativa: use a tolerância f64 do teste existente `speculative_marginal_recovers_target_exactly`;
- teste manual que falhava (empate) entregue como pronto; DepthController não coberto; sem seed fixa, sem casos regressivos versionados, sem a rodada de 10×.
Exigências desta rodada:
1. Toda propriedade com `#[test]` dentro de `proptest!`, `ProptestConfig` com seed fixa (`rng_algorithm`/`FileFailurePersistence` com arquivos `proptest-regressions/` versionados).
2. Sampler: estratégia que gera logits finitos (com empates forçados e, se o código aceitar, `-inf`), `temperature = 0`, penalidades variadas; o caminho rápido de greedy deve ser igual ao de referência (descubra no código qual é a regra de empate e teste essa regra, não a suposta).
3. `spec/math.rs`: distribuições válidas; aceite em [0,1]; residual normalizado; marginal igual ao alvo na tolerância do teste existente.
4. `spec/depth.rs` (DepthController): k sempre em `1..=max_k` e a sondagem nunca para por mais que o limite do código, sob sequências arbitrárias de aceite.
5. `cargo test --release -p model` e os testes puros de `gpu` passam; depois uma rodada com `PROPTEST_CASES` = 10× o padrão; relate contagem e tempo. Mostre que cada propriedade realmente executa (por exemplo, quebrando temporariamente uma asserção e vendo falhar; desfaça).
