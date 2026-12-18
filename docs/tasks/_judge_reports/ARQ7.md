# Revisão ARQ7 rodada 2 (coordenador, família Claude; worker MiniMax)

VERDICT: PASS

- 7 propriedades, todas `#[test]` dentro de `proptest!`, com `ChaCha` + `RngSeed::Fixed` por crate e `FileFailurePersistence::SourceParallel("proptest-regressions")`; 7 arquivos de regressão versionados. Só `#[cfg(test)]` e dev-dependency (`proptest 1.12`): nada entra no binário release.
- Sampler: `temperature = 0.0` explícito, empate forçado entre 0 e 1 que sobrevive às penalidades (histórico exclui os tokens empatados), caminho rápido = `shaped_distribution` one-hot = primeiro máximo dos logits ajustados. Não finitos: os dois caminhos dão o mesmo `NonFiniteLogit`.
- `spec/math.rs`: distribuições válidas (pesos positivos normalizados); aceite em [0,1] = min(p/q,1); residual normalizado; marginal = alvo em 1e-12 (tolerância do teste existente).
- DepthController: `max_k` em 1..=MAX_MTP_DEPTH, 192 passos com aceites arbitrários; k sempre em 1..=max_k, toda profundidade medida, nenhuma fica mais de `PROBE_EVERY*max_k` passos sem sondagem.
- Reexecutado pelo coordenador: `cargo test --release -p model --lib` 67/0/5; `-p gpu --lib spec::` 11/0; `PROPTEST_CASES=2560` (10×) model 3/3 e gpu 4/4. Sentinela independente no DepthController falhou como esperado e voltou a passar ao restaurar.
