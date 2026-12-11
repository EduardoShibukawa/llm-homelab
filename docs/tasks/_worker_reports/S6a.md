# Worker S6a — Sampler completo

Modelo worker: nvidia/moonshotai/kimi-k3.1-pro

## Resultado

**PASS.** O gate da fatia e `cargo test --workspace` (sem `--ignored`) terminaram verdes.

## Arquivos alterados/criados

- `engine/crates/model/src/sampler.rs` — reescrito com:
  - defaults da SPEC-001 (`temperature=1`, `top_p=0.95`, `top_k=20`, `min_p=0`, penalties neutras e `seed=None`);
  - repetição sobre prompt+completion, presence/frequency sobre completion, temperatura/argmax, top-k determinístico, top-p e min-p, nessa ordem;
  - RNG SplitMix64 documentado, estado de RNG por request e seed efetiva inspecionável;
  - `Sampler` stateful, `shaped_distribution`, `try_sample` e `try_sample_with_history` falíveis;
  - `SamplerError` para logits vazios, NaN/Inf, configuração inválida e falha numérica.
- `engine/crates/model/tests/sampler.rs` — criado com 16 testes: vetores manuais de cada controle, ordem dos filtros, empate por menor índice, 100 draws reproduzíveis, χ² com 100.000 amostras, histórico stateful e erros tipados.
- `docs/tasks/_worker_reports/S6a.md` — este relatório.

Nenhum outro arquivo foi editado. Não houve acesso ao pack nem carga de MLX, portanto o lock de pack não era necessário.

## Gate S6a

Comando:

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
cargo test --release -p model --test sampler
```

Saída final relevante:

```text
running 16 tests
test defaults_match_spec_001 ... ok
test invalid_inputs_and_configs_return_typed_errors ... ok
test min_p_is_relative_to_the_shaped_maximum ... ok
test legacy_sample_signature_remains_available ... ok
test non_finite_logits_return_typed_errors ... ok
test penalties_precede_temperature_and_greedy_argmax ... ok
test presence_and_frequency_penalties_use_completion_counts ... ok
test repetition_penalty_uses_prompt_and_completion_once_per_token ... ok
test splitmix64_matches_reference_vectors ... ok
test stateful_history_and_caller_owned_rng_are_equivalent ... ok
test top_k_then_top_p_uses_top_k_ranked_mass ... ok
test top_p_includes_the_token_crossing_the_nucleus ... ok
test top_k_filters_and_breaks_ties_by_lower_index ... ok
test top_k_one_is_argmax_for_every_draw ... ok
test same_seed_reproduces_one_hundred_draws ... ok
test unfiltered_sampling_matches_softmax_chi_square ... ok

test result: ok. 16 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 6.86s
```

## Medição estatística

Comando complementar para expor a métrica:

```bash
cargo test --release -p model --test sampler unfiltered_sampling_matches_softmax_chi_square -- --nocapture
```

Saída:

```text
chi_square=4.708636, df=7, critical_p_0_01=18.475, draws=100000, observed=[1448, 3106, 4631, 6313, 10550, 14058, 25506, 34388]
test unfiltered_sampling_matches_softmax_chi_square ... ok
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 15 filtered out; finished in 6.82s
```

Assim, χ² = **4,708636 < 18,475**, atendendo **p > 0,01** com 7 graus de liberdade.

## Workspace

Comando:

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
cargo test --workspace
```

Resultados relevantes (todos sem `--ignored` na invocação):

```text
model lib:       test result: ok. 24 passed; 0 failed; 5 ignored
s0_foundation:   test result: ok. 5 passed; 0 failed; 1 ignored
sampler:         test result: ok. 16 passed; 0 failed; 0 ignored; finished in 78.38s
server:          test result: ok. 2 passed; 0 failed; 0 ignored
Doc-tests model: test result: ok. 0 passed; 0 failed; 0 ignored
Doc-tests server:test result: ok. 0 passed; 0 failed; 0 ignored
```

Os demais crates e doc-tests também passaram. As warnings exibidas pertencem a arquivos de outras fatias (`real_forward.rs`, `loader`, `backend`, `tokenizer`, `server`) e não foram alteradas.

## Compatibilidade e observações

- `generate.rs` não foi tocado e seu teste antigo `generate::tests::generates_until_eos` passou no workspace.
- Para manter compilável a chamada antiga `sample(&logits, &config) -> usize`, ela permanece como adaptador legado. A API nova e recomendada é falível (`Sampler::sample`, `try_sample` ou `try_sample_with_history`), pela qual NaN/Inf produzem `SamplerError::NonFiniteLogit`. O adaptador legado documenta seed 0 para `seed=None` e retorno 0 em erro, pois sua assinatura não permite propagar falhas.
- Presence/frequency contam apenas completion, conforme `sampling.py`; repetition considera prompt+completion. `top_p=0` desabilita nucleus, também conforme a referência.
- Não houve relatório prévio `docs/tasks/_judge_reports/S6a.md`; portanto esta não foi uma rodada de correção.
