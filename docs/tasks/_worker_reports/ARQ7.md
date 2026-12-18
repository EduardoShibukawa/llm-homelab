# ARQ7 — Testes de propriedade (sampler e aceite especulativo)

## Resumo

Foram adicionadas **7 propriedades `proptest`**, todas com `#[test]` dentro de `proptest!`, execução em CPU e sem alteração da lógica de produção:

- 3 no `model` (caminho greedy rápido, regra de empate e rejeição de logits não finitos);
- 3 nas funções puras de `spec/math.rs` (aceite, residual e marginal);
- 1 no `DepthController` (faixa de `k` e continuidade das sondagens).

A configuração usa `RngAlgorithm::ChaCha`, seed fixa por crate, `RngSeed::Fixed` e `FileFailurePersistence::SourceParallel("proptest-regressions")`. `contextualize_config` é aplicado à configuração para que `PROPTEST_CASES` possa controlar a rodada, sem perder a seed fixa nem a persistência no regime normal.

## Arquivos alterados

### Dependências

- `engine/crates/model/Cargo.toml`: `proptest = "1.12"` em `[dev-dependencies]`;
- `engine/crates/gpu/Cargo.toml`: `proptest = "1.12"` em `[dev-dependencies]`;
- `engine/Cargo.lock`: resolução de `proptest 1.12.0` e transitive dependencies.

### Testes e wiring de módulos `#[cfg(test)]`

- `engine/crates/model/src/sampler.rs`;
- `engine/crates/model/src/sampler/arq7_greedy.rs`;
- `engine/crates/model/src/sampler/arq7_tie.rs`;
- `engine/crates/model/src/sampler/arq7_nonfinite.rs`;
- `engine/crates/gpu/src/spec/math.rs`;
- `engine/crates/gpu/src/spec/math/arq7_acceptance.rs`;
- `engine/crates/gpu/src/spec/math/arq7_residual.rs`;
- `engine/crates/gpu/src/spec/math/arq7_marginal.rs`;
- `engine/crates/gpu/src/spec/depth.rs`;
- `engine/crates/gpu/src/spec/depth/arq7_controller.rs`.

### Casos regressivos versionados

- `engine/crates/model/proptest-regressions/sampler/arq7_greedy.txt`;
- `engine/crates/model/proptest-regressions/sampler/arq7_tie.txt`;
- `engine/crates/model/proptest-regressions/sampler/arq7_nonfinite.txt`;
- `engine/crates/gpu/proptest-regressions/spec/math/arq7_acceptance.txt`;
- `engine/crates/gpu/proptest-regressions/spec/math/arq7_residual.txt`;
- `engine/crates/gpu/proptest-regressions/spec/math/arq7_marginal.txt`;
- `engine/crates/gpu/proptest-regressions/spec/depth/arq7_controller.txt`.

Cada arquivo contém um seed `cc` persistido, que é replayado antes dos casos novos.

## Propriedades

### Sampler

`arq7_greedy.rs` gera logits `f32` finitos em faixa arbitrária, força um empate exato entre os tokens 0 e 1 e varia repetition/presence/frequency penalties com históricos. A configuração usa explicitamente `temperature = 0.0`. A propriedade compara o caminho rápido com:

1. a distribuição de referência (`shaped_distribution`) + token one-hot;
2. um cálculo independente do primeiro máximo dos logits ajustados.

A regra descoberta no código e testada é: **empate após adjustment seleciona o menor índice**. O histórico exclui os tokens empatados, garantindo que a igualdade sobreviva às penalidades.

`arq7_tie.rs` força o empate como máximo global e verifica que tanto o caminho rápido quanto a referência selecionam o índice 0.

`arq7_nonfinite.rs` gera `NaN`, `+inf` e `-inf`. O código atual não os aceita: ambos os caminhos retornam `SamplerError::NonFiniteLogit` no mesmo índice, e o teste compara a renderização do erro porque `NaN != NaN`.

### Aceite especulativo

As estratégias de `spec/math.rs` geram pares de pesos positivos (`1e-9..1e9`) e os normalizam explicitamente; não usam `Vec<f64>` arbitrária como distribuição.

- `acceptance_probability`: resultado finito em `[0, 1]`, igual a `min(p / q, 1)`;
- `residual_distribution`: comprimento correto, componentes finitos e não negativos, soma normalizada com erro `< 1e-12`;
- `speculative_output_marginal`: marginal finito, não negativo e normalizado; cada componente coincide com o alvo dentro de `< 1e-12`, a mesma tolerância do teste existente `speculative_marginal_recovers_target_exactly`.

### DepthController

A propriedade varia `max_k` em `1..=MAX_MTP_DEPTH` e executa 192 passos sob sequências arbitrárias de aceite. Em cada passo verifica `1 <= k <= max_k`. Também exige que toda profundidade seja medida e que nenhuma profundidade fique `PROBE_EVERY * max_k` passos consecutivos sem ser selecionada, cobrindo o warm-up e as sondagens periódicas. O seed regressivo versionado deste caso usa `max_k = 3`, cobrindo a profundidade máxima na persistência.

## Prova de que cada propriedade executa

Para cada uma das 7 propriedades foi inserida temporariamente uma asserção `prop_assert!(false, "ARQ7 temporary execution sentinel")`, o teste alvo foi executado em release e a asserção foi removida em seguida. Todas as execuções falharam como esperado e gravaram o seed regressivo:

```text
model-greedy:    Test failed: ARQ7 temporary execution sentinel ... 0 passed; 1 failed
model-tie:       Test failed: ARQ7 temporary execution sentinel ... 0 passed; 1 failed
model-nonfinite: Test failed: ARQ7 temporary execution sentinel ... 0 passed; 1 failed
gpu-acceptance:  Test failed: ARQ7 temporary execution sentinel ... 0 passed; 1 failed
gpu-residual:    Test failed: ARQ7 temporary execution sentinel ... 0 passed; 1 failed
gpu-marginal:    Test failed: ARQ7 temporary execution sentinel ... 0 passed; 1 failed
gpu-depth:       Test failed: ARQ7 temporary execution sentinel ... 0 passed; 1 failed
```

As saídas completas ficaram em `/tmp/arq7-sentinel-*.log`. O repositório final não contém a asserção sentinel.

## Gates executados

Nenhum teste com GPU/Metal e nenhum teste `#[ignore]` foi executado.

### CPU model

```text
$ cd engine && cargo test --release -p model
running 72 tests
...
test result: ok. 67 passed; 0 failed; 5 ignored; ...
...
running 16 tests (tests/sampler.rs)
test result: ok. 16 passed; 0 failed; 0 ignored; ...
...
real 9.43s
```

Resultado: **PASS**, 0 falhas.

### Unitários puros de GPU (`spec::`)

```text
$ cd engine && cargo test --release -p gpu --lib 'spec::' -- --test-threads=1
running 11 tests
...
test result: ok. 11 passed; 0 failed; 0 ignored; 0 measured; 95 filtered out; finished in 0.01s
real 0.08s
```

Resultado: **PASS**, 0 falhas. O filtro `spec::` exclui o teste que abre `MetalContext` e não executa gates de pack/Metal.

### Rodada 10×

O padrão do `proptest` é 256 casos por propriedade; a rodada pediu 10×, portanto `PROPTEST_CASES=2560`.

```text
$ cd engine && PROPTEST_CASES=2560 cargo test --release -p model arq7 -- --test-threads=1
running 3 tests
...
test result: ok. 3 passed; 0 failed; ...
finished in 0.03s
real 0.16s

$ cd engine && PROPTEST_CASES=2560 cargo test --release -p gpu --lib arq7 -- --test-threads=1
running 4 tests
...
test result: ok. 4 passed; 0 failed; ...
finished in 0.04s
real 0.10s
```

Contagem da rodada:

- 7 propriedades × 2.560 casos novos = **17.920 casos gerados**;
- 7 seeds regressivos versionados = **7 replays**;
- total executado = **17.927 casos**.

Tempo: **0,26 s de wall clock somando os dois comandos** (`0,16 s` model + `0,10 s` GPU); o tempo reportado pelo harness para as propriedades foi `0,03 s` + `0,04 s` = **0,07 s**.

## Desvios e pendências

- O G-build foi executado no recorte explícito do adendo: crate `model` completo em release e unitários puros `gpu::spec` em release/serial. O `cargo test --workspace --release` integral não foi executado para não abrir Metal nem rodar gates de pack, conforme a restrição da rodada.
- Os avisos preexistentes de `unused_parens`, `unused_variables` e `unused_mut` permaneceram; não são relacionados a ARQ7.
- Não houve mudança de algoritmo, threshold ou resultado numérico de produção.
