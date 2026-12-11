# Worker report — S6b Server: thread do motor, SSE, non-stream e stop

**Status: PASS**  
**Modelo worker: nvidia/moonshotai/kimi-k3.1-pro**

## Implementação

- Thread dedicada e exclusiva para `Box<dyn LmEngine>`; prefill e decode com o sampler da S6a, sem `spawn_blocking` por token.
- Admissão single-flight documentada no código: uma requisição por vez, sem fila de espera; concorrência retorna HTTP `429`. Canal limitado fornece backpressure e cancelamento por desconexão.
- `Qwen4ChatEncoder` adapta `tokenizer::chat::encode_messages` + `Tokenizer` para ids e bytes de detokenização.
- Respostas non-stream e SSE com role/content deltas, `finish_reason`, usage, usage opcional em stream via `stream_options.include_usage` e `data: [DONE]` final.
- Stop por `<|im_end|>`/EOS: ids padrão `248046` e `248044`; o binário também lê todos os ids de `generation_config.json`. O stop terminal conta em `completion_tokens`, mas não é detokenizado nem alimentado de volta no motor, como no MTPLX.
- `max_tokens` esgotado produz `finish_reason="length"`; prompt + `max_tokens` acima do limite de 2048 (ou limite menor do motor) produz HTTP `400` antes do prefill.
- Detokenização incremental que retém sufixos UTF-8 incompletos, emite somente prefixos válidos e erro em UTF-8 inválido/truncado.
- `/health` retorna `{ok:true,model}` e `/v1/models` usa o model id configurado.
- `serve` usa o encoder real e `MockEngine`; o motor real permanece fora do escopo, para a S6d.

## Arquivos criados/alterados

- `engine/crates/server/Cargo.toml`
- `engine/crates/server/src/lib.rs`
- `engine/crates/server/src/engine_thread.rs` (novo)
- `engine/crates/server/src/detok.rs` (novo)
- `engine/crates/server/src/bin/serve.rs` (novo)
- `engine/crates/server/tests/api_mock.rs` (novo)
- `docs/tasks/_worker_reports/S6b.md`

Nenhum arquivo de outra fatia foi alterado. Não houve artefato `compare_S6b.json`, pois esta fatia não é de paridade.

## Cobertura medida

Os testes executam o `MockEngine` e o sampler reais e cobrem:

- non-stream com `length`, conteúdo e usage `3 prompt + 3 completion = 6`;
- EOS antes do limite, sem texto do stop e usage `3 prompt + 1 completion = 4`;
- SSE com `Aé!`, incluindo `é` dividido entre dois tokens, sem caractere de substituição, usage `3 + 4 = 7`, `length` e `[DONE]` único/final;
- HTTP `400` para `2046 + 3 > 2048`;
- HTTP `429` comprovado com um motor bloqueado no prefill enquanto uma segunda requisição chega;
- `/health`, `/v1/models`, ids EOS padrão e testes unitários de prefixos UTF-8 válidos/inválidos/truncados.

## Gates e verificações

Diretório: `/Users/shibuka/Projetos/llm-homelab/engine`.

### 1. `cargo test --release -p server`

```text
running 3 tests
test detok::tests::emits_valid_prefix_before_incomplete_suffix ... ok
test detok::tests::rejects_invalid_or_truncated_utf8 ... ok
test detok::tests::waits_for_split_multibyte_characters ... ok
test result: ok. 3 passed; 0 failed; 0 ignored

running 7 tests
test default_stop_set_is_a_set_of_both_generation_config_eos_ids ... ok
test eos_stops_before_length_is_not_detokenized_and_counts_in_usage ... ok
test health_and_models_report_the_configured_model ... ok
test non_stream_reaches_length_and_reports_exact_usage ... ok
test prompt_plus_max_tokens_over_2048_is_a_400 ... ok
test second_request_is_429_while_the_engine_is_occupied ... ok
test stream_preserves_split_utf8_usage_finish_and_done_sentinel ... ok
test result: ok. 7 passed; 0 failed; 0 ignored

Doc-tests server: test result: ok. 0 passed; 0 failed
```

### 2. `cargo test --workspace --release`

Execução final verde, sem `--ignored`:

```text
model (lib):       test result: ok. 38 passed; 0 failed; 5 ignored
sampler:           test result: ok. 16 passed; 0 failed; 0 ignored
s0_foundation:     test result: ok. 5 passed; 0 failed; 1 ignored
server (lib):      test result: ok. 3 passed; 0 failed; 0 ignored
api_mock:          test result: ok. 7 passed; 0 failed; 0 ignored
tokenizer (lib):   test result: ok. 1 passed; 0 failed; 0 ignored
backend/harness-io/loader e demais testes: 0 failed
Doc-tests backend/harness_io/loader/model/server/tokenizer: 0 failed
```

Trecho final:

```text
Doc-tests tokenizer
running 0 tests
test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
```

### 3. Qualidade adicional

```text
cargo fmt -p server -- --check
cargo clippy --release -p server --all-targets --no-deps -- -D warnings
    Checking server v0.1.0
    Finished `release` profile [optimized] target(s)
```

## Desvios e observações

- O plano não possui linha S6b na tabela da seção 3 (passa de S6a para S6c); foi seguida integralmente a seção S6b, sem editar o plano.
- Quando `max_tokens` é omitido, o servidor usa o default operacional explícito de 256 tokens; a especificação não define esse default.
- As primeiras execuções do workspace encontraram falha transitória em `model/src/gdn.rs:420`, fora desta fatia. Foram feitas cinco repetições com esperas de 2 minutos, conforme COMMON, sem editar o arquivo. Na última, após atualização pelo worker responsável, o teste e todo o workspace passaram.
- Permanecem warnings de outros crates (`model`, `tokenizer`, `loader`, `backend`); o crate `server` passa clippy com `-D warnings`.
