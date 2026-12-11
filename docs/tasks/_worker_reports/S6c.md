# Worker report — S6c Thinking on/off, reasoning_content e budget

**Status: PASS**  
**Modelo worker: nvidia/moonshotai/kimi-k3.1-pro**

## Implementação

- Política de thinking conforme SPEC-001: `reasoning_effort` (topo, depois `chat_template_kwargs`) > `thinking` > `enable_thinking` > `chat_template_kwargs.enable_thinking` > default enabled/high do encoder.
- Aliases off (`minimal`, `none`, `off`, `disable`, `disabled` e vazio), `medium → low`, effort inválido → HTTP 400. O nível de effort é lido somente do topo.
- Teto com precedência `thinking_budget` > `thinking_token_budget` > `reasoning.max_tokens` > `chat_template_kwargs.thinking_budget`; apenas inteiros positivos contam. Thinking off desativa o teto.
- Encoder recebe controles já resolvidos, sem conflitos espúrios entre campos de precedências diferentes. Os goldens off foram reusados com o tokenizer real.
- Separação por ids `<think>=248068` e `</think>=248069`: marcadores não vazam no texto; non-stream e SSE emitem `reasoning_content` separado e `usage.completion_tokens_details.reasoning_tokens`.
- `ThinkingEngine` aplica boost finito de 10.000 somente ao logit de `</think>` depois de N tokens de raciocínio commitados. O id forçado é o próximo token e é realimentado no motor. Abaixo do cap, prefill/decode permanecem inalterados.
- Um registry request→prefill associa a política ao decorator sem editar `engine_thread.rs`, que não pertence à lista de arquivos desta fatia. Requests rejeitados cancelam seu registro.
- `min_thinking_tokens` não foi implementado.

## Arquivos criados/alterados

- `engine/crates/server/src/thinking.rs` (novo)
- `engine/crates/server/src/lib.rs`
- `engine/crates/server/tests/thinking_mock.rs` (novo)
- `docs/tasks/_worker_reports/S6c.md`

Nenhum arquivo de outra fatia foi alterado. Não houve `compare_S6c.json`: esta é uma fatia de comportamento/API com goldens de ids, não uma fatia de paridade numérica de tensores.

## Cobertura e números medidos

- **14 combinações** de precedência on/off (mínimo exigido: 8).
- Três comparações exatas de ids contra os dois goldens off, incluindo `reasoning_effort=off` sobre `enable_thinking=true`; todos terminam em `[248068, 248069]`.
- Non-stream: `reasoning_content="rs"`, `content="ab"`, 2 reasoning tokens em 5 completion tokens.
- SSE: deltas de raciocínio e conteúdo separados, 1 reasoning token em 3 completion tokens, usage e `[DONE]` final.
- Budget N=3 com motor que nunca fecha naturalmente: saída exata `[21,21,21,248069,21,21]`; os três primeiros são raciocínio, o close ocorre na posição seguinte ao cap e os ids realimentados incluem `248069`.
- Abaixo do cap: duas execuções de 5 tokens produziram ids idênticos.
- Thinking off: 0 reasoning tokens e ausência de `message.reasoning_content`.
- Compatibilidade S6b: os 7 testes anteriores continuam verdes. Envelopes legados sem controles e sem raciocínio permanecem inalterados; o detalhe de usage é incluído quando há controles explícitos ou raciocínio observado, incluindo zero no off explícito.

## Gates e verificações

Diretório: `/Users/shibuka/Projetos/llm-homelab/engine`. O prefixo `lockf` é exigido pelo COMMON porque o teste de golden carrega o tokenizer do pack.

### 1. Gate da fatia

```bash
lockf -k /tmp/llmh-pack.lock cargo test --release -p server --test thinking_mock
```

```text
running 9 tests
test budget_precedence_skips_non_positive_and_non_integer_values ... ok
test precedence_covers_fourteen_request_combinations ... ok
test invalid_reasoning_effort_is_an_http_400 ... ok
test thinking_off_has_zero_reasoning_tokens ... ok
test sse_has_separate_reasoning_deltas_and_detailed_usage ... ok
test non_stream_routes_by_ids_and_counts_reasoning_tokens ... ok
test budget_forces_close_after_exact_cap_and_feeds_it_back ... ok
test below_budget_decode_is_bit_exact ... ok
test qwen4_encoder_reuses_the_off_golden_prompts ... ok

test result: ok. 9 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.05s
```

### 2. Regressão completa do server

```bash
lockf -k /tmp/llmh-pack.lock cargo test --release -p server
```

```text
server lib:       3 passed; 0 failed
api_mock:         7 passed; 0 failed
thinking_mock:    9 passed; 0 failed
Doc-tests server: 0 failed
```

### 3. Workspace exigido, sem `--ignored` na invocação

```bash
lockf -k /tmp/llmh-pack.lock cargo test --workspace
```

Todos os alvos terminaram com 0 falhas. Resumo:

```text
backend:          1 passed; 0 failed
harness-io:      11 passed; 0 failed
loader:           1 passed; 0 failed; 2 ignored
model lib:       41 passed; 0 failed; 5 ignored
s0_foundation:    5 passed; 0 failed; 1 ignored
sampler:         16 passed; 0 failed
server lib:       3 passed; 0 failed
api_mock:         7 passed; 0 failed
thinking_mock:    9 passed; 0 failed
tokenizer lib:    1 passed; 0 failed
demais suítes:    0 failed
Doc-tests:        0 failed
```

Últimas linhas:

```text
Doc-tests tokenizer
running 0 tests
test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
```

### 4. Workspace em release e qualidade

```bash
lockf -k /tmp/llmh-pack.lock cargo test --workspace --release
cargo fmt -p server -- --check
cargo clippy --release -p server --all-targets --no-deps -- -D warnings
```

Workspace release verde com os mesmos totais e 0 falhas; `thinking_mock`: 9 passed em 0,05 s; `sampler`: 16 passed. Formatação e clippy do `server` passaram. Permanecem apenas warnings preexistentes em `model`, `tokenizer`, `loader` e `backend`, fora desta fatia.

## Observações

- O default sem cap foi mantido: não existe flag de servidor `--agent-thinking-budget auto` nesta implementação; caps explícitos do cliente funcionam com ou sem tools.
- Não houve relatório prévio `docs/tasks/_judge_reports/S6c.md`; esta não foi uma rodada de correção.
