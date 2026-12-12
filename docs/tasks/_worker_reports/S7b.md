# Worker S7b — tool_calls na API + e2e smoke

Modelo worker: nvidia/moonshotai/kimi-k3.1-pro

**Status: PASS.** A API agora entrega `message.tool_calls` em non-stream e deltas OpenAI completos/indexados no fechamento de cada bloco em stream, sempre reutilizando o parser por IDs da S7a. O smoke real chamou `get_weather` corretamente; não foi necessário usar o fallback MTPLX.

## Arquivos criados/alterados

- `engine/crates/server/src/toolcalls.rs` (novo): integração com `parse_assistant_response_ids`, conversão para o formato OpenAI, serialização de `arguments` como string JSON, tratamento de `tool_choice:"none"` e buffer de streaming por IDs de controle.
- `engine/crates/server/src/lib.rs`: campo `tool_choice` no request, hooks de tokenização/decodificação no `ChatCodec`, parser no non-stream, deltas no SSE e `finish_reason="tool_calls"` quando há chamadas.
- `engine/crates/server/tests/toolcalls_mock.rs` (novo): 4 testes de API com motor/codec determinísticos; cobrem non-stream, stream com duas chamadas e índices 0/1, argumentos Unicode, ausência de markup cru, texto puro com tools e `tool_choice:"none"`.
- `engine/crates/server/tests/toolcalls_real.rs` (novo, `#[ignore]`): smoke real com uma tool `get_weather(city)`, pergunta explícita, greedy e thinking off; grava o artefato antes de assertar o resultado.
- `docs/tasks/TASK-002-artifacts/dumps/v2/compare_S7b.json` (novo): evidência comportamental do smoke real, explicitamente não sendo paridade numérica de tensores.
- `docs/benchmarks/ratchet.json`: métrica inicial `S7b.api.get_weather_smoke` (`max`, best `1`, eps `0`), conforme COMMON/E2.
- `docs/tasks/_worker_reports/S7b.md`: este relatório.

## Resultado funcional

- Non-stream: `content` textual fora dos blocos, `tool_calls[].function.arguments` como JSON string parseável e `finish_reason="tool_calls"`.
- Stream: o markup fica retido desde `<tool_call>`; somente no ID de `</tool_call>` o bloco é parseado e emitido como `delta.tool_calls[{index,id,type,function{name,arguments}}]`. Múltiplas chamadas mantêm índices crescentes; `[DONE]` e usage continuam válidos.
- `tool_choice:"none"` remove `tools` antes do encoder e desativa a interpretação de chamadas, mesmo quando o motor scripted produz markup de tool.
- Real: HTTP 200, **1** chamada, nome **`get_weather`**, argumentos **`{"city":"Paris"}`**, `finish_reason="tool_calls"`, content `null`, markup oculto, 216 prompt tokens + 26 completion tokens = 242; reasoning tokens = 0.

## Gates

### 1. Mock oficial

```bash
cd engine && cargo test --release -p server --test toolcalls_mock
```

Saída final:

```text
running 4 tests
test tools_with_plain_text_keep_content_and_original_finish_reason ... ok
test tool_choice_none_removes_tools_before_encoding_and_never_emits_calls ... ok
test non_stream_uses_s7a_parser_and_openai_tool_call_shape ... ok
test stream_emits_complete_indexed_calls_only_at_block_close ... ok

test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s
```

### 2. Real oficial, sob lock exclusivo

```bash
cd engine && lockf -k /tmp/llmh-pack.lock cargo test --release -p server --test toolcalls_real -- --ignored --nocapture
```

Exit 0. Saída relevante final (JSON de request omitido aqui apenas por concisão; está completo no artefato):

```text
{"test":"S7b.toolcalls_real","kind":"behavioral_tool_call_smoke_not_tensor_parity","thinking":"off","http_status":200,"response":{"choices":[{"message":{"role":"assistant","content":null,"tool_calls":[{"id":"call_chatcmpl-1_0","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":216,"completion_tokens":26,"total_tokens":242,"completion_tokens_details":{"reasoning_tokens":0}}},"smoke":{"tool_call_count":1,"name":"get_weather","arguments":{"city":"Paris"},"arguments_parseable":true,"finish_reason":"tool_calls","raw_tool_markup_hidden":true,"matched":1},"pass":true}
test real_weather_tool_call_smoke ... ok

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 71.07s
```

O modelo chamou a tool diretamente; portanto a exceção que exigiria comparar uma não-chamada com o MTPLX não se aplica. O smoke real é non-stream, como permite o aceite singular; o caminho SSE é exercitado no gate mock, inclusive com duas chamadas.

### 3. Workspace comum, sem `--ignored` na invocação

```bash
cd engine && cargo test --workspace
```

Exit 0. **108 passed, 0 failed, 31 ignored** (somente testes de pack/goldens executados por gates próprios). Inclui os 4 novos mocks e todos os testes anteriores de API/thinking. Cauda:

```text
   Doc-tests tokenizer
running 0 tests
test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
```

### 4. Regressão release do server

```bash
cd engine && cargo test --release -p server
```

Exit 0: 3 testes de lib, 7 `api_mock`, 9 `thinking_mock`, 4 `toolcalls_mock`, zero falhas; `api_real` e `toolcalls_real` permanecem ignorados nesta invocação. O gate real desta fatia passou acima; `api_real` já havia passado na S6d.

### 5. Ratchet E2

```bash
python3 docs/tasks/_runner/ratchet.py check
```

Saída relevante final:

```text
S6d.api.greedy_matched_tokens            best=16             now=16             ok
S6d.server.startup_seconds               best=0.0494354      now=0.0494354      ok
S7b.api.get_weather_smoke                best=1              now=1              ok
S4c.max_rel_l2                           best=0.0170742      now=0.0170742      ok
RATCHET OK
```

Nenhum `REGRESSION`; `ratchet.py update` não foi executado.

### 6. Qualidade

```bash
cd engine
cargo fmt -p server -- --check
cargo clippy --release -p server --all-targets --no-deps -- -D warnings
```

Ambos passaram após um ajuste pontual de lint no teste mock (`cmp_owned`). Restam somente warnings preexistentes em `model` e `tokenizer`, fora do escopo.

## Desvios e observações

- Não existe linha S7b na tabela da seção 3 do plano (a tabela vai de S6c para S7a); a integração reutiliza exatamente a linha/contrato S7a e os relatórios aprovados de S7a e S6d.
- Não houve `docs/tasks/_judge_reports/S7b.md` preexistente, portanto esta não foi uma rodada de correção.
- `docs/tasks/_runner/status.txt` já estava modificado pelo runner e não foi editado por este worker. Não houve commit/reset/checkout/stash/clean, nem escrita em `/Users/shibuka/Projetos/mtplx`.
