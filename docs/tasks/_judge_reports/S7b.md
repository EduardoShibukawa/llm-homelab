# Relatório do Juiz — Fatia S7b (tool_calls na API + e2e smoke)

Modelo juiz: nvidia/minimaxai/minimax-m3.1-flash

- **Raiz:** `/Users/shibuka/Projetos/llm-homelab`
- **Data:** 2026-12-12
- **Avaliada:** fatia S7b do plano J1
- **Fontes lidas:** `docs/tasks/_judge_specs/COMMON.md`, `docs/tasks/_worker_specs/{COMMON,S7b}.md`, o plano J1 (convenções comuns, seção S7b e tabela da seção 3), as Emendas E1/E2, o relatório do worker e todo o código/artefato alterado pela fatia.

## 1. Estado do repositório e escopo

Antes dos gates, reproduzi a inspeção com `git diff pre-S7b` e `git status --short`:

```text
--- diff name-status pre-S7b ---
M       docs/benchmarks/ratchet.json
M       docs/tasks/_runner/status.txt
M       engine/crates/server/src/lib.rs

--- arquivos novos (untracked) ---
docs/tasks/TASK-002-artifacts/dumps/v2/compare_S7b.json
docs/tasks/_worker_reports/S7b.md
engine/crates/server/src/toolcalls.rs
engine/crates/server/tests/toolcalls_mock.rs
engine/crates/server/tests/toolcalls_real.rs
```

Atribuição do diff:

- `engine/crates/server/src/{toolcalls.rs,lib.rs}` e `engine/crates/server/tests/{toolcalls_mock.rs,toolcalls_real.rs}` estão na lista editável da S7b.
- `docs/benchmarks/ratchet.json` é uma alteração expressly exigida pelo COMMON item 12 e pela Emenda E2.
- `docs/tasks/TASK-002-artifacts/dumps/v2/compare_S7b.json` é o artefato expressly exigido pelo COMMON item 8 e pela spec da S7b.
- `docs/tasks/_worker_reports/S7b.md` é o relatório do worker exigido pelo COMMON.
- `docs/tasks/_runner/status.txt` contém apenas as duas linhas de log do runner (`S7b worker#1` e `S7b judge#1`); não é edição de implementação do worker.

Não identifiquei alteração de outra fatia. `git diff --check pre-S7b` também passou sem whitespace inválido.

Pré-verificação de recursos:

```text
$ ollama ps
NAME    ID    SIZE    PROCESSOR    CONTEXT    RUNNER    UNTIL

$ pgrep -fl 'ollama|llama-server|mtplx serve'
88800 /Applications/Ollama.app/Contents/Resources/ollama serve
```

O daemon do Ollama já estava ocioso e `ollama ps` não mostrou modelo carregado. Eu não iniciei Ollama, llama-server nem `local.mtplx.qwen4`; o smoke real abaixo carregou somente o pack MTPLX, sob `lockf`.

## 2. Comandos rodados pelo juiz e saídas

### 2.1 Gate oficial 1 — mock da API em release

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
cargo test --release -p server --test toolcalls_mock
```

Saída relevante:

```text
running 4 tests
test tools_with_plain_text_keep_content_and_original_finish_reason ... ok
test tool_choice_none_removes_tools_before_encoding_and_never_emits_calls ... ok
test non_stream_uses_s7a_parser_and_openai_tool_call_shape ... ok
test stream_emits_complete_indexed_calls_only_at_block_close ... ok

test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
GATE1_EXIT=0
```

### 2.2 Gate oficial 2 — smoke real no pack, em release e sob lock exclusivo

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
lockf -k /tmp/llmh-pack.lock cargo test --release -p server --test toolcalls_real -- --ignored --nocapture
```

Saída relevante medida pelo juiz:

```text
running 1 test
test real_weather_tool_call_smoke has been running for over 60 seconds
{"test":"S7b.toolcalls_real","kind":"behavioral_tool_call_smoke_not_tensor_parity","thinking":"off","sampling":{"temperature":0.0,"top_k":1,"seed":7},"http_status":200,"response":{"choices":[{"message":{"role":"assistant","content":null,"tool_calls":[{"id":"call_chatcmpl-1_0","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":216,"completion_tokens":26,"total_tokens":242,"completion_tokens_details":{"reasoning_tokens":0}}},"smoke":{"tool_call_count":1,"name":"get_weather","arguments":{"city":"Paris"},"arguments_parseable":true,"finish_reason":"tool_calls","raw_tool_markup_hidden":true,"matched":1},"pass":true}
test real_weather_tool_call_smoke ... ok

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 65.73s
GATE2_EXIT=0
```

O modelo chamou a ferramenta, portanto a exceção que exigiria comparar uma não-chamada com o MTPLX **não se aplica**. O fallback MTPLX não precisou ser executado.

O gate real regenerou `docs/tasks/TASK-002-artifacts/dumps/v2/compare_S7b.json`; a medição independente do arquivo regenerado foi:

```text
pass=True
http_status=200
tool_call_count=1
name=get_weather
arguments={"city":"Paris"}
arguments_parseable=True
finish_reason=tool_calls
raw_tool_markup_hidden=True
content=None
prompt_tokens=216
completion_tokens=26
total_tokens=242
reasoning_tokens=0
```

### 2.3 Suíte obrigatória do workspace

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
cargo test --workspace
```

Resumo colhido da execução do juiz:

```text
backend:              1 passed; 0 failed; 0 ignored
harness-io:          11 passed; 0 failed; 0 ignored
loader:               1 passed; 0 failed; 2 ignored
model (lib e testes): 55 passed; 0 failed; 24 ignored
sampler:             16 passed; 0 failed; 0 ignored
server (lib):         3 passed; 0 failed; 0 ignored
api_mock:             7 passed; 0 failed; 0 ignored
api_real:             0 passed; 0 failed; 1 ignored
thinking_mock:        9 passed; 0 failed; 0 ignored
toolcalls_mock:       4 passed; 0 failed; 0 ignored
toolcalls_real:       0 passed; 0 failed; 1 ignored
tokenizer:            1 passed; 0 failed; 3 ignored
doc-tests:            0 passed; 0 failed; 0 ignored

Total: 108 passed; 0 failed; 31 ignored
GATE3_EXIT=0
```

Os 31 ignorados são os testes de pack/goldens já ignorados por natureza; o smoke real exigido pela fatia foi executado explicitamente na seção 2.2 e passou.

### 2.4 Ratchet obrigatório (Emenda E2)

```bash
cd /Users/shibuka/Projetos/llm-homelab
python3 docs/tasks/_runner/ratchet.py check
```

Saída:

```text
S6d.api.greedy_matched_tokens            best=16             now=16             ok
S6d.server.startup_seconds               best=0.0494354      now=0.0494354      ok
S7b.api.get_weather_smoke                best=1              now=1              ok
S1.max_rel_l2                            best=0.005          now=0.005          ok
S3a.max_rel_l2                           best=0              now=0              ok
S3b.max_rel_l2                           best=0.0882078      now=0.0882078      ok
S3c.max_rel_l2                           best=0.00627207     now=0.00627207     ok
S3d.max_rel_l2                           best=0.00805814     now=0.00805814     ok
S4a.max_rel_l2                           best=0.00660035     now=0.00660035     ok
S4b.max_rel_l2                           best=0.00973604     now=0.00973604     ok
S4c.max_rel_l2                           best=0.0170742      now=0.0170742      ok
RATCHET OK
GATE4_EXIT=0
```

Nenhuma métrica rastreada regrediu. A nova métrica `S7b.api.get_weather_smoke` foi registrada com `direction=max`, `best=1.0`, `eps=0.0` e mediu `now=1`.

### 2.5 Checagens de qualidade adicionais

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
cargo fmt -p server -- --check
cargo clippy --release -p server --all-targets --no-deps -- -D warnings
```

`cargo fmt --check` passou. O clippy não encontrou diagnóstico no crate `server` nem em seus alvos; os avisos exibidos pertencem aos crates `model` e `tokenizer`, fora do escopo desta fatia e preexistentes.

## 3. Critérios de aceite, um a um

| # | Critério autoritativo | Resultado | Evidência medida/verificada |
|---:|---|---|---|
| 1 | Gate mock: `cargo test --release -p server --test toolcalls_mock` | **OK** | Exit 0; 4/4 testes passaram, 0 falhou (seção 2.1). |
| 2 | Gate real: `lockf -k /tmp/llmh-pack.lock cargo test --release -p server --test toolcalls_real -- --ignored --nocapture` | **OK** | Exit 0; 1/1 passou em 65,73 s; motor e tokenizer reais (seção 2.2). |
| 3 | `cd engine && cargo test --workspace` verde | **OK** | Exit 0; 108 passed, 0 failed, 31 ignored (seção 2.3). |
| 4 | `python3 docs/tasks/_runner/ratchet.py check` sem REGRESSION | **OK** | `RATCHET OK`; `S7b.api.get_weather_smoke now=1, best=1` (seção 2.4). |
| 5 | `tools`/`tool_choice` disponíveis no caminho do encoder; `tool_choice:"none"` impede chamadas | **OK para o escopo da S7b** | `ChatCompletionRequest` recebeu `tool_choice`; `ChatCodec::encode_chat` recebe o request inteiro; `tools` é repassado a `encode_messages`. Em `none`, `prepare_tool_request` remove `tools` antes da codificação e desativa o parser. O mock verifica no request recebido pelo codec `tools == None` e `tool_choice == Some("none")`, e confirma que não há `message.tool_calls`. |
| 6 | Non-stream: o parser S7a gera `message.tool_calls` | **OK** | `toolcalls.rs:35-37` chama `parse_assistant_response_ids`; `lib.rs:459-485` incorpora as calls em `choices[0].message.tool_calls`. O mock confere array, nome, argumentos JSON parseáveis, ID e conteúdo fora do markup. |
| 7 | Stream: emitir `tool_calls[{index,id,function{name,arguments}}]` na finalização de `</tool_call>` | **OK** | `StreamingToolCalls` mantém IDs pendentes desde o token de abertura e só produz o delta ao encontrar o ID de fechamento (`toolcalls.rs:147-172`). O mock verificou duas chamadas, índices 0 e 1, IDs distintos, nomes e argumentos parseáveis. |
| 8 | `finish_reason="tool_calls"` quando há chamada | **OK** | Non-stream e stream usam `TOOL_CALLS_FINISH_REASON`; mock e smoke real mediram exatamente `tool_calls`. |
| 9 | `tool_choice:"none"` → nenhuma chamada | **OK** | O teste dedicado usa um motor que deliberadamente produz markup; resposta não contém `tool_calls`, finish reason permanece `stop` e o encoder recebeu `tools=None`. |
| 10 | Texto puro com tools preservado | **OK** | O mock `tools_with_plain_text_keep_content_and_original_finish_reason` confirmou `content="Weather is unavailable."`, ausência de calls e `finish_reason="stop"`. |
| 11 | Real: 1 tool `get_weather(city)`, prompt explícito, `temperature=0`, thinking off | **OK** | Request real contém exatamente uma tool `get_weather`, `temperature=0`, `top_k=1`, `seed=7`, `enable_thinking=false`; reasoning tokens medidos = 0. |
| 12 | Real: produz 1 tool call parseável com `name=="get_weather"` | **OK** | Medido: `tool_call_count=1`, `name=get_weather`, `arguments={"city":"Paris"}`, `arguments_parseable=true`, HTTP 200. Não foi necessário o fallback MTPLX porque houve chamada. |
| 13 | Artefato `compare_S7b.json` presente e válido | **OK** | JSON válido, `pass=true`, request/resposta/smoke/usage registrados; o teste o grava antes do `ensure!(pass, ...)`. |
| 14 | Arquivos editáveis e nenhum arquivo alheio alterado | **OK** | Verificação `git diff pre-S7b` e lista de untracked na seção 1; nenhuma violação. |

## 4. Fidelidade à referência MTPLX e revisão anti-trapaça

A tabela da seção 3 não possui uma linha própria S7b; os pontos aplicáveis são os da linha S7a e a convenção comum “Todas”. Verifiquei:

- **Parser não reimplementado:** a integração reutiliza `parse_assistant_response_ids` da S7a (`toolcalls.rs:35-37`), aprovado pelo juiz S7a com 51/51 goldens.
- **Fronteiras por IDs de controle:** abertura/fechamento de tool-call são detectados por token IDs, não por busca textual; o corpo é decodificado e entregue ao parser oficial. Isso preserva o contrato MTPLX `<tool_call>\n<function=NAME>...\n</tool_call>` e evita interpretar markup literal por accident.
- **Parâmetros:** `arguments` é serializado como string JSON, como exige o formato OpenAI; no smoke real o valor foi `{"city":"Paris"}` e reparseado com sucesso.
- **Sem paridade tensorial aplicável:** a fatia é comportamental. O artefato declara explicitamente `kind="behavioral_tool_call_smoke_not_tensor_parity"`, portanto não há tensor, `rel_l2`, `max_abs` ou `cos` a comparar.
- **Sem trapaça numérica:** o smoke real abre `Qwen4Model::open(&pack)` e `Qwen4ChatEncoder::from_manifest`; não usa mock, cópia da referência ou resposta pré-gravada. O booleano `matched` é derivado de status, quantidade de calls, nome, argumentos parseáveis, finish reason e ausência de markup cru.
- **`#[ignore]`:** somente o teste que realmente carrega o pack é ignorado, como previsto; ele foi executado no gate oficial e passou. Os demais testes da S7b não são ignorados.
- **Limiares:** o aceite real exige exatamente 1 call e nome `get_weather`; o teste usa igualdade, não um limiar relaxado. O ratchet novo é exato (`eps=0`).
- **Escopo de recursos:** nenhum f32 de peso >64 MB foi materializado, `RealEmbedLmHead::load` não foi usado, não houve `+1` em norms nem uso do campo `bits` do manifest.
- **Qualidade dos mocks:** o motor scripted emite IDs reais de markup e o codec é lossless; as asserções verificam conteúdo, contagem, índices, IDs, nomes, argumentos, finish reason, usage, `[DONE]` e ausência de markup cru. Não são testes vazios nem tautológicos.

## 5. Problemas encontrados

Nenhum problema bloqueante foi encontrado. As observações abaixo não violam os critérios de aceite da S7b.

| ID | Severidade | Local | Observação | Correção/recomendação |
|---|---|---|---|---|
| P1 | Baixa | `engine/crates/server/src/lib.rs:114-121` | O encoder real recebe e repassa `tools`; `tool_choice` chega ao `ChatCodec`, mas o adapter `Qwen4ChatEncoder` não aplica a semântica de seletor explícito `{type:"function",function:{name:...}}` nem `required`. O escopo/aceite explícito desta fatia exige principalmente `auto` e `none`, ambos verificados, portanto isto não bloqueia a S7b. | Em uma fatia API posterior, validar o seletor contra as tools declaradas, filtrar/promover a tool escolhida e cobrir `required`/seletor explícito com testes. |
| P2 | Baixa | `engine/crates/server/tests/toolcalls_real.rs:129-137` | O `matched` exige argumentos JSON parseáveis, mas não exige explicitamente `city=="Paris"`; na medição real o valor foi efetivamente `Paris`. | Adicionar a asserção de `city` para tornar o golden comportamental mais forte; não é exigido pelo aceite numérico da fatia. |
| P3 | Informativa | `engine/crates/server/src/toolcalls.rs:175-179,182-186` | O stream depende de `<tool_call>`/`</tool_call>` serem tokens de controle únicos, como&S7a/reference garantem. Um bloco truncado por `max_tokens` vira erro de stream, não `finish_reason="length"`. | Em hardening posterior, testar explicitamente tool-call truncado e definir o contrato OpenAI desejado (`length` versus erro). |

## 6. Conclusão

Todos os gates oficiais e os gates comuns foram reproduzidos pelo juiz e passaram. O smoke real, executado sob o lock do pack, mediu uma única chamada `get_weather` com argumentos parseáveis `{"city":"Paris"}`, `finish_reason="tool_calls"`, reasoning tokens zero e `pass=true`. A suíte do workspace ficou verde, o ratchet não reportou regressão e a inspeção do diff não encontrou violação de escopo ou indício de trapaça.

VERDICT: PASS
