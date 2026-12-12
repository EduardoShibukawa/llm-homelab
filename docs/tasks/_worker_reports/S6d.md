# Worker S6d — Integração do server com o motor real

**Status: PASS**  
**Modelo worker: nvidia/moonshotai/kimi-k3.1-pro**

## Implementação

- `engine/crates/server/src/bin/serve.rs`
  - Substitui o `MockEngine` por `Qwen4Model::open(&pack)` (`Bf16Emu`, como na S5b).
  - Mantém o `Qwen4ChatEncoder` real e a união dos stops de `generation_config.json`.
  - Conserva `QWEN4_PACK` e `LLMH_BIND`; com porta `0`, informa o endereço efetivo de
    `listener.local_addr()` e o tempo até o bind.
- `engine/crates/server/tests/api_real.rs` (novo, `#[ignore]`)
  - Abre um `axum::serve` real em `127.0.0.1:0`, aguarda `/health` por HTTP e mede o startup
    desde tokenizer + stops + `Qwen4Model::open` + thread do motor + bind até o health 200.
  - Gera antes uma referência independente pela API `LmEngine` da S5b, com o mesmo prompt de
    chat, `temperature=0`, `top_k=1`, seed 7 e 16 tokens. Essa instância é destruída antes de
    abrir o motor do servidor, mantendo somente um modelo carregado por vez.
  - Envia non-stream e stream com thinking off. Um codec decorador registra os ids no limite de
    detokenização, sem alterar a lib do server; o caso tem 16 tokens sem stop e termina por
    `length`, portanto todos os ids gerados são observados e comparados, não apenas o texto.
  - Valida HTTP real, desserialização chunked, conteúdo, prompts, usage, zero reasoning tokens,
    `finish_reason=length`, JSON de cada evento SSE e exatamente um `data: [DONE]` final.
- `docs/tasks/TASK-002-artifacts/dumps/v2/compare_S6d.json` (novo): paridade comportamental de
  ids, explicitamente marcada como não sendo paridade numérica de tensores.
- `docs/benchmarks/ratchet.json`: métricas iniciais `S6d.api.greedy_matched_tokens` (max) e
  `S6d.server.startup_seconds` (min), exigidas pela Emenda E2.

## Resultado dos aceites

| Critério | Medido | Resultado |
|---|---:|---|
| Startup até `/health` | **0,049118042 s** | PASS (< 30 s) |
| Prompt de chat, thinking off | 33 tokens; sufixo `[248068,248069]` | PASS |
| Greedy direto vs non-stream | **16/16 ids idênticos** | PASS |
| Greedy direto vs stream | **16/16 ids idênticos** | PASS |
| Conteúdo non-stream e stream | `1, 2, 3, 4, 5, 6` | PASS |
| Usage em ambos | 33 prompt + 16 completion = 49 | PASS |
| Thinking off | 0 reasoning tokens; sem `reasoning_content` | PASS |
| SSE | JSON válido, `length`, `[DONE]` único e final | PASS |
| RSS máximo do gate final | 9.119.055.872 bytes (~9,12 GB) | registrado |

Ids da referência, non-stream e stream (idênticos):

```text
[16, 11, 220, 17, 11, 220, 18, 11, 220, 19, 11, 220, 20, 11, 220, 21]
```

## Gates e saídas

Diretório: `/Users/shibuka/Projetos/llm-homelab`.

### 1. Gate oficial S6d

```bash
cd engine
lockf -k /tmp/llmh-pack.lock /usr/bin/time -l cargo test --release -p server \
  --test api_real -- --ignored --nocapture
```

Exit 0. Saída relevante final:

```text
running 1 test
S6d startup: 0.049s (limit 30.000s)
{"test":"S6d.api_real","kind":"behavioral_token_parity_not_tensor_parity","startup":{"seconds":0.049118042,"limit_seconds":30.0},"prompt_tokens":33,"max_tokens":16,"greedy":{"expected_ids":[16,11,220,17,11,220,18,11,220,19,11,220,20,11,220,21],"non_stream_ids":[16,11,220,17,11,220,18,11,220,19,11,220,20,11,220,21],"stream_ids":[16,11,220,17,11,220,18,11,220,19,11,220,20,11,220,21],"non_stream_matched_prefix":16,"stream_matched_prefix":16,"matched_tokens":16},"content":"1, 2, 3, 4, 5, 6","sse_done":true,"thinking":"off","pass":true}
test real_server_matches_s5b_greedy_stream_and_non_stream ... ok
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 59.58s
61.69 real
9119055872 maximum resident set size
```

### 2. Workspace exigido, sem `--ignored` na invocação

```bash
cd engine
lockf -k /tmp/llmh-pack.lock cargo test --workspace
```

Exit 0. Todos os alvos terminaram com `test result: ok` e zero falhas. Resumo:

```text
backend:             1 passed; 0 failed
harness-io:         11 passed; 0 failed
loader:              1 passed; 0 failed; 2 ignored
model lib:          47 passed; 0 failed; 5 ignored
sampler:            16 passed; 0 failed
server lib:          3 passed; 0 failed
api_mock:            7 passed; 0 failed
api_real:            0 failed; 1 ignored (executado separadamente no gate acima)
thinking_mock:       9 passed; 0 failed
tokenizer lib:       1 passed; 0 failed
demais suítes:       0 failed
Doc-tests:           0 failed
```

Cauda:

```text
Doc-tests tokenizer
running 0 tests
test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
```

### 3. Regressão release do server

```bash
cd engine
lockf -k /tmp/llmh-pack.lock cargo test --release -p server
```

Exit 0:

```text
server lib:     3 passed; 0 failed
api_mock:       7 passed; 0 failed
api_real:       1 ignored (o gate --ignored passou separadamente)
thinking_mock:  9 passed; 0 failed
Doc-tests:      0 failed
```

### 4. Ratchet E2

```bash
python3 docs/tasks/_runner/ratchet.py check
```

Exit 0; todas as métricas anteriores permaneceram `ok`:

```text
S5b.greedy.matched_prefix                best=32             now=32             ok
S5b.decode.seconds_per_token             best=0.622493       now=0.622493       ok
S6d.api.greedy_matched_tokens            best=16             now=16             ok
S6d.server.startup_seconds               best=0.0507878      now=0.049118       improved
...
RATCHET OK
```

O `best` de startup foi semeado com a primeira execução verde (0,050787791 s); a execução final
melhorou para 0,049118042 s. Não rodei `ratchet.py update`, reservado ao fluxo pós-juiz.

### 5. Qualidade

```bash
cd engine
cargo fmt -p server -- --check
cargo clippy --release -p server --test api_real --no-deps -- -D warnings
```

Ambos passaram. Restam somente warnings preexistentes em `model` e `tokenizer`, fora da fatia.

## Desvios e observações

- Na primeira tentativa do gate, o cliente HTTP mínimo do teste fazia `Shutdown::Write` após o
  request e uma resposta chegou sem headers interpretáveis. Removi esse half-close, mantendo
  `Connection: close`, e acrescentei contexto de erro. A mesma execução seguinte passou; não foi
  necessário alterar motor, server, testes de terceiros ou limiares.
- O teste não adiciona dependências: usa TCP/HTTP da biblioteca padrão e as dependências já
  presentes no crate. O servidor testado usa o mesmo `app_with_config`, encoder, configuração de
  stops e `Qwen4Model` do binário de produção.
- Não houve relatório `docs/tasks/_judge_reports/S6d.md`; esta não foi uma rodada de correção.
- `docs/tasks/_runner/status.txt` já estava modificado pelo runner e não foi editado por este
  worker. Não houve commit/reset/checkout/stash/clean nem escrita em `/Users/shibuka/Projetos/mtplx`.
