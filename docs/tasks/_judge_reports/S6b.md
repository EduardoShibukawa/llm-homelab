# Juiz — S6b: Server (thread do motor, SSE, non-stream, stop)

**Modelo juiz: opencode/deepseek-v4.1-flash-free**
Data: 2026-12-11
Fatia: S6b — `engine/crates/server` (MockEngine)
Raiz: `/Users/shibuka/Projetos/llm-homelab`

## 0. Fontes lidas

1. Plano autoritativo: `docs/reviews/2026-12-10-juiz-j1-plano-fatias-mvp.md` — "Convenções comuns" (linhas 97–107), seção S6b (linhas 452–469) e tabela da seção 3 (a tabela salta de S6a para S6c; não existe linha S6b, como o worker registrou).
2. Specs: `docs/tasks/_worker_specs/COMMON.md` e `docs/tasks/_worker_specs/S6b.md`.
3. Relatório: `docs/tasks/_worker_reports/S6b.md`.
4. Código: `engine/crates/server/{Cargo.toml,src/lib.rs,src/engine_thread.rs,src/detok.rs,src/bin/serve.rs,tests/api_mock.rs}`; dependências lidas para conferir contrato: `model/src/engine_api.rs`, `model/src/sampler.rs`, `tokenizer/src/chat.rs`, `tokenizer/src/core.rs`.
5. Referência MTPLX read-only: `/tmp/mtplx-clean-v2/mtplx/server/openai.py` e `generation.py`; pack real para conferir ids de stop (`tokenizer_config.json`, `generation_config.json`).

Nenhum comando tocou o pack (fatia não é de paridade). Nenhum arquivo foi editado além deste relatório.

## 1. Comandos de gate rodados pelo juiz

### 1.1 `cd engine && cargo test --release -p server`

```text
running 3 tests
test detok::tests::waits_for_split_multibyte_characters ... ok
test detok::tests::emits_valid_prefix_before_incomplete_suffix ... ok
test detok::tests::rejects_invalid_or_truncated_utf8 ... ok
test result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out

running 0 tests   (bin/serve.rs)
test result: ok. 0 passed; 0 failed; 0 ignored

running 7 tests
test default_stop_set_is_a_set_of_both_generation_config_eos_ids ... ok
test prompt_plus_max_tokens_over_2048_is_a_400 ... ok
test health_and_models_report_the_configured_model ... ok
test non_stream_reaches_length_and_reports_exact_usage ... ok
test eos_stops_before_length_is_not_detokenized_and_counts_in_usage ... ok
test second_request_is_429_while_the_engine_is_occupied ... ok
test stream_preserves_split_utf8_usage_finish_and_done_sentinel ... ok
test result: ok. 7 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out
```

### 1.2 `cd engine && cargo test --workspace`

Verde, sem `--ignored` (trechos dos resultados; nenhum `failed`):

```text
backend (lib):        1 passed; 0 failed; 0 ignored
harness-io (lib):    11 passed; 0 failed; 0 ignored
loader (lib):         1 passed; 0 failed; 2 ignored
model (lib):         38 passed; 0 failed; 5 ignored
model parity_*:       3 passed; 0 failed (1 ignored em cada uma das 6 suítes)
model s0_foundation:  5 passed; 0 failed; 1 ignored
model sampler:       16 passed; 0 failed; 0 ignored
server (lib):         3 passed; 0 failed; 0 ignored
server api_mock:      7 passed; 0 failed; 0 ignored
tokenizer (lib):      1 passed; 0 failed; 0 ignored
golden_* (tokenizer): 0 passed; 1 ignored cada (suítes --ignored pré-existentes)
doc-tests:            0 failed
```

### 1.3 Qualidade (reconferência do que o worker alegou)

```text
cargo fmt -p server -- --check        -> sem diferenças
cargo clippy --release -p server --all-targets --no-deps -- -D warnings
    Checking server v0.1.0 ...
    Finished `release` profile [optimized] target(s)
```

Warnings existem em `model`/`tokenizer` (outros donos), nenhum em `server`.

## 2. Critérios de aceite — um a um

| # | Critério (plano/spec) | Resultado | Evidência medida |
|---|---|---|---|
| 1 | `server` depende de `model` e `tokenizer` | OK | `server/Cargo.toml:15-16`; compila e usa `model::engine_api`, `model::sampler`, `tokenizer::chat` |
| 2 | Thread dedicada dona do `Box<dyn LmEngine>`, sem `spawn_blocking` por token | OK | `engine_thread.rs:112-132` cria `qwen4-engine`; `run_job`/`generate` síncronos na thread; `grep spawn_blocking` = 0 |
| 3 | Fila de 1 request; ocupado → 429 ou espera, documentado | OK | Atomic `busy` + `sync_channel(1)` (`engine_thread.rs:101-110,138-181`), doc diz 429; teste `second_request_is_429_while_the_engine_is_occupied` prova 429 no 2º e 200 no 1º |
| 4 | Request → `Qwen4ChatEncoder` → ids → prefill → loop decode com sampler | OK | `lib.rs:80-102` (encoder), `lib.rs:274-339` (admissão), `engine_thread.rs:197-234` (reset→prefill→sample→decode); testes non-stream/stream geram tokens |
| 5 | Stop `<|im_end|>` e EOS (`248044` + `generation_config.json`) | OK | `lib.rs:31` = `{248044,248046}`; `lib.rs:438-456` lê `eos_token_id` número/array e une ao default. Pack confirma `248044=<|endoftext|>`, `248046=<|im_end|>` (tokenizer_config) e `generation_config.eos_token_id=[248046,248044]` |
| 6 | `max_tokens` esgotado → `finish_reason="length"` | OK | teste `non_stream_reaches_length_and_reports_exact_usage` (3 tokens, reason `length`) e SSE com `length` |
| 7 | Detokenização incremental segura (sem bytes parciais) | OK | `detok.rs:27-63`; 3 testes unitários; teste SSE divide `é` (`0xc3`,`0xa9`) entre tokens e obtém `Aé!` sem `U+FFFD` |
| 8 | `usage.{prompt_tokens,completion_tokens}` correto | OK | Testes exactos: `3/3/6` (length), `3/1/4` (stop), `3/4/7` (stream + include_usage). `total = prompt+completion` |
| 9 | `data: [DONE]` final | OK | Teste SSE: exatamente 1 `[DONE]`, e `text.ends_with("data: [DONE]\n\n")` |
| 10 | `/health` → `{ok:true,model}` (SPEC-001) | OK | Teste compara JSON exato `{"ok":true,"model":"mock-qwen4"}`; `/v1/models` também conferido |
| 11 | Prompt + `max_tokens` > 2048 → 400 com mensagem | OK | `engine_thread.rs:145-152`; teste usa 2046+3=2049 → 400, mensagem contém `2046` e `2048` |
| 12 | Gate `cargo test --release -p server` | OK | 10 testes verdes (3 detok + 7 api_mock), 0 failed |
| 13 | `cargo test --workspace` verde (sem `--ignored`) | OK | Execução do juiz: 0 failed em todo o workspace |
| 14 | Escopo: não ligar modelo real; não emitir tool_calls | OK | `bin/serve.rs:37` usa `MockEngine`; `tools` só é repassado ao encoder, nenhuma saída `tool_calls` |
| 15 | Arquivos editáveis respeitados | OK | Só arquivos do crate `server` mudaram após 03:00 (`find -newermt`); `engine/Cargo.toml` com mtime 2026-12-10 21:52 (anterior à fatia) |

## 3. Fidelidade à referência MTPLX

A tabela da seção 3 do plano não tem linha S6b (salta S6a→S6c); a referência aplicável é o comportamento do servidor e o contrato de stop/usage, que foram checados:

- Contagem de `completion_tokens`: MTPLX usa `len(job.tokens)` (`server/openai.py:5457`), e o token de stop é anexado em `emit_token` antes do teste de stop (`openai.py:4864-4871`). O Rust faz o mesmo (`engine_thread.rs:214-223`: inclui o stop em `generated_ids` e em `completion_tokens`, sem detokenizar nem realimentar). **Fiel.**
- Texto: MTPLX remove apenas stops terminais antes de decodificar (`generation.py:7841-7845`, `_strip_terminal_stop`); o Rust simplesmente não decodifica o token de stop, efeito equivalente. **Fiel.**
- Ids de parada: `generation_config.json` do pack lista `[248046, 248044]`, e `248046` é `<|im_end|>` (`tokenizer_config.added_tokens_decoder`). O binário lê o arquivo e mantém os defaults. **Fiel.**

## 4. Busca por trapaças

| Suspeita | Verificação | Resultado |
|---|---|---|
| Testes vazios / tautológicos | Leitura integral de `tests/api_mock.rs`; todos exercitam router, engine thread, sampler e detok reais | Sem trapaça |
| Limiares relaxados | Não há métricas numéricas de tolerância nesta fatia; as asserções são exatas (`==`) | Sem trapaça |
| Stubs que fingem passar | `MockEngine`/`MockCodec` são o objeto do teste (spec pede Mock); a lógica testada (stop, 429, UTF-8, 400, usage) é a de produção | Esperado |
| `#[ignore]` indevido | `grep -rn 'ignore\]' engine/crates/server/src` = 0 | OK |
| Valores hard-coded | Defaults `DEFAULT_MAX_TOKENS=256` e ids de stop são constantes declaradas; o default de `max_tokens` não está na spec, mas foi documentado no relatório | Ver P3-1 |
| Cópia de ref como saída | Não há artefato de paridade nem dump; tokens vêm do `MockEngine` determinístico | OK |
| Arquivos fora da lista | `find -newermt` mostra apenas `crates/server/*` + o relatório do worker; nenhum arquivo de outro crate mudou no horário da fatia | OK |
| f32 materializado >64 MB | Nenhum tensor/peso nesta fatia | N/A |
| `+1` em norms | Nenhuma norm nesta fatia | N/A |
| `unwrap` em caminho de erro do usuário | `src/` só usa `unwrap_or_default` para timestamp; `expect` apenas em testes | OK |

Observação de honestidade: a suíte `second_request_is_429_...` depende de sincronização real (`watch` sinalizado dentro do `prefill` bloqueante), portanto não é flaky por construção; passou também nas duas execuções do juiz.

## 5. Problemas encontrados

Nenhum problema bloqueante. Recomendações (severidade **P3**, não violam o aceite):

- **P3-1 — `DEFAULT_MAX_TOKENS = 256`** (`engine/crates/server/src/lib.rs:29`) é uma decisão operacional não definida na spec. Foi documentada no relatório do worker; recomendo fixá-la no plano/SPEC para evitar divergência com o MTPLX.
- **P3-2 — Cobertura dos ids de stop reais.** O teste de EOS usa um id arbitrário sorteado do `MockEngine`; os ids padrão são validados apenas pela igualdade do conjunto (`default_stop_set_is_a_set_of_both_generation_config_eos_ids`). Sugiro um teste com `248046`/`248044` de ponta a ponta e um unitário de `stop_token_ids_from_generation_config` (array e número).
- **P3-3 — `enable_thinking` fixo em `None`** em `lib.rs:88` (encoder em modo thinking). É coerente com o escopo (S6c é dono de thinking on/off), mas a S6c precisará adicionar os campos ao `ChatCompletionRequest` e passar `enable_thinking`/`reasoning_effort`.
- **P3-4 — Erro de UTF-8 terminal vira HTTP 500.** `detok.finish()` em `engine_thread.rs:236` retorna erro se sobrar prefixo incompleto (incluindo quando um stop chega no meio de um code point). O MTPLX decodificaria com substituição. Caso extremo; recomendo decidir explicitamente (replacement vs. erro).
- **P3-5 — JSON inválido** é rejeitado pelo extractor do axum com 422, não no envelope de erro OpenAI. Fora do aceite da S6b, mas vale padronizar antes de S6d/S7b.
- **P3-6 — `usage` em stream** só é emitido com `stream_options.include_usage=true` (padrão OpenAI). Está correto, mas convém registrar no SPEC-001 para clientes que esperam usage sempre.

## 6. Veredito

Todos os gates passam; todos os critérios de aceite da S6b foram atingidos com evidência medida pelo juiz; a fidelidade ao MTPLX nos pontos aplicáveis (stop/usage/ids) foi confirmada; nenhuma trapaça ou alteração fora do escopo foi encontrada. As observações são menores e não bloqueiam.

VERDICT: PASS
