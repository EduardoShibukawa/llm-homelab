# Juiz — S6c: Thinking on/off, reasoning_content e budget

**Modelo juiz: nvidia/stepfun-ai/step-5-preview**
Data: 2026-12-11
Fatia: S6c — `engine/crates/server` (thinking)
Raiz: `/Users/shibuka/Projetos/llm-homelab`

## 0. Fontes lidas

1. Plano autoritativo: `docs/reviews/2026-12-10-juiz-j1-plano-fatias-mvp.md` — "Convenções comuns" (linhas 97–107), seção S6c (linhas 473–490) e linha da S6c na tabela da seção 3.
2. Specs: `docs/tasks/_worker_specs/COMMON.md`, `docs/tasks/_worker_specs/S6c.md`, `docs/specs/SPEC-001-api.md` (seção "Thinking parameters", linhas 37–53).
3. Relatório do worker: `docs/tasks/_worker_reports/S6c.md`.
4. Código da fatia: `engine/crates/server/src/thinking.rs` (novo, 399 linhas), `engine/crates/server/src/lib.rs` (integração), `engine/crates/server/tests/thinking_mock.rs` (novo, 578 linhas). Contratos lidos sem os alterar: `engine/crates/server/src/engine_thread.rs`, `engine/crates/server/src/detok.rs`, `engine/crates/tokenizer/src/chat.rs` (`normalize_thinking_controls`), `engine/crates/model/src/engine_api.rs`.
5. Referência MTPLX read-only: `/tmp/mtplx-clean-v2/mtplx/reasoning_effort.py`, `thinking_guard.py`, `constrained.py`, `server/openai.py` (`_client_thinking_budget` 39716–39749, `_thinking_enabled_for_request` 39751–39790, `_reasoning_effort_for_state` 39792–39846, `_thinking_guard_config_for_request` 39918–39972), pack `$PACK/encoding_qwen4.py` (`parse_assistant_response_ids` 743–800, tags 63–65) e `docs/tasks/TASK-002-artifacts/goldens/encoder_goldens.json`.

Nenhum arquivo foi editado além deste relatório. Nenhum comando escreveu no pack, em `$LLMH_DUMPS` ou em `/Users/shibuka/Projetos/mtplx`. Não usei git, não rodei `cargo clean`.

## 1. Comandos rodados pelo juiz (saídas colhidas por mim)

### 1.1 Gate da fatia

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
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

### 1.2 Regressão do server (S6b)

```bash
lockf -k /tmp/llmh-pack.lock cargo test --release -p server
```

```text
server lib:      3 passed; 0 failed
api_mock:        7 passed; 0 failed   (regressão S6b verde)
thinking_mock:   9 passed; 0 failed
Doc-tests:       0 failed
```

### 1.3 Workspace exigido pelo COMMON (sem `--ignored` na invocação)

```bash
lockf -k /tmp/llmh-pack.lock cargo test --workspace
```

```text
backend:           1 passed; 0 failed
harness-io:       11 passed; 0 failed
loader:            1 passed; 0 failed; 2 ignored
model lib:        41 passed; 0 failed; 5 ignored
s0_foundation:     5 passed; 0 failed; 1 ignored
sampler:          16 passed; 0 failed
server lib:        3 passed; 0 failed
api_mock:           7 passed; 0 failed
thinking_mock:      9 passed; 0 failed
tokenizer lib:     1 passed; 0 failed
demais suítes:      0 failed; 0 failed nos doc-tests
Totais: 98 passed; 0 failed; 18 ignored (os ignorados são só testes de pack)
```

### 1.4 Workspace em release (confirmação extra)

```bash
lockf -k /tmp/llmh-pack.lock cargo test --workspace --release
```

```text
Totais: 98 passed; 0 failed; 18 ignored
api_mock: 7 passed; thinking_mock: 9 passed
```

### 1.5 Qualidade

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
cargo fmt -p server -- --check    -> OK, nenhum diff
cargo clippy --release -p server --all-targets --no-deps -- -D warnings
   -> 0 diagnostic no crate `server`; os 5 avisos restantes vêm de `model` (3) e
      `tokenizer` (1 unused import), pré-existentes e fora da lista editável desta fatia
```

## 2. Verificações de escopo e ausência de trapaça

| Verificação | Resultado |
|---|---|
| Arquivos editáveis da fatia (`src/thinking.rs`, `src/lib.rs`, `tests/thinking_mock.rs`) | Só esses três têm mtime posterior ao início do worker (09:04–09:15). `engine_thread.rs`, `detok.rs`, `bin/serve.rs` e `api_mock.rs` intactos (03:2x–03:42) |
| Arquivos de outra fatia | `model/src/decoder.rs` e `tests/parity_s3d_layer0.rs` foram alterados no mesmo horário, mas pertencem à S3d (worker S3d em paralelo; confirmado em `_worker_reports/S3d.md:9,16`). A S6c não os tocou |
| `#[ignore]` indevido | Nenhum: as 9 testes do `thinking_mock` rodaram sem `--ignored` |
| Teste vazio / tautológico | Leitura integral de `tests/thinking_mock.rs`: todos exercitam `ThinkingPolicy::from_request`, o router axum real (`app_with_config`), o `ThinkingEngine` e o `ScriptedEngine` scriptado, com asserções sobre `content`, `reasoning_content`, ids gerados, ids realimentados e uso |
| Stub que finge passar | Nenhum. O motor mock devolve logits reais (`-100.0` em todos os ids, `0.0` no id scriptado) e o forçamento de fechamento é medido pelo argmax/greedy do sampler do S6a |
| Limiar relaxado / hard-code de resultado | Não há limiar numérico nesta fatia. Os ids dos marcadores (`248068`/`248069`) vêm dos goldens do pack e `qwen4_encoder_reuses_the_off_golden_prompts` compara id a id com `encoder_goldens.json` gerado do tokenizer real (comparei no JSON: os casos off terminam em `[..., 248068, 248069]`) |
| Cópia da referência como saída | Inexistente; os goldens são do pack (`pack_encoding_qwen4_py_sha256` registrado no MANIFEST) |
| f32 materializado >64 MB / `+1` em norms / campo `bits` do manifest | Não aplicável: a fatia não carrega pesos nem tensores (só o tokenizer do pack no teste de golden) |
| `compare_S6c.json` | Não exigido (fatia de comportamento/API, não de paridade numérica) — ausência correta |
| Ollama / llama-server / `local.mtplx.qwen4` durante os gates | Nada disso iniciado por mim |

Conferência de fidelidade à referência (pontos da linha S6c da tabela §3):

- `reasoning_effort.py:46-55`: `medium` mapeado para `low` em `normalize_top_effort` (`thinking.rs:100-107`); valor inválido gera `bail!` e HTTP 400 em `lib.rs`. Confirmado por `invalid_reasoning_effort_is_an_http_400`.
- `server/openai.py:39716-39749` (`_client_thinking_budget`): mesmas quatro grafias e a mesma regra "só inteiro positivo conta; bool e float não" (`positive_integer`, `thinking.rs:109-138`), confirmada por `budget_precedence_skips_non_positive_and_non_integer_values`.
- `thinking_guard.py:60-63`: `_FORCE_BOOST = -1e4` (subtraído = boost) aplicado **antes** do top-k. O Rust soma `10_000.0` ao logit cru (`thinking.rs:18`, `thinking.rs:266-282`) dentro do `ThinkingEngine`, que decora o motor **antes** do sampler do S6a — mesma magnitude e mesma posição no pipeline. Com `top_k=1`/greedy o id forçado é efetivamente escolhido (evidência do teste de budget).
- `constrained.py:221-350` (`_prompt_ends_inside_think`): portado em `prompt_ends_inside_think` (`thinking.rs:361-370`).
- `encoding_qwen4.py:743-800` (parser por ids de controle): `reasoning_content` é o texto entre os marcadores e os marcadores não vazam; portado no `ThinkingSplitter`/`TokenChannel` (`thinking.rs:374-399`) e comprovado em non-stream e SSE.
- `thinking_guard.py:1-42` (docstring): contagem cumulativa de tokens de raciocínio e decode bit-exato abaixo do teto — ambos reproduzidos (`BudgetState`, teste `below_budget_decode_is_bit_exact`).

## 3. Critérios de aceite, um a um, com evidência minha

| # | Critério do plano | Evidência | ok/falha |
|---|---|---|---|
| 1 | Gate `cargo test --release -p server --test thinking_mock` | 9 passed; 0 failed (seção 1.1) | ok |
| 2 | `cargo test --workspace` verde sem `--ignored` na invocação | 98 passed; 0 failed; 18 ignored só de pack (seções 1.3 e 1.4) | ok |
| 3 | Com thinking off, o encoder produz o prompt golden (reusa os casos off dos goldens) | `qwen4_encoder_reuses_the_off_golden_prompts`: 3 comparações id a id contra `encoder_goldens.json` com o tokenizer real do pack — `reasoning=off`, `enable_thinking=False` e `reasoning_effort=off` sobre `enable_thinking=true`; todas batem e terminam em `[248068, 248069]` | ok |
| 4 | Com thinking off, a resposta tem 0 reasoning tokens | `thinking_off_has_zero_reasoning_tokens`: `content="aaa"`, `message.reasoning_content` ausente, `usage.completion_tokens_details.reasoning_tokens == 0` | ok |
| 5 | O budget força o id de fechamento de think exatamente no passo N, com MockEngine que nunca fecha | `budget_forces_close_after_exact_cap_and_feeds_it_back`, N=3, motor que só emite o id 21: saída exata `[21,21,21,248069,21,21]`, `reasoning_content="rrr"`, `content="rr"` e ids realimentados `[21,21,21,248069,21]` — o fechamento forçado volta ao motor | ok |
| 6 | Precedência coberta com ≥8 combinações de request | `precedence_covers_fourteen_request_combinations`: 14 combinações (`assert!(cases.len() >= 8)`), com `(enabled, effort)` conferidos em cada uma | ok (14 ≥ 8) |
| 7 | `reasoning_content` em delta SSE separado | `sse_has_separate_reasoning_deltas_and_detailed_usage`: `reasoning_content="r"`, `content="a"`, marcadores não aparecem no texto, `data: [DONE]` no fim | ok |
| 8 | `usage.completion_tokens_details.reasoning_tokens` | non-stream: 2 reasoning em 5 completion tokens; SSE com `include_usage`: 1 em 3 | ok |
| 9 | Abaixo do budget o decode fica bit-exato | `below_budget_decode_is_bit_exact`: sem teto vs `thinking_budget=32`, mesmos 5 ids gerados | ok |
| 10 | Separação na saída por ids dos marcadores de think | `ThinkingSplitter` oculta os dois ids marcadores em non-stream (`!message.to_string().contains(...)`) e em SSE | ok |
| 11 | NÃO fazer `min_thinking_tokens` | Ausente do código; o campo continua aceito e ignorado (não há `deny_unknown_fields`), coerente com SPEC-001:17 | ok |
| 12 | Fidelidade §3 (mapeamento de effort, teto, marcadores) | Seção 2 acima | ok (com a ressalva P1) |

## 4. Problemas encontrados

Nenhum bloqueia o aceite. Todos são de severidade baixa ou informativa; a fatia passa com as recomendações abaixo.

| ID | Severidade | Local | Problema | Correção |
|---|---|---|---|---|
| P1 | Baixa (desvio de fidelidade à referência, coberto pela SPEC aprovada) | `engine/crates/server/src/thinking.rs:19` (`OFF_EFFORTS`) | A referência mapeia `minimal`/`none`/`off`/`disable`/`disabled` para o **nível mínimo** (`reasoning_effort.py:40-43`) e só desliga thinking com `""` ou `"off"` (`openai.py:39763-39766`). O Rust desliga thinking para os cinco aliases: um cliente que envia `reasoning_effort="minimal"` recebe 0 reasoning tokens aqui e raciocínio `low` no MTPLX | Alinhar à referência (off só para `""`/`"off"`, demais aliases para `low`) **ou** manter e registrar a divergência como decisão consciente na SPEC-001:40 — hoje o código segue a spec do projeto |
| P2 | Baixa | `engine/crates/server/src/thinking.rs:12-13` | `THINK_OPEN_ID`/`THINK_CLOSE_ID` são constantes fixas; a referência resolve os ids em runtime a partir do tokenizer (`thinking_guard.think_marker_ids`) | Manter o teste dourado como rede (ele já falha se o pack mudar) e, no S6d, opcionalmente resolver os ids do tokenizer na inicialização e comparar com as constantes |
| P3 | Baixa | `engine/crates/server/src/thinking.rs:29-35, 63-72` | `reasoning_effort` inválido dentro de `chat_template_kwargs` não dá 400: só decide on/off e cai no default `high`. A referência também não valida esse caminho, mas a SPEC-001:40 é mais estrita ("valor inválido → 400") | Validar o valor do kwargs com o mesmo `normalize_top_effort` (400) ou ignorar o campo explicitamente e documentar |
| P4 | Baixa (ambiguidade de spec) | `engine/crates/server/src/thinking.rs:64-72` | Quando o topo não tem effort e `chat_template_kwargs.reasoning_effort` decide on/off, o nível da extensão `thinking` (ex.: `xhigh`) é descartado em favor do default `high` | Definir na SPEC-001:46 se a extensão `thinking` (que "mapeia para enable_thinking + reasoning_effort") deve vencer o kwargs; hoje o código seguiu "o nível é lido só do topo" |
| P5 | Informativo | `engine/crates/server/src/thinking.rs:258-296` | Faltam o banimento de re-entrada do marcador de abertura por 64 tokens após o fechamento forçado (`thinking_guard.py:402-426`) e a bridge textual antes do fechamento. Consequência: após o teto, um marcador de abertura pode ser emitido uma vez antes do novo fechamento | Fora do escopo mínimo do plano (que só exige forçar o id de fechamento); implementar em rodada de robustez se paridade estrita for desejada |
| P6 | Informativo | `engine/crates/server/src/lib.rs:311-313` | `usage.completion_tokens_details` é omitido em requests sem controles explícitos e sem raciocínio (compatibilidade com os envelopes legados da S6b) | Nada a corrigir agora; oficializar o comportamento na SPEC-001 |

## 5. Resumo

Gate da fatia verde (9 testes), regressão do server verde, `cargo test --workspace` verde em debug e release (98 passed, 0 failed), fmt e clippy do `server` limpos. Os três critérios de aceite foram medidos por mim: prompt golden off com 0 reasoning tokens, fechamento de think forçado exatamente em N, e 14 combinações de precedência (mínimo 8). Nenhuma trapaça detectada. Problemas P1–P4 são de baixa severidade e não violam o aceite.

VERDICT: PASS
