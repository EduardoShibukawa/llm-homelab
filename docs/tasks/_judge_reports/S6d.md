# Juiz S6d — Integração do server com o motor real

**Modelo juiz: nvidia/stepfun-ai/step-5-preview**
Data: 2026-12-11
Fatia: S6d — `engine/crates/server` (motor real na API)
Raiz: `/Users/shibuka/Projetos/llm-homelab`
**Veredito: PASS** (com 5 recomendações de severidade baixa/informativa, seção 5)

## 0. Fontes lidas

1. Plano autoritativo: `docs/reviews/2026-12-10-juiz-j1-plano-fatias-mvp.md` — "Convenções comuns a todas as fatias" (linhas 97–107), seção **S6d — Integração com o motor real** e tabela da seção 3 "Detalhes arquiteturais críticos" (a tabela salta de S6a para S6c: **não existe linha S6d**, confirmado por mim; a S6d não tem itens de fidelidade MTPLX próprios).
2. Specs: `docs/tasks/_worker_specs/COMMON.md` (itens 4, 5, 12), `docs/tasks/_worker_specs/S6d.md`, e as emendas aprovadas `docs/reviews/2026-12-11-emenda-e1-gate-p3-s5a.md` e `docs/reviews/2026-12-11-emenda-e2-ratchet-metricas.md` (item 3 prevê métricas de desempenho a partir do S8).
3. Relatório do worker: `docs/tasks/_worker_reports/S6d.md`.
4. Código da fatia: `engine/crates/server/src/bin/serve.rs` (17 linhas alteradas), `engine/crates/server/tests/api_real.rs` (novo, 563 linhas, 1 teste `#[ignore]`), `docs/tasks/TASK-002-artifacts/dumps/v2/compare_S6d.json` (novo) e 2 métricas novas em `docs/benchmarks/ratchet.json`.
5. Contratos lidos sem alterar: `engine/crates/server/src/{lib.rs,engine_thread.rs,detok.rs,thinking.rs}`, `engine/crates/model/src/{model40.rs,sampler.rs,engine_api.rs}`, `engine/crates/tokenizer/src/chat.rs`, e os relatórios/juízos de S5b e S6b/S6c dos quais a fatia depende.
6. Referência independente usada por mim (não pelo worker): o encoder Python **do próprio pack** (`$PACK/encoding_qwen4.py::Qwen4ChatEncoder`) e o binário Rust `model/src/bin/generate_cli.rs` (caminho de greedy distinto do servidor e do teste do worker).

Nenhum arquivo foi editado além deste relatório. Nada foi escrito no pack, em `$LLMH_DUMPS` ou em `/Users/shibuka/Projetos/mtplx`. Git usado só para leitura (`git diff --name-status pre-S6d`, `git status`, mtimes). Sem `cargo clean`. Nenhum Ollama/llama-server/`local.mtplx.qwen4` iniciado.

## 1. Comandos rodados pelo juiz (saídas colhidas por mim)

Ambiente: lock `/tmp/llmh-pack.lock` livre no início; todos os comandos que tocam o pack sob `lockf -k` e `--release`, como manda o COMMON.

### 1.1 Gate oficial S6d (o comando exato do plano)

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
lockf -k /tmp/llmh-pack.lock /usr/bin/time -l cargo test --release -p server \
  --test api_real -- --ignored --nocapture
```

```text
running 1 test
S6d startup: 0.049s (limit 30.000s)
{"test":"S6d.api_real","kind":"behavioral_token_parity_not_tensor_parity","startup":{"seconds":0.049435416,"limit_seconds":30.0},"prompt_tokens":33,"max_tokens":16,"greedy":{"expected_ids":[16,11,220,17,11,220,18,11,220,19,11,220,20,11,220,21],"non_stream_ids":[16,11,220,17,11,220,18,11,220,19,11,220,20,11,220,21],"stream_ids":[16,11,220,17,11,220,18,11,220,19,11,220,20,11,220,21],"non_stream_matched_prefix":16,"stream_matched_prefix":16,"matched_tokens":16},"content":"1, 2, 3, 4, 5, 6","sse_done":true,"thinking":"off","pass":true}
test real_server_matches_s5b_greedy_stream_and_non_stream ... ok
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 63.59s
EXIT=0
        63.70 real       695.54 user        157.75 sys
     9116336128  maximum resident set size
```

(Repare: `EXIT=0`. O RSS de pico medido por mim foi 9.116.336.128 bytes ≈ 9,12 GB — mesmo valor do worker, 9.119.055.872 B.)

### 1.2 `cd engine && cargo test --workspace`

```text
backend:            1 passed; 0 failed
harness-io:        11 passed; 0 failed
loader:             1 passed; 0 failed; 2 ignored
model lib:         47 passed; 0 failed; 5 ignored
s0_foundation:      5 passed; 0 failed; 1 ignored
sampler:           16 passed; 0 failed
server lib:         3 passed; 0 failed
api_mock:           7 passed; 0 failed
api_real:           0 passed; 0 failed; 1 ignored  (executado no gate 1.1)
thinking_mock:      9 passed; 0 failed
tokenizer lib:      1 passed; 0 failed; 1 ignored
demais suítes:      0 failed (só testes #[ignore] de pack)
Doc-tests:         0 failed
Totais (awk sobre o log): passed=104  failed=0  ignored=30
EXIT=0
```

Nenhum `test result: FAILED` no log (conferido com `grep -c` → 0).

### 1.3 Regressão release do server

```bash
cd engine && lockf -k /tmp/llmh-pack.lock cargo test --release -p server
```

```text
server lib:      3 passed; 0 failed
bin/serve.rs:    0 passed; 0 failed
api_mock:        7 passed; 0 failed
api_real:        0 passed; 0 failed; 1 ignored
thinking_mock:   9 passed; 0 failed
Doc-tests:       0 failed
```

### 1.4 Ratchet (Emenda E2)

```bash
python3 docs/tasks/_runner/ratchet.py check
```

```text
S5b.decode.seconds_per_token    best=0.622493   now=0.622493   ok
S6d.api.greedy_matched_tokens   best=16         now=16         ok
S6d.server.startup_seconds      best=0.0507878  now=0.0494354  improved
S1.max_rel_l2 ... S4c.max_rel_l2                    ok (nenhum REGRESSION)
RATCHET OK
exit=0
```

Nenhuma métrica rastreada regrediu. `ratchet.py update` **não** foi rodado por mim (reservado ao driver após PASS).

### 1.5 Qualidade

```bash
cargo fmt -p server -- --check                       -> OK, nenhum diff
cargo clippy --release -p server --all-targets --no-deps -- -D warnings
   -> 0 diagnostic no crate `server` e em `tests/api_real.rs`;
      restam apenas 3 avisos em `model` e 1 em `tokenizer` (BTreeMap não usado),
      pré-existentes e fora da lista editável desta fatia
```

### 1.6 Verificação independente do greedy (extra que o worker não fez)

O teste do worker compara o servidor contra uma referência construída **pelo próprio teste**. Para fechar essa lacuna, eu gerei o prompt por um caminho independente — o encoder Python do próprio pack — e decodifiquei greedy por um binário Rust diferente, `generate_cli`:

```bash
# (a) ids do prompt com o encoder Python do pack, tokenizer HF, thinking off
$PACK/encoding_qwen4.py::Qwen4ChatEncoder.encode(messages, add_generation_prompt=True,
                                                 enable_thinking=False).to_tokens()
-> prompt_ids = [248045,8678,198,24342,286,4879,369,716,310,974,13,248046,198,
                 248045,846,198,2427,494,799,310,16570,11,18101,539,73982,13,
                 248046,198,248045,74455,198,248068,248069]   (33 tokens,
                 cauda [198,248068,248069] — confere com o teste)

# (b) greedy independente (binário separado, argmax estrito estilo np.argmax)
cd engine && lockf -k /tmp/llmh-pack.lock ./target/release/generate_cli \
  --pack ~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed \
  --ids '<os 33 ids acima>' --n 16 --greedy
```

```text
{"greedy":true,"prompt_tokens":33,"generated_tokens":[16,11,220,17,11,220,18,11,220,19,11,220,20,11,220,21],"decode_steps":16,
 "decode_seconds_per_token":0.6167160495,"tokens_per_second":1.621491772122269}
```

**Ids idênticos aos 16 do servidor (non-stream e stream), 16/16.** O texto continua sendo `1, 2, 3, 4, 5, 6` (ids 16="1", 11=",", 220=" ", conferidos nos goldens `tokenizer_goldens.json` gerados do tokenizer real do pack, casos `[16,11,220,16,17,18]` de "Hello, 世界! 123" e "…[1,2,3]"). Decode 0,617 s/token, compatível com `S5b.decode.seconds_per_token=0.622` do ratchet.

## 2. Escopo e ausência de trapaça

| Verificação | Resultado |
|---|---|
| `git diff --name-status pre-S6d` | Só 3 arquivos rastreados: `engine/crates/server/src/bin/serve.rs` (permitido), `docs/benchmarks/ratchet.json` (permitido pelo COMMON item 12 / Emenda E2) e `docs/tasks/_runner/status.txt` (**runner**, não worker: o diff mostra as 2 linhas de log do runner) |
| Arquivos novos (untracked) | `engine/crates/server/tests/api_real.rs` e `docs/tasks/TASK-002-artifacts/dumps/v2/compare_S6d.json` — ambos da lista da fatia; mais `docs/tasks/_worker_reports/S6d.md` |
| Janela de trabalho do worker (mtime 23:00–23:40) | Só esses arquivos + logs do runner (`_logs/S6d-worker-*.log`, `_logs/ratchet.log`). Nenhum arquivo de outra fatia foi tocado S6b/S6c/S5b intactos |
| `#[ignore]` indevido | Nenhum: o único `#[ignore]` é o `real_server_matches_s5b_greedy_stream_and_non_stream`, que carrega o pack (63 s, 9 GB) — exatamente o caso previsto no plano; rodou verde no gate com `--ignored` |
| Teste vazio / tautológico | O teste exercita HTTP real por TCP (`http_request`), desserialização chunked manual, roteador axum de produção (`app_with_config`), thread do motor, encoder real, sampler (`temperature=0`, `top_k=1`, `seed=7`), detokenizador incremental, uso e SSE. 45+ asserções/`ensure!` efetivos |
| Stub que finge passar | Nenhum: o servidor testado abre `Qwen4Model::open` real (mmap do pack) e o codec real; não há motor falso em nenhum ponto |
| Limiar relaxado | `MAX_TOKENS=16` e `STARTUP_LIMIT_SECONDS=30.0` são os números do plano; o exigido é `assert_eq!(matched_tokens, 16)` (igualdade total de vetor em `assert_eq!(non_stream_ids, expected_ids)` e `assert_eq!(stream_ids, expected_ids)`), não `>=` |
| Valores hard-coded | Nenhum id esperado é fixo no teste: `expected_ids` vem da execução ao vivo; conferi que a lista `[16,11,220,…]` só existe no JSON de saída ( artefato ) e não como entrada |
| Cópia da referência como saída | Descartada pela verificação independente 1.6 (prompt vindo do encoder Python do pack, greedy vindo de outro binário Rust) |
| f32 materializado >64 MB / `RealEmbedLmHead::load` / `+1` em norms / campo `bits` do manifest | Não aplicável: a fatia só muda o `bin/serve.rs` e o teste; nenhuma leitura nova de pesos foi introduzida (o `Qwen4Model` é o da S5b) |
| Ollama / llama-server / `local.mtplx.qwen4` | Nada disso aparece no log do worker (`docs/tasks/_logs/S6d-worker-230007.log`); nem foi iniciado por mim |
| `compare_S6d.json` | Presente, com `pass:true`, os 16 ids das três fontes e o startup medido |

Fidelidade à referência: a tabela §3 não tem linha S6d (o worker registrou isso e a S6b também), portanto não há pontos de fidelidade MTPLX a conferir nesta fatia. O que era constitutivo — prompt de chat com thinking off, stops de `generation_config.json` e o caminho greedy do S5b — foi verificado na seção 1.6 contra o encoder do pack e contra um greedy de binário distinto.

## 3. Critérios de aceite, um a um, com evidência minha

| # | Critério do plano (seção S6d) | Evidência | ok/falha |
|---|---|---|---|
| 1 | Gate oficial: `lockf -k /tmp/llmh-pack.lock cargo test --release -p server --test api_real -- --ignored --nocapture` | Exit 0, 1 passed, 0 failed (seção 1.1) | ok |
| 2 | Teste sobe server em porta efêmera e faz `POST /v1/chat/completions` com `temperature=0`, `max_tokens=16`, stream e non-stream, thinking off | `api_real.rs:341-359` (bind `127.0.0.1:0`, `ensure!(address.port() != 0)`), body em `completion_request()` com `temperature:0, top_k:1, seed:7, max_tokens:16, enable_thinking:false, stream` | ok |
| 3 | Os tokens gerados batem com o greedy da S5b para o mesmo prompt | **16/16 ids idênticos** non-stream e **16/16** stream contra a referência S5b-style do teste; e 16/16 contra o oráculo independente da seção 1.6 (`generate_cli`, argmax estrito). `S6b.greedy.matched_prefix=32` segue no ratchet | ok |
| 4 | SSE válido terminando em `[DONE]` | `sse.ends_with("data: [DONE]\n\n")`, `frames.last() == "[DONE]"`, contagem de `[DONE]` == 1, cada frame `data:` com JSON válido (12 payloads + role + finish `length` + usage), nenhum payload com `error` | ok |
| 5 | Startup do server (até `/health` responder) < 30 s, com registro do tempo | **0,049435416 s** (limite 30,000000 s) no meu gate; 0,049118042 s na corrida do worker; gravado em `compare_S6d.json` e na métrica `S6d.server.startup_seconds` | ok |
| 6 | `cd engine && cargo test --workspace` verde | 104 passed, 0 failed, 30 ignored (só pack) — seção 1.2 | ok |
| 7 | `ratchet.py check` sem REGRESSION (Emenda E2) | `RATCHET OK`, exit 0; `S6d.server.startup_seconds` "improved" — seção 1.4 | ok |
| 8 | Métricas novas registradas em `ratchet.json` com direction/best medidos (COMMON item 12) | `S6d.api.greedy_matched_tokens` (max, best 16) e `S6d.server.startup_seconds` (min, best 0,0507878) adicionadas, com o arquivo de origem apontando para `compare_S6d.json` | ok |
| 9 | Integração com o motor real em `bin/serve.rs` (substituir MockEngine) | `serve.rs:38` `Qwen4Model::open(&pack)` (Bf16Emu, o default de `model40.rs:52-54`); `MockEngine` removido; encoder e stops reais mantidos; porta 0 informa `listener.local_addr()` e o tempo até o bind | ok |

Critérios adicionais que a spec da fatia implicava e que também medi:

| # | Item | Evidência | ok/falha |
|---|---|---|---|
| 10 | Um único modelo carregado por vez (teto de RAM) | A referência é aberta, usada e `drop(reference_model)` **antes** de abrir o motor do servidor (`api_real.rs:335,345`); RSS de pico do gate 9,12 GB | ok |
| 11 | Thinking off → 0 reasoning tokens e sem `reasoning_content` | `assert_usage` exige `reasoning_tokens == 0`; ausência de `message.reasoning_content` e de deltas `reasoning_content` no SSE | ok |
| 12 | Usage real | `usage.prompt_tokens == 33`, `completion_tokens == 16`, `total == 49` em non-stream e no evento de usage do SSE | ok |
| 13 | `finish_reason=length` com 16 tokens sem stop | Garantido por `ensure!(expected_ids.iter().all(|t| !stops.contains(t)))` antes de comparar — os 16 ids gerados são realmente observados no codec (decorador registra no limite de detokenização), não só o texto | ok |

## 4. Por que a referência do teste não é uma prova circular

A referência do `api_real.rs` usa a mesma `Qwen4Model` do servidor, então sozinha não detectaria um erro comum aos dois. Eu a fechei por duas pontas independentes: (i) o prompt de 33 tokens e a cauda `[248068,248069]` vêm do **encoder Python do próprio pack**, não do Rust; (ii) os 16 tokens greedy vêm de **outro binário** (`generate_cli`, `argmax` estrito, `LmEngine` direto), também não do caminho do servidor. Os três conjuntos de ids coincidem exatamente, e o texto resultante ("1, 2, 3, 4, 5, 6") é consistente com os goldens de tokenizer gerados do pack.

## 5. Problemas encontrados (nenhum bloqueia o aceite)

| ID | Severidade | Local | Problema | Correção exigida/recomendada |
|---|---|---|---|---|
| P1 | Baixa | `engine/crates/server/tests/api_real.rs:554,556` | `"sse_done": true` e `"pass": true` no artefato `compare_S6d.json` são literais, não derivados das asserções que os justificam | Tornar os dois campos derivados de booleanos capturados durante a validação, para que o artefato seja autodescritivo. Hoje não há risco de falso PASS: o JSON só é escrito depois de todas as asserções (`api_real.rs:537-557`) |
| P2 | Baixa | `docs/tasks/TASK-002-artifacts/dumps/v2/compare_S6d.json` | A convenção "todo teste de paridade imprime `{"test","tensor","rel_l2","max_abs","cos","pass"}`" não é preenchida: a S6d é paridade **comportamental** e imprime `kind:"behavioral_token_parity_not_tensor_parity"` sem `rel_l2` | Manter como está (a tabela §3 não tem linha S6d e não há tensor comparado) e conservar o campo `kind` declarando a natureza — o worker já fez isso |
| P3 | Baixa | `docs/benchmarks/ratchet.json` (métrica `S6d.server.startup_seconds`, `eps=0.05`) | Tolerância de 50 ms sobre uma métrica de ~50 ms é ±100% relativo; um startup 2× pior passaria | Apertar para ~0,01 s quando o S8 medir startup com a máquina ociosa (Emenda E2 item 3 pede N≥3 e mediana) |
| P4 | Baixa | `engine/crates/server/tests/api_real.rs:335,361` | A referência e o servidor compartilham o mesmo motor; o teste sozinho não pega erro sistemático comum aos dois | Mitigado pela minha verificação independente (seção 1.6). Para S7b/S8:(opcional) gravar os 33 ids do prompt vindo do encoder do pack como golden fixo, para detectar mudança de prompt |
| P5 | Informativo | `engine/crates/server/tests/api_real.rs:377-381` | 0,049 s de startup reflete bind + `/health` com mmap preguiçoso: o custo real de carregar 9 GB de pesos é pago no primeiro request, não no startup | Registrar isso no ADR-003/S8 (medir "tempo até o primeiro token", não só até o bind) |

## 6. Resumo

Gate oficial verde por mim (exit 0, 16/16 ids em non-stream e stream, startup 0,049435416 s < 30 s), `cargo test --workspace` verde (104 passed, 0 failed), regressão release do server verde, `fmt`/`clippy` do `server` limpos, `ratchet.py check` sem REGRESSION. Os tokens do servidor batem com um greedy independente (outro binário Rust, prompt codificado pelo encoder Python do pack). Escopo conferido via `git diff pre-S6d` e mtimes: só `bin/serve.rs`, `tests/api_real.rs`, `compare_S6d.json`, `ratchet.json` (sanção do COMMON/E2) e o relatório. Nenhuma trapaça detectada; P1–P4 são de severidade baixa e não violam o aceite.

VERDICT: PASS