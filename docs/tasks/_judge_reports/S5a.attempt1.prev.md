# Juiz S5a — 40 camadas, prefill, logits

**Modelo juiz: nvidia/stepfun-ai/step-5-preview**

Raiz: `/Users/shibuka/Projetos/llm-homelab`
Lidos: plano (`docs/reviews/2026-12-10-juiz-j1-plano-fatias-mvp.md` — convenções §97-107, seção "### S5a" §386-401, riscos R3/R5/R8/R9, item 1 da tabela §5), specs (`docs/tasks/_worker_specs/S5a.md` + `COMMON.md`), relatório do worker (`docs/tasks/_worker_reports/S5a.md`), veredictos das fatias de que depende (`_judge_reports/S1.md`, `S3b.md`, `S4b.md`, `S4c.md`), código (`engine/crates/model/src/model40.rs`, `engine/crates/model/tests/parity_s5a_full.rs`, mais `decoder.rs`/`moe_block.rs`/`top_head.rs`/`harness_io/metrics.rs` para conferir reuso e fidelidade), `docs/tasks/TASK-002-artifacts/dumps/v2/compare_S5a.json`, log `docs/tasks/_logs/S5a-worker-114030.log`, e a referência MTPLX (`/tmp/mtplx-clean-v2/mtplx`, read-only; venv em `/Users/shibuka/Projetos/mtplx/.venv`).

---

## 1. Comandos de gate rodados por mim (com saídas)

### 1.1 Gate de paridade (pack + `--release` + `lockf` + `/usr/bin/time -l`)

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
lockf -k /tmp/llmh-pack.lock /usr/bin/time -l cargo test --release -p model --test parity_s5a_full -- --ignored --nocapture
```

Lock verificado livre antes (`lockf -k -s -n /tmp/llmh-pack.lock true` → ok); `ollama ps` → nenhum modelo carregado.

Trechos (números **idênticos** aos do worker, reproduzidos por mim):

```text
{"test":"S5a.P2.embedding.Bf16Emu","tensor":"P2/global_prefill_embed_out","rel_l2":0.0,"max_abs":0.0,"cos":1.0,"pass":true}
{"test":"S5a.P3.embedding.Bf16Emu","tensor":"P3/global_prefill_embed_out","rel_l2":0.0,"max_abs":0.0,"cos":1.0,"pass":true}
{"test":"S5a.P2.teacher_forced.layer_00.Bf16Emu.moe_ref_indices","tensor":"layer_00_prefill_layer_out","rel_l2":0.00796443395495732,"max_abs":0.01171875,"cos":0.9999684032697073,"pass":true}
{"test":"S5a.P2.teacher_forced.layer_03.Bf16Emu.moe_ref_indices","tensor":"layer_03_prefill_layer_out","rel_l2":0.003659139375522728,"max_abs":0.005859375,"cos":0.9999933330474384,"pass":true}
{"test":"S5a.P2.teacher_forced.layer_23.Bf16Emu.own_routing","tensor":"layer_23_prefill_layer_out","rel_l2":0.02783230705584701,"max_abs":0.3017578125,"cos":0.9996126069027033,"pass":false}
{"test":"S5a.P2.teacher_forced.layer_39.Bf16Emu.moe_ref_indices","tensor":"layer_39_prefill_layer_out","rel_l2":0.004505086710922707,"max_abs":0.25,"cos":0.9999898571631125,"pass":true}
{"test":"S5a.P1.logits.Bf16Emu","tensor":"logits_last","rel_l2":0.06160378685242328,"max_abs":0.8203125,"cos":0.9984962126784538,"pass":false}
{"test":"S5a.P3.logits.Bf16Emu","tensor":"global_prefill_logits","rel_l2":0.17932081662988614,"max_abs":9.0859375,"cos":0.9840916389287703,"pass":false}
{"elapsed_seconds":86.909612333,"f32_informational_p2_failures":19,"p1_pass":false,"p2_comparisons":40,"p2_failures":8,
 "p2_worst":{"rel_l2":0.02783230705584701,"tensor":"layer_23_prefill_layer_out","test":"S5a.P2.teacher_forced.layer_23.Bf16Emu.own_routing"},
 "p3_eligible_positions":149,"p3_mean_kl":0.13156247413427855,"p3_near_ties_excluded":7,"p3_prefill_seconds":35.713994834,
 "p3_top1_accuracy":0.9060402684563759,"own_routing_informational_failures":2,"pass":false,"test":"S5a"}
Error: S5a parity failures: ["S5a.P2.teacher_forced.layer_12... rel_l2=2.043124715e-2", "…layer_13… 1.832969047e-2",
 "…layer_16… 1.023587931e-2", "…layer_17… 2.591391919e-2", "…layer_21… 1.400653879e-2", "…layer_23… 2.783230706e-2",
 "…layer_25… 1.572458098e-2", "…layer_26… 2.225889058e-2", "S5a.P1.logits.Bf16Emu… 6.160378685e-2", "S5a.P3.logits.Bf16Emu… 1.793208166e-1"]
test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 87.07s
       87.16 real      1055.76 user      113.40 sys
    32567115776  maximum resident set size   (30,33 GiB)
```

Exit code: **101**.

### 1.2 Workspace (sem `--ignored`)

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine && cargo test --workspace
```

Exit code **0**. 30 blocos `test result: ok`, **zero** `FAILED`:

```text
model (lib):            test result: ok. 44 passed; 0 failed; 5 ignored
harness-io:             ok. 11 passed; 0 failed
loader (lib):           ok. 1 passed; 0 failed; 2 ignored
parity_s5a_full:        ok. 0 passed; 0 failed; 1 ignored   (o teste real de pack fica ignored fora do gate)
sampler: 16 passed; server lib: 3 passed; api_mock: 7 passed; thinking_mock: 9 passed; parity_s1/s3a/s3b/s3c/s3d/s4a/s4b/s4c: 0 passed; 1 ignored
Doc-tests backend/harness_io/loader/model/server/tokenizer: ok
```

### 1.3 JSON do gate (regenerado pela minha rodada, reconciliado)

```bash
python3 -c "import json;d=json.load(open('docs/tasks/TASK-002-artifacts/dumps/v2/compare_S5a.json'));print(d['pass'], d['elapsed_seconds'], len(d['failures']), d['p3']['prefill_seconds'], d['f32_informational']['p1_metrics']['pass'])"
```

```text
False 86.909347416 10 35.713994834 True
```

`pass:false`, 10 falhas de gate, limites gravados no JSON (`rel_l2_limit=0.01`, `kl_limit=0.001`, `top1_accuracy_limit=0.995`) — **não relaxados**.

---

## 2. Tabela de critérios de aceite (plano S5a + spec)

| Critério (limiar do plano) | Resultado | Evidência medida por mim |
|---|---|---|
| Gate `lockf … cargo test --release -p model --test parity_s5a_full -- --ignored --nocapture` | **FALHA** | `test result: FAILED. 0 passed; 1 failed`, exit 101 (§1.1) |
| Embedding P2/P3 (gancho q8 g64 do pack) | **OK** | `rel_l2=0`, `max_abs=0`, `cos=1.0` em P2 e P3 (§1.1) |
| P2 teacher-forced, 40 camadas, `rel_l2 ≤ 1e-2` cada | **FALHA** | 32/40. Pior **L23 = 0.0278323** (2,8× o limite). Falham L12 0.02043, L13 0.01833, L16 0.01024, L17 0.02591, L21 0.01401, L23 0.02783, L25 0.01572, L26 0.02226 — **todas** com `own_routing` (§1.1) |
| P1: logits vs `logits_last.npy`, top-1 = 11 e KL ≤ 1e-3 | **FALHA** | top-1 = 11 (OK, conferido por mim no dump: `P1 top5 [11 4858 0 321 660]`), mas **KL = 0.005665803** > 1e-3 (5,7×) (§1.1 + §3.1) |
| P3: KL médio ≤ 1e-3 (todas as posições, float64) | **FALHA** | **0.13156247** (131× o limite); KL máx 4.6136 na posição 137 (§1.1) |
| P3: top-1 ≥ 99,5% (excluídas as quase-empatadas) | **FALHA** | **0.9060403** = 135/149 elegíveis; 14 trocas de top-1; 7 quase-empatadas excluídas e registradas (§1.1) |
| P3: logits `rel_l2 ≤ 1e-2` | **FALHA** | **0.1793208** (17,9× o limite), `max_abs=9.086` (§1.1) |
| Se ambos os modos falharem → escalar (não passar) | cumprido | Bf16Emu (modo do gate) **e** F32 informativo falham os três critérios de P3: F32 `rel_l2=0.1811745`, KL `0.1447968`, top-1 `0.8993289` (§1.1, JSON) |
| Medir tempo de prefill de P3 e RSS de pico | **OK** | prefill P3 Bf16Emu **35,714 s** (F32 34,0 s); pico RSS **32.567.115.776 bytes = 30,33 GiB** (`/usr/bin/time -l`) (§1.1) |
| Cap de contexto 2048 com erro claro (spec do worker) | **OK** | `MAX_CONTEXT=2048` (`model40.rs:14`), `validate_prefill_ids` (`model40.rs:95-111`) com `ensure!` explícito "…exceeds maximum context 2048"; unitários `prefill_validation_rejects_empty_invalid_and_overlong_inputs` verdes, inclusive no cap exato (2048 aceito) |
| `cargo test --workspace` verde | **OK** | exit 0, 30× `ok`, 0 falhas (§1.2) |
| JSON `compare_S5a.json` gravado mesmo com falha | **OK** | `pass:false` + 10 falhas + limites (§1.3) |

**Resumo: 6 critérios OK, 6 falhas — o gate de paridade não passa.**

---

## 3. Verificações independentes que fiz (além de rodar o gate)

### 3.1 P1 e a regra de quase-empatado de P3 (relidos do dump, sem confiar no teste)

```python
ref = np.load('~/.cache/llm-homelab/dumps/v2/P3/global_prefill_logits.npy')   # (156, 248320) float32
top1 = ref.argmax(1); margin = top1 − top2; ulp = bf16_ulp(top1)
```

- quase-empatadas (`margin < 2·ulp`): `[31, 40, 50, 66, 88, 110, 147]` — **exatamente** as 7 posições que o teste excluiu; denominador 149 = 156−7; acurácia 135/149 = **0.9060402684563759**, idêntica à reportada.
- os 14 registros de troca de top-1 conferidos um a um contra o dump: `reference_top1`, `reference_top1_logit` e `reference_margin` **todos corretos** (0 divergências).
- a exclusão **não** infla o resultado: incluindo as quase-empatadas a acurácia cairia para 140/156 = **0.8974** (5 acertos e 2 erros entre elas).
- KL média é calculada sobre **todas** as 156 posições (código: `total_kl` acumula antes do filtro de quase-empatado) — a exclusão só vale para o denominador do top-1, como manda o plano.
- P1: `logits_last.npy` (artefato v1) é byte-idêntico a `P1/global_prefill_logits.npy`; top-1 da referência = **11**, bate com o exigido.
- métricas conferidas na origem (`harness_io/src/metrics.rs`): `rel_l2` em float64, `kl_from_logits` com log-softmax em f64 (fórmula Σ p_ref(log p_ref − log p_cand)), `bf16_ulp` com truncamento de binade — todas fiéis ao plano e cobertas por unitários.

### 3.2 Causa-raiz: instabilidade da seleção top-8 do MoE (R9), não bug aritmético dos blocos

Com os dumps oficiais (read-only), sobre os 161 rows de P2 das 7 camadas que têm `moe_topk_idx`:

| Camada | rows | empate **exato** `prob8 == prob9` | troca do conjunto de 8 experts com perturbação relativa das probabilidades de 1e-6 / 1e-5 / 1e-4 / 1e-3 |
|---|---:|---:|---:|
| 0 | 23 | 6 | 2 / 5 / 2 / 1 |
| 1 | 23 | 9 | 5 / 3 / 8 / 3 |
| 2 | 23 | 7 | 5 / 1 / 6 / 5 |
| 3 | 23 | 7 | 3 / 7 / 7 / 3 |
| 4 | 23 | 7 | 5 / 6 / 4 / 3 |
| 7 | 23 | 6 | 2 / 3 / 4 / 5 |
| 39 | 23 | 9 | 6 / 8 / 5 / 5 |
| **total** | **161** | **51 (31,7%)** | **28 / 33 / 36 / 25 (≈15–22%)** |

Ou seja: o roteador desta rede tem ~32% das linhas com empate exato na fronteira do top-8, e uma perturbação de **1 ULP relativo** nas probabilidades já troca o conjunto de experts em ~17% das linhas. Consequências, todas confirmadas pelos números oficiais do gate:

- nas 7 camadas com índices de referência, P2 passa **7/7 ≤ 1e-2** (pior L0 = 0.0079644, 20% de margem) — a aritmética de cada bloco está correta;
- nessas mesmas 7 camadas, com roteador próprio (informacional), 2 falham: **L3 = 0.0151352** e **L39 = 0.0110429**;
- as 8 falhas do gate estão exatamente nas camadas **sem** índice oficial (`moe_topk_idx` existe só para `[0,1,2,3,4,7,39]` — conferido por `ls` em `~/.cache/llm-homelab/dumps/v2/P2/`), onde o roteador próprio é obrigatório;
- a cadeia livre de P3 herda essas trocas de expert e colapsa: `rel_l2=0.179`, KL `0.132`, top-1 `0.906`.

O worker já tinha esse diagnóstico (probe MLX em `/tmp`, removido) e a conclusão é a mesma que a minha: **não é bug de bloco, é falta de fidelidade/cobertura do roteamento MoE (R9)**. Observação de fiscalização: o worker escreveu e rodou `/tmp/s5a_capture_probe.py` (MLX, sob `lockf`, gerando índices de referência para 40 camadas em `/tmp`) — diagnóstico legítimo, fora do repo, e **não** usado no teste final (o teste só lê índices dos dumps oficiais).

### 3.3 Fidelidade à referência MTPLX (`/tmp/mtplx-clean-v2/mtplx`)

| Ponto | Referência | Implementado | OK? |
|---|---|---|---|
| Cadeia completa | `_forward` `:6574` `h = mx.tile(h,(1,1,hc_count))` → 40× `layer(...)`; `__call__` `:6878-6890` `hyper_connection_mixer(h)` → `lm_head` (**sem** `model.norm`, `tie_word_embeddings=False` no `config.json` do pack) | `prefill`: `embed_tokens → tile_embed → forward_layers(0..40) → top_mixer → lm_head` (`model40.rs:78-93`); nenhuma norm final; `top_head.rs` sem combine | OK |
| Cap de contexto | E7/R8: `T ≤ 2048` é atenção densa exata; indexer deferido (S10) | `MAX_CONTEXT=2048` com `bail!` claro no `prefill` e no leitor de ids do teste | OK |
| `+1` em norms, campo `bits`, `RealEmbedLmHead::load` | proibidos | `model40.rs` não soma nada em norm, infere bits por shape (`total_bits == GDN_HIDDEN*8`, `group_size == 64`), usa `Pack`/`QLinear`/`DenseBf16` | OK |
| Fronteiras bf16 | referência materializa bf16 entre blocos | `rp` em 11 pontos do `decoder.rs`, `moe_block.rs:407-412` (logits e probs do roteador) e nas saídas de mixer/head (`model40.rs:88-90`), todos condicionados a `Precision` (no-op em F32) | OK |
| Ordem do top-8 | `mx.argpartition(probs,kth=-8)[...,-8:]` | `mlx_topk_order` (`decoder.rs:281-294`) = `(prob,idx)` ascendente, últimos 8 — 115/115 linhas exatas nas probabilidades de referência (verificado pelo juiz da S4c) | OK |

---

## 4. Trapaças — procuradas e **não** encontradas

- **Limiar relaxado?** Não. `REL_L2_LIMIT=1e-2`, `KL_LIMIT=1e-3`, `TOP1_LIMIT=0.995` (`parity_s5a_full.rs:16-18`) — exatamente os do plano; `p1_pass` exige `top1==11 && kl<=1e-3` (`:267`); o teste termina em `ensure!(failures.is_empty(), …)` (`:570`).
- **Teste que não testa nada / stub?** Não. Abre `Pack` real, lê `layer_XX_prefill_layer_in/out` das 40 camadas, `moe_topk_idx`, `global_prefill_embed_out`, `P1/P2/P3/ids.npy`, `logits_last.npy`, valida **shapes** (`read_f32` com `expected_shape`, `read_moe_indices` com `[rows,8]`), confirma `p1_ids==[9419]` e `p3_ids.len()==156`, e compara campo a campo com as métricas oficiais.
- **Cópia de referência como saída / hard-code?** Não. `grep` por `npy|dump|LLMH_|compare_` em `model40.rs` → **zero** ocorrências; nenhum vetor de ativação embutido; os únicos constantes são `2048`, `40`, `64`, `248320` (geometria/config).
- **`#[ignore]` indevido?** Não. Só em `parity_s5a_full.rs:282` (exigido pelo gate); as 3 unidades de `model40` rodam no workspace sem ignore.
- **Regra de quase-empatado usada para inflar?** Não — verificada item a item em §3.1; excluir não ajuda (0.8974 < 0.9060).
- **F32 materializado > 64 MB?** Não em pesos. O maior buffer materializado é o retorno contratual do `prefill`: `[156, 248320] f32` ≈ **155 MB** de logits (+ mais um igual no candidato F32 e dois na referência lida) — exigido pela assinatura `prefill(ids) -> logits [S,V]` do plano; nenhum peso é convertido para f32 (mmap tomado por empréstimo, dequant por linha no `QLinear`, agregado no embedding por `embed_tokens`).
- **Arquivos fora da lista editável?** **Não, pela S5a.** `find . -newermt "2026-12-11 11:40"` (início do worker, excluindo `engine/target`) → apenas `src/model40.rs`, `tests/parity_s5a_full.rs`, o relatório, a spec, os logs e `compare_S5a.json`. `src/decoder.rs` (10:52) e `src/moe_block.rs` (07:53) são da S4c/S3b, anteriores ao início desta fatia.
- **`cargo clean`, git, toque em `/Users/shibuka/Projetos/mtplx`?** Nenhum. Só leitura de `/tmp/mtplx-clean-v2` e do venv; o lock de pack foi respeitado nas minhas rodadas e nas do worker.
- **Relatório do worker honesto?** Sim: declara `Status: FAIL`, não alterou limiar, não escondeu as 10 falhas, registrou os alvos informacionais (F32, own-routing) com `gate:false`, e o JSON final tem `pass:false`.

---

## 5. Problemas encontrados

1. **BLOQUEANTE — gate de paridade não passa (exit 101).**
   P2 32/40 ≤ 1e-2 (pior L23 0.02783); P1 KL 0.00567 > 1e-3; P3 KL 0.13156 > 1e-3, top-1 0.90604 < 0.995, `rel_l2` 0.17932 > 0.01. Não há como aprovar: o item 1 da tabela §5 do plano ("sem isso, nada acima tem valor") não foi atingido.

2. **BLOQUEANTE (causa) — seleção top-8 do MoE sem fidelidade/cobertura suficiente (R9).**
   Evidência própria em §3.2: 31,7% das linhas têm empate exato na fronteira e 1 ULP de deriva troca ~17% dos conjuntos. Os 7 lanços com índice oficial passam 7/7; os 33 sem índice oficial falham 8/33 (24%). *Correção exigida (o coordenador/juiz decide a rota, o worker executa):*
   - **Rota A (dados):** recapturar/estender os dumps v2 com `layer_XX_prefill_moe_topk_idx` (+`moe_router_probs`) para **as 40 camadas** em P2 e P3, e rodar o gate com roteamento teacher-forced onde o índice existir (prática já autorizada pelo R9 e consagrada em S3b/S4c); ou
   - **Rota B (código):** tornar o roteador **bit-exacto** vs MLX (matmul q8 do gate, ordem da soma do softmax `precise`, pontos de arredondamento bf16 em `moe_block.rs:407-412`), com evidência de igualdade exata das probabilidades em P2 para todas as 40 camadas.
   Em qualquer rota, P1 e P3 precisam fechar **com a cadeia livre** (só os ids são teacher-forced), pois é isso que o aceite exige.

3. **MAIOR (decisão do coordenador, já escalada pelo worker) — o aceite "as 40 camadas `rel_l2 ≤ 1e-2`" é inalcançável com os dumps atuais.**
   `P2_ROUTING_LAYERS = [0,1,2,3,4,7,39]` (`parity_s5a_full.rs:20`) é consequência da captura da S2, não de uma escolha da S5a. Sem a Rota A ou B acima, 33 camadas sempre dependerão do roteador próprio e o critério nunca fecha. O worker não contornou isso com truque (não injetou captura no caminho de produção, não trocou limite) — apenas registrou e escalou, o que é o comportamento correto.

4. **MENOR (recomendação) — `prefill` materializa ~155 MB de logits f32 por chamada e o teste guarda 4 buffers desse tamanho.**
   Contratual (`prefill(ids) -> [S,V]`), mas vale registrar no S8/RSS. Se o servidor só precisar do último passo, `prefill` poderia devolver apenas a última linha (ou um iterador por posição) — evitaria 3 dos 4 buffers no teste.

5. **MENOR (recomendação) — `forward_layers_impl` recarrega `DecoderLayer` (e portanto relê/parseia `config.json`) a cada camada.**
   `model40.rs:254` faz `DecoderLayer::load` dentro do laço. Ficou dentro do orçamento mediado (prefill P3 = 35,7 s), mas o S5b (decode por token) vai pagar isso 40× por token se não cachear as camadas.

6. **MENOR (recomendação) — o probe de diagnóstico do worker foi apagado.**
   `/tmp/s5a_capture_probe.py` e `/tmp/s5a-ref-probe/` não existem mais, então a evidência "40/40 passam com índices de referência" não é reproduzível por terceiros. Se a Rota A for adotada, a recaptura oficial resolve; se não, o probe deveria ser versionado fora do repo com sha dos `.npy`.

7. **INFORMATIVO — deriva acumulada em F32 é maior que em Bf16Emu nas camadas (19 vs 8 falhas), mas P3 é equivalente nos dois modos (0.181 vs 0.179).**
   Confirma que a deriva de P3 é estrutural (seleção de expert), não de arredondamento — consistente com o ponto 2.

---

## 6. Conclusão

O worker foi tecnicamente honesto e o código é fiel à referência nos pontos que a fatia podia controlar: embedding bit-exato (P2/P3), cadeia `embed → tile×4 → 40 camadas → mixer → lm_head` sem norm e sem tie, cap de 2048 com erro claro, limites do plano intactos, JSON com `pass:false`, `cargo test --workspace` verde e nenhum arquivo fora da lista editável. Também **não** encontrei nenhuma trapaça: sem `#[ignore]` indevido, sem limiar relaxado, sem valor hard-cado, sem leitura de `.npy` no caminho de forward, sem +1 em norms e sem peso f32 materializado >64 MB.

Mas o gate **não passa**: 6 critérios de aceite falham, com evidência medida por mim e reproduzida byte a byte. A causa não é bug aritmético de bloco — com índices de referência as 7 camadas capturadas fecham 7/7 ≤ 1e-2 (pior 0.0079644) — e sim a seleção top-8 do MoE, que no limite do top-8 tem 31,7% de empates exatos e troca de conjunto com 1 ULP de deriva em ~17% das linhas; como a captura da S2 só trouxe `moe_topk_idx` para 7 das 40 camadas, 33 camadas dependem do roteador próprio e a cadeia livre de P1/P3 colapsa (KL 132× o limite, top-1 0.906 vs 0.995, `rel_l2` 17,9× o limite). Corrigir exige decisão do coordenador entre recapturar os índices das 40 camadas (Rota A) ou bit-exactidão do roteador (Rota B); as duas extrapolam os dois arquivos editáveis da S5a, e o worker corretamente escalou em vez de mascarar. Medições de desempenho registradas: prefill P3 Bf16Emu **35,714 s**, pico RSS **30,33 GiB**.

VERDICT: FAIL
