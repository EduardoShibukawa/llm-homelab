# IDXm — prefill em lote com o indexer QSA em produção (relatório do worker)

Worker: Claude Opus 5.5 (Orca, dispatch ctx_20d7c2bf3bd1, task_2873dd5a7def). Base de comparação: `pre-IDXm` = 254a562.
Tudo sem commit (o coordenador integra). Sem push, sem edição de `docs/benchmarks/ratchet.json`.

## 1. Resumo

- **Causa da regressão de TTFT 1K (1,77 s → 8–11 s):** o commit `85be718` (IDXc) fez o prefill em lote com indexer passar por `BlkQsa::forward_rows`. Ali as projeções Q/K/V/gate/o usavam o matmul de referência da V7 (qmm ingênuo, ~0,6 s por camada QSA por chunk de 1024 linhas). Com 10 camadas QSA, isso dá ~6 s por chunk. A hipótese do estudo (gather do PLE no host serializado com a GPU) foi descartada por medição: o encode do host é ~20 ms por chunk.
- **Correção:** `prefill::qsa_layer_sparse`:
  - projeções, normas, RoPE e append da V12;
  - indexer (pool + seleção top-512 blocos);
  - atenção:
    - densa da V12 enquanto `kv_len ≤ 2048`, com o pool do indexer atualizado mesmo assim;
    - esparsa (`k_attn_sparse_gqa_shared`) acima de 2048 chaves.
- **Resultado no servidor (A/B alternado, mesma janela):** TTFT novo/base = **0,16** em 1K, **0,155** em 8K e **0,158** em 32K, ou seja ~6,3× mais rápido. Decode: tok/s e drafted/steps equivalentes em 1K. Em 8K/32K, ms/passo ficou +3% na mediana dos dois A/Bs, com efeito misto por servidor; fica em aberto para o juiz (§7.3). Pico de memória 19,08 → 18,50 GB. 0 erros/SIGKILL em 3 servidores × 4 requisições a 32K.
- **Metas absolutas (1,5 / 10 / 45 s):** não as declaro atingidas. Ver §6. As medianas da janela do A/B são 1,61 / 11,69 / 47,2 s, com a GPU ocupada a ~1120–1260 MHz (máx. 1380). Em medição anterior, com clock mais alto, foram 1,34 / 9,6 / 41,6 s. Depois da semeadura MTP em lote (§7), o A/B curto alternado deu 1K 1,378 s (novo/base 0,149) e 8K 11,20 s (novo/base 0,161), com clock de 1167–1284 MHz (§7.3).
- **Paridade:**
  - gates V12/V17 verdes;
  - gates novos do indexer verdes (camadas vs oráculo CPU e MLX nos limiares da V12; seleção exata vs CPU; atenção esparsa vs oráculo f64);
  - E1(b) pós-prefill contra M=1 diverge em 8K/32K. É pré-existente (legado igual ou pior) e foi aceito pelo coordenador. Isolamento em §5.

## 2. Arquivos alterados (fatia da IDXm)

| Arquivo | O quê |
|---|---|
| `engine/crates/gpu/src/prefill.rs` | `qsa_layer_sparse` (V12 + indexer + densa ≤2048 / esparsa >2048); `PrefillWorkspace::with_indexer` (scratch do indexer de posse do prefill); `prefill_chunk()` (`LLMH_PREFILL_CHUNK`, 128..4096, padrão 1024); ordenação MoE paralela (3 kernels) com volta serial por `LLMH_IDXM_SERIAL_MOE_SORT=1`; marcadores de perfil; `teacher_forced_layer_e7_sparse`; flags experimentais de isolamento (desligadas por padrão) |
| `engine/crates/gpu/kernels/k_prefill_attn.metal` | `k_prefill_moe_count/offsets/scatter` (ordenação MoE paralela); staging do `k_prefill_moe_sort` de 4 para 16 KB |
| `engine/crates/gpu/kernels/k_index.metal` | `k_attn_sparse_gqa_shared`: um threadgroup por (linha, kv_head) com as 8 cabeças de query (simdgroups), K/V do bloco em threadgroup memory. Aritmética por cabeça idêntica à do `k_attn_sparse_gqa` (bit_diffs = 0) |
| `engine/crates/gpu/src/k_attn.rs` | `sdpa_sparse_gqa_shared` |
| `engine/crates/gpu/src/k_index.rs` | `indexer_step_with` (projeção injetável) e `indexer_pool_only_with` (só pool, sem seleção); remoção do buffer `partials` não usado; checagem bit a bit do kernel shared no bench |
| `engine/crates/gpu/src/blk_qsa.rs` | `attach_indexer_with_capacity`; `prefill_sparse_attention`; `prefill_indexer_pool_only`; `idxm_stage` (perfil por estágio com `LLMH_IDXM_PROFILE_QSA=1`) |
| `engine/crates/gpu/src/metal_engine.rs` | laço de chunks usa `qsa_layer_sparse`; workspace do indexer por camada reduzido a 4 linhas (decode/verify); chunk único até chunk + 127 linhas; `LLMH_IDXM_LEGACY_QSA=1` volta ao caminho anterior; `idxm_indexer_snapshot` (testes) |
| `engine/crates/gpu/src/spec.rs` | semeadura MTP em grupos (64 linhas/CB pelo plano) e depois em lote (§7), com `LLMH_IDXM_MTP_SEED_PLAN=1` para voltar ao plano por linha; `set_batched_prefill`; trace `LLMH_V17_TRACE` e impressão digital do cache `LLMH_IDXM_SEED_FINGERPRINT` |
| `engine/crates/server/src/engine_thread.rs` | trace `IDXm server reset+prefill=` sob `LLMH_V17_TRACE` |
| `engine/crates/gpu/tests/idxm_prefill.rs` (novo) | gates do indexer em lote (§4) |
| `engine/crates/gpu/tests/idxk_spec_identity.rs` | hash esperado `f3fdf74321a79fb7`; exige `56e71f8c2d52a7a1` com `LLMH_IDXM_LEGACY_QSA=1` (autorizado pelo coordenador, msg_2ae8a42d907f) |

Artefatos:
- Doc de benchmark: `docs/benchmarks/2026-12-16-idxm-batched-prefill.md`
- `docs/tasks/TASK-003-artifacts/compare_IDXm_{indexer_layers,long_layer,engine,e1b,e1b_legacy,e1b_extra_new,e1b_extra_legacy,e1b_var_sparse,e1b_var_mlxproj}.json`
- `bench_IDXm.json`
- `ratchet_pending/IDXm.json`

A bateria de gates também regravou `compare_V*.json`, `bench_V*.json` e `ratchet_pending/V*.json` (V9, V11b, V12, V13b, V14, V15), com saída das execuções legítimas desta tarefa. O `compare_V12_layers.json`, sobrescrito por uma execução de 10 camadas, foi restaurado do HEAD.

## 3. Diagnóstico (passo obrigatório)

### 3.1 Decomposição do TTFT antes da correção

- **Medição:** servidor 1K (~1035 tokens), `LLMH_IDXM_PROFILE_QSA=1`, que sincroniza por estágio e por isso só serve para proporções.
- **Antes:** TTFT ~8,2 s, dominado pelas 10 camadas QSA em `forward_rows` com indexer. As projeções no qmm de referência custavam ~0,6 s por camada.
- **Bisseção:** `pre-IDXc` 1,77 s → `85be718` 8–11 s. O commit ligou o indexer no prefill em lote pelo `forward_rows`. A hipótese do PLE no host não se confirmou (encode ~20 ms/chunk).

### 3.2 Perfil por estágio de um chunk de 1024 linhas depois da correção (soma ~1,16 s de GPU)

| Estágio | ms | % |
|---|---|---|
| moe.gate_up | 329 | 28,3 |
| gdn.in_proj | 166 | 14,2 |
| moe.down | 130 | 11,2 |
| gdn.scan | 72 | 6,2 |
| hc.down | 64 | 5,5 |
| hc.up | 57 | 4,9 |
| gdn.out_proj | 56 | 4,8 |
| moe.sort (antes da ordenação paralela) | 44 | 3,7 |
| qkv_proj (10 QSA) | 42 | 3,6 |
| moe.shared | 37 | 3,1 |
| sparse_attn / densa | 35 | 3,0 |
| gdn.conv_l2_gates | 26 | 2,2 |
| gate_o_proj | 20 | 1,7 |
| indexer (project_qk + score + topk + pool) | ~5 | 0,4 |

Os GEMMs grandes rodam a ~7–9 TFLOPS. Acima de 2K de contexto, a atenção esparsa custava ~170 ms por chunk antes do kernel `shared`, que tirou −28% no prefill 8K real.

### 3.3 Decomposição do TTFT no servidor depois da correção (trace `LLMH_V17_TRACE`)

| Prompt | tronco | semeadura MTP (antes de §7) | reset+prefill | TTFT cliente |
|---|---|---|---|---|
| 1K (1034 tok) | 1470 ms | 172 ms (GPU 150) | 1642 ms | 1,644 s |
| 8K (8089 tok) | 11450 ms | 254 ms (GPU 225, 1536 linhas na janela MTP) | 11702 ms | 11,71 s |

## 4. Gates

### Bateria (`/tmp/idxm/gates/status.txt`, AC, `lockf`, `--test-threads=1`)

- **PASS:**
  - `workspace` (`cargo test --workspace`)
  - `idxb_sparse`, `idxc_plan`, `v9_e2e`, `v11b_fused`, `v13b_mtp`, `v14_verify`, `v15_spec`
  - `idxg_long_mtp long_context`, `v12_prefill`, `v17_prefill`, `idxj_verify_identity`
- **`idxk_spec_identity`:** falhou na bateria só pelo hash. Depois da atualização autorizada passa nos dois modos:
  - novo: total `f3fdf74321a79fb7`;
  - `LLMH_IDXM_LEGACY_QSA=1`: total `56e71f8c2d52a7a1`.
- **`idxm_prefill`:** na bateria original, 3 de 4 PASS; o `idxm_e1b_post_prefill` falhava em 8K/32K (divergência pré-existente, ver §5). Depois do ajuste da §10 (pedido do coordenador, task_dacce04d8341), 4 de 4 PASS.

### Gates novos (`tests/idxm_prefill.rs`)

- **`idxm_indexer_layer_parity`:**
  - 10 camadas QSA, dumps P3;
  - vs CPU teacher-forced ≤ 2e-3 e vs MLX ≤ 1e-2 (limiares V12), determinístico;
  - números idênticos aos da V12 porque a atenção é a densa da V12 até 2048 chaves;
  - PASS.
- **`idxm_indexer_long_layer`:**
  - camada 3, 4096 tokens, entrada sintética;
  - seleção top-k idêntica ao `select_blocks` da CPU (0 linhas diferentes);
  - atenção esparsa vs oráculo f64 mascarado 8,96e-7 (limite 1e-5);
  - determinístico, cursor igual;
  - lote vs M=1 5,6e-3, informativo como na V12 E7;
  - PASS.
- **`idxm_indexer_engine_gate`:**
  - P3 e prefill_8k;
  - determinístico, top-1 igual ao M=1 (e ao MLX em P3), cursor do indexer igual;
  - rel_l2 dos logits vs M=1: 0,326 (P3) e 0,346 (8K), informativo; V12 registra 0,329 e o piso MLX é 0,364;
  - PASS.

### Semeadura MTP em lote (§7)

- `idxk_spec_identity` PASS nos dois modos (seed em lote e plano), total `f3fdf74321a79fb7`, impressões digitais do cache MTP idênticas.
- Demais gates em §7.2.

## 5. E1(b) pós-prefill e isolamento

**Como se mede:** saída greedy de 64 tokens depois do prefill em lote contra depois do prefill M=1, ambos com indexer. "token" é o primeiro token divergente e "margem" é a margem top1−top2 do M=1 nesse ponto. O limite de 2 ULP bf16 é 0,25.

### 5.1 Prompts originais (depth 0 e depth 2 idênticos em todas as linhas)

| Prompt | Tamanho | Novo: token / margem | Legado: token / margem | depth 2 drafted/steps (novo) |
|---|---|---|---|---|
| decode_1k | 1025 | 0 / 0,0 (empate; passa) | 0 / 0,0 | 38/34 |
| code | 5365 | exato | exato | 38/32 |
| prefill_8k | 8079 | 7 / 0,625 | 7 / 0,625 | 40/36 |
| prefill_32k | 32252 | 11 / 1,625 | 25 / 0,5 | 39/35 |

### 5.2 Prompts longos extras e variantes (depth 0)

Os prompts extras foram montados de conteúdo do repositório em `pre-IDXm`:
- texto: ADRs/specs, benchmarks e relatórios;
- código: `model/src/*.rs` e `gpu/src/{plan,verify,spec,metal_engine}.rs`.

| Prompt | Tamanho | Modo | Token | Margem |
|---|---|---|---|---|
| prefill_32k | 32252 | novo | 11 | 1,625 |
| prefill_32k | 32252 | legado | 25 | 0,5 |
| prefill_32k | 32252 | novo + esparsa também <2048 (`LLMH_IDXM_EXP_SPARSE_ALWAYS=1`) | 25 | 0,5 |
| prefill_32k | 32252 | novo + projeções do caminho MLX (`LLMH_IDXM_EXP_MLX_PROJ=1`) | 11 | 1,625 |
| text16k | 16023 | novo | 0 | 0,375 |
| text16k | 16023 | legado | 0 | 0,375 |
| code16k | 16023 | novo | 1 | 0,375 |
| code16k | 16023 | legado | 16 | 0,5 |
| text32k | 32023 | novo | 4 | 0,25 (passa) |
| text32k | 32023 | legado | 0 | 1,5 |
| code32k | 32023 | novo | 31 | 0,25 (passa) |
| code32k | 32023 | legado | 3 | 0,25 (passa) |
| prefill_8k | 8079 | novo / legado | 7 / 7 | 0,625 / 0,625 |

### 5.3 Critério do coordenador (msg_237b65674af2)

- **Mediana do token de divergência, 5 prompts longos:** novo [11, 0, 1, 4, 31] → **4**; legado [25, 0, 16, 0, 3] → **3**. Com o 8K: 5,5 contra 5. Passa.
- **Margem máxima:** novo 1,625 ≤ 2 × 1,5 (maior margem do legado, text32k) = 3,0. Passa.
- **Variantes:** só a troca para atenção densa abaixo de 2048 chaves move a divergência do 32K original de 25 para 11. A variante esparsa-sempre reproduz exatamente o legado; a de projeções MLX reproduz exatamente o novo.
- **Projeções:** neutras na saída, e são a causa do TTFT: a variante MLX-proj leva 294 s de prefill a 32K contra 45 s do novo.
- **Por que a esparsa-sempre não pode ser padrão:** reprova o gate de camadas da V12 contra o oráculo CPU (6,9e-3 > 2e-3).
- **Decisão do coordenador (msg_2e9e50eed3d5):** manter o novo como padrão; `LLMH_IDXM_LEGACY_QSA=1` volta ao caminho anterior.
- **Causa provável da divergência em geral:** qmm (lote) contra qmv (M=1), com rel_l2 ≈ 0,33 nos logits já no caminho denso (V12 0,329; piso MLX 0,364). Registrado em `DECISIONS.md` (856bd28).

## 6. A/B de servidor base × novo (32K incluso)

### Protocolo

- `run_decode.py v1`, porta 8116, `LLMH_QSA_INDEXER=1`, `LLMH_KV_CAP=32768`, `LLMH_SPEC_LOG=1`, AC.
- Ordem alternada: base_a, new_a, new_b, base_b, new_c (só 32K).
- N=3 + 1 warmup por contexto e servidor. Pico de memória pelo `/usr/bin/time -l`. Clock pelo `/tmp/idxl/gpufreq.py`.
- pmset "AC Power" no início e no fim de cada servidor.
- Dados em `bench_IDXm.json` (bruto por requisição, incluindo as linhas `spec:` com drafted/steps).

### Resultados

| Contexto | TTFT base (mediana) | TTFT novo (mediana) | novo/base | decode base tok/s | decode novo tok/s |
|---|---|---|---|---|---|
| 1K | 10,03 s | 1,613 s | **0,161** | 92,45 | 94,82 |
| 8K | 75,33 s | 11,69 s | **0,155** | 88,20 | 88,12 |
| 32K | 299,3 s | 47,24 s | **0,158** | 94,45 | 90,82 |

- **Clock** (média dos amostras com GPU ocupada > 50%): base_a 1120 MHz, new_a 1260, new_b 1123, base_b 1154, new_c 1128.
- **Medição anterior com clock mais alto** (observação, não meta atingida): novo 1,34 / 9,6 / 41,6 s. Nessa janela o próprio base também foi ~20% mais rápido (8,2 s a 1K).
- **Pico de memória (footprint):** base 19,08 GB; novo 18,48–18,50 GB.
- **32K:** 12 requisições em 3 servidores novos (new_a, new_b, new_c), 0 erros, 0 SIGKILL. O "1 signal" do `time -l` é o SIGTERM do encerramento.
- **Decode e drafted/steps:**
  - drafted/steps por requisição estão no bruto;
  - o 32K de new_a teve 73–85 tok/s com drafted 56–63 em 32–34 passos, e new_b 90–92. Atribuo ao ruído de clock (new_a teve o maior MHz médio, mas variou), não à IDXm;
  - o decode não passa pelo código alterado: o caminho de decode/verify é o mesmo, e o seed MTP é bit-idêntico.

## 7. Semeadura MTP em lote (pedido do coordenador, msg_a9674759540a)

### 7.1 Implementação (`spec.rs::seed_history_batched`)

- **Lote:** 128 linhas por command buffer, em 7 estágios capturados e agendados com `schedule_concurrent`, separados por barreira de memória.
- **Estágios em lote:** só os que não mudam de numérica com o número de linhas:
  - `embed_rows`;
  - RMSNorm deslocada por linha (`k_idxm_mtp_rms_norm_shifted_rows`, mesmo corpo do kernel de uma linha);
  - `fc_hidden` em Steel com rows = 4·n (o caminho por linha já usa Steel com rows = 4);
  - `tile`, `add`, norma de k, RoPE e append.
- **Estágios por linha (M=1):** `fc_embedding` (GEMV), leitura HC (GEMV; um workspace por linha, sem dependência entre linhas) e projeções k/v (qmv).
- **Barreiras:** necessárias porque o agendador rastreia hazards por `(buffer, offset)` exato e os estágios em lote e por linha usam vistas diferentes dos mesmos buffers.
- **Volta ao caminho anterior:** `LLMH_IDXM_MTP_SEED_PLAN=1` (plano por linha, 64 linhas/CB).

### 7.2 Paridade e aceitação

- Impressão digital FNV-1a dos K/V válidos do cache MTP (`LLMH_IDXM_SEED_FINGERPRINT=1`) idêntica entre lote e plano em todos os prompts do `idxk_spec_identity`: `43bc66639c663c12` (1024 linhas), `7723805eb7e1e522` (1033), `e4df279a34748b80` (1077).
- `idxk_spec_identity` PASS nos dois modos, total `f3fdf74321a79fb7`.
- Como o cache é bit-idêntico, a aceitação não muda por construção.
- Gates (`/tmp/idxm/gates/seed_status.txt`, AC):
  - `idxg_long_mtp long_context` PASS em lote e com `LLMH_IDXM_MTP_SEED_PLAN=1`, com a mesma impressão digital nas 1536 linhas da janela MTP (`64fded035c9a5f03`);
  - `v15_spec` PASS, critério (d): off 0,6763 contra MTPLX 0,7008 = 0,965×, e thinking_low 0,968×, ambos ≥ 0,95;
  - `v13b_mtp`, `v17_prefill`, `v14_verify` e `cargo test --workspace` PASS;
  - build release do servidor OK.
- **Padrão:** o lote fica ligado. A aceitação é igual por construção, e drafted/steps no servidor estão em §7.3.
- **`ratchet.py check`:** falha em V9.metal.peak_rss_gb, V9.metal.startup_s, V14.rollback_ms e V15.spec.tokens_per_step_thinking. Todos com o mesmo valor (ou melhor) já no HEAD, ou seja, pré-existentes e não causados pela IDXm. A V12 `state_over_mlx_floor` (1,519, informativa) também é igual ao HEAD.

**Custo da semeadura em 1K (1024 linhas):**

| Caminho | GPU | parede |
|---|---|---|
| Plano por linha | 143 ms | ~166 ms |
| Em lote | 35 ms | ~54 ms |

### 7.3 A/B curto 1K/8K base × novo (alternado, mesma janela)

Mesmo protocolo da §6, só 1K/8K, ordem base_a, new_a, new_b, base_b, com o binário novo já com a semeadura em lote. Dados em `bench_IDXm.json` → `ab2`.

| Contexto | TTFT base (mediana) | TTFT novo (mediana) | **novo/base** | decode base tok/s | decode novo tok/s |
|---|---|---|---|---|---|
| 1K | 9,262 s | 1,378 s | **0,149** | 93,14 | 94,90 |
| 8K | 69,40 s | 11,20 s | **0,161** | 98,41 | 89,12 |

- **Clock** (MHz médio com GPU ocupada): base_a 1292, new_a 1284, new_b 1167, base_b 1075.
- **Variação com o clock:** no servidor de clock mais alto (new_a, 1284 MHz) o novo fez 1,30–1,32 s em 1K e 10,3–10,9 s em 8K. No new_b, a 1167 MHz, fez 1,44–1,45 s e 11,2–11,9 s.
- **Metas:** não as declaro atingidas como gate. Nesta janela, 1K = 1,378 s fica abaixo de 1,5 s e 8K = 11,20 s fica acima de 10 s. Medição anterior em clock mais alto: 9,6 s em 8K, só como observação.
- **Erro no base:** o base_b teve 1 requisição 1K com erro do binário base ("tokenizer stream ended with an incomplete UTF-8 sequence" no corte de 64 tokens). Não é erro do caminho novo.
- **Pico de memória:** base 6,68 GB, novo 6,11 GB (prompts até 8K).

**Decode (ponto para o juiz):**
- **Por requisição:** drafted/steps estão no bruto e são equivalentes. Medianas somando os dois A/Bs:

  | Contexto | steps base / novo | drafted base / novo |
  |---|---|---|
  | 1K | 36 / 36 | 42,5 / 42 |
  | 8K | 37 / 38 | 41 / 40,5 |
  | 32K | 35,5 / 34 | 38,5 / 40 |

- **ms/passo (mediana dos dois A/Bs):**

  | Contexto | base | novo | diferença |
  |---|---|---|---|
  | 1K | 18,56 | 18,41 | — |
  | 8K | 18,31 | 18,85 | +2,9% |
  | 32K | 18,52 | 19,14 | +3,3% |

- **Por servidor o efeito é misto.** No A/B longo, o new_b (1123 MHz) fez 18,1–18,5 ms em 8K, igual ao base. No A/B curto, o new_b (1167 MHz) fez 19,1–20,5 ms.
- **tok/s em 8K:** empatou no A/B longo (88,1 contra 88,2) e ficou abaixo no curto (89,1 contra 98,4). Neste último, boa parte vem da variância de passos: o base teve duas requisições de 34 passos.
- **O que mudou no decode:** o caminho de decode/verify não foi alterado (seed bit-idêntico, mesmo plano). Muda só o estado KV depois do prefill em lote (numérica qmm, §5) e o tamanho do workspace do indexer de decode (1024 → 4 linhas). Não consigo afirmar "sem regressão" com essa variância: um efeito de ≤3% em ms/passo a 8K/32K fica em aberto.
- **Isolamento sugerido:** A/B no mesmo binário, novo contra `LLMH_IDXM_LEGACY_QSA=1`, só decode.

## 8. Flags de ambiente

| Flag | Efeito |
|---|---|
| `LLMH_IDXM_LEGACY_QSA=1` | prefill em lote com indexer pelo caminho anterior (`forward_rows`); hash idxk `56e71f8c2d52a7a1` |
| `LLMH_PREFILL_M1=1` | prefill M=1 (sem lote) |
| `LLMH_IDXM_MTP_SEED_PLAN=1` | semeadura MTP pelo plano por linha (sem o lote da §7) |
| `LLMH_IDXM_SERIAL_MOE_SORT=1` | ordenação MoE serial (single-TG) no prefill |
| `LLMH_PREFILL_CHUNK=<128..4096>` | tamanho do chunk do prefill (padrão 1024) |
| `LLMH_IDXM_PROFILE_QSA=1` | perfil por estágio (sincroniza a cada estágio; só diagnóstico) |
| `LLMH_IDXM_EXP_SPARSE_ALWAYS=1`, `LLMH_IDXM_EXP_MLX_PROJ=1` | variantes de isolamento da §5 (só teste; desligadas por padrão) |
| `LLMH_V17_TRACE=1`, `LLMH_IDXM_SEED_FINGERPRINT=1` | trace de TTFT por fase; impressão digital do cache MTP |

## 9. Desvios e pendências

- **Metas absolutas de TTFT:** não atingidas na janela do A/B (§6/§7.3). A razão novo/base (~0,16) é o número principal.
- **Decode em 8K/32K:** ms/passo +2,9% e +3,3% na mediana dos dois A/Bs, com efeito misto por servidor (§7.3). Sugestão: A/B só de decode no mesmo binário, novo contra `LLMH_IDXM_LEGACY_QSA=1`.
- **`idxm_e1b_post_prefill`:** 1K e código continuam exigindo E1(b) estrita. Em 8K/32K o teste virou guarda de regressão da divergência pré-existente aceita (§10). A E1(b) estrita nesses dois prompts continua não passando, e o teste imprime isso.
- **`sudo`/powermetrics indisponíveis:** clock pelo IOReport (`gpufreq.py`).
- **Proposta de tarefa nova (kernel MoE/GEMM)**, para o coordenador abrir a spec:
  - **Números:** pelo trace, um chunk de 1024 linhas custa ~1,16 s de GPU, distribuído assim:
    - moe.gate_up 28% (~330 ms);
    - gdn.in_proj 14% (~166 ms);
    - moe.down 11% (~130 ms);
    - hc.down+up ~10%;
    - gdn.out_proj ~5%.
  - **Limite atual:** os GEMMs já rodam a ~7–9 TFLOPS, ~65–80% do pico no clock observado (~1,1–1,26 GHz). O espaço é de ~15–25% nesses estágios; 8K ≤ 10 s exige ~13% a menos no tronco no clock desta janela.
  - **(a) MoE gate_up/down:** medir primeiro a ocupação do qmm agrupado por expert (M variável por expert; os experts com poucas linhas tendem a subocupar a GPU). Depois avaliar tiles maiores, double-buffer dos pesos 4-bit em threadgroup memory e fundir gate+up+SwiGLU num só kernel, evitando escrever e reler a saída intermediária.
  - **(b) gdn.in_proj:** um qmm só para as projeções concatenadas, com saída já no layout do conv/scan.
  - **(c) hc.down/up:** fundir norma+down+silu+up+sigmoid por chunk.
  - **Critério:** paridade por camada nos limiares V12 e E1(b) "não pior que o legado".

## 10. Ajuste do `idxm_e1b_post_prefill` (task_dacce04d8341)

Pedido do coordenador: um teste que falha sempre vira armadilha para os gates seguintes. O ajuste não relaxa a E1(b) onde ela vale.

- **Onde a E1(b) estrita continua valendo:** `decode_1k`, `code` e qualquer prompt fora da tabela abaixo (inclusive os `file:` extras): divergência ≤ 2 ULP bf16 contra o prefill M=1, como antes.
- **Guarda de regressão em `prefill_8k` e `prefill_32k`:** tabela `E1B_ACCEPTED_DIVERGENCE` em `engine/crates/gpu/tests/idxm_prefill.rs`. A guarda exige token de divergência ≥ o registrado e margem M=1 ≤ a registrada:

  | Prompt | token registrado | margem registrada |
  |---|---|---|
  | prefill_8k | 7 | 0,625 |
  | prefill_32k | 11 | 1,625 |

  Base: msg_250dab43e0a7 e o item "2026-12-16 IDXm — E1(b) do prefill em lote contra o prefill M=1 em contexto longo" do `docs/tasks/_runner/DECISIONS.md`.
- **Saída:** cada linha da guarda cita esse item e diz se passaria na E1(b) estrita. O JSON ganhou os campos `gate` (`e1b` ou `regression_guard`) e `pass`, e mantém `e1b_pass` com o resultado estrito.
- **Mensagem de falha:** lista prompt, depth, gate, token e margem de cada linha reprovada, e cita o item do DECISIONS.md.

### Execução única

Comando:

```
LLMH_PACK=$HOME/.cache/llm-homelab/pack-aligned lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test idxm_prefill idxm_e1b_post_prefill -- --ignored --nocapture --test-threads=1
```

Condições: AC, sem cache de referência, log completo em `/tmp/idxm/e1b_guard.log`. Artefato regravado: `compare_IDXm_e1b.json`.

```
IDXm e1b {... "depth":0, "first_diff":0, "gate":"e1b", "pass":true, "prompt":"decode_1k", "ref_margin":0.0, "two_ulp_bf16":0.25 ...}
IDXm e1b {... "depth":2, "drafted":38, "first_diff":0, "gate":"e1b", "pass":true, "prompt":"decode_1k", "steps":34 ...}
IDXm e1b guard prompt=prefill_8k depth=0 first_diff=Some(7) margin=Some(0.625) (registrado: token>=7, margem<=0.625) guard=PASS e1b_estrita=não passaria [DECISIONS.md 2026-12-16 IDXm (E1(b) do prefill em lote contra M=1 em contexto longo; msg_250dab43e0a7)]
IDXm e1b guard prompt=prefill_8k depth=2 first_diff=Some(7) margin=Some(0.625) (registrado: token>=7, margem<=0.625) guard=PASS e1b_estrita=não passaria [...]
IDXm e1b {... "depth":0, "exact":true, "gate":"e1b", "pass":true, "prompt":"code" ...}
IDXm e1b {... "depth":2, "drafted":38, "exact":true, "gate":"e1b", "pass":true, "prompt":"code", "steps":32 ...}
IDXm e1b guard prompt=prefill_32k depth=0 first_diff=Some(11) margin=Some(1.625) (registrado: token>=11, margem<=1.625) guard=PASS e1b_estrita=não passaria [...]
IDXm e1b guard prompt=prefill_32k depth=2 first_diff=Some(11) margin=Some(1.625) (registrado: token>=11, margem<=1.625) guard=PASS e1b_estrita=não passaria [...]
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 3 filtered out; finished in 812.67s
```

**Tempos de prefill desta execução:**

| Prompt | lote | M=1 |
|---|---|---|
| decode_1k | 1,21 s | 14,3 s |
| code | 6,53 s | 75,1 s |
| prefill_8k | 10,31 s | 113,7 s |
| prefill_32k | 45,70 s | 470,4 s |

