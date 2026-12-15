# IDXf-ratchet — recuperação de V9.metal.peak_rss_gb / startup_s

Modelo worker: opencode-go/qwen4-max (Orca, task_650a6aedbef8)
Estado: **investigação concluída; ratchet NÃO recuperado — a premissa da tarefa não se confirma.**

Decisão autônoma (a coordenação parou sem responder ao `ask`, msg_eb2a52e6b59e):
escolhi a **opção 2 — tentar a otimização de memória/startup**, único caminho legítimo
executável por mim (não posso editar `ratchet.json` nem relaxar limiares; reverter a V11b
desfaz trabalho aprovado). A tentativa = decomposição completa do RSS + experimento de
compilação lazy + verificação de todas as fontes de alocação. Conclusão: o gap de ~14 MB
não é removível no escopo dos 6 arquivos da rodada nem sem desfazer trabalho aprovado.

## Tarefa recebida

Recuperar `V9.metal.peak_rss_gb` (0,282 vs best 0,265 GB) e `V9.metal.startup_s`
(0,058 vs best 0,051 s), supostamente regredidos na rodada de correção IDXf por
buffers/aloções adicionais nos 6 arquivos de código alterados.

## O que foi medido (AC, Metal, release, `lockf -k /tmp/llmh-pack.lock`, `--test-threads=1`)

Limiares do ratchet (best + eps, máquina `05f31e0b530b`):

| métrica | best | eps | teto (best+eps) |
|---|---:|---:|---:|
| `V9.metal.peak_rss_gb` | 0.264978432 | 0.0033122304 | **0.268290662** |
| `V9.metal.startup_s` | 0.051409542 | 0.0006426193 | **0.052052161** |

### A/B: rodada de correção vs checkpoint dd5c278

V9 bench N=3 (mediana), mesmo protocolo, mesmo pack (12/12, anterior ao baseline):

| código | peak_rss_gb | startup_s (mediana) | dispatches | ratchet |
|---|---:|---:|---:|---|
| **dd5c278 (pré-rodada, 6 arquivos revertidos)** | **0.280** | **0.067** | 896 | FAIL |
| rodada de correção (working tree) | 0.282 | 0.058–0.060 | 896 | FAIL |

**A rodada de correção acrescenta só ~1–2 MB de RSS e startup dentro do ruído.**
O checkpoint pré-rodada já reprova o ratchet. A regressão NÃO é da rodada IDXf.

### Decomposição do RSS (processo filho V9, `getrusage` por estágio)

| estágio | RSS pico |
|---|---:|
| após `GpuPack::open` (mmap) | 15 MB |
| após loop de 40 camadas | 86 MB |
| após `pipeline_cache` (library compilada) | 93,5 MB |
| após `build_decode_plan` (fim do open) | 104 MB |
| após prefill (156 tokens, M=1) | 234 MB |
| após decode (64 tokens) | **282 MB** |

- O RSS é dominado por **páginas de pesos mmap'd** faultadas no prefill/decode (~178 MB)
  e pelo loop de camadas (~70 MB). O modelo/pack é o mesmo do baseline (12/12).
- O loop de camadas é dominado pelo **estado recorrente GDN** (`GDN_REC_STATE_LEN` =
  32×128×128 f32 = 2 MiB/camada GDN, zerado e portanto residente; ~60 MiB no total) —
  inerente ao modelo e já presente no baseline. Não é alocação nova da rodada.
- Arena: reserva 160 MiB / usa 66 MiB (2 pools); scratch_arena reserva 64 MiB; 48 pipelines.
  A reserva não residente não conta no RSS (RSS após open 104 MB < 224 MiB reservados);
  redimensionar pools não reduz o RSS de forma relevante.
- Startup: `MetalContext::new` ~35 ms (custo fixo do SO), library ~5,7 ms, plan ~7 ms,
  camadas ~6 ms, pack ~6 ms. Total ~60 ms.

### Experimento: compilação lazy da library (teto de recuperação)

Removi temporariamente da library combinada os kernels não usados no caminho denso
(`k_index` 1967 linhas + `k_qmm` + `prefill` + IDXf deep `SRC_IDXF_STRICT`/`SRC_IDXF_QMV`,
~4000 linhas) e medi: **RSS caiu só ~1,2 MB (282→280,9)**. Ou seja, a compilação eager
da library NÃO é a causa do RSS. Experimento revertido (paridade GDN sensível ao TU).

## Causa raiz identificada

- O best do ratchet foi medido em **ea78da7 (12-13 01:53, "V9 PASS")**, quando
  `engine/crates/gpu/src/plan.rs` **não existia** (sem DecodePlan/PlanConcurrent).
  Naquele ponto o decode era serial/não-fundido: **2052 dispatches**, RSS 0,265 GB.
- **V11a/V11b** introduziram o `DecodePlan`/`PlanConcurrent` (captura de dispatches,
  `scratch_arena` com views estáticas, `FusionScratch`, `rope_cache`), reduzindo para
  **896 dispatches** e elevando o decode de 51→65,7 tok/s (trabalho APROVADO). Essa
  infraestrutura persistente é o custo de RSS/startup que o baseline não tinha.
- **`bench_V9.json` ficou obsoleto desde ea78da7** (último commit do arquivo). O
  `ratchet.py check` continuou "OK" em V11b→IDXe porque lia o artefato antigo. A rodada
  de correção IDXf foi a primeira a re-rodar o V9 bench e regenerar `bench_V9.json`,
  **expondo a regressão acumulada** de V11a/V11b/IDX — não uma regressão nova dela.

## Por que o escopo da tarefa (6 arquivos da rodada) não recupera o ratchet

- A rodada contribui com ~1–2 MB; o gap é ~14 MB de RSS e ~8 ms de startup, acumulados
  de trabalho aprovado anterior (sobretudo o DecodePlan da V11b).
- A única alocação nova relevante da rodada no indexer (`pooled_bf16`, 2 MiB/camada)
  **não é exercitada no V9** (denso, `LLMH_QSA_INDEXER` desligado; 896 dispatches).
- Mexer nos 6 arquivos não remove o custo do DecodePlan nem as páginas de pesos.

## Gates autoritativos (código da rodada, sem instrumentação; AC, lockf, --test-threads=1)

| gate | comando | resultado |
|---|---|---|
| `cargo test --workspace` | `lockf … cargo test --workspace` | **exit 0** — 79 suítes ok, 280 passed, 0 failed, 68 ignored |
| V9 E2E (correção) | `lockf … cargo test --release -p gpu --test v9_e2e -- --ignored --nocapture --test-threads=1` | **PASS** (exit 0) — P1 KL=0, P3 KL elig=0.14849 / top1=0.90604, greedy 25/32, determinismo bit-exato |
| V9 bench N=3 (perf) | `lockf … cargo test --release -p gpu --test v9_bench -- --ignored --nocapture --test-threads=1` | **PASS** (exit 0) — decode mediano 66.749 tok/s (≥20), prefill ~66 tok/s, 896 dispatches, AC |
| `ratchet.py check` | `python3 docs/tasks/_runner/ratchet.py check` | **FAIL** (exit 1) — `V9.metal.peak_rss_gb` e `V9.metal.startup_s` |

Números do ratchet nesta tomada (mediana N=3):

| métrica | best | now | teto (best+eps) | estado |
|---|---:|---:|---:|---|
| `V9.metal.peak_rss_gb` | 0.264978 | **0.282116** | 0.268291 | REGRESSION |
| `V9.metal.startup_s` | 0.051410 | **0.080317** | 0.052052 | REGRESSION |

- RSS é estável entre tomadas (0.280–0.284 GB); o gap de ~14 MB é sólido, não ruído.
- Startup é muito ruidoso (esta tomada: 0.049 / 0.080 / 0.081 s; tomadas anteriores
  0.052–0.079 s). Mesmo o melhor caso (0.049) só passa isolado; a mediana N=3 reprova.
- A única outra REGRESSION, `V12.batch_vs_decode_state_over_mlx_floor`, é informativa por E7.3.
- `docs/benchmarks/ratchet.json` NÃO foi alterado. Limiares NÃO foram relaxados. Sem push/deploy.

## Encaminhamento (decisão do owner)

Instrução da coordenação (msg_568b8fd3d678): fechar os gates e reportar honestamente;
a decisão de re-baseline fica para o owner. Gates fechados acima. Opções para o owner:

1. **Re-baseline (recomendado se o trade-off for aceito):** o aumento de RSS/startup é o
   custo do DecodePlan da V11b, que melhorou o decode (métrica aprovada). É análogo ao
   precedente V18 ("owner aceita 2,282 GB como best de pico de memória"). Requer emenda/
   decisão do owner para atualizar o best via `ratchet.py update` — não posso fazer
   (ratchet.json proibido, sem relaxar limiar por conta própria).
2. **Fatia dedicada de otimização de memória/startup:** reduzir o footprint do DecodePlan
   (scratch/pools lazy ou dimensionados, reuso de buffers) e o startup. É trabalho novo,
   maior, sobre infraestrutura aprovada da V11b, com risco de paridade; pode não recuperar
   os 14 MB inteiros (a maior parte do RSS são pesos mmap'd inalterados).
3. **Reverter o DecodePlan da V11b:** desfaz trabalho aprovado e piora o decode. Não recomendado.

## Nota de método

Nenhum push/deploy. GPU sempre sob `lockf -k /tmp/llmh-pack.lock`. Prefill serial
`--test-threads=1`. Toda instrumentação temporária foi removida; os 6 arquivos de código
estão no estado da rodada de correção (diff vs dd5c278 = 3794 inserções, 89 remoções).