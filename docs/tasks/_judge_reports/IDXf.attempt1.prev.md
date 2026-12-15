# Relatório do Juiz — IDXf

**Data:** 2026-12-14  
**Modelo juiz: nvidia/minimaxai/minimax-m3.1-flash**  
**Raiz auditada:** `/Users/shibuka/Projetos/llm-homelab`

## 1. Fontes lidas e escopo

- `docs/tasks/_judge_specs/COMMON.md`.
- `docs/tasks/_worker_specs/IDXf.md` e `docs/tasks/_worker_specs/COMMON.md`.
- `docs/specs/SPEC-003-context-long-and-perf.md`.
- `docs/tasks/_worker_reports/IDXf.md`.
- `docs/benchmarks/2026-12-14-idxf-mtp-indexer-perf.md`.
- O diff de `pre-IDXf` até o estado auditado e os arquivos alterados:
  - `engine/crates/gpu/kernels/k_index.metal`;
  - `engine/crates/gpu/src/spec.rs`;
  - benchmark e relatório novos, ainda não rastreados.
- Os testes `idxb_sparse`, `idxc_plan` e `idxb_indexer`, além do caminho de MTP em `spec.rs`.

O plano J1 de 2026-12-10 não tem uma seção `IDXf`; para esta fatia, as fontes executáveis são a spec de `IDXf` e o SPEC-003. A tag `pre-IDXf` existe e aponta para `4718106`. A spec `IDXf.md` foi commitada depois dessa tag pelo coordenador; o diff de código do worker está limitado a `k_index.metal` e `spec.rs`, mais os dois artefatos previstos.

## 2. Ambiente e integridade do diff

A máquina estava em AC (`pmset -g batt`) e `ollama ps` não mostrou modelo local carregado. Os gates e as medições Metal que abriram o pack foram executados em release sob `lockf -k /tmp/llmh-pack.lock`; o comando literal `cargo test --workspace` também foi executado sem lock, conforme a spec da fatia.

```text
Now drawing from 'AC Power'
ollama ps: nenhum modelo carregado
```

```bash
git diff --name-status pre-IDXf
# docs/tasks/_worker_specs/IDXf.md              (commit do coordenador após a tag)
# engine/crates/gpu/kernels/k_index.metal
# engine/crates/gpu/src/spec.rs

git ls-files --others --exclude-standard
# docs/benchmarks/2026-12-14-idxf-mtp-indexer-perf.md
# docs/tasks/_worker_reports/IDXf.md

git diff --check pre-IDXf
# exit 0, sem saída
```

Não houve edição de `docs/benchmarks/ratchet.json`. Não identifiquei arquivo de código fora do escopo atribuível ao worker. O SPEC-003 não fixa `phys_footprint_peak` para esta fatia, e o benchmark não trouxe medição de footprint.

## 3. Comandos executados pelo juiz e saídas

### 3.1 Workspace

O gate literal foi executado em debug, e também em release sob o lock, como exige o preâmbulo comum:

```bash
cd engine && cargo test --workspace
cd engine && lockf -k /tmp/llmh-pack.lock cargo test --release --workspace
```

Saída resumida idêntica nos dois modos:

```text
79 suítes com "test result: ok"
279 passed; 0 failed; 68 ignored
WORKSPACE_DEBUG_EXIT=0
WORKSPACE_EXIT=0
```

### 3.2 Ratchet

```bash
python3 docs/tasks/_runner/ratchet.py check
```

Saída final:

```text
V12.batch_vs_decode_state_over_mlx_floor best=1.1996 now=1.51914 REGRESSION
...
RATCHET OK
RATCHET_EXIT=0
```

A linha `REGRESSION` é a métrica informativa da Emenda E7.3; o runner retornou `RATCHET OK` e exit 0. Não há regressão bloqueante.

### 3.3 Gate `idxb_sparse`

```bash
cd engine
LLMH_PACK="$HOME/.cache/llm-homelab/pack-aligned" \
  lockf -k /tmp/llmh-pack.lock \
  cargo test --release -p gpu --test idxb_sparse -- --nocapture
```

```text
96 passos, cap 256: esparsa×densa rel_l2=3.632e-3; cursor do indexer 96
pooling incremental (24 blocos) GPU×CPU rel_l2=3.987e-6
test result: ok. 1 passed; 0 failed; 1 ignored
IDXB_EXIT=0
```

O resultado medido é `3.632e-3 <= 3.633e-3`, portanto o piso numérico foi atingido.

### 3.4 Gate `idxc_plan`

```bash
cd engine
LLMH_PACK="$HOME/.cache/llm-homelab/pack-aligned" \
  lockf -k /tmp/llmh-pack.lock \
  cargo test --release -p gpu --test idxc_plan \
  -- --ignored --nocapture --test-threads=1
```

```text
IDXc DecodePlan summary: dispatches_1pass=946 waves=683 barriers=682 qsa_layers=10
fusions={gdn_pre:30 gdn_out:30 hc_read:81 moe_router:40 moe_gate_up:40
         moe_shared:40 lm_head_argmax:1 index_prep_pool:10}
dispatches_before: 2122, dispatches_after: 946
PlanConcurrent(unfused) vs LegacySerial (40 tokens): rel_l2=0.000e0 bit_diffs=0
PlanConcurrent(fused)    vs LegacySerial (40 tokens): rel_l2=1.626e-6 top1_fused=261 top1_serial=261
test result: ok. 2 passed; 0 failed
IDXC_EXIT=0
```

O caminho sem fusões foi bit-exato. O caminho fundido, que é o plano ativo, manteve o mesmo top-1 com `rel_l2=1.626e-6`.

### 3.5 Paridade do top-k do indexer

```bash
cd engine && lockf -k /tmp/llmh-pack.lock \
  cargo test --release -p gpu --test idxb_indexer -- --nocapture
```

```text
16K blocos (distinto): serial 7.191 ms, paralelo 0.095 ms, 75.6x; ids iguais: true
16K blocos (empatado): serial 108.768 ms, paralelo 0.057 ms, 1905.4x; ids iguais: true
capture_idxa: blocos 513 ... seleção GPU 512 (faltando [], sobrando [])
test result: ok. 5 passed; 0 failed
IDXB_INDEXER_EXIT=0
```

Também foi feita uma verificação temporária, fora do repositório, do caminho novo em registradores com exatamente **8.192 blocos**, comparando-o ao top-k serial:

```text
8192 blocks tied=false: serial=5.178250 ms parallel=0.077375 ms equal=true len=512
8192 blocks tied=true:  serial=97.443125 ms parallel=0.035000 ms equal=true len=512
TOPK8192_EXIT=0
```

Isso confirma que `REG_CAP=32` mantém a seleção bit-idêntica no tamanho de 32K, inclusive no caso empatado. Não é, porém, uma comparação A/B do mesmo kernel paralelo antes/depois da alteração.

### 3.6 Decode real em 1K/8K/32K

Servidor release real, Metal, indexer ligado, KV 32K, pack realinhado e cliente SSE com `temperature=0`, `enable_thinking=false`, `max_tokens=64`. Para 1K, depth 0/2/3 foram medidos duas vezes; a tabela usa a mediana das duas execuções. Para 8K e 32K, foi feita uma execução com depth 2.

| Contexto | Depth | Prompt tokens | TTFT | Decode tok/s | finish/error | Texto |
|---|---:|---:|---:|---:|---|---|
| 1K | 0 | 1.026 | 13,84 s | **62,834** | `length`, sem erro | coerente |
| 1K | 2 | 1.026 | 8,05 s | **87,176** | `length`, sem erro | coerente |
| 1K | 3 | 1.026 | 8,07 s | **74,581** | `length`, sem erro | coerente |
| 8K | 2 | 8.080 | 68,54 s | **64,974** | `length`, sem erro | coerente |
| 32K | 2 | 32.253 | 307,11 s | **54,703** | `length`, sem erro | coerente |

Ganho medido em 1K: depth 2 = `87,1758 / 62,8344 = 1,387x`; depth 3 = `74,5813 / 62,8344 = 1,187x`. Todas as respostas tiveram 64 tokens, não continham `NaN` e foram textualmente coerentes. O `/health` reportou em todos os casos:

```text
context_limit=32768, kv_cap_requested=32768,
indexer=true, indexer_block_topk=512
```

### 3.7 Verificação adicional indisponível por referência ausente

```bash
cd engine && LLMH_PACK="$HOME/.cache/llm-homelab/pack-aligned" \
  lockf -k /tmp/llmh-pack.lock \
  cargo test --release -p gpu --test v15_spec -- --ignored --nocapture --test-threads=1
```

```text
Error: read /tmp/mtplx-clean-v2/mtplx/data/qwen38_code_ranked_64k.npy
Caused by: No such file or directory
V15_SPEC_EXIT=101
```

A referência read-only indicada, `/tmp/mtplx-clean-v2/mtplx`, não existe nesta máquina. Este teste adicional não é gate da IDXf e a falha é por artefato externo ausente, não por teste quebrado pelo worker. A árvore proibida `/Users/shibuka/Projetos/mtplx` não foi lida nem tocada.

## 4. Critérios de aceite, um a um

| Critério | Resultado | Evidência medida pelo juiz |
|---|---|---|
| `cargo test --workspace` verde | **OK** | Debug e release: 79 suítes, 279 passed, 0 failed, 68 ignored. |
| `ratchet.py check` OK | **OK** | exit 0, `RATCHET OK`; regressão de V12 é informativa por E7.3. |
| `idxb_sparse` com `rel_l2 <= 3.633e-3` | **OK** | `3.632e-3`; pooling GPU×CPU `3.987e-6`. |
| `idxc_plan` verde/bit-exato | **OK** | Unfused: `bit_diffs=0`; fused: `rel_l2=1.626e-6`, mesmo top-1. |
| Decode medido e documentado em 1K/8K/32K | **OK** | 1K/8K/32K medidos no servidor real; 32K = 54,703 tok/s. |
| Sem NaN e texto coerente | **OK** | Todas as cinco respostas: `finish_reason=length`, `error=null`, `contains_nan=false`, texto coerente. |
| MTP depth 2/3 funcional e ganho medido | **OK em 1K** | Depth 2 = 87,176 tok/s, depth 3 = 74,581, contra 62,834 no AR. |
| MTP com indexer em 8K/32K | **FALHA** | `effective_depth` desliga a especulação quando `history >= mtp.cache_cap`; o benchmark identifica 8K/32K como “fallback AR”. Não há MTP no contexto longo que a fatia deveria otimizar. |
| Reduzir dispatches/token de 946 para **<500** | **FALHA** | `dispatches_1pass=946`; a própria meta permanece 89,2% acima do teto. |
| Otimizar `k_index_score` e `k_attn_sparse` sobre 8.192 blocos | **FALHA** | O delta não modifica `k_index_score` nem `k_attn_sparse`; modifica apenas `k_index_topk_parallel` (`REG_CAP 8→32`). O SPEC-003 ainda identifica score/sparse como gargalos. |
| Decode **>=100 tok/s em 1K/8K** | **FALHA** | 1K = 87,176; 8K = 64,974. |
| Critério do SPEC-003: decode **>=95 tok/s em 1K/8K** | **FALHA** | 1K = 87,176; 8K = 64,974. |
| Sem editar `ratchet.json` sem decisão | **OK** | `git diff pre-IDXf` não inclui o ratchet. |
| Sem trapaça nos padrões vedados | **OK** | Sem `#[ignore]` novo, stub, limiar relaxado, `+1` em norma, peso f32 materializado novo >64 MiB ou cópia da referência como saída. O top-k novo foi confrontado com o serial em 8.192 blocos. |

## 5. Fidelidade à referência e auditoria de trapaças

- A referência MTPLX read-only `/tmp/mtplx-clean-v2/mtplx` está ausente, então não foi possível repetir literalmente a comparação MTPLX. Isso não autoriza usar a árvore proibida.
- A alteração aritmética efetiva da IDXf é a escolha entre guardar as chaves do top-k em registradores ou relê-las da memória global. A auditoria do kernel mostra o mesmo `index_finite_key`, o mesmo radix select, o mesmo threshold e a mesma coleta cronológica nos dois caminhos.
- A verificação independente em 8.192 blocos, nos casos distinto e empatado, encontrou ids idênticos ao top-k serial e 512 elementos válidos.
- A mudança em `spec.rs` não copia logits, tokens ou saída da referência. Ela desativa a especulação acima da capacidade do cache denso da cabeça MTP.
- O fallback evita o estouro `FastMtp history update exceeds KV cache capacity` e produz resposta real, mas **desligar MTP não implementa a ativação/otimização da MTP em contexto longo** pedida pela fatia.
- Não foram encontrados stubs, testes vazios, `#[ignore]` indevido, valores hard-coded de saída, materialização f32 grande nem alteração de fórmula de normalização.

## 6. Problemas encontrados e correções exigidas

| Severidade | Arquivo:linha | Problema | Correção exigida |
|---|---|---|---|
| **Alta — bloqueante** | `docs/tasks/_worker_specs/IDXf.md:11`; `docs/benchmarks/2026-12-14-idxf-mtp-indexer-perf.md:9-10` | A meta de dispatches é `<500`, mas o plano medido continua em **946**. O benchmark chama a meta de “stretch”, mas nenhuma decisão do owner a rebaixou. | Implementar fusões adicionais no plano e medir `dispatches_1pass <500`, preservando `idxc_plan` (unfused bit-exato e fused com mesmo top-1). Documentar antes/depois. |
| **Alta — bloqueante** | `docs/tasks/_worker_specs/IDXf.md:14`; `docs/specs/SPEC-003-context-long-and-perf.md:58`; `docs/benchmarks/2026-12-14-idxf-mtp-indexer-perf.md:47-48` | Meta de 100 tok/s em 1K/8K não atingida; o juiz mediu 87,176 e 64,974 tok/s. Mesmo o piso de 95 tok/s do SPEC-003 falhou. | Otimizar até atingir >=100 tok/s em 1K e 8K com indexer ligado, usando protocolo com mediana e evidência bruta. |
| **Alta — bloqueante** | `engine/crates/gpu/src/spec.rs:2350-2354`; `docs/benchmarks/2026-12-14-idxf-mtp-indexer-perf.md:48-49` | Em 8K/32K a MTP é desligada e o resultado é AR esparso. Isso evita o crash, mas não atende “MTP depth 2/3” no cenário de contexto longo que motivou a fatia. | Portar o caminho esparso/indexer para a cabeça MTP e para o verify, ou outra solução que mantenha especulação correta e rápida em 8K/32K; adicionar gate que prove que a MTP está ativa nesse regime. O fallback pode permanecer apenas como proteção. |
| **Alta — bloqueante** | `docs/tasks/_worker_specs/IDXf.md:13`; `docs/specs/SPEC-003-context-long-and-perf.md:30`; `engine/crates/gpu/kernels/k_index.metal:282` | O escopo pede otimizar `k_index_score` e `k_attn_sparse`; o worker otimizou apenas `k_index_topk_parallel`. Não há comparação antes/depois do custo de score/sparse em 8.192 blocos. | Otimizar os dois kernels pedidos, medir antes/depois no caso de 8.192 blocos e adicionar regressão de custo/paridade. |
| **Média** | `docs/tasks/_worker_reports/IDXf.md:67-79`; `docs/benchmarks/2026-12-14-idxf-mtp-indexer-perf.md:47-62` | O relatório apresenta tiro único e números que o juiz não reproduziu: o ganho de MTP de 1,92x virou 1,387x; 8K/32K foram 48,19/40,77 no worker e 64,974/54,703 no juiz. Não há JSON bruto com timestamps. | Publicar execuções brutas, N, warm-up/discard, mediana/desvio e configuração exata; usar o mesmo procedimento para depth 0/2/3. Isso não muda o FAIL, pois todos os valores medidos ficam abaixo do aceite. |
| **Baixa** | `docs/tasks/_worker_reports/IDXf.md:101-104`; `docs/benchmarks/ratchet.json` | A fatia criou métricas de tok/s por contexto/depth, mas não as adicionou ao ratchet. A spec proíbe editar sem decisão, então isto não é tratado como gate falho nesta rodada. | Obter decisão do owner e então adicionar as métricas com `direction` e `best` inicial medido. |

## 7. Conclusão

Os gates mecânicos passam e não há evidência de trapaça nos testes. Porém, três metas explícitas e dois critérios numéricos de desempenho não foram atingidos: os dispatches continuam em 946, `k_index_score`/`k_attn_sparse` não foram otimizados, a MTP fica desligada em 8K/32K e o decode medido ficou abaixo de 100 (e também de 95) tok/s em 1K/8K. Pelo COMMON, qualquer aceite não atingido exige FAIL.

VERDICT: FAIL
