# IDXn — kernels de prefill: MoE, qmm, hc, atenção densa, scan GDN (relatório do worker)

Worker: Claude Opus 5.5 (Orca, task_c16151867912, dispatch ctx_d10170316b2a). Base: tag `judge-IDXm2` (3afda90). Sem commit, sem push, sem edição de `docs/benchmarks/ratchet.json`. Doc de benchmark: `docs/benchmarks/2026-12-16-idxn-prefill-kernels.md`. Dados brutos e scripts: `/tmp/idxn/`.

## 1. Resumo

- **Ganho:** o tronco do prefill em lote ficou ~22–26% mais rápido em GPU, e todos os kernels novos são **bit a bit iguais** aos que substituem. A impressão digital do motor inteiro (logits, hidden, estado GDN/KV, cache do indexer) é igual à do base em 1K, 8K e 32K. Os hashes `idxk`/`idxj` não mudam e a E1(b) é idêntica à registrada.
- **Prefill no mesmo processo** (GPU, A/B alternado `none` × `all`): novo/base = **0,740** (1K), **0,776** (8K) e **0,749** (32K).
- **Servidor, A/B pareado** (base e novo no ar ao mesmo tempo, requisições alternadas ABBA): TTFT novo/base = **0,882** (1K), **0,796** (8K) e **0,800** (32K).
- **Absolutos do A/B pareado:** clock médio 1034 MHz, com a máquina estrangulada. Base 1,90 / 12,37 / 53,9 s; novo 1,65 / 9,82 / 40,9 s.
- **Absolutos do novo sozinho**, numa janela mais fria (~1264 MHz): 1,0 / 7,8 / 33 s. MTPLX: 0,88 / 7,07 / 35,6 s.
- **Decode:** igual por construção (estado pós-prefill bit a bit igual, caminho de decode intocado). O A/B pareado passo a passo dá razões de 0,98–1,00, dentro do controle A/A, com tokens, logits, steps e drafted idênticos em depth 1 e 2, em 1K e 8K.
- **Metas:**
  - ≥ 15% a menos de tronco: atingida (22–26% em GPU; 20% no TTFT do servidor em 8K/32K).
  - 32K ≤ 45 s: atingida mesmo estrangulado (40,9 s).
  - 8K ≤ 10 s: 9,82 s estrangulado (1034 MHz) e 7,8 s na janela fria. Abaixo de 10 s nos dois casos, mas sem a margem de 15% na janela estrangulada.
  - 1K ≤ 1,2 s: só na janela fria (1,0 s). Estrangulado deu 1,65 s, e nessa janela o próprio base fez 1,90 s.

## 2. Arquivos alterados

| Arquivo | O quê |
|---|---|
| `engine/crates/gpu/kernels/k_prefill_idxn.metal` (novo) | todos os kernels novos (tabela da §3); concatenado depois de `k_prefill_attn.metal` |
| `engine/crates/gpu/src/prefill.rs` | `KERNEL_SOURCE` = attn + idxn; módulo `idxn` (flags `LLMH_IDXN_KERNELS`, registro de GPU por chunk); lista de tiles no `MoeWorkspace`; despachos novos no MoE, `qmm_batch`, `dense_matmul_rows` (split-k em duas passadas), `hc_read` (up + gate_mean), `prefill_attention` (GQA8 até 2048 chaves) e `gdn_layer` (conv paralela, scan); diagnóstico `LLMH_IDXN_MOE_STATS=1` (com o perfil) |
| `engine/crates/gpu/src/metal_engine.rs` | só no laço de prefill: `idxn::refresh_flags()` no início do chunk e `idxn::record_chunk_gpu()` no fim (2 linhas) |
| `engine/crates/gpu/tests/idxn_prefill.rs` (novo) | `idxn_prefill_ab` (A/B no mesmo processo + identidade bit a bit), `idxn_profile`, `idxn_moe_bench` (micro-bench por kernel com conferência bit a bit), `idxn_decode_paired` (decode pareado, método da IDXm2) |
| `docs/tasks/TASK-003-artifacts/bench_IDXn.json`, `ratchet_pending/IDXn.json` | métricas |
| `docs/benchmarks/2026-12-16-idxn-prefill-kernels.md` | doc de benchmark |

A bateria de gates regravou `compare_V*.json`, `bench_V*.json`, `ratchet_pending/V*.json` e `compare_IDXm_*.json` com saídas desta execução. Não restaurei nenhum.

## 3. Kernels novos (todos em `engine/crates/gpu/kernels/k_prefill_idxn.metal`, atrás de `LLMH_IDXN_KERNELS`)

Regra comum: cada elemento de saída é calculado com a mesma sequência de operações do kernel que substitui. Nos GEMMs isso quer dizer a mesma cadeia de `simdgroup_multiply_accumulate` 8x8x8 em K crescente (acumulador f32 zerado), a mesma conversão x→bf16 e a mesma desquantização `bfloat(scale * float(q) + bias)`. Só muda quem calcula o quê (tamanho de tile, distribuição dos threadgroups, onde os operandos moram). Por isso a saída é bit a bit igual, o que o teste `idxn_prefill_ab` confere no motor inteiro (logits, hidden final, estado GDN/KV de todas as camadas e cache do indexer).

| Flag | Kernel(s) | Substitui | O que muda |
|---|---|---|---|
| `moe_gate_up` | `k_prefill_idxn_moe_tiles` + `k_prefill_idxn_gather_dual_v1_q{4,8}` | `k_prefill_gather_qmm_rhs_dual_*` | lista de tiles `(expert, m0)` montada na GPU (sem readback); um threadgroup por tile de até 64 linhas × 64 colunas (gate e up), 8 simdgroups 4x2, BK=32; simdgroups sem linhas válidas pulam o MMA (grão de 8 linhas); SiLU(gate)·up nos registradores |
| `moe_down` | `k_prefill_idxn_gather_v1_q{4,8}` | `k_prefill_gather_qmm_rhs_*` | mesma lista de tiles; tile de 64 linhas × 128 colunas |
| `qmm` | `k_prefill_idxn_qmm_v1_q{4,8}` | `k_prefill_qmm_*` (sem split-k) | tile 128×64 (simdgroups 32×32), escrita direta dos fragmentos; só N ≥ 4096, K ≤ 2048 e ≥ 256 linhas (in_proj_qkv/z, q_proj), onde o micro-bench mediu ganho |
| `hc` | `k_prefill_idxn_dense_part` + `k_prefill_idxn_dense_sum` | split-k dentro do `k_prefill_dense_steel` (hc.down) | parciais de cada partição de K em threadgroups separados (64 → 256 TGs) e soma em ordem `0 + p0 + p1` |
| `hc` | `k_prefill_idxn_hc_up_mean` | `k_prefill_dense_steel` (hc.up) + `k_prefill_hc_gate_mean` | o threadgroup calcula 64 linhas × 16 colunas dos 4 streams e faz a média no epílogo: `gates` (32 MB por chamada) não é escrito nem relido |
| `attn` | `k_prefill_idxn_attention_gqa8x` | `k_prefill_attention` (1025..1264 chaves) | cópia do `k_prefill_attention_gqa8` com buffer de scores para 1264 chaves (32 KB de TG memory): o prompt de 1K (1025 tokens, chunk único) caía no kernel escalar |
| `attn` | `k_prefill_idxn_attention_gqa8d` | `k_prefill_attention` (1265..2048 chaves) | aritmética do GQA8, com só os scores em TG memory (8×2048 bf16 = 32 KB), Q em fragmentos nos registradores e K/V lidos do cache direto para os fragmentos (zeros fora da faixa, como o `kv_tile` zerado) |
| `scan` | `k_prefill_idxn_gdn_scan` | `k_gdn_recurrence` (sem checkpoint) | estado da coluna `(head, dv)` em registradores; entradas da linha seguinte lidas antes da conta da linha atual |
| `scan` | `k_prefill_idxn_gdn_conv_rows` + `_conv_state` | `k_gdn_conv1d` | um thread por (linha, canal) em vez de um thread por canal percorrendo as T linhas; estado novo em dispatch separado |

Detalhes:
- **Flags:** `LLMH_IDXN_KERNELS=none` volta a todos os kernels anteriores; também aceita listas, por exemplo `moe_gate_up,hc`. A flag é relida a cada chunk, para alternar no mesmo processo.
- **Concatenação:** `k_prefill_idxn.metal` entra no fim da translation unit do prefill. Usa os helpers de `k_prefill_attn.metal` e as constantes/`gdn_round_bf16`/`gdn_bf16_element` de `k_gdn_pre.metal`, todos já presentes antes no `metal_engine::kernel_source()`. Os hashes de identidade de decode/verify não mudaram, então a adição não alterou a compilação dos kernels existentes.

## 4. Diagnóstico (antes de codar)

- **Perfil:** o perfil por estágio do base (`/tmp/idxn/profile_base_{1k,8k}.log`) reproduz o da IDXm: moe.gate_up 28%, gdn.in_proj 14%, moe.down 11%.
- **Ocupação do MoE** (`LLMH_IDXN_MOE_STATS=1`, 40 camadas, 1025 linhas):
  - mediana de 9 linhas por expert, média 32, 51 experts vazios por camada, máximo 846;
  - 65% das linhas ficam em experts com ≥ 64 linhas.
  - O kernel antigo usava um threadgroup por (expert, N-tile) e percorria todas as linhas do expert, então o expert mais carregado serializava o fim do dispatch. Só a lista de tiles, com o mesmo corpo, já deu 0,61× no gate_up.
- **Modelo de custo do MoE v1:** `D·tiles + m·linhas`, com D ≈ 14 linhas equivalentes. A desquantização fixa por tile custa ~30% do gate_up na distribuição real. Com tiles cheios, o kernel chega a ~9,9 TFLOPS, perto do qmm denso (10,8 TFLOPS a ~1364 MHz, ~77% do pico).
- **Experimentos sem ganho** (descartados; fontes em `/tmp/idxn/discarded_*.metal`):
  - prefetch em registradores do próximo passo de K (~1%);
  - layout de simdgroups 2×4 com 32 linhas (~0%);
  - GQA4 com 4 heads por threadgroup (substituído pelo GQA8 com K/V direto, 2× mais rápido);
  - `inject` lendo x uma vez (+2% mais lento);
  - 4 ou 8 colunas por threadgroup no scan (0%);
  - chunk de 2048 (sem ganho e muda a numérica).
  - Os experimentos "sem desquantização" e "sem MMA" mostraram que o MMA domina (3,7 ms de 4,45) e não a latência de memória.

## 5. Gates (`/tmp/idxn/gates/status.txt`, AC, `lockf`, `--release`, `--test-threads=1`)

| Gate | Resultado |
|---|---|
| `idxn_prefill_ab` 1K/8K/32K (`none` × `all`) | PASS, bit a bit igual nos 3 |
| `idxk_spec_identity` padrão | PASS, `total=f3fdf74321a79fb7` |
| `idxk_spec_identity` com `LLMH_IDXM_LEGACY_QSA=1` | PASS, `total=56e71f8c2d52a7a1` |
| `idxj_verify_identity` padrão | PASS, `total=f33bb1fa13d4e76b` (igual à IDXm2) |
| `idxj_verify_identity` com legado | PASS, `total=f04a2a63e7bba900` |
| `v12_prefill` (`v12_kernel_parity`, `v12_layer_parity`, `v12_batched_gate`, …) | PASS (5/5) |
| `v17_prefill` | PASS |
| `idxm_prefill` (4/4, inclui `idxm_e1b_post_prefill`) | PASS. E1(b): 1K e código estritos; guarda 8K 7/0,625 e 32K 11/1,625, iguais ao registrado |
| `cargo test --workspace` | PASS |
| `idxb_sparse`, `idxc_plan`, `v9_e2e`, `v11b_fused`, `v13b_mtp`, `idxg_long_mtp long_context` | PASS |
| `v15_spec` | 1ª execução FAIL no critério (e) (decode 84,2 < 96 tok/s, AR 52 tok/s, máquina lenta); 2ª execução PASS (96,7 tok/s) |
| `v14_verify` | FAIL no critério (d) (`verify(3)/decode(1)` 1,37 e 1,56 > 1,35; a razão variou de 1,21 a 1,58 entre processos). **O base `judge-IDXm2` reprova igual na mesma janela:** A/B alternado base/novo/base/novo = 1,42 / 1,44 / 1,57 / 1,54 (`/tmp/idxn/gates/v14ab/`). É timing de decode/verify, código que esta fatia não toca. |

**Ratchet (`ratchet.py check`):** FAIL em `V9.metal.peak_rss_gb` e `V9.metal.startup_s` (pré-existentes), `V14.verify3_over_decode1`, `V14.verify3_ms`, `V14.rollback_ms`, `V15.spec.decode_tok_s_off` (96,66 contra 98,9), `V15.spec.tokens_per_step_thinking` (2,161, igual ao HEAD; pré-existente segundo a IDXm) e V12 `state_over_mlx_floor` (1,519, igual ao HEAD). As regressões V14/V15 são de tempo de decode/verify, que esta fatia não altera (estado bit a bit igual). O base reproduz a falha da V14 na mesma janela. Não editei o `ratchet.json`.

## 6. Medições

Ver o doc de benchmark. Os números principais:

| | 1K | 8K | 32K |
|---|---|---|---|
| GPU do prefill, mesmo processo, novo/base | 0,740 | 0,776 | 0,749 |
| TTFT servidor pareado, novo/base | 0,882 | 0,796 | 0,800 |
| TTFT novo, pareado (1034 MHz, estrangulado) | 1,648 s | 9,82 s | 40,9 s |
| TTFT novo, janela fria (~1264 MHz, sem base no par) | ~1,0 s | ~7,8 s | ~33 s |
| Pico de memória 32K (servidor) | | | base 18,51 GB, novo 18,52 GB |

O clock está em todos os blocos (IOReport). Com carga contínua, o M3 Max caiu de ~1290 para ~900 MHz depois de ~4 min nesta sessão. Por isso o A/B sequencial de servidores ficou confundido (doc §5.2), e o número principal é o pareado.

## 7. Comandos

```sh
# identidade + A/B no mesmo processo
LLMH_IDXN_PROMPTS=decode_1k,prefill_8k,prefill_32k LLMH_IDXN_ROUNDS=3 LLMH_PACK=$HOME/.cache/llm-homelab/pack-aligned \
  lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test idxn_prefill idxn_prefill_ab -- --ignored --nocapture --test-threads=1
# micro-bench por kernel (contagens reais do MoE em /tmp/idxn/moe_counts_1k.log; sem o log usa Zipf)
... idxn_prefill idxn_moe_bench ...
# decode pareado (A = all, B = none; LLMH_IDXN_AA=1 para A/A; LLMH_IDXN_DEPTH=1|2; LLMH_IDXN_PROMPT=prefill_8k)
LLMH_KV_CAP=32768 ... idxn_prefill idxn_decode_paired ...
# servidor pareado: /tmp/idxn/ab_paired.sh (8117 novo, 8118 base); agregação /tmp/idxn/pairagg.py
# gates: /tmp/idxn/gates.sh e /tmp/idxn/gates2.sh
```

## 8. Desvios e pendências

- **`gdn.in_proj`:** a alavanca 2 (um qmm para as projeções concatenadas, saída no layout do conv) não foi feita. O qmm já roda a ~10,8 TFLOPS (77% do pico) e o micro-bench indica só ~2% de ganho com a fusão. Entrou só o qmm v1 de 128 linhas (−6%).
- **hc:** a fusão completa norma+down+silu+up+sigmoid não foi feita. Entraram o down em duas passadas e o up + gate_mean (hc_read −31%).
- **`v14_verify` critério (d) e o ratchet V14/V15:** em aberto pelo clock/janela. O base reprova igual; precisa de uma janela fria para o juiz confirmar.
- **Próximos ganhos possíveis, fora desta fatia ou pequenos:**
  - atenção esparsa do prefill (`k_attn_sparse_gqa_shared` em `k_index.metal`, ~76 ms/chunk acima de 2048 chaves, ~8% de um chunk em 32K). É escalar; uma versão com mais ILP, ainda bit a bit, deve render 20–40 ms/chunk. Arquivo de outra posse (`k_index`/`blk_qsa`);
  - shared expert com gate+up+SiLU fundidos (~6 ms/chunk);
  - desquantização mais barata no MoE (parte fixa ~30%).
- **1K no servidor:** o TTFT tem partes fixas fora do tronco (semeadura MTP, tokenização), por isso a razão é 0,88 contra 0,74 no tronco.
