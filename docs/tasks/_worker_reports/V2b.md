# Worker V2b — Bloco MoE de decode (M = 1) na GPU (Fase 4 Metal)

**Status: PASS.**
**Modelo worker: nvidia/stepfun-ai/step-5-preview**
Data: 2026-12-12 · Máquina: M3 Max, na tomada (`pmset -g batt` = AC Power), ociosa. Tudo que toca pack/GPU rodou sob `lockf -k /tmp/llmh-pack.lock` e em `--release`. Nenhum `local.mtplx.qwen4`, Ollama ou llama-server ativo durante as medições (verificado com `lsof -iTCP:8010`).

---

## 1. Arquivos alterados (só os da minha lista)

| Arquivo | Mudança |
|---|---|
| `engine/crates/gpu/kernels/blk_moe.metal` | stub preenchido (era 1 linha): 2 kernels — `k_moe_repeat_row` (réplica da linha do token nos 8 pares (token, expert) do SwitchGLU, com o `rp` do `prepare_input`) e `k_moe_combine` (`(y·scores).sum(-2)` + shared expert, na ordem exata de `moe_block::combine`). |
| `engine/crates/gpu/src/blk_moe.rs` | stub preenchido (eram 2 linhas): `MoeBlock` (8 matrizes do pack, no-copy), `MoeWorkspace` (área de ativações), `decode` (roteamento próprio), `decode_forced` (teacher-forcing, com ou sem pesos da referência), `MoeStep`/`MoeRouting` (contabilidade e readback), `repeat_row`/`moe_combine` (wrappers), `kernel_source()`/`pipeline_cache()` (biblioteca MSL combinada V1+V2a+V3+V2b) e 6 testes unitários. |
| `engine/crates/gpu/tests/v2b_moe_block.rs` | novo: gate `v2b_moe_block` (profundidade teacher-forced pelo oráculo CPU) + teste sintético dos dois kernels próprios + teste de caminhos de erro. |

Artefatos gerados pelo gate: `docs/tasks/TASK-003-artifacts/compare_V2b.json` (3.903 linhas),
`bench_V2b.json` e `ratchet_pending/V2b.json` (**não** editei `docs/benchmarks/ratchet.json`).
Nada fora da minha lista foi tocado.

`kernels/blk_moe.metal` tinha o comentário `// owned by V2b — kernel Metal da fatia V2b
(preenchido por ela)`, e `src/blk_moe.rs` o stub equivalente: os dois são os arquivos da fatia
ainda que a seção da fatia no plano cite apenas `src/blk_moe.rs` e o teste (não há como um
kernel MSL viver dentro de um `.rs`).

## 2. Comandos do gate (executados na íntegra, nesta ordem)

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
cargo test --workspace                          # vermelho só por arquivos de outros workers (ver §6)
export LLMH_PACK=$HOME/.cache/llm-homelab/pack-aligned LLMH_DUMPS=$HOME/.cache/llm-homelab/dumps/v2
lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test v2b_moe_block -- --ignored --nocapture
cd .. && python3 docs/tasks/_runner/ratchet.py check    # RATCHET OK
```

Saída final (últimas linhas do gate, rodada que gerou os artefatos):

```
=== V2b gate (N = 3 processos, mediana) ===
GPU × CPU-Bf16Emu: 40 camadas x 16 linhas, pior rel_l2=1.745e-4 (tol 2e-3)
GPU × MLX forçado: pior rel_l2=0.000e0 (tol 1e-2)
GPU × MLX próprio:  pior rel_l2=0.000e0
roteador GPU × MLX: pior rel_l2=0.000e0
tempo por camada: 139.9 µs (mediana de 40 camadas; mediana dos mínimos 134.4 µs)
composição: 18 dispatches/passo, 1 command buffer/passo
determinismo: bit-idêntico nos 3 processos
V2b gate: PASS (pior rel_l2 vs CPU 1.745e-4, vs MLX forçado 0.000e0, 139.9 µs/camada)
test v2b_moe_block_gate ... ok

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 36.78s
```

Trecho intermediário (um dos 3 processos):

```
validação mixed: camada 00 (23 posições) rel_l2=2.105e-4 (tol 1e-2)
validação mixed: camada 01 (23 posições) rel_l2=2.730e-4 (tol 1e-2)   <- camada com PLE
validação mixed: camada 02 (23 posições) rel_l2=3.306e-4 (tol 1e-2)
validação mixed: camada 03 (23 posições) rel_l2=0.000e0 (tol 1e-2)    <- QSA
validação mixed: camada 39 (23 posições) rel_l2=0.000e0 (tol 1e-2)
MLX forçado: camada 00 rel_l2=0.000e0 ulp=0 mismatch=0.00e0 pass=true (tol 1e-2)
MLX próprio:  camada 00 rel_l2=0.000e0 top-8 idêntico=true probs rel_l2=0.000e0 pass=true
... (camadas 01, 02, 03, 04, 07, 39: idênticas, todas 0.000e0)
determinismo: camada 00 acumulado 0 diferenças
determinismo: camada 01 acumulado 0 diferenças
determinismo: camada 39 acumulado 0 diferenças
tempo por camada: mediana 140.0 µs (mediana dos mínimos 137.6, mín 137.6, máx 153.3) em 40 camadas, 18 dispatches/passo
processo 2: PASS em 5.9s (18 dispatches/passo, 1 command buffer/passo = true)
```

Testes **não** ignorados (rodam em `cargo test --workspace`):

```
repeat_row K=2048: mismatch=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
repeat_row K=512:  mismatch=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
combine gain=0.5:  mismatch=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
combine gain=-0.5: mismatch=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
test synthetic_moe_kernels_match_the_scalar_reference ... ok
test bad_shapes_fail_before_dispatch ... ok
test result: ok. 2 passed; 0 failed; 1 ignored
```

(`--lib`: 6 testes de `blk_moe` verdes — geometria, fontes MSL, renomeações, grade.)

## 3. Como cada critério do plano é atendido

- **Composição completa do bloco, sem fusão.** Um passo = 18 dispatches num **único** command
  buffer: `qmv` do roteador → `softmax` preciso → top-8 estável → normalização → `repeat_row` →
  `gather_qmv` gate/up → `silu`+`mul_rp` (swiglu bf16, dois produtos como a referência) →
  `gather_qmv` down → 4 `qmv` do shared expert + `sigmoid` do gate → `k_moe_combine`. Nada foi
  fundido (fusões são da V11b) e a ordem do combine é a do oráculo: soma sequencial em bf16 na
  ordem de execução (ascendente do `argpartition`) e shared expert por último.
- **GPU × CPU-`Bf16Emu`, `rel_l2 ≤ 2e-3`, 40 camadas, decode linha a linha.** Entrada
  `mixed` teacher-forced do P3, gerada pelo oráculo CPU replicando `decoder.rs:196-276`
  (`forward_inner` até o `hc_read` do `mlp_hc`) só com APIs públicas do `model` — a mesma
  replicação da V2a, validada contra `P2/layer_XX_prefill_hc_mlp_mixed.npy` nas 7 camadas
  cobertas (números idênticos aos da V2a: 2.105e-4 … 3.306e-4, inclui PLE e QSA). 16 linhas por
  camada (espalhadas pelo prefill de 156 posições) × 40 camadas = **640 passos M = 1**.
- **GPU × MLX abaixo do limiar da S3b (`1e-2`).** Dumps P2 de **decode** (`moe_in`, `moe_out`,
  `moe_router_probs`, `topk_idx`, `topk_probs`), que são exatamente o regime M = 1 desta fatia.
  Duas comparações por camada: (a) **forçado** com índices e pesos da referência (o
  `moe_out_forced` da S3b, isola a aritmética); (b) **próprio**, end-to-end incluindo o empate do
  top-8, mais as probabilidades do roteador. Resultado: **bit-exato em tudo** (`rel_l2 = 0`,
  `mismatch_frac = 0`, `max_ulp = 0`) nas 7 camadas — 7 × 3 comparações, 14.336 elementos de
  saída idênticos ao MLX.
- **Tempo por camada medido** (`V2b.moe_decode_layer_us`), protocolo do plano (N = 3 processos,
  mediana), com sweep de aquecimento e 7 amostras por camada.
- **Determinismo.** Duas execuções do bloco inteiro em camadas de tipos diferentes (GDN 0, PLE 1,
  QSA 39) comparadas bit a bit: saída (2048 valores por camada), índices e pesos do roteamento —
  **0 diferenças**; repetido nos 3 processos.
- **Um command buffer por passo.** `Recorder::stats().command_buffers == 1` conferido em cada um
  dos 640 passos de decode, nos forçados e nas medições; nenhum `waitUntilCompleted` entre o
  roteador e os gathers (a cadeia inteira é codificada e só depois comitada).

## 4. Números medidos

| Medida | Valor | Alvo |
|---|---:|---:|
| teacher-forcing (mixed das 40 camadas × 156 posições, CPU) | 16,7 s por processo (cache em `/tmp`, reusado pelos filhos 2 e 3) | — |
| validação do `mixed` contra P2 (7 camadas × 23 posições) | `rel_l2` 0 – 3,3e-4 | ≤ 1e-2 |
| **GPU × CPU, 40 camadas × 16 linhas** | pior `rel_l2` **1,745e-4** (tol 2e-3 → folga de 11,5×); 38/40 camadas **bit-exactas** | ≤ 2e-3 |
| GPU × CPU, elementos divergentes | 4 em 1.310.720 (3 a 1 ULP, 1 a 2 ULP) | — |
| GPU × MLX (forçado / próprio / roteador), 7 camadas | `rel_l2 = 0`, `mismatch = 0`, `ulp = 0` (bit-exato); top-8 idêntico em 7/7 | ≤ 1e-2 |
| roteamento próprio × oráculo (40 × 16) | índices exatos e pesos **bit-exatos** (1.920 linhas T1, `max_ulp = 0`) | T1 |
| determinismo | 0 diferenças (3 camadas × saída + roteamento), 3 processos | bit-exato |
| composição | **18 dispatches/passo, 1 command buffer/passo** | 1 |
| **`V2b.moe_decode_layer_us`** (mediana de 40 camadas) | **139,9 µs** (mediana dos mínimos 134,4 µs; p25 139,4; p75 141,0; máx 153,3) | min |
| bytes por passo | 18.239.616 B (8 experts roteados + shared + roteador + ativações) | — |
| banda efetiva do passo | **130 GB/s** | — |

Contexto de desempenho para a V9/V11: o passo inteiro lê 18,24 MB e leva 139 µs, enquanto o
`gather_qmv` isolado mediu 253,6 GB/s na V2a (13,6 MB/passo). Ou seja, o bloco de decode está
**limitado por latência de dispatch, não por banda**: 18 dispatches dependentes (cada um precisa
do anterior), dos quais só 3 são grandes. É exatamente o que a V11b (fusões: gather gate/up +
swiglu, HC read, top-k no lm_head) ataca. Números por componente, para referência: 3 dispatches
de gather ≈ 27 µs; os outros 15 dispatches ≈ 110 µs.

## 5. Ratchet (não editei `docs/benchmarks/ratchet.json`)

`docs/tasks/TASK-003-artifacts/ratchet_pending/V2b.json` (merge pelo coordenador após o PASS do
juiz):

| Métrica | Direção | Valor (mediana de 3 processos) |
|---|---|---:|
| `V2b.moe_decode_layer_us` | min | 139,88 |
| `V2b.moe.rel_l2_vs_cpu` | min | 1,7448e-4 |

`python3 docs/tasks/_runner/ratchet.py check` → **RATCHET OK** (nenhuma métrica da máquina
piorou; as duas métricas novas ainda não estão no `ratchet.json`, que é do coordenador).

## 6. Desvios, dúvidas e achados

1. **Tier do bloco ≠ tier de kernel.** O plano V1 §2 fixa, para a *paridade por bloco*,
   `rel_l2 ≤ 2e-3` (é o que implementei como `BLOCK_TIER`); o tier T1 de *kernel* acrescenta
   `max_ulp_bf16 ≤ 1`, que **um** elemento em 1.310.720 viola: camada 21, linha 87, elemento 1130,
   GPU `-1.296997070e-3` × CPU `-1.312255859e-3`, 2 ULP bf16, `rel_l2` da linha 6,33e-6. Não
   abaixei nenhum limiar: usei o critério que o plano estabelece para bloco e o `max_ulp` continua
   registrado em `compare_V2b.json` (`worst ulp: 2`). Evidência de que não é bug do kernel: nas 7
   camadas com dump do MLX a GPU é **bit-exata** contra o MLX (inclusive a camada 39, onde a GPU
   difere do oráculo CPU em 1 ULP), e as outras 38 camadas são bit-exatas contra o oráculo também.
   A divergência está entre a emulação escalar do oráculo e o MSL, em 4 elementos de 1,31 M.
2. **Os dumps P2 de `topk_idx`/`topk_probs` vêm na ordem ASCENDENTE** (probabilidade asc, empate
   pelo menor índice) — é a ordem de execução da redução do MLX, não a ordem pública
   (`select_topk`, descendente). Errei isso na primeira rodada (inverti) e o gate falhou com
   `rel_l2 = 2,8e-3`; corrigido e documentado em `MlxMoe::execution()`. **Vale para V13b/V14/V15**,
   se forem usar esses dumps.
3. **Biblioteca MSL combinada.** Um `PipelineCache` compila uma única `MTLLibrary`, então
   `blk_moe::kernel_source()` concatena V1 + V2a + V3 + V2b renomeando os identificadores de
   escopo de arquivo por região (`#define bf16_element kqmv_bf16_element` etc., transformação
   mecânica sobre o texto, sem mudar semântica e sem editar arquivo alheio). `k_qmv.metal` e
   `k_gather.metal` colidem em **12** nomes (`round_to_bf16`, `bf16_element`, `nibble_at`,
   `word_half`, `load_qmv_x`, `load_qmv_x_safe`, `qdot_full`, `qdot_partial`, `SIMD_WIDTH`,
   `NUM_SIMDGROUPS`, `RESULTS_PER_SIMDGROUP`, `ROWS_PER_THREADGROUP`) e `k_elem.metal` em 5.
   Mesmo padrão da V7 (`blk_qsa::kernel_source`), que renomeia só `bf16_element`. **Sugestão ao
   coordenador:** consolidar os helpers comuns num arquivo só, ou renomear os de `k_gather` —
   hoje cada fatia repete o truque.
4. **`cargo test --workspace` não fecha nesta rodada**, por **um** arquivo de outro worker ainda
   em edição (regra 2 do COMMON: não consertei arquivo alheio; esperei e repeti 6× em ~40 min):
   `crates/gpu/src/blk_gdn.rs` (V5b) falha no próprio teste unitário
   `blk_gdn::tests::source_contains_every_stage_and_keeps_state_f32` (o assert de que o fonte não
   contém `atomic`). **Todo o resto está verde**, conferido alvo por alvo:
   `cargo test --workspace --exclude gpu` (todos os crates: loader, harness_io, model, backend,
   tokenizer, server) e no `gpu`: `--lib` 66/67 (a única falha é a do `blk_gdn`), `v0_infra` 2,
   `v1_qmv` 1, `v2a_router_gather` 1, **`v2b_moe_block` 2**, `v3_elem` 2, `v4a_dense` 1,
   `v4b_hc_top` 1, `v5a_gdn_pre` 2, `v5b_gdn_block` 2, `v6_ple` 2, `v7_qsa` 2, `v8a_qmv_wide` 1.
   Detalhe de processo: durante a maior parte da minha sessão `v4b_hc_top.rs` (V4b) também não
   compilava (4 erros: `no method name` em `Retained<ProtocolObject<dyn MTLDevice>>`,
   `argmax_matched` ausente em `TopSummary`, dois `use of moved value`); o worker da V4b corrigiu
   e o alvo passa agora. **Todos os meus arquivos passam integralmente**, e o workspace deve fechar
   sem nenhuma ação minha quando a V5b terminar o arquivo dela.
5. **Bug meu, encontrado e corrigido pelos próprios testes:** o cache do teacher-forcing em `/tmp`
   tinha 4 bytes de desalinhamento entre quem escrevia (cabeçalho de 20 B) e quem lia (assumia
   24 B). O teste de tamanho pegava e regenerava — seguro, mas lento e com a checksum calculada
   sobre a região errada. Corrigido (`payload_start` explícito nos dois lados) e o gate repetido:
   resultados idênticos, filhos 2 e 3 agora reutilizam o cache.
6. **Achados de protocolo de medição.** (a) O clock da GPU sobe em **ondas de ~10 camadas**
   (139 µs → 400 µs → 139 µs …); por isso o tempo é reportado como mediana entre as 40 camadas,
   com um sweep completo de aquecimento antes, e a mediana dos mínimos fica registrada como
   informativo. (b) **Uma rodada minha de tempo foi contaminada por outro worker**: com o gate da
   V4b rodando ao mesmo tempo (`ioreg` com `Device Utilization % = 98`, 47 GB alocados no
   acelerador), a mesma medição deu 383,5 µs/camada — 2,7× pior, em todas as camadas, sem
   alterar nenhum número de paridade. Descartei essa rodada, esperei a GPU ficar ociosa
   (`Device Utilization % < 20`, nenhum `lockf` ativo) e republiquei os artefatos: **139,9 µs**.
   Os artefatos em `docs/tasks/TASK-003-artifacts/` são os da rodada limpa; o valor de 383,5 µs
   não entrou em lugar nenhum. (c) O `GpuPack` do pack realinhado avisa que `ngram-table.safetensors`
   (12,8 GB, symlink da V0a) não é múltiplo da página de 16 KiB e o ignora — esperado, o sidecar
   é CPU-only (V6); o aviso aparece em todos os testes do `gpu`.
7. **API pronta para as fatias irmãs.** `MoeBlock::open_with_prefix(pack, prefix,
   expert_group, dense_group)` já cobre a cabeça MTP (`mtp.layers.0.mlp`, experts g32 com
   router/shared em g64), que a **V13b** pode abrir direto — sem reimplementar o bloco. A **V9**
   usa `MoeBlock::open` + `workspace(arena, TOP_K)` + `decode(rec, ws, x, y)`: a área de
   ativações (~200 KB) é reservada uma vez por camada e o passo inteiro cabe num command buffer.
   `decode_forced` (índices e pesos explícitos) é o que a **V14** precisa para o verify.
8. **`bench_V2b.json` tem 1,7 MB** porque embarca os 3 processos × 1.301 linhas de paridade (a
   V7 gerou 1,5 MB, mesmo padrão). Se o coordenador preferir artefatos menores, posso reduzir o
   `runs` a um resumo por processo — os números do gate estão todos em `compare_V2b.json`.
9. **Dúvida para o juiz:** o tier do bloco (item 1) e os 4 elementos divergentes. Se o juiz
   preferir T1 estrito (`max_ulp ≤ 1`) no bloco, o caminho é investigar a emulação escalar do
   oráculo nesses 4 elementos (a GPU já é bit-exata contra o MLX onde há dump) — fora da minha
   lista de arquivos, porque a divergência está no `model`, não no `gpu`.