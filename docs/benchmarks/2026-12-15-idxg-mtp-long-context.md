# IDXg — MTP depth 2 em contexto longo (8K/32K) com indexer

**Data:** 2026-12-15 · **Fatia:** T-IDX IDXg · **Worker:** Claude Opus 5.5 (Orca)

## O que mudou (resumo técnico)

1. **Verify esparso (V14 + indexer).** O plano do verify (`r = 2..4`) passa a
   capturar, nas camadas QSA com indexer anexado, `index_qk_proj` (qmv_wide) →
   `k_index_prep_pool_multi` → `k_index_score_bf16` (rows = r) →
   `k_index_topk_parallel` → `k_attn_sparse_2pass_1_opt`/`_2`, gravando chaves
   cruas e blocos no **mesmo** `IndexerCache` do decode. Posições via
   `ScheduledPlan::patch_position` (sem mudar `plan.rs`). O cursor do indexer
   avança no verify e recua no `commit`.
2. **Bug corrigido em `k_index_score_bf16` (multi-linha).** O kernel fazia
   early-return dos simdgroups sem blocos **antes** da `threadgroup_barrier`
   que carrega `q_sh`; no último threadgroup parte de `q_sh` (a linha 1 com
   rows = 3) ficava sem carregar → scores lixo nos últimos ≤ 63 blocos → top-k
   errado. Regressão coberta por `idxg_long_mtp::indexer_multirow_kernels_match_single_row`
   (rows = 3 bit-exato contra rows = 1 em score, ids do top-k e atenção).
3. **Cabeça MTP com janela deslizante.** O cache KV da cabeça (2.048) vira uma
   janela: quando falta espaço, descarta os tokens mais antigos até sobrar
   `cap − 512` (memmove no host, `KvCacheGpu::shift_front`) e o RoPE usa
   posição absoluta (`pos_offset + idx`). O prefill semeia só a cauda de até
   1.536 linhas e o tronco retém só esses hiddens
   (`prefill_batched_with_hidden_from`), em vez de `P × 32 KiB` no host.
   `LLMH_MTP_KV_CAP` permite janela maior (alternativa medida abaixo).

## Paridade greedy (critério E1(b) da Emenda E9)

`lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test idxg_long_mtp long_context -- --ignored --nocapture --test-threads=1`
(128 tokens, depth 2 contra depth 0, mesmo processo, indexer ligado).

| prompt | tokens | 1ª divergência | margem AR | 2 ULP bf16 | E1(b) |
|---|---:|---:|---:|---:|---|
| decode_1k | 1.025 | 48 | 0,5 | 0,25 | **falha** (pré-existente, ver abaixo) |
| prefill_8k | 8.079 | 114 | 0 (empate) | 0,25 | passa |
| code8k (fonte Rust) | 7.188 | 12 | 0,125 | 0,25 | passa |
| prefill_32k | 32.252 | 87 | 0,25 | 0,25 | passa |
| code32k (fonte Rust) | 26.704 | 48 | 0 (empate) | 0,25 | passa |

Determinismo: 1K rodado 2× na árvore isolada → mesmos tokens e mesma divergência.

**1K (4 ULP) é pré-existente ao verify V14, não à IDXg:**
- checkpoint `pre-IDXg`, mesmo prompt: indexer ligado diverge no token 7
  (margem 0,25, near-tie); indexer desligado diverge no 47 (margem 0,125).
  Com o código IDXg e indexer desligado o resultado é idêntico ao checkpoint
  (47, 0,125) — o caminho sem indexer não mudou.
- Teste `verify_commit_chain_matches_ar` (verify r=3 + commit encadeados
  sobre os próprios tokens do AR, com e sem rollback): os logits do verify
  diferem do decode M=1 a partir do índice 4 **sem indexer** (verify denso
  original, `max |Δlogit| = 3,69`, média do máximo por linha 1,05) e a partir
  do 5 com o verify esparso novo (`max |Δ| = 1,75`, média 0,79). Uma inversão
  com margem 0,5 está dentro do ruído que o verify V14 já tinha; nas três
  primeiras linhas a partir do prefill o verify esparso é bit-exato ao AR
  (`rel_l2 = 0`). A causa é a numérica do restante do verify V14 (mesma
  família do empate de MoE top-8 qmv_wide × qmv_fast registrado na E9).

## Aceite e decode in-process (128 tokens)

| prompt | depth 2 tok/s | aceite | tokens/passo | depth 0 tok/s |
|---|---:|---:|---:|---:|
| decode_1k | 102,98 | 0,667 | 2,31 | 67,63 |
| prefill_8k | **101,42** | 0,770 | 2,54 | 66,57 |
| prefill_32k | 90,04 | 0,712 | 2,40 | 63,68 |
| code8k | 59,55 | 0,512 | 2,02 | 55,01 |
| code32k | 66,21 | 0,529 | 2,05 | 57,29 |

### Alternativas de desenho medidas (prefill_8k)

| desenho | aceite | tok/s |
|---|---:|---:|
| verify esparso + janela MTP 2.048 (**escolhido**) | 0,770 | 101,42 |
| verify esparso + janela MTP 8.192 (`LLMH_MTP_KV_CAP=8192`, cabeça vê ~todo o contexto denso) | 0,496 | 58,72 |
| verify **denso** antigo + janela 2.048 (`LLMH_VERIFY_DENSE=1`, antes do fix do kernel) | 0,466 | 50,25 |
| verify esparso com o bug do score (antes do fix) | 0,823 | 99,85 |

A janela local de 2.048 dá aceite maior que a cabeça densa sobre o contexto
inteiro. Não implementei o indexer dentro da cabeça MTP: a janela já iguala o
aceite de 1K em 8K/32K, e a cabeça densa longa foi pior.

## Servidor (protocolo comum, porta 8111, N=3, 64 tokens)

Binários das árvores isoladas (`git archive pre-IDXg` e `pre-IDXg` + só os
arquivos da IDXg), para não misturar o WIP da IDXh. Medidas com outras fatias
compilando na máquina (lockf cobre só a GPU): **ruído alto** (±20%).

| ctx | antes (pre-IDXg, MTP só ≤ 2K) | depois (IDXg) | depois, rodada 2 |
|---|---|---|---|
| 1K | 67,54 / 71,71 / 69,33 → **69,33** | 69,17 / 68,54 / 72,57 → **69,17** | 55,46 / 62,52 / 67,14 → 62,52 |
| 8K | 57,62 / 61,26 / 53,82 → **57,62** (AR) | 54,59 / 81,04 / 55,70 → **55,70** (MTP) | 59,02 / 67,48 / 52,47 → 59,02 |
| 32K | 50,54 / 49,82 / 47,04 → **49,82** (AR) | 49,73 / 58,56 / 65,24 → **58,56** (MTP) | — |

MTP ativo confirmado no servidor por `LLMH_SPEC_LOG=1` (linhas `spec:` com
`fallback_ar ≤ 1`, aceite 0,39–0,65 em 8K/32K). TTFT 8K ~77 s, 32K ~307 s.

**Por que o servidor não repete o in-process:** (a) a resposta do servidor
(sem system prompt, nonce) tem aceite menor (~0,5 contra 0,77); (b) no
servidor o verify gasta ~28–34 ms de parede para 18–19 ms de GPU, ~10–12 ms de
host por passo, contra ~1,5 ms in-process. Suspeita principal: o gather do
sidecar PLE (`ngram-table` mmap) com páginas frias no caminho crítico de cada
verify, mais escalonamento da thread do motor. Subir a QoS da thread do motor
(`USER_INTERACTIVE`) baixou para 3–12 ms (1K 72,52 mediana), sem eliminar.

## Memória (servidor, depois de 32K)

| | phys_footprint (fim) | phys_footprint_peak |
|---|---:|---:|
| antes | 2.790 MB | 19 GB |
| depois | 2.711 MB | 18 GB |

O pico de ~18–19 GB é do prefill de 32K e já existia; a IDXg não o piora
(retém só 1.536 hiddens em vez de 32K × 32 KiB ≈ 1 GiB). Os ~1,84 GiB citados
no handoff eram o footprint MoE, não o pico do processo.
