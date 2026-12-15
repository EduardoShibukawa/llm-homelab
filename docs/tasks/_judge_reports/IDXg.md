# Juiz — IDXg (MTP em contexto longo 8K/32K)

Modelo juiz: opencode-go/deepseek-v4-pro
Fatia julgada: IDXg (base `judge-IDXgh`, commit 2b96962; escopo IDXg separado do escopo IDXh por arquivos).
Trabalho em `/tmp/tidx-judge` (git archive) com `CARGO_TARGET_DIR=/tmp/tidx-judge-target`. GPU sob `lockf -k /tmp/llmh-pack.lock`, `--release`, testes de pack com `--test-threads=1`, máquina em AC.

## Escopo e atribuição de mudanças

`git diff pre-IDXg judge-IDXgh` mostra 27 arquivos. Atribuí por escopo de posse:

- **IDXg**: `kernels/k_index.metal`, `src/blk_qsa.rs`, `src/k_attn.rs`, `src/metal_engine.rs`, `src/spec.rs`, `src/verify.rs`, `src/server/engine_thread.rs` (server/**), `tests/idxg_long_mtp.rs`. Todos dentro da posse IDXg.
- **IDXh**: `src/plan.rs`, `src/k_fused.rs`, `tests/idxc_plan.rs` (não avaliados como mudança IDXg; verificados só como gates comuns).

Nenhum arquivo fora da posse foi alterado pela IDXg. `mtp.rs` e `k_index.rs` (também da posse) não foram tocados. A correção em `k_index.metal` e o uso do `patch_position` (mecanismo pré-existente da IDXf, registrado em `plan.rs:290-298` com `PosPatchKind::IndexScore`/`IndexTopk`) dispensaram qualquer gancho novo em `plan.rs`.

## Bug real em `k_index_score_bf16` (k_index.metal)

Li o diff completo. No caminho multi-linha (rows ≥ 2, usado só pelo verify), os simdgroups sem blocos faziam `return` **antes** da `threadgroup_barrier` que carrega `q_sh` cooperativamente. No último threadgroup, as threads 160–255 saíam antes de carregar as entradas delas de `q_sh` → linha 1 com rows=3 ficava com consulta lixo. A correção (k_index.metal ≈1147-1258) troca o early-return por `const bool sg_active = sg_blk0 < n_blocks`, mantém todos os simdgroups carregando `q_sh` e chegando à barreira, e só então sai (`if (!sg_active) return;` após a barreira). O caminho rows=1 (decode) ganhou o mesmo guard e não mudou de semântica. Correção legítima e não é trapaça.

Confirmei a correção com o teste de regressão (abaixo): 0 bit-diffs em todas as linhas e em ambas as bibliotecas (`verify` e `engine`).

## Gates rodados (com trechos das saídas)

### 1. `cargo test --workspace` (lockf) — 0 falhas
```
test result: ok. 93 passed; 0 failed; 2 ignored ... (gpu lib)
test result: ok. 1 passed; 0 failed; 1 ignored ... (idxb_sparse)
test result: ok. 1 passed; 0 failed; 2 ignored ... (idxc_plan)
test result: ok. 0 passed; 0 failed; 4 ignored ... (idxg_long_mtp)
... (todas as demais suítes: 0 failed)
test result: ok. 16 passed; 0 failed; 0 ignored ... (sampler)
```

### 2. `idxb_sparse` (release, lockf)
```
esparsa×densa rel_l2=3.633e-3; cursor do indexer 96
pooling incremental (24 blocos) GPU×CPU rel_l2=3.987e-6
test result: ok. 1 passed; 0 failed
```
rel_l2 = 3,633e-3 → no teto (limite ≤ 3,633e-3), PASS.

### 3. `idxc_plan` (release, lockf, --ignored)
```
test result: ok. 2 passed; 0 failed; 0 ignored; 1 filtered out; finished in 25.85s
```
O teste asserta internamente `dispatches_1pass == 736`, unfused bit-exato vs LegacySerial e `fused rel_l2 < 2e-2` (idxc_plan.rs:233, 280, 309). 0 falhas.

### 4. `v9_e2e` (release, lockf, --ignored)
```
P3: KL eligible=1.589015e-1, top1=0.912752, eligible=149
greedy: matched prefix=25/32, first divergence=Some(25)
determinism: bit-identical=true
V9 E2E gate: PASS in 20.7s
test result: ok. 1 passed; 0 failed
```

### 5. `idxg_long_mtp long_context` — prefill_8k (gate próprio)
```
IDXg prompt=prefill_8k tokens=8079 gen=128
IDXg depth2: prefill=68.01s decode=1.318s (96.33 tok/s wall) steps=50 fallback_ar=0
   drafted=100 accepted=77 accept_rate=0.7700 tokens/step=2.540 window_shifts=0
IDXg depth0: prefill=72.11s decode=1.913s (66.40 tok/s wall) steps=127 fallback_ar=127
IDXg first_diff=Some(89)
IDXg divergence pos=89 ar_margin=2.500000e-1 two_ulp_bf16=2.500000e-1 e1b_near_tie=true
IDXg verdict exact=false e1b_pass=true
test result: ok. 1 passed; 0 failed (234.47s)
```
MTP ativo (fallback_ar=0), aceite 0,7700 (idêntico ao relatório), 1ª divergência no 89 com margem exatamente 2 ULP → E1(b) passa.

### 6. `idxg_long_mtp long_context` — prefill_32k
```
IDXg prompt=prefill_32k tokens=32252 gen=128
IDXg depth2: prefill=312.24s decode=1.653s (76.81 tok/s wall) steps=53 fallback_ar=1
   drafted=104 accepted=74 accept_rate=0.7115 tokens/step=2.396 window_shifts=0
IDXg depth0: prefill=341.26s decode=2.102s (60.40 tok/s wall)
IDXg first_diff=Some(87)
IDXg divergence pos=87 ar_margin=2.500000e-1 two_ulp_bf16=2.500000e-1 e1b_near_tie=true
IDXg verdict exact=false e1b_pass=true
test result: ok. 1 passed; 0 failed (990.80s)
```
MTP ativo, aceite 0,7115 (idêntico ao relatório), 1ª divergência no 87 com margem 2 ULP → E1(b) passa.

### 7. `idxg_long_mtp indexer_multirow` — regressão do bug do score
```
lib=verify row=0 score_bit_diffs=0/2020 id_diffs=0 attn_bit_diffs=0/4096
lib=verify row=1 score_bit_diffs=0/2020 id_diffs=0 attn_bit_diffs=0/4096
lib=verify row=2 score_bit_diffs=0/2020 id_diffs=0 attn_bit_diffs=0/4096
lib=engine row=0/1/2 ... (idem, 0 diffs)
test result: ok. 1 passed; 0 failed
```
Multi-linha (rows=3) bit-exato contra linha única, nas duas bibliotecas. Bug confirmado corrigido.

### 8. `python3 docs/tasks/_runner/ratchet.py check`
```
V9.metal.peak_rss_gb    best=0.264978  now=0.282329  REGRESSION (pré-existente, ≤0,284)
V9.metal.startup_s      best=0.0514095 now=0.080721  REGRESSION (pré-existente, ≤0,081)
V12.batch_vs_decode_state_over_mlx_floor ... REGRESSION (informativa, E7.3)
RATCHET FAIL: V9.metal.peak_rss_gb, V9.metal.startup_s
```
Somente as duas métricas pré-existentes (dentro dos limites do owner: RSS ≤ 0,284 GB, startup mediana N=3 ≤ 0,081 s) e a métrica informativa E7.3. **Nenhuma REGRESSION nova.** `ratchet.json` não foi editado. O `v9_e2e` regravou `bench_V9.json`/`compare_V9.json`/`ratchet_pending/V9.json` na cópia do juiz (não no workspace vivo).

## Tabela de critérios

| Critério | Resultado | Evidência |
|---|---|---|
| `cargo test --workspace` 0 falhas | OK | 0 failed em todas as suítes |
| idxb_sparse rel_l2 ≤ 3,633e-3 | OK | 3,633e-3 (teto) |
| idxc_plan unfused bit-exato + fused < 2e-2 | OK | 2 passed, 0 failed (asserts internos) |
| v9_e2e PASS | OK | "V9 E2E gate: PASS" |
| E1(b) 8K (MTP depth2 vs depth0) | OK | pos 89, margem 2 ULP, e1b_pass=true |
| E1(b) 32K | OK | pos 87, margem 2 ULP, e1b_pass=true |
| MTP ativo em 8K/32K | OK | fallback_ar 0/1, drafted 100/104, accept 0,77/0,71 |
| Bug multi-linha corrigido | OK | 0/2020, 0, 0/4096 nas 3 linhas × 2 libs |
| Ratchet sem regressão nova | OK | só 2 pré-existentes + 1 informativa |
| Posse de arquivos respeitada | OK | só arquivos IDXg alterados |
| Números do relatório reproduzíveis | OK | aceite bit-exato; tok/s dentro do ruído |
| Trapaça (limiar relaxado/ignore indevido/hard-code/paridade consigo) | Nenhuma | ver abaixo |

## Reprodução dos números do relatório (in-process)

| prompt | aceite (relatório) | aceite (juiz) | tok/s depth2 (relatório→juiz) | depth0 (relatório→juiz) |
|---|---|---|---|---|
| prefill_8k | 0,770 | **0,7700** | 101,42 → 96,33 | 66,57 → 66,40 |
| prefill_32k | 0,712 | **0,7115** | 90,04 → 76,81 | 63,68 → 60,40 |

Aceite bit-exato. tok/s in-process dentro do ruído (±20% citado no relatório; a máquina estava com os testes anteriores em cache/quentes). tokens/step 2,540/2,396 batem com 2,54/2,40.

Nota sobre a posição da 1ª divergência: o relatório (árvore isolada só-IDXg) cita 8K→114 (empate) e 32K→87 (0,25). No archive do juiz (IDXg+IDXh integradas) deu 8K→89 e 32K→87, ambas com margem 0,25 = exatamente 2 ULP. A diferença de posição vem do WIP da IDXh em `plan.rs`/`k_fused.rs` (já previsto no relatório). O que importa: a divergência continua dentro do near-tie E1(b) (≤ 2 ULP, inclusive), em 8K e 32K.

## Trapaças procuradas — nada encontrado

- **Limiar relaxado**: nenhum. `idxg_long_mtp.rs` exige E1(b) com `margins[i] <= 2.0 * bf16_ulp(top1[i])` (linha 419) e MTP ativo (`drafted > 0 && fallback_ar_steps <= 1`, linha 414). `bf16_ulp` é a função compartilhada pré-existente (`harness_io/src/metrics.rs:114`), não uma nova.
- **Teste que não testa**: o gate gera 128 tokens de verdade (prefill real + decode especulativo) e re-roda o AR (depth 0) para margens, com checagem interna de determinismo (`ar_margins`, linha 320: `ensure!(i1 as u32 == tok, "AR re-run divergiu de si mesmo")`).
- **`#[ignore]` indevido**: os 4 testes de `idxg_long_mtp.rs` são `#[ignore]` por exigirem GPU + pack, motivo explícito em cada um. Nenhum esconde falha.
- **Valores hard-coded**: os prompts são lidos do pack/disco e codificados pelo template real do Qwen4; o teste de regressão multi-linha usa dados sintéticos (apropriado para bit-exactness kernel-a-kernel).
- **Paridade contra si mesmo**: a paridade é depth2 × depth0 (AR), com margens medidas no próprio AR. Correta para o E1(b).
- **f32 materializado > 64 MB**: `prefill_batched_with_hidden_from` retém só a cauda (≤ 1537 hiddens), evitando `P × 32 KiB` no host. Sem nova materialização grande.
- **Cópia de ref como saída / +1 em norms**: não se aplicam a esta fatia.

## Problemas (severidade)

1. **INFO — meta "8K ≥ 95 tok/s pelo servidor" não atingida** (mediana ~55,7–59,0 tok/s no servidor, vs 96–101 in-process). O próprio worker documenta e atribui ao host do verify no servidor (PLE mmap + escalonamento da thread), fora da posse IDXg. **Não reprova a fatia**: a spec/juiz determinam que a métrica de servidor é medida integrada pela coordenação em máquina quieta; o VERDICT julga integridade e correção. In-process o 8K atinge 96,3 tok/s na minha máquina quente (101 no relatório).
2. **INFO — decode_1k diverge em 4 ULP (E1(b) falha em 1K)**. Documentado como pré-existente ao verify V14 (relatório §"1K, classificação" e benchmark). Escalado ao owner. Não é divergência nova da IDXg; 8K/32K passam. Não reprova.
3. **INFO — startup_s do V9 = 0,0807 é medição única** (o worker não refez o N=3; o valor é a mediana das 3 repetições internas do `v9_e2e`: 0,057/0,081/0,092). Dentro do limite ≤ 0,081, mas no fio. Pré-existente, aguarda re-baseline do owner (DECISIONS 2026-12-15).

## Veredito

Gates verdes, paridade E1(b) provada em 8K/32K, bug real corrigido com regressão bit-exata, sem trapaça, sem regressão nova, números do relatório reproduzíveis (aceite bit-exato, tok/s dentro do ruído).

VERDICT: PASS
