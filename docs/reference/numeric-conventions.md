# Convenções numéricas

Referência das tolerâncias, das precisões e das regras de determinismo usadas
pelos gates de paridade do engine. Todo o conteúdo aqui foi conferido contra o
código no commit `b023566b27893bbb1105e3bea7683f3d8b6eba0a` e revalidado
contra `5140c27b10afbad57b60d1bd74839e066be2c578` (HEAD no fim da fatia); cada
afirmação sobre código traz `arquivo:linha`.

Autoridade normativa: `docs/ADRs/006-engine-layered-runtime.md`,
`docs/tasks/_worker_specs/TIDX-COMMON.md` e as emendas `E1`…`E9` em
`docs/reviews/`. Este documento **descreve** o que o código faz; não é uma
especificação nova. Divergências entre um valor publicado e o valor que o
código efetivamente exige estão registradas em [Divergências conhecidas](#7-divergências-conhecidas-não-resolvidas) e
**não são resolvidas aqui**.

---

## 1. Métricas

As métricas vivem em `engine/crates/harness_io/src/metrics.rs` e são consumidas
pelo harness de paridade da GPU (`engine/crates/gpu/src/harness.rs`).

| Métrica | Definição | Fonte |
|---|---|---|
| `rel_l2` | `‖ref − cand‖₂ / ‖ref‖₂`, acumulado em `f64` | `engine/crates/harness_io/src/metrics.rs:12` |
| `max_abs` | maior erro absoluto elemento a elemento | `engine/crates/harness_io/src/metrics.rs:34` |
| `cosine` | similaridade de cosseno em `f64` (0 se alguma norma for 0) | `engine/crates/harness_io/src/metrics.rs:44` |
| `kl_from_logits` | `KL(ref ‖ cand)` sobre logits **não normalizados**, via `log_softmax` | `engine/crates/harness_io/src/metrics.rs:82` |
| `bf16_ulp` | distância entre BF16 adjacentes **na binade do valor** (trunca, não arredonda) | `engine/crates/harness_io/src/metrics.rs:114` |
| `mismatch_frac` | fração de elementos cujos valores arredondados a BF16 diferem | `engine/crates/gpu/src/harness.rs:23` |
| `max_ulp_bf16` | maior distância em ULP BF16 entre os valores arredondados, com `−0.0` normalizado para `0.0` | `engine/crates/gpu/src/harness.rs:24` |

`rel_l2` retorna `+∞` quando a referência é o vetor nulo e o candidato não é
(`engine/crates/harness_io/src/metrics.rs:22`); `0.0` quando ambos são nulos.

O `bf16_ulp` é *binade-aware*: para `|x| < 1` ele devolve `2^(exp−127−7)`, e
para subnormal BF16 devolve `2^-133`
(`engine/crates/harness_io/src/metrics.rs:124`–`132`). Isso importa porque
`2 × bf16_ulp(top1)` é a régua de E1(b) e de E9: trocar a régua por um ULP
"médio" mudaria o resultado do gate.

O `topk` do harness resolve empates pelo **índice ascendente** e ordena NaN
pela ordem total do IEEE (`engine/crates/harness_io/src/metrics.rs:100`–`108`).

### 1.1 Como ler `rel_l2` com o `f64` do host

`rel_l2` acumula em `f64` sobre buffers `f32`; logo o erro de leitura é
~`1e-7` relativo, muito abaixo de qualquer tolerância de gate (a menor é
`1e-5`). Nenhum gate decide por um `rel_l2` abaixo de `1e-6`.

---

## 2. Tiers de paridade

Definidos em `engine/crates/gpu/src/harness.rs:11`–`20` (comentário
normativo) e implementados em `engine/crates/gpu/src/harness.rs:47`–`95`.

| Tier | `mismatch_frac` | `max_ulp_bf16` | `rel_l2` | Quando |
|---|---|---|---|---|
| **T0** (exato) | `== 0` | `== 0` | **informativo** | kernels que portam a ordem de operações do MLX sem transcendentais |
| **T1** (linear) | `<= 1e-3` | `<= 1` | `<= 3e-3` | operações lineares |
| **T1** (transcendental) | `<= 2e-2` | `<= 1` | `<= 3e-3` | operações com `exp/sigmoid/softplus/silu/cos/sin/rsqrt` |
| **T2** (estado f32) | `∞` (não julga) | `u32::MAX` (não julga) | `<= 1e-5` por passo, `<= 1e-4` após 156 passos | estado recorrente |

Referências: `engine/crates/gpu/src/harness.rs:56` (T0), `:63` (T1 linear),
`:70` (T1 transcendental), `:78` (T2 parametrizado).

Em T0 o `rel_l2` é apenas informativo porque "dois `f32` que caem no mesmo
BF16 são indistinguíveis para o engine"
(`engine/crates/gpu/src/harness.rs:14`–`15`). O `mean_streams` é medido em T0
— mais estrito que o T1 do plano — justamente porque a soma sequencial em
BF16 e o divisor no fim reproduzem a ordem do MLX
(`engine/crates/gpu/tests/v3_elem.rs:49`–`52`).

---

## 3. Tolerâncias por gate

As tolerâncias **vivas** são as constantes `const` dos arquivos de teste. Esta
tabela é o índice "qual número o código realmente exige".

### 3.1 Gates de GPU (`engine/crates/gpu/tests/`)

| Gate | Constante | Valor | Arquivo:linha |
|---|---|---|---|
| `v1_qmv` | `GROUP_SIZE` (tronco) | `64` | `engine/crates/gpu/tests/v1_qmv.rs:56` |
| | `MTP_GROUP_SIZE` | `32` | `engine/crates/gpu/tests/v1_qmv.rs:58` |
| | `LM_HEAD_TARGET_GBPS` | `250.0` | `engine/crates/gpu/tests/v1_qmv.rs:70` |
| | `WIDE_MATRIX_TARGET_GBPS` | `230.0` | `engine/crates/gpu/tests/v1_qmv.rs:71` |
| `v2a_router_gather` | `MIXED_TOLERANCE` | `1e-2` | `engine/crates/gpu/tests/v2a_router_gather.rs:90` |
| `v2b_moe_block` | `MIXED_TOLERANCE` | `1e-2` | `engine/crates/gpu/tests/v2b_moe_block.rs:82` |
| | `MLX_TOLERANCE` | `1e-2` | `engine/crates/gpu/tests/v2b_moe_block.rs:84` |
| | `CPU_TOLERANCE` | `2e-3` | `engine/crates/gpu/tests/v2b_moe_block.rs:86` |
| `v4a_dense` | `GBPS_TARGET` | `200.0` | `engine/crates/gpu/tests/v4a_dense.rs:66` |
| `v4b_hc_top` | `BLOCK_REL_L2_LIMIT` | `2e-3` | `engine/crates/gpu/tests/v4b_hc_top.rs:97` |
| `v5b_gdn_block` | `BLOCK_CPU_LIMIT` | `2e-3` | `engine/crates/gpu/tests/v5b_gdn_block.rs:43` |
| | `STATE_STEP_LIMIT` | `1e-5` | `engine/crates/gpu/tests/v5b_gdn_block.rs:44` |
| | `STATE_FINAL_LIMIT` | `1e-4` | `engine/crates/gpu/tests/v5b_gdn_block.rs:45` |
| | `MLX_LIMIT` | `1e-2` | `engine/crates/gpu/tests/v5b_gdn_block.rs:46` |
| | `MLX_REC_LIMIT` | `1e-4` | `engine/crates/gpu/tests/v5b_gdn_block.rs:47` |
| `v6_ple` | `STATE_STEP_LIMIT` | `1e-5` | `engine/crates/gpu/tests/v6_ple.rs:35` |
| | `STATE_FINAL_LIMIT` | `1e-4` | `engine/crates/gpu/tests/v6_ple.rs:36` |
| `v7_qsa` | `MAX_2PASS_OVER_MLX_FLOOR_V7` | `1.0` | `engine/crates/gpu/tests/v7_qsa.rs:131` |
| `v9_e2e` | `P1_KL_LIMIT` | `1e-3` | `engine/crates/gpu/tests/v9_e2e.rs:16` |
| | `P2_CPU_REL_L2_LIMIT` | `2e-3` | `engine/crates/gpu/tests/v9_e2e.rs:17` |
| | `P2_MLX_REL_L2_LIMIT` | `1e-2` | `engine/crates/gpu/tests/v9_e2e.rs:18` |
| | `P3_FLOOR_KL` | `0.212894` | `engine/crates/gpu/tests/v9_e2e.rs:19` |
| | `P3_FLOOR_TOP1` | `0.8926` | `engine/crates/gpu/tests/v9_e2e.rs:20` |
| | `MLX_FLOOR_B_FIRST_DIVERGENCE` | `Some(25)` | `engine/crates/gpu/tests/v9_e2e.rs:26` |
| `v11a_bench` | `MAX_ENCODE_CPU_MS_PER_TOKEN` | `2.0` | `engine/crates/gpu/tests/v11a_bench.rs:39` |
| | `MAX_GPU_IDLE_MS_PER_TOKEN` | `1.5` | `engine/crates/gpu/tests/v11a_bench.rs:40` |
| | `MIN_DECODE_TOK_S` | `40.0` | `engine/crates/gpu/tests/v11a_bench.rs:41` |
| | `E3_TARGET_RATIO` | `0.9` | `engine/crates/gpu/tests/v11a_bench.rs:42` |
| `v11b_fused` | paridade fundida | `rel_l2 <= 5e-3` **e** top-1 exato **e** todos os tokens iguais | `engine/crates/gpu/tests/v11b_fused.rs:651` |
| `v12_prefill` | `LAYER_CPU_LIMIT` | `2e-3` | `engine/crates/gpu/tests/v12_prefill.rs:37` |
| | `LAYER_MLX_LIMIT` | `1e-2` | `engine/crates/gpu/tests/v12_prefill.rs:38` |
| | `P3_FLOOR_KL` / `P3_FLOOR_TOP1` | `0.212894` / `0.8926` | `engine/crates/gpu/tests/v12_prefill.rs:35`–`36` |
| `v13b_mtp` | `LAYER_REL_L2_LIMIT` | `2e-3` | `engine/crates/gpu/tests/v13b_mtp.rs:24` |
| | `PREPARE_REL_L2_LIMIT` | `2e-3` | `engine/crates/gpu/tests/v13b_mtp.rs:25` |
| | `TOP1_LIMIT` | `0.99` | `engine/crates/gpu/tests/v13b_mtp.rs:26` |
| | `EXPECTED_POSITIONS` | `156` | `engine/crates/gpu/tests/v13b_mtp.rs:23` |
| | `REPETITIONS` / `BENCH_DRAFTS` | `3` / `64` | `engine/crates/gpu/tests/v13b_mtp.rs:27`–`28` |
| `v14_verify` | `LOGITS_REL_L2_LIMIT` | `1e-2` | `engine/crates/gpu/tests/v14_verify.rs:19` |
| | `STATE_REL_L2_LIMIT` | `1e-3` | `engine/crates/gpu/tests/v14_verify.rs:20` |
| | `VERIFY3_OVER_DECODE1_LIMIT` | `1.35` | `engine/crates/gpu/tests/v14_verify.rs:21` |
| `v15_spec` | `ACCEPT_OFF_INFO` | `0.63` | `engine/crates/gpu/tests/v15_spec.rs:31` |
| | `ACCEPT_THINKING_INFO` | `0.51` | `engine/crates/gpu/tests/v15_spec.rs:32` |
| | `ACCEPT_MTPLX_RATIO_MIN` | `0.95` | `engine/crates/gpu/tests/v15_spec.rs:35` |
| | `DECODE_OFF_TOK_S_MIN` | `96.0` | `engine/crates/gpu/tests/v15_spec.rs:52` |
| | `CHI2_P_MIN` | `0.01` | `engine/crates/gpu/tests/v15_spec.rs:54` |
| `idxb_pack` | pooling GPU×CPU | `< 1e-5` | `engine/crates/gpu/tests/idxb_pack.rs:213` |
| | projeção GPU×CPU | `< 1e-2` | `engine/crates/gpu/tests/idxb_pack.rs:211` |
| `idxb_sparse` | pooling incremental GPU×CPU | `< 1e-3` | `engine/crates/gpu/tests/idxb_sparse.rs:132` |
| | esparsa × densa | `< 1e-2` | `engine/crates/gpu/tests/idxb_sparse.rs:138` |
| `idxc_plan` | `PlanConcurrent` fundido × `LegacySerial` | `< 2e-2` **e** argmax igual | `engine/crates/gpu/tests/idxc_plan.rs:309`–`312` |
| `v0_infra` | `RSS_LIMIT_BYTES` | `50 << 20` | `engine/crates/gpu/tests/v0_infra.rs:74` |
| | `ENCODE_TARGET_US` / `ENCODE_GATE_US` | `5.0` / `10.0` | `engine/crates/gpu/tests/v0_infra.rs:76`–`77` |
| `v5a_gdn_pre` | pré-processamento GDN | (oráculo CPU, sem constante de gate) | `engine/crates/gpu/tests/v5a_gdn_pre.rs` |
| `v8a_qmv_wide` | `qmv_wide` (E3) | (oráculo CPU, sem constante de gate) | `engine/crates/gpu/tests/v8a_qmv_wide.rs` |
| `v8b_qmm` | `qmm` split-k | (oráculo CPU, sem constante de gate) | `engine/crates/gpu/tests/v8b_qmm.rs` |

O `v12_prefill` não usa `LAYER_MLX_LIMIT` como teto absoluto: o limite efetivo
é `max(1e-2, 1.01 * cpu_vs_mlx.rel_l2)`
(`engine/crates/gpu/tests/v12_prefill.rs:452`–`454`). O teto de CPU
(`2e-3`) é rígido (`engine/crates/gpu/tests/v12_prefill.rs:456`).

### 3.2 Gates do oráculo CPU (`engine/crates/model/tests/`)

| Teste | Constante | Valor | Arquivo:linha |
|---|---|---|---|
| `parity_s1_top_head` | `lm_head` × logits | `rel_l2 <= 5e-3` + top-5 idêntico | `engine/crates/model/tests/parity_s1_top_head.rs:70`, `:132` |
| | KL da cadeia do mixer | `<= 1e-3` | `engine/crates/model/tests/parity_s1_top_head.rs:83`, `:137` |
| `parity_s3a_hc` | `REL_L2_LIMIT` | `1e-2` | `engine/crates/model/tests/parity_s3a_hc.rs:9` |
| `parity_s3b_moe` | `ROUTER_TOLERANCE` | `1e-2` | `engine/crates/model/tests/parity_s3b_moe.rs:30` |
| | `MOE_OUT_TOLERANCE` | `1e-2` | `engine/crates/model/tests/parity_s3b_moe.rs:31` |
| | `BOUNDARY_GAP_TOLERANCE` | `1e-3` | `engine/crates/model/tests/parity_s3b_moe.rs:32` |
| `parity_s3d_layer0` | `REL_L2_LIMIT` | `1e-2` | `engine/crates/model/tests/parity_s3d_layer0.rs:12` |
| `parity_s4b_qsa` | `REL_L2_LIMIT` | `1e-2` | `engine/crates/model/tests/parity_s4b_qsa.rs:12` |
| `parity_s4c_layers04` | `TEACHER_FORCED_LIMIT` | `1e-2` | `engine/crates/model/tests/parity_s4c_layers04.rs:15` |
| | `FREE_RUNNING_LIMIT` | `2e-2` | `engine/crates/model/tests/parity_s4c_layers04.rs:16` |
| `parity_s5a_full` | `REL_L2_LIMIT` | `1e-2` | `engine/crates/model/tests/parity_s5a_full.rs:17` |
| | `KL_LIMIT` (informativo pós-E1) | `1e-3` | `engine/crates/model/tests/parity_s5a_full.rs:18` |
| | `TOP1_LIMIT` (informativo pós-E1) | `0.995` | `engine/crates/model/tests/parity_s5a_full.rs:19` |
| | `P3_FLOOR_KL` | `0.212894` | `engine/crates/model/tests/parity_s5a_full.rs:25` |
| | `P3_FLOOR_TOP1` | `0.8926` | `engine/crates/model/tests/parity_s5a_full.rs:26` |
| | `P3_FLOOR_KL_ALL_POSITIONS` (informativo) | `0.205212` | `engine/crates/model/tests/parity_s5a_full.rs:28` |
| `parity_s5b_decode` | `CACHE_LIMIT` | `1e-5` | `engine/crates/model/tests/parity_s5b_decode.rs:12` |
| `parity_v13a_mtp` | `REL_L2_LIMIT` | `1e-2` | `engine/crates/model/tests/parity_v13a_mtp.rs:51` |
| | `KL_LIMIT` | `1e-2` | `engine/crates/model/tests/parity_v13a_mtp.rs:53` |
| | `TOP1_LIMIT` | `0.97` | `engine/crates/model/tests/parity_v13a_mtp.rs:55` |
| | `CACHE_LIMIT` | `1e-4` | `engine/crates/model/tests/parity_v13a_mtp.rs:57` |
| | `FREE_RUNNING_REL_L2` | `0.5` | `engine/crates/model/tests/parity_v13a_mtp.rs:61` |

`P2_ROUTING_LAYERS` é `[0, 1, 2, 3, 4, 7, 39]` nos dois lados
(`engine/crates/model/tests/parity_s5a_full.rs:30`,
`engine/crates/gpu/tests/v2b_moe_block.rs:102`,
`engine/crates/gpu/tests/v2a_router_gather.rs:92`).

### 3.3 Piso P3 e Emenda E1

O gate P3 não é "KL pequeno": é "**não pior que o piso medido**". O piso vem de
um `exp` corretamente arredondado e vale `KL 0.212894` / `top-1 0.8926`
(`engine/crates/model/tests/parity_s5a_full.rs:23`–`26`,
`engine/crates/gpu/tests/v9_e2e.rs:19`–`20`). O gate passa se
`mean_kl <= P3_FLOOR_KL && top1_accuracy >= P3_FLOOR_TOP1`
(`engine/crates/model/tests/parity_s5a_full.rs:559`–`560`,
`engine/crates/gpu/tests/v9_e2e.rs:403`).

Os limites originais (`KL_LIMIT 1e-3`, `TOP1_LIMIT 0.995`, `REL_L2_LIMIT 1e-2`)
continuam sendo **medidos e impressos**, mas são informativos
(`engine/crates/model/tests/parity_s5a_full.rs:552`–`555`). O
`P3_FLOOR_KL_ALL_POSITIONS` (`0.205212`) também é informativo
(`engine/crates/model/tests/parity_s5a_full.rs:27`–`28`).

O `v9_e2e` fixa os floors num teste dedicado para que ninguém os mude em
silêncio: `assert_eq!(P2_CPU_REL_L2_LIMIT, 2e-3)` etc.
(`engine/crates/gpu/tests/v9_e2e.rs:240`–`243`).

### 3.4 Ratchet

`docs/benchmarks/ratchet.json` guarda a métrica
`S5a.P3.mean_kl_eligible_vs_mlx`, com `direction: "min"`, `eps: 1e-06`,
`baseline_mlx_floor: 0.212894`, `scope: "machine"` e `kind_class:
"correctness"`. O `best` registrado para a máquina `05f31e0b530b` é
`0.1777126187962956` (histórico: rebase E1.2 a partir de `0.172821`).

A regra do ratchet é "nunca piorar, sempre melhorar"
(`docs/benchmarks/ratchet.json`, campo `description`); o
`best_global_informational` nunca bloqueia (E2.2). O `best` bloqueia **só contra
a máquina** (`scope: "machine"`), e uma métrica é pior que o `best` quando
`v > best + eps` (para `direction: "min"`)
(`docs/tasks/_runner/ratchet.py:72`–`73`).

Pela Emenda E8, métricas com `kind_class = "perf"` recebem
`eps = max(eps atual, 0,0125 × best)` na máquina `05f31e0b530b` (1,25 %, a
deriva máxima medida com código idêntico sendo 1,02 %); métricas de
corretude **não** recebem essa folga de deriva
(`docs/reviews/2026-12-13-emenda-e8-ratchet-ruido-perf.md:24`). Na prática, as
métricas de corretude do `ratchet.json` têm `eps` absoluto pequeno ou nulo
(ex.: `S5a.P3.mean_kl_eligible_vs_mlx` tem `eps: 1e-06`;
`V9.metal.greedy_matched_prefix` tem `eps: 0.0`), enquanto as de perf têm
`eps` proporcional ao `best` (ex.: `V13b.mtp_draft_ms` tem
`eps: 0,05588` para `best: 2,235208`, ou seja 2,5 % — a exceção que o
próprio E8 registra para essa métrica).

---

## 4. Onde acumula em `f32` e onde armazena em BF16

Esta é a fronteira central do engine: **o estado numérico é `f32`; a
persistência entre camadas/passi é BF16 ou quantizada**.

### 4.1 A emulação BF16 do oráculo

`Precision` tem exatamente dois modos: `F32` e `Bf16Emu`
(`engine/crates/model/src/precision.rs:1`–`5`). `round_bf16` faz round-to-nearest-even
com desempate pela mantissa par e preserva NaN
(`engine/crates/model/src/precision.rs:9`–`17`); `rp` aplica o arredondamento
elemento a elemento na fronteira de um tensor
(`engine/crates/model/src/precision.rs:20`–`26`).

O arredondamento **não** contrai FMA implícita: o teste
`msl_keeps_the_exact_arithmetic_contract` exige que a MSL contenha
`simd_shuffle_xor`, `simd_sum` e `fp contract(off)`, proíba `fast::` e
`rsqrt`, e permita exatamente **uma** ocorrência de `fma(`
(`engine/crates/gpu/src/k_elem.rs:540`–`547`).

### 4.2 A receita de `qmv` (o exemplo canônico)

`engine/crates/gpu/kernels/k_qmv.metal:8`–`21` documenta a aritmética portada
do MLX 0.32.2, e ela é a referência de onde o `f32` acumula:

- `x` é lido como `f32` e **arredondado a BF16 dentro do kernel** — equivale
  ao `astype(x, bf16)` que o op faz antes do kernel e ao `rp(Bf16Emu)` do
  oráculo. As ativações do engine ficam em `f32` na arena; o arredondamento
  acontece **uma única vez por elemento**
  (`engine/crates/gpu/kernels/k_qmv.metal:8`–`11`).
- **4 bits**: somas parciais de 4 elementos de `x` em aritmética **BF16** (cada
  `+` arredonda); produtos exatos em `f32` porque os nibbles vêm pré-escalados
  por potências de 2 (`x/16`, `x/256`, `x/4096`) — mesma ordem de soma do MLX
  (`engine/crates/gpu/kernels/k_qmv.metal:12`–`14`).
- **8 bits**: sem pré-escala; `accum += x*q` sequencial
  (`engine/crates/gpu/kernels/k_qmv.metal:15`).
- **Termo do grupo**: `fma(scale, accum, sum * bias)` em **`f32`**, acumulado
  entre blocos (`result[row] +=`)
  (`engine/crates/gpu/kernels/k_qmv.metal:16`–`17`).
- **Redução entre as 32 lanes**: `simd_sum` (árvore xor de 1, 2, 4, 8, 16),
  espelhando o `simd_sum_xor` do oráculo
  (`engine/crates/gpu/kernels/k_qmv.metal:18`–`19`).
- **Saída**: uma única conversão para BF16 (RNE), guardada como `f32` com bits
  preservados — o harness compara em BF16 (tier T0)
  (`engine/crates/gpu/kernels/k_qmv.metal:20`–`21`).

Resumo: **a soma parcial dentro do grupo de 4 é BF16; o acumulador do grupo e
o `fma` final são `f32`; a redução entre lanes é `f32` em árvore xor; só a
saída volta a BF16.** O `group_size` é parâmetro de execução (tronco 64,
MTP 32) e `bits` especializa o kernel por template
(`engine/crates/gpu/kernels/k_qmv.metal:23`–`24`).

### 4.3 Estados recorrentes: sempre `f32`

| Estado | Onde | Precisão |
|---|---|---|
| Estado GDN (conv + rec) | `engine/crates/model/src/gdn.rs:24`–`27` (`GdnState { conv: Vec<f32>, rec: Vec<f32> }`); tamanhos em `:18`–`19` | `f32` |
| Estado GDN na GPU | `engine/crates/gpu/src/blk_gdn.rs:248`–`251` (`GdnStateGpu { conv: BufView, rec: BufView }`); `new` em `:255`–`261`, `reset` em `:264`–`267` | `f32` |
| Estado de conv PLE | `engine/crates/model/src/ple.rs:513`–`514` (`PleState { conv: Vec<f32> }`); `PLE_CONV_STATE_LEN` em `:19` | `f32` |

É por isso que o tier T2 existe: "Estado f32: o critério é o `rel_l2`; BF16 não
é a granularidade" (`engine/crates/gpu/src/harness.rs:81`). O passo isolado
exige `1e-5` e o estado após 156 passos exige `1e-4`
(`engine/crates/gpu/src/harness.rs:19`–`20`,
`engine/crates/gpu/tests/v5b_gdn_block.rs:44`–`45`).

### 4.4 KV cache: BF16 na GPU, `f32` no oráculo

A GPU mantém o cache de KV em **BF16**: `KvCacheGpu` usa `GpuTensor::detached`
com `loader::DType::BF16` e shape `[cap, kv_heads, head_dim]`
(`engine/crates/gpu/src/k_attn.rs:666`–`717`). O teto de capacidade vem de
`MAX_KV_CAP` (`engine/crates/gpu/src/k_attn.rs:684`–`687`).

O oráculo CPU mantém `KvCache` com `keys: Vec<f32>` / `values: Vec<f32>` em
layout `[token, kv_head, head_dim]`
(`engine/crates/model/src/kvcache.rs:8`–`19`), e **não** pagina nem quantiza
(`engine/crates/model/src/kvcache.rs:8`–`10`). O limite de contexto denso é
`DEFAULT_MAX_CONTEXT = 2048`
(`engine/crates/model/src/kvcache.rs:4`), e ultrapassar dispara o erro
`"dense QSA context limit exceeded: … (the sparse indexer is not implemented)"`
(`engine/crates/model/src/kvcache.rs:86`–`90`).

Consequência prática: **a comparação GPU×CPU do cache não pode ser bit a bit**;
por isso existe o `CACHE_LIMIT` de `1e-5`
(`engine/crates/model/tests/parity_s5b_decode.rs:12`) e o de `1e-4` no MTP
(`engine/crates/model/tests/parity_v13a_mtp.rs:57`).

### 4.5 Pesos

Os pesos vêm do pack já quantizados (q4/q8) ou em BF16; o `lm_head` é q8 com
grupo 64 (`engine/crates/gpu/src/blk_top.rs:50`–`55`). Nenhum peso é copiado
para o cache de KV: "Nenhum peso é copiado para cá"
(`engine/crates/gpu/src/k_attn.rs:665`).

### 4.6 Rooter MoE

O router projeta em BF16 (a fronteira `rp(&mut logits, self.precision)` está em
`engine/crates/model/src/moe_block.rs:424`, e o softmax BF16 em
`engine/crates/model/src/moe_block.rs:430`) e faz top-8 com desempate pelo
**maior índice**
(`engine/crates/model/src/moe_block.rs:93`–`110`: "empate resolvido pelo maior
índice").

O `silu` é deliberadamente **duas** operações BF16, não uma em `f32`:
`x * mx.sigmoid(x)` arredonda o sigmoid antes da multiplicação, e a forma
`x / (1 + e^-x)` em `f32` "dá resultados diferentes em ~1 ULP bf16 e não fecha
a paridade" (`engine/crates/model/src/moe_block.rs:40`–`47`). Esse ~1 ULP é a
origem histórica dos gates T1 (e não T0) em MoE.

---

## 5. Reduções que precisam ser determinísticas

Determinismo é uma propriedade **estrutural**, não uma tolerância: um kernel
não determinístico reprova por ser "quase igual" — ele reprova porque o gate
exige reprodutibilidade bit a bit entre execuções.

### 5.1 Proibição de atômicas

- Os kernels fundidos são "estritamente determinísticos com zero atômicas"
  (`engine/crates/gpu/src/k_fused.rs:6`).
- O argmax em GPU usa "duas passagens determinísticas, sem atômicas"
  (`engine/crates/gpu/src/blk_top.rs:24`–`26`).
- A MSL de `verify` é compilada **sem** `atomic_`, garantido por teste
  (`engine/crates/gpu/src/verify.rs:3684`–`3695`).

### 5.2 Ordem total no argmax

O comparador do argmax é uma **ordem total** (valor decrescente, índice
crescente): o resultado não depende da ordem de agendamento e o empate resolve
pelo **índice menor** (`engine/crates/gpu/src/blk_top.rs:27`–`29`). O mesmo
princípio aparece no `topk` do harness
(`engine/crates/harness_io/src/metrics.rs:101`–`108`).

### 5.3 Reduções em árvore, não sequenciais onde o MLX também é em árvore

O `simd_sum` (árvore xor 1/2/4/8/16) é obrigatório no `qmv`
(`engine/crates/gpu/kernels/k_qmv.metal:18`–`19`) e no `mean_streams`, medido
em T0 (`engine/crates/gpu/tests/v3_elem.rs:49`–`52`). Onde a soma **não** pode
ser reordenada, o teste de indexador esparso registra explicitamente: "A
esparsa soma o escore em ordem diferente (`simd_sum` contra soma sequencial),
então a igualdade é até arredondamento, não bit a bit"
(`engine/crates/gpu/tests/idxb_sparse.rs:136`–`138`).

### 5.4 RNG

O sampler é determinístico por semente: `SamplerConfig.seed: Option<u64>`
(`engine/crates/model/src/sampler.rs:19`) com SplitMix64 (Vigna)
(`engine/crates/model/src/sampler.rs:83`–`108` — cada draw consome um `u64` e
a conversão para `f64` usa os 53 bits superiores multiplicados por `2^-53`).
O `v7_qsa`
usa semente fixa `0x7ea_51de` para o gerador sintético
(`engine/crates/gpu/tests/v7_qsa.rs:107`–`108`).

### 5.5 Onde a divergência de ordem é aceita de propósito

- O `idxb_sparse` aceita `< 1e-2` entre esparsa e densa porque a ordem de soma
  difere (`engine/crates/gpu/tests/idxb_sparse.rs:136`–`138`).
- O `idxc_plan` aceita `< 2e-2` entre o plano fundido e o serial, mas exige
  **argmax idêntico** (`engine/crates/gpu/tests/idxc_plan.rs:308`–`312`).

---

## 6. Como ler uma divergência caótica

O motor MTPLX gera texto por argmax; uma diferença de 1 ULP em uma camada
pode trocar o token e, a partir daí, produzir uma sequência completamente
diferente. Isso **não** é um bug: é a amplificação esperada de um sistema
autoregressivo. O protocolo do projeto trata isso com quatro mecanismos.

### 6.1 A régua: E1(b) — margem do primeiro empate

A régua de E1(b) é: **avalia-se somente a primeira divergência**, e ela passa
se a margem entre o top-1 e o top-2 for `<= 2.0 * bf16_ulp(top1)`.
Implementação: `evaluate_e1b_parity` em
`engine/crates/gpu/tests/v15_spec.rs:969`–`1000`; a comparação inclusiva está
em `engine/crates/gpu/tests/v15_spec.rs:988` (`margin <= limit`).

O racional: se o token sorteado e o token alternative estão dentro de 2 ULP
BF16, eles são **indistinguíveis para o engine** — trocar um pelo outro não é
um erro de arredondamento, é um empate legítimo. Por isso o gate exclui
"near-ties" da média de KL: `margin < 2.0 * ulp` marca a posição como empate
(`engine/crates/model/tests/parity_s5a_full.rs:315`–`317`).

O mesmo corte aparece no oráculo de decode
(`engine/crates/model/tests/parity_s5b_decode.rs:228`–`232`) e no MTP
(`engine/crates/model/tests/parity_v13a_mtp.rs:145`–`147`).

### 6.2 Emenda E9 — o `<=` é inclusivo

E9 §1 fixa que a régua é **inclusiva**: `margin <= 2.0 * bf16_ulp(top1)`.
Consequência: uma posição cuja margem seja **exatamente** 2 ULP é aprovada.
A implementação de `v15_spec` usa `<=`
(`engine/crates/gpu/tests/v15_spec.rs:988`); o teste `parity_s5b_decode` usa
`<` (ver
[Divergências](#7-divergências-conhecidas-não-resolvidas)).

### 6.3 Piso de divergência do MLX

O `v9_e2e` registra `MLX_FLOOR_B_FIRST_DIVERGENCE = Some(25)`: o próprio MLX
diverge do ground truth a partir do passo 25, e o engine só é julgado até
lá (`engine/crates/gpu/tests/v9_e2e.rs:26`, `:483`). No oráculo de decode o
piso é `None` — não há divergência esperada
(`engine/crates/model/tests/parity_s5b_decode.rs:18`).

O piso é aplicado assim: o gate passa se a **primeira** divergência
acontecer em um passo `>= 25`
(`engine/crates/gpu/tests/v9_e2e.rs:483`).

### 6.4 Onde a divergência **não** é aceitável

Nem toda divergência é caos tolerado. As seguintes são erros duros:

- **Bit-exatidão exigida**: `v11b_fused` exige `rel_l2 <= 5e-3` **e** top-1
  igual **e** `matched == ref_toks.len()` — todos os tokens devem coincidir
  (`engine/crates/gpu/tests/v11b_fused.rs:648`–`651`).
- **Argmax igual exigido**: `idxc_plan` exige `argmax(fused) == argmax(serial)`
  (`engine/crates/gpu/tests/idxc_plan.rs:312`).
- **Top-1 exato exigido**: `parity_s1_top_head` exige top-5 idêntico
  (`engine/crates/model/tests/parity_s1_top_head.rs:70`, `:136`).
- **KL do gate P1** é rígido (`1e-3`), sem piso e sem exclusão de empate
  (`engine/crates/gpu/tests/v9_e2e.rs:16`, `:276`).

### 6.5 Checklist de leitura de uma falha numérica

1. **É T0, T1 ou T2?** O tier decide o que é erro. Um `rel_l2` de `5e-4` passa
   em T2 (`1e-5` por passo? não) e falha em T0.
2. **A divergência está na primeira posição, ou em uma posição posterior?**
   Use o log de E1(b): a primeira divergência com margem `> 2 ULP` é a
   candidata real a bug.
3. **É uma mudança de ordem de redução?** Compare com o comentário do kernel
   (`simd_sum` vs. sequencial) antes de investigar aritmética.
4. **É precisão de armazenamento?** BF16 na GPU vs `f32` no oráculo explica
   `1e-5`–`1e-3` sem bug.
5. **A expectativa é o piso?** Compare com o piso da tabela §3 antes de abrir
   investigação.

---

## 7. Divergências conhecidas (não resolvidas)

Esta seção existe para **registrar**, não para corrigir. Cada item diz onde a
publicação e o código divergem.

### 7.1 `idxb_sparse`: `< 1e-2` no código vs. `≤ 3,633e-3` publicado

- O gate publicado do `idxb_sparse` registra `rel_l2 = 3,633e-3` para a
  atenção esparsa contra a densa
  (`docs/tasks/_judge_reports/IDXij.md`, seção "Reprodução dos números").
- O código exige `l2 < 1e-2` (`engine/crates/gpu/tests/idxb_sparse.rs:138`),
  ou seja, uma folga ~2,75× maior que o valor publicado.
- **Não resolvido.** O código é deliberadamente mais tolerante porque a
  esparsa soma o escore em ordem diferente (`simd_sum` contra soma
  sequencial), como o próprio comentário registra
  (`engine/crates/gpu/tests/idxb_sparse.rs:136`–`137`). A questão de se o
  gate publicado deveria ser `3,633e-3` ou `1e-2` fica para o owner.

### 7.2 E1(b): `<` no oráculo vs. `<=` na Emenda E9

- A Emenda E9 §1 fixa `margin <= 2.0 * bf16_ulp(top1)` (inclusivo).
- `engine/crates/gpu/tests/v15_spec.rs:969`–`1000` implementa com `<=`.
- `engine/crates/model/tests/parity_s5b_decode.rs:232` filtra near-ties com
  `margin < 2.0 * bf16_ulp(top1)` (**exclusivo**).
- Diferença prática: apenas a posição com margem **exatamente** igual a 2 ULP.
  **Não resolvido.**

### 7.3 V12: `1e-2`/`1e-3` rebaixados a informativos

A Emenda E7 (§`docs/reviews/2026-12-13-emenda-e7-v12-batch-vs-decode.md`)
rebaixa os limites por-camada de `1e-2` (MLX) e `1e-3` (CPU) a informativos,
porque o batch e o decode não produzem os mesmos logits no MLX. No código
vigente os limites são `LAYER_CPU_LIMIT = 2e-3` e `LAYER_MLX_LIMIT = 1e-2`
(`engine/crates/gpu/tests/v12_prefill.rs:37`–`38`), com o teto MLX efetivo
`max(1e-2, 1.01 * cpu_vs_mlx.rel_l2)`
(`engine/crates/gpu/tests/v12_prefill.rs:452`–`454`). O nome das constantes
preserva a rastreabilidade ao plano. **Não resolvido como divergência
documentada.**

### 7.4 `v7_qsa`: fator 2,0 → 1,0

A Emenda E4 R1.publica o piso por caso `(kL, rows)` e a meta definitiva de
`1,0 ×` o piso do MLX; o código usa `MAX_2PASS_OVER_MLX_FLOOR_V7 = 1.0`
(`engine/crates/gpu/tests/v7_qsa.rs:131`) com o comentário explícito "Na V7 o
piso provisório era 2,0; na V11b baixou para a meta definitiva 1,0"
(`engine/crates/gpu/tests/v7_qsa.rs:130`). Os 9 valores de piso estão em
`engine/crates/gpu/tests/v7_qsa.rs:115`–`125`. **Documentado, não é divergência
ativa.**

### 7.5 `mlx_2pass_vs_dense_V7.json` — referência externa

Os pisos de `v7_qsa` vêm de
`docs/tasks/TASK-003-artifacts/mlx_2pass_vs_dense_V7.json`, gerado pelo script
`docs/reference/mlx-emu-scripts/mlx_2pass_vs_dense.py` com as mesmas seeds e
shapes do teste (`engine/crates/gpu/tests/v7_qsa.rs:109`–`114`). **O gate
falha se um caso não tiver piso tabelado** — é uma dependência de artefato
externo que o juiz deve conferir.

---

## 8. Referências

- `engine/ARCHITECTURE.md` — visão geral do runtime em camadas.
- `docs/reference/kernel-conventions.md` — nomes de kernel, threadgroups, MSL.
- `docs/reference/rust-perf-conventions.md` — onde o tempo vai; A/B e medição.
- `docs/ADRs/006-engine-layered-runtime.md` — autoridade do desenho.
- `docs/reviews/2026-12-11-emenda-e1-gate-p3-s5a.md` … `2026-12-13-emenda-e9-v15-spec.md` — emendas E1…E9.
- `docs/benchmarks/ratchet.json` — métricas e `best` por máquina.
