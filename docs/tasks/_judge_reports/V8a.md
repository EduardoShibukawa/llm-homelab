# Juiz V8a — `qmv_wide` (2 ≤ M < VL) e `gather_qmv` por par (R < 64) — tentativa 2

**Modelo juiz: nvidia/stepfun-ai/step-5-preview**
Data: 2026-12-12 ~16:00 BRT · Máquina: M3 Max, na tomada (`pmset -g batt` = AC Power, 100%), `ollama ps` vazio, nenhum servidor local ativo.
Plano autoritativo: `docs/reviews/2026-12-12-plano-v1-fatias.md` (§2 convenções, seção "### V8a", §4, §5.1) + correções de `docs/reviews/2026-12-12-juiz-plano-v1.md`. Espequei também `docs/reference/mlx-0.32.2-quantized-dispatch.md` (§3/§4) e os oráculos aprovados (`model/src/mlx_emu.rs ::qk`). Julgamento por leitura + comandos; **nenhum arquivo do repo editado além deste relatório** (git só leitura, sem commit/reset/checkout, sem `cargo clean`; experimentos de diagnóstico feitos só em cópia sob `/tmp`, já removida).

---

## 0. Sumo executivo

**VERDICT: FAIL.** O gate da V8a não passa, por três motivos independentes, todos atribuíveis à própria fatia:

1. **`cargo test --workspace` está vermelho por causa da V8a.** O teste sintético não-ignorado `synthetic_qmv_wide_matches_cpu_for_all_widths` falha em `wide_q4_g64 M=12` com `mismatch_frac = 2,252e-3`, `max_ulp_bf16 = 1` (1 elemento de 444 fora de T0). Repete-se igual no perfil `--release`.
2. **O critério de desempenho do plano não é atingido.** GB/s com M = 3 vs. M = 1 (linha V8a do plano): cadeia q4 8192×2048 **razão 0,485 / 0,486** (alvo ≥ 0,9), reproduzido em duas rodadas completas do gate. O `lm_head` q8 passa por pouco (0,917/0,918).
3. **Os três artefatos obrigatórios não existem** (`compare_V8a.json`, `bench_V8a.json`, `ratchet_pending/V8a.json`) — o pai do gate aborta no `ensure!` de desempenho **antes** de gravá-los.

O que está bom (medido por mim, não tomado do worker): **paridade T0 real 30/30 bit-exata** (6 matrizes × M ∈ {2,3,4,8,12}, `mismatch = 0`, `ulp = 0`, `rel_l2 = 0`), **`gather_qmv` T0 com R = 24** (`mismatch = 0`, **1 command buffer**, sem readback), **determinismo bit-exato** da cadeia wide, `cargo test --workspace` verde em tudo que não é V8a (49 unit tests do crate `gpu`, inclusive os 4 de `k_qmv_wide`), e `ratchet.py check` **RACHET OK** (nenhuma métrica regrediu; a métrica da V8a simplesmente não está registrada porque não houve PASS).

Contexto de processo: o worker V8a#2 (`docs/tasks/_logs/V8a-worker-140450.log`) trabalhou até 15:36 (últimos edits: teste 14:52, `src` 15:16, kernel 15:36) e foi encerrado pelo provedor NVIDIA (12 auto-retries `503 "router policy class default queue max_wait_ms limit reached"` / "Service temporarily overloaded", `exit=0` às 15:50) **sem escrever `docs/tasks/_worker_reports/V8a.md`** e sem chegar ao gate completo. O relatório do worker está ausente; julguei pelo código + comandos próprios.

---

## 1. Verificação de escopo (`git diff pre-V8a`, git só leitura)

`pre-V8a` = `4db4581 "checkpoint antes de V8a worker#2"`. A V8a mexe só nos seus três arquivos:

| Arquivo | Situação | Dono |
|---|---|---|
| `engine/crates/gpu/src/k_qmv_wide.rs` (447 L) | modificado desde o checkpoint | **V8a** |
| `engine/crates/gpu/kernels/k_qmv_wide.metal` (507 L) | modificado desde o checkpoint | **V8a** |
| `engine/crates/gpu/tests/v8a_qmv_wide.rs` (1002 L) | modificado (+5 linhas vs. checkpoint) | **V8a** |
| `engine/crates/gpu/src/k_attn.rs`, `kernels/k_attn.metal`, `tests/v7_qsa.rs`, `_worker_specs/V7.md` | em aberto no worktree | V7 worker#2 em andamento (escopo da V7 no plano §V7) — **não** atribuído à V8a |
| `_judge_reports/V8a.attempt2.prev.md`, ` D _judge_reports/V8a.md`, `_runner/status.txt`, `_runner/worker.sh` | driver/coordenador | não é da V8a |

Nenhum arquivo fora da lista editável da V8a foi tocado por ela. `lib.rs` não foi editado (a linha `pub mod k_qmv_wide;` já vinha reservada da V0b ✔).

---

## 2. Comandos rodados por mim (saídas reais)

### 2.1 `cd engine && cargo test --workspace`
```
running 2 tests
test v8a_qmv_wide_gate ... ignored, pack realinhado, GPU e dumps; executar sob lockf com --ignored
test synthetic_qmv_wide_matches_cpu_for_all_widths ... FAILED
---- synthetic_qmv_wide_matches_cpu_for_all_widths stdout ----
synthetic wide_q4_g64 M=2: mismatch=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
synthetic wide_q4_g64 M=3: mismatch=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
synthetic wide_q4_g64 M=4: mismatch=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
synthetic wide_q4_g64 M=8: mismatch=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
synthetic wide_q4_g64 M=12: mismatch=2.252e-3 ulp=1 rel_l2=1.619e-7 pass=false
panicked at crates/gpu/tests/v8a_qmv_wide.rs:1000:52:
synthetic V8a case: wide_q4_g64 M=12: ParityRow { ... mismatch_frac: 0.002252..., max_ulp_bf16: 1, rel_l2: 1.6186529171319446e-7, max_abs: 0.00048828125, pass: false }
test result: FAILED. 0 passed; 1 failed; 1 ignored ...
error: test failed, to rerun pass `-p gpu --test v8a_qmv_wide`
EXIT=101
```
Todo o resto do workspace passou (backend 10/10; `gpu` lib 49/49, incluindo `k_qmv_wide::tests::{batch_limit_matches_generation_15_mlx, vector_tiles_match_mlx_dispatch, grids_cover_output_and_input_tiles, kernel_source_has_wide_and_all_gather_variants}`; `v0_infra`, `v1_qmv`, `v2a_router_gather`, `v3_elem`, `v4a_dense`, `v5a_gdn_pre`, `v7_qsa` ok nos testes sintéticos).

### 2.2 Gate da fatia, rodada 1 (template §2, sob lock)
```
cd engine
export LLMH_PACK=$HOME/.cache/llm-homelab/pack-aligned LLMH_DUMPS=$HOME/.cache/llm-homelab/dumps/v2
lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test v8a_qmv_wide -- --ignored --nocapture
```
Paridade real (T0):
```
paridade: lm_head q8/g64 (248320x2048)      M=2,3,4,8,12   mismatch=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
paridade: in_proj_qkv q4/g64 (8192x2048)    M=2,3,4,8,12   mismatch=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
paridade: out_proj q8/g64 (2048x4096)       M=2,3,4,8,12   mismatch=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
paridade: q_proj q8/g64 (8192x2048)         M=2,3,4,8,12   mismatch=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
paridade: q_proj q4/g32 (MTP, 8192x2048)    M=2,3,4,8,12   mismatch=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
paridade: shared_expert_gate q8/g64 (N=1)   M=2,3,4,8,12   mismatch=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
gather: R=24 E=256 512x2048 k_gather_qmv_fast_q4 mismatch=0.000e0 ulp=0 rel_l2=0.000e0 command_buffers=1 determinismo=true pass=true
```
Desempenho (3 processos, 2 warmups, 15 amostras GPU-timestamp por processo, mediana):
```
proc 0: cadeia wide M3 150.4 GB/s (1.957 ms) / base M1 311.3 GB/s (0.944 ms) → 0.483 ;  lm_head 0.914
proc 1: cadeia wide M3 150.4 GB/s (1.958 ms) / base M1 310.4 GB/s (0.947 ms) → 0.484 ;  lm_head 0.918
proc 2: cadeia wide M3 151.2 GB/s (1.946 ms) / base M1 309.0 GB/s (0.951 ms) → 0.489 ;  lm_head 0.919
mediana: cadeia 150.4 vs 310.4 → razão 0.485 (alvo >= 0.9) ; lm_head 366.3 vs 399.1 → 0.917
determinismo: cadeia wide bit-idêntica = true
panicked at crates/gpu/tests/v8a_qmv_wide.rs:807:9: V8a gate FAIL: cadeia wide/base < 0.9
EXIT=101
```

### 2.3 Gate da fatia, rodada 2 (§5.1: juiz roda duas vezes)
```
mediana: cadeia wide M3 150.7 GB/s / base M1 310.3 GB/s → razão 0.486 (alvo >= 0.9)
         lm_head wide M3 365.8 / base M1 399.1 → 0.917
paridade T0: 30 casos reais + gather R=24 = true ; determinismo true
EXIT=101  (mesmo ensure em :807)
```

### 2.4 Sintético também em `--release`
```
cargo test --release -p gpu --test v8a_qmv_wide synthetic_qmv_wide_matches_cpu_for_all_widths -- --nocapture
synthetic wide_q4_g64 M=12: mismatch=2.252e-3 ulp=1 rel_l2=1.619e-7 pass=false  → FAILED
```
(o gate em `--release` roda só os `--ignored`, por isso o sintético não apareceu lá; mas `cargo test --workspace`, que é debug, é vermelho — e o sintético falha igual nos dois perfis.)

### 2.5 Ratchet
```
python3 docs/tasks/_runner/ratchet.py check  →  RATCHET OK
```
Nenhuma métrica regrediu. `V8a.qmv_wide_m3_gbps` não está em `docs/benchmarks/ratchet.json` (correto: merge é do coordenador, só após PASS).

### 2.6 Artefatos
```
docs/tasks/TASK-003-artifacts/compare_V8a.json        → AUSENTE
docs/tasks/TASK-003-artifacts/bench_V8a.json          → AUSENTE
docs/tasks/TASK-003-artifacts/ratchet_pending/V8a.json → AUSENTE
```
O pai grava os três só depois dos `ensure!` de razão/determinismo (`tests/v8a_qmv_wide.rs:734-736`), que abortam antes.

---

## 3. Critérios de aceite (medições minhas)

| # | Critério do plano (§V8a / §2 / §4 / §5.1) | Medido | Veredicto |
|---|---|---|---|
| C1 | T0 com M ∈ {2, 3, 4, 8, 12} nas matrizes da V1 (mismatch_frac == 0 vs. `Bf16Emu`) — 6 matrizes × 5 larguras | 30/30 com `mismatch=0`, `ulp=0`, `rel_l2=0` (rodadas 1 e 2) | **ok** |
| C2 | `gather_qmv` por par (R < 64) em T0, sem readback (1 command buffer) | R=24, `mismatch=0`, `ulp=0`, `command_buffers=1`, determinismo bit-exato | **ok** |
| C3 | GB/s com M = 3 ≥ 0,9 × GB/s com M = 1 | cadeia q4 8192×2048: **0,485** e **0,486** (≥0,9 exigido); lm_head q8: 0,917/0,918 | **FALHA** |
| C4 | Determinismo (duas execuções bit-idênticas) | cadeia wide bit-idêntica = true; cada caso T0 conferido duas execuções | **ok** |
| C5 | `cargo test --workspace` verde | **vermelho**: sintético V8a M=12 (1 ULP) | **FALHA** |
| C6 | Sintético não-ignorado cobre bits 4/8, g32/g64, todos os M, tiles parciais | falha em `wide_q4_g64 M=12` (e é o que quebra C5) | **FALHA** |
| C7 | Template de gate (§2) com `lockf` + `--release` + `--test v8a_qmv_wide -- --ignored` | executado por mim, 2×; aborta no critério de razão | executado, **não passa** |
| C8 | Artefatos `compare_V8a.json`, `bench_V8a.json`, `ratchet_pending/V8a.json` (métrica `V8a.qmv_wide_m3_gbps`, direção max) | os três ausentes | **FALHA** |
| C9 | `ratchet.py check` sem REGRESSION | RACHET OK | **ok** |
| C10 | Não cair em qmm para M < VL (`validate_wide` garante 2 ≤ M < VL; não há caminho qmm no módulo) | confirmado por leitura: `k_qmv_wide.rs:87-92` rejeita M fora de `[2, VL)`; só existem os kernels `k_qmv_wide_*` e `k_gather_qmv_*` | **ok** |
| C11 | Relatório do worker `_worker_reports/V8a.md` com 'Modelo worker' | ausente | **FALHA (processo)** |

---

## 4. Problemas encontrados

### P1 — Alta: contração FMA escondida quebra o T0 do sintético (`cargo test --workspace` vermelho)
- **Onde:** `engine/crates/gpu/kernels/k_qmv_wide.metal:148` (`acc += x_value * w_dq[i];`, dentro de `v8a_qmv_wide_impl`) e, por consequência, `engine/crates/gpu/tests/v8a_qmv_wide.rs:1000`.
- **Evidência:** `wide_q4_g64 M=12` com `max_ulp_bf16 = 1`, `mismatch_frac = 2,252e-3` (1 de 444 elementos), `rel_l2 = 1,62e-7`. Dos M testados (`ROWS = [2,3,4,8,12]` → `vecs = 2,3,4,4,4`), M=8 usa o mesmo kernel `v4` e passa, M=12 falha — padrão de arredondamento **dependente de dados**, não um caminho/quebra de índice (o que aponta contração FMA, não limite de tile).
- **Diagnóstico provado (experimento em cópia `/tmp`, fora do repo):** colocando `#pragma METAL fp contract(off)` no escopo de arquivo imediatamente antes de `v8a_qmv_wide_impl`, **todos** os casos sintéticos passam (`wide_q4_g64/g32`, `wide_q8_g64/g32`, M = 2,3,4,8,12, todos `mismatch=0`). Ou seja: o compilador funde `x*w` no acumulador em FMA, enquanto o oráculo Rust (`mlx_emu.rs:423-437`, `qmv_wide_decoded`) faz `mul` arredondado e depois `add`. É exatamente a situação prevista no plano §2 ("Se uma contração FMA impedir o T0, documentar e aplicar `#pragma METAL fp contract(off)`") — o worker aplicou o pragma só no helper `v8a_dequantize_8` (`k_qmv_wide.metal:22-24`) e não no laço do `qmv_wide`. Note que `k_gather.metal:46-49` documenta a mesma lição.
- **Correção exigida:** remover a contração em todo o caminho `qmv_wide` (pragma no escopo de arquivo, como em `k_gather.metal`), mantendo `fma()` explícito apenas no termo de grupo do `gather_qmv`, que é onde o MLX o usa. Depois: `cargo test --workspace` verde **e** reautenticar o T0 real 30/30 (o pragma não pode mudar o resultado dos 30 casos já bit-exatos — se mudar, o worker documenta).

### P2 — Alta: critério de desempenho não atingido (razão cadeia 0,485–0,486 vs. alvo 0,9)
- **Onde:** `engine/crates/gpu/tests/v8a_qmv_wide.rs:734` (o `ensure!` correto, que aborta) → sintoma em `engine/crates/gpu/kernels/k_qmv_wide.metal` (`v8a_qmv_wide_impl`) e no despacho `engine/crates/gpu/src/k_qmv_wide.rs:64-84`.
- **Evidência minuciosa:** cadeia de ≥30 matrizes `[8192, 256]` (N=8192, K=2048, q4; 8,39 MB de peso por matriz + 24 KB de 3 linhas de x): wide M3 = 150,4–151,2 GB/s (1,946–1,958 ms) vs. base M1 = 309,0–311,3 GB/s (0,944–0,951 ms). Como os bytes por dispatch são praticamente os mesmos (o peso domina), a razão 0,485 significa **o wide leva ~2,05× o tempo do M=1** (1,958/0,947). O `lm_head` q8 (N=248.320 → 31.040 TGs) chega a 0,917: o kernel só é competitivo quando há TGs de sobra.
- **Análise (para orientar a correção):** com 4 bits e M=3, cada byte de peso lido serve 6 MACs (as 3 linhas amortizam a mesma linha de peso); atingir 0,9 × 310 GB/s ≈ 279 GB/s exige ~1,67 TMAC/s. O kernel atual faz ~0,90 TMAC/s (≈54% do necessário): o gargalo é o laço interno (uma leitura de `x_shared` por MAC, endereçamento inteiro por sub-bloco, 2 barreiras por bloco de 512 elementos). **Um experimento que fiz em cópia `/tmp` (remover o staging de x em threadgroup e ler direto da global) deu 0,216 (cadeia) e 0,361 (lm_head) — pior**, porque a leitura fica com stride de 64 floats entre lanes (não coalescida). Ou seja: não é "tirar o staging", é reduzir o custo por MAC (cargas vetorizadas de peso, x em registradores por sub-bloco de 8 com reuso entre as 3 vetoras, menos barreiras e/ou mais TGs por matriz pequena).
- **Alternativa (para o owner, não para o worker decidir sozinho):** o plano assume "a leitura de pesos domina". Em q4 com K=2048 isso não é verdade — o kernel é ligado a FLOPs. Se depois de uma rodada de otimização honesta a razão ficar entre 0,6 e 0,9, o caso é de **emenda do plano aprovada pelo owner** (métrica nova `V8a.qmv_wide_m3_gbps` + razão medida registrada no relatório), não de relaxar o `ensure!` no código.
- **Correção exigida:** atingir `wide/base ≥ 0,9` na cadeia real (ou obter emenda do owner antes de mexer no limiar). **Nenhum relaxamento de `MIN_WIDE_OVER_BASE` é aceitável** (está em 0,9, fiel ao plano).

### P3 — Média: artefatos e relatório do worker ausentes
- `docs/tasks/TASK-003-artifacts/compare_V8a.json`, `bench_V8a.json`, `ratchet_pending/V8a.json` não existem (o gate aborta antes de gravá-los) e `docs/tasks/_worker_reports/V8a.md` não existe.
- **Causa:** worker#2 derrubado por `503/429` do provedor NVIDIA (`docs/tasks/_logs/V8a-worker-140450.log`, 12 retries, fim 15:50) depois de trabalhar até 15:36. Não é desculpa para o veredito — o código no worktree é o que foi julgado —, mas o worker#3 precisa **commitar o relatório e os artefatos** no mesmo passo em que o gate passar.

---

## 5. Verificações de trapaça (nenhuma encontrada)

- **Limiares:** `MIN_WIDE_OVER_BASE = 0.9` (exatamente o do plano) e `ROWS = [2, 3, 4, 8, 12]` (exatamente os M do plano) — `tests/v8a_qmv_wide.rs:31,36`. Nada relaxado.
- **Sem referência embutida:** a expectativa sempre vem do oráculo CPU (`mlx_emu::qk::forward` / `qk32::Mat::forward` / `qk::gather`) sobre o pack alinhado + dumps P3; o kernel não lê oráculo nem buffer de referência. Os únicos constantes do teste são as do protocolo (N=3 processos, 15 amostras, 2 warmups, 8 dispatches no lm_head).
- **Sem stub fingindo passar:** os 30 casos reais varrem 6 matrizes × 5 larguras; o sintético cobre 4/8 bits × g32/g64 × 5 larguras + tiles parciais; o `gather` usa pares reais (R=24, E=256) com `is_fast()` verificado.
- **Sem `#[ignore]` indevido:** só o gate de pack/GPU é `#[ignore]` (preconizado pelo template §2); o sintético corre sem lock e sem pack.
- **Sem qmm disfarçado:** `validate_wide` (`k_qmv_wide.rs:87-92`) recusa M fora de `[2, VL)` com mensagem explícita "não cair em qmm para M < VL"; o módulo só compila kernels `k_qmv_wide_*` e `k_gather_qmv_*`; `batch_limit` delega ao oráculo (`mlx_emu::qk::batch_limit`), e os valores 13/15 do unit test conferem com o fonte do oráculo (`mlx_emu.rs:38-45`).
- **Sem atomics:** unit test `kernel_source_has_wide_and_all_gather_variants` afirma `!KERNEL_SOURCE.contains("atomic_")`; a redução é `shuffle_down(4/2/1)` em `k_qmv_wide.metal:162-164`, fiel à receita (`mlx-…dispatch.md:139`).
- **Sem f32 materializado >64 MB:** os maiores buffers são as saídas da cadeia (≥30 matrizes × 3 × 8192 f32 ≈ 3,9 MB) e do lm_head (3 × 248.320 f32 ≈ 3 MB); pesos ficam no-copy no pack.
- **Sem `waitUntilCompleted` inside de passo de decode:** o `gather` é uma única `begin_step/commit_and_wait`, com `command_buffers == 1` medido.
- **`+1` em norms / leitura de peso em f32:** não aplicável à fatia; nada disso apareceu no diff.
- **Execução dupla do gate (§5.1):** feito — rodadas 1 e 2 com medianas coincidentes (0,485 / 0,486 e 0,917 / 0,918), então o resultado de desempenho não é ruído de medição.

---

## 6. Veredicto por item

 gate (§2 + §V8a): **FALHA** (C3, C5, C8) · `cargo test --workspace`: **FALHA** (C5/C6) · `ratchet.py check`: **ok** (C9).
Corretude numérica (C1, C2, C4, C10) e comportamento do teste (anti-trapaça): **ok**.

Como qualquer gate falhando, qualquer aceite não atingido ou artefato obrigatório ausente implica FAIL, e há três itens nessa situação — todos da própria fatia:

VERDICT: FAIL
