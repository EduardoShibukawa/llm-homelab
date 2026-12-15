# Juiz da fatia IDXh

**Modelo juiz: nvidia/minimaxai/minimax-m3.1-flash**

**Checkout julgado:** `/tmp/tidx-judge`, archive do commit `2b96962` (`judge-IDXgh`, IDXg+IDXh integradas)  
**Alvo de build isolado:** `CARGO_TARGET_DIR=/tmp/tidx-judge-target`  
**Condições:** M3 Max 48 GB, `AC Power`, GPU sob `lockf -k /tmp/llmh-pack.lock`.

## Resumo executivo

Os quatro gates explicitamente listados no briefing passaram: `cargo test --workspace`, `idxb_sparse`, `idxc_plan` e `v9_e2e`. No `idxc_plan`, a configuração de produção realmente usa 736 dispatches/token, o caminho unfused é bit-exato e o fused mede `rel_l2=2.865e-7`; a ablação e os dois rastreios com oráculo f64 reproduzem os números do worker.

Entretanto, a configuração que o worker turned como **produção** quebra o gate de paridade V11b já existente: `v11b_fused` mede `all_fused` com `rel_l2=6.199e-2` no prompt P3, acima do limite existente de `5e-3`, e termina com `Error: V11b parity or determinism failed`. A mutação causal está em `FusionConfig::all_enabled()`, que a IDXh passou a ligar cinco fusões profundas. Logo, o gate `idxc_plan` com prompt sintético não prova a paridade da candidata em produção; a affirmations “736 com paridade provada” não é sustentada pelo gate V1 existente.

Há ainda erro documental material: no commit final, o plano V9 denso mede **696**, não 896 dispatches/token como afirma o relatório/benchmark da IDXh. Os 896 são o número anterior à Rodada 2. O ganho A/B de 1,84%/1,09% também não foi reproduzido como ganho (a medição do juiz ficou dentro do ruído), e, pela política da própria trilha, diferenças abaixo de 3% não devem ser apresentadas como mejora demonstrada.

**Veredito: FAIL** por paridade de produção quebrada no gate V11b e por números finais do relatório não reproduzíveis.

## Comandos e evidências

### 1. Workspace

```bash
cd /tmp/tidx-judge/engine && \
lockf -k /tmp/llmh-pack.lock env CARGO_TARGET_DIR=/tmp/tidx-judge-target \
cargo test --workspace
```

Trecho:

```text
test result: ok. 93 passed; 0 failed; 2 ignored; ...    # gpu lib
test result: ok. 16 passed; 0 failed; ...               # model sampler
test result: ok. 7 passed; 0 failed; ...                # server
Doc-tests ...: ok
```

Exit 0. Os testes ignorados são os gates GPU explicitamente executados abaixo.

### 2. `idxb_sparse`

```bash
lockf -k /tmp/llmh-pack.lock env CARGO_TARGET_DIR=/tmp/tidx-judge-target \
cargo test --release -p gpu --test idxb_sparse -- --nocapture
```

```text
96 passos, cap 256: esparsa×densa rel_l2=3.633e-3; cursor do indexer 96
pooling incremental (24 blocos) GPU×CPU rel_l2=3.987e-6
test result: ok. 1 passed; 0 failed
```

### 3. `idxc_plan` — produção, paridade e ablação

```bash
lockf -k /tmp/llmh-pack.lock env CARGO_TARGET_DIR=/tmp/tidx-judge-target \
cargo test --release -p gpu --test idxc_plan -- --ignored --nocapture --test-threads=1
```

Trechos:

```text
IDXc DecodePlan summary: dispatches_1pass=736 waves=603 barriers=602 qsa_layers=10
fusions=FusionStats { ... qmv_quad_q4: 30, qmv_quad_q8: 0, qsa_prep_all: 0,
attn_sparse_2pass_gate: 10, gdn_rec_norm_gate: 30, qmv_q8_hc_write: 0,
moe_deep: 40, dispatches_before: 2122, dispatches_after: 736 }

PlanConcurrent(unfused) vs LegacySerial (40 tokens): rel_l2=0.000e0 bit_diffs=0
PlanConcurrent(fused) vs LegacySerial (40 tokens): rel_l2=2.865e-7 top1_fused=220 top1_serial=220

IDXh ablation hc_read_opt:       dispatches_1pass=946 rel_l2=2.865e-7
IDXh ablation qmv_quad_q4:       dispatches_1pass=856 rel_l2=2.865e-7
IDXh ablation qsa_prep_all:      dispatches_1pass=856 rel_l2=2.957e-2
IDXh ablation attn_sparse_gate:  dispatches_1pass=936 rel_l2=2.865e-7
IDXh ablation gdn_rec_norm_gate: dispatches_1pass=916 rel_l2=2.865e-7
IDXh ablation qmv_q8_hc_write:   dispatches_1pass=906 rel_l2=3.127e-2
IDXh ablation moe_deep:          dispatches_1pass=866 rel_l2=2.865e-7
IDXh deep combined: dispatches_1pass=606 rel_l2=2.065e-2
IDXh candidate (excluding QSA prep-all and Q8+HC write): dispatches_1pass=736 rel_l2=2.865e-7
```

O A/B in-process do juiz reproduziu as contagens, mas não o ganho relatado:

```text
IDXh A/B medians N=5:
baseline-946 wall=16464.0 us/token gpu=15679.0;
candidate-736 wall=16431.0 us/token gpu=15700.7
```

Ou seja, −0,20% wall e +0,14% GPU, ambos dentro do ruído; não reproduziu −1,84% wall/−1,09% GPU do relatório. O gate em si passou.

### 4. Rastreios por tensor/oráculo f64

```bash
lockf -k /tmp/llmh-pack.lock env CARGO_TARGET_DIR=/tmp/tidx-judge-target \
cargo test --release -p gpu --lib idxh_ -- --ignored --nocapture --test-threads=1
```

```text
IDXh QMV+HC trace layer=15 ... qmv_bit_diffs=1 qmv_first_diff=Some(86)
hc_bit_diffs=3
IDXh QMV f64 row=86 serial=-0.10839844 fused=-0.10888672
oracle_f64=-1.086425913927e-1 oracle_bf16=-0.10888672
serial_abs_err=2.441538927087e-4 fused_abs_err=2.441273572913e-4

IDXh QSA first divergence layer=8:
Some(("q_proj", 2255, -0.00093460083, -0.00093078613, 6.285885076411677e-8))
IDXh QSA QMV f64 layer=8 row=2255 ...
oracle_bf16=-0.00093460083
serial_abs_err=1.845939550549e-6 fused_abs_err=1.968757715076e-6
```

A análise de causa raiz das **duas fusões que o worker excluiu** é plausível e foi reproduzida: no QSA, a primeira divergência é um único elemento de `q_proj`, com caches KV e de indexer inteiros bit-exatos; no QMV+HC, é um único elemento de QMV na camada 15 e três células HC herdadas. O oráculo f64 confirma que o resultado fundido está no máximo a um arredondamento BF16 do valor serial, e em um dos casos está mais perto do f64. Não encontrei evidência de índice/stride/barreira/WAR **nessas duas divergências**. Isso não valida, porém, a candidata de produção: uma das cinco fusões profundas que nela permaneceram ligadas quebra o gate V11b no prompt P3.

### 5. V9 E2E

```bash
lockf -k /tmp/llmh-pack.lock env CARGO_TARGET_DIR=/tmp/tidx-judge-target \
cargo test --release -p gpu --test v9_e2e -- --ignored --nocapture --test-threads=1
```

```text
P1: KL=0.000000e0 top1=11 pass=true
P2: worst CPU-M1 prefill=1.080933e-3 (layer 23)
P3: KL eligible=1.589015e-1, top1=0.912752, eligible=149
greedy: matched prefix=25/32, first divergence=Some(25)
determinism: bit-identical=true
V9 E2E gate: PASS in 23.0s
```

### 6. Gate V11b existente — FAIL

Este gate não estava na lista mínima do briefing, mas é o gate de paridade do V11b no plano V1 e compara exatamente `FusionConfig::all_enabled()` com o caminho unfused. Como a IDXh mudou `all_enabled()`, ele é atribuível diretamente à fatia.

```bash
lockf -k /tmp/llmh-pack.lock env CARGO_TARGET_DIR=/tmp/tidx-judge-target \
cargo test --release -p gpu --test v11b_fused -- --ignored --nocapture --test-threads=1
```

Trechos:

```text
parity all_fused rel_l2=6.199e-2 mismatch=9.683e-1 ulp=1563 toks=5/5 pass=false
ablation all_fused disp=696 bar=602 68.41 tok/s
=== V11b Gate Summary (N = 3 processes, median) ===
Decode fused (V11b): 68.36 tok/s (dispatches=696, barriers=602)
Parity & determinism : parity_ok=false, bit_identical=true, topk_exact=true, e3_det=true
Error: V11b parity or determinism failed
FAILED
```

O diagnóstico adicional no mesmo P3 mostra que a falha já aparece no prefill:

```text
moe_shared P3(156): rel_l2=0.000e0 ulp=0
all_fused  P3(156): rel_l2=1.881e-1 ulp=1934
```

Os sete fusões V11b individualmente continuaram bit-exatas; a falha vem do conjunto adicional de fusões profundas habilitado pela IDXh.

### 7. V9 denso e contagem de dispatches

```bash
lockf -k /tmp/llmh-pack.lock env CARGO_TARGET_DIR=/tmp/tidx-judge-target \
cargo test --release -p gpu --test v9_bench -- --ignored --nocapture --test-threads=1
```

```text
V9_RUN ... "dispatches_last_token":696 ... (3/3 runs)
median: decode=53.485 tok/s, startup=0.070s, peak RSS=0.280GB, dispatches=696
V9 bench gate: PASS
```

O número final correto do plano V9 denso é **696**, não 896. O `v11b_fused` final também mediu 696.

### 8. Ratchet

```bash
cd /tmp/tidx-judge && python3 docs/tasks/_runner/ratchet.py check
```

Resultado final:

```text
V9.metal.decode_tok_s        best=65.7179 now=68.3581 improved
V9.metal.peak_rss_gb         best=0.264978 now=0.279839 REGRESSION
V9.metal.startup_s           best=0.0514095 now=0.0698713 REGRESSION
V12.batch_vs_decode_state_over_mlx_floor ... 1.51914 REGRESSION (informativa E7.3)
RATCHET FAIL: V9.metal.peak_rss_gb, V9.metal.startup_s
```

As duas regressões V9 são as exceções pré-existentes explicitamente aceitas no briefing: RSS `0,279839 <= 0,284 GB` e startup `0,069871 <= 0,081 s`. Não apareceu outra regressão bloqueante. A métrica V12 é informativa por E7.3.

## Tabela de critérios

| Critério | Resultado do juiz | Evidência |
|---|---|---|
| `cargo test --workspace` | PASS | exit 0 |
| `idxb_sparse`, `rel_l2 <= 3.633e-3` | PASS | `3.633e-3`; pooling `3.987e-6` |
| Produção com indexer = 736 dispatches | PASS no `idxc_plan` | `dispatches_1pass=736`, assert em `idxc_plan.rs:233` |
| Unfused bit-exato | PASS no cenário `idxc_plan` | `rel_l2=0`, `bit_diffs=0` |
| Fused `rel_l2 < 2e-2` | PASS apenas no cenário sintético do `idxc_plan` | `2.865e-7` |
| Ablação por fusão | PASS como diagnóstico | tabela reproduzida acima |
| Causa raiz QSA prep-all / QMV Q8+HC | PLAUSÍVEL para as duas fusões excluídas | rastreios e oráculo f64 reproduzidos |
| `<500` dispatches/token | NÃO ATINGIDO; fallback da spec exige piso com paridade comprovada | melhor medido 736; a paridade de produção não sobrevive ao gate V11b |
| Gate V11b existente | **FAIL** | `all_fused rel_l2=6.199e-2 > 5e-3`; exit 101 |
| V9 E2E | PASS | `V9 E2E gate: PASS` |
| Contagem V9 denso reportada | **FAIL de fidelidade** | real final 696; relatório afirma 896 |
| RSS V9 <= 0,284 GB | PASS por exceção pré-existente | `0,279839 GB` |
| Startup V9 mediana <= 0,081 s | PASS por exceção pré-existente | `0,069871 s` |
| Ratchet, nenhuma regressão nova | PASS | somente V9 RSS/startup, ambos aceitos; V12 informativa |
| Ganho A/B de 1,84%/1,09% | NÃO REPRODUZIDO | juiz: −0,20% wall/+0,14% GPU, dentro do ruído |

## Problemas encontrados e correção exigida

1. **ALTA — paridade da configuração de produção quebrada.**  
   `engine/crates/gpu/src/k_fused.rs:103-120`: `all_enabled()` liga `idxf_hc_read_opt`, `idxf_qmv_quad_q4`, `idxf_attn_sparse_gate`, `idxf_gdn_rec_norm_gate` e `idxf_moe_deep`. A candidata de 736 fails `v11b_fused` no P3 (`rel_l2=6.199e-2`, limite `5e-3`; `engine/crates/gpu/tests/v11b_fused.rs:636,651,1037`).  
   **Correção exigida:** isolar em P3 cada uma das cinco fusões profundas, corrigir a que não preserva a aritmética e só então reativá-la em `all_enabled()`. Não basta adicionar um assert apenas no prompt sintético de `idxc_plan`; o gate P3 existente precisa ficar verde. Alternativamente, manter produção no conjunto V11b validado até a candidata passar o gate V11b.

2. **MÉDIA — contagem V9 final incorreta e relatório internamente contraditório.**  
   O commit final produz 696 dispatches/token no V9 denso (`v9_bench`, três runs), mas `docs/tasks/_worker_reports/IDXh.md:7-8,39` e `docs/benchmarks/2026-12-15-idxh-deep-fusion-perf.md:10-12,55` ainda afirmam 896. O benchmark também diz que a produção “permanece em 946” e que “produção não ativa nenhuma fusão profunda”, enquanto a Rodada 2 e o código dizem 736/produção com deep fusions.  
   **Correção exigida:** regenerar os artefatos e atualizar o relatório/benchmark com os números do commit final, indicando explicitamente que 896 era a rodada anterior.

3. **MÉDIA — afirmação de ganho de performance abaixo do limiar de ruído.**  
   `docs/tasks/_worker_reports/IDXh.md:77` e `docs/benchmarks/2026-12-15-idxh-deep-fusion-perf.md:78` apresentam −1,84% wall/−1,09% GPU como redução da candidata. A reprodução do juiz deu −0,20%/+0,14%; abaixo de 3%, a `TIDX-COMMON.md` exige A/B antes de concluir melhora.  
   **Correção exigida:** apresentar o resultado como “dentro do ruído / sem ganho demonstrado” salvo A/B alternado repetido que supere o limiar aplicável.

4. **BAIXA — comentários e asserts dos diagnósticos ficaram desatualizados.**  
   `engine/crates/gpu/src/k_fused.rs:71` ainda diz que as deep fusions permanecem desligadas em `all_enabled`, embora agora estejam ligadas. Em `engine/crates/gpu/tests/idxc_plan.rs:314-437`, a ablação e a candidata imprimem números, mas apenas a configuração inicial de produção tem asserts de contagem/paridade.  
   **Correção exigida:** alinhar o comentário e, após corrigir o problema alto, adicionar asserts explícitos para a candidata e para os valores da ablação.

VERDICT: FAIL
