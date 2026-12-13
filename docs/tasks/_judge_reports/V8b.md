# Juiz da fatia V8b — `qmm` / `qmm_splitk` / `gather_qmm_rhs`

Modelo juiz: nvidia/minimaxai/minimax-m3.1-flash

Data: 2026-12-13 05:01 -03 · Raiz: `/Users/shibuka/Projetos/llm-homelab` · Máquina: Apple M3 Max 48 GB, na tomada.

## 1. Fontes e escopo do julgamento

- Especificação do juiz: `docs/tasks/_judge_specs/COMMON.md`.
- Plano autoritativo: `docs/reviews/2026-12-12-plano-v1-fatias.md`, §2 (convenções e tiers), seção `### V8b` e linha V8b da §4.
- Correções do plano: `docs/reviews/2026-12-12-juiz-plano-v1.md`. As emendas E3/E4 alteram V8a/V7, não a V8b.
- Specs: `docs/tasks/_worker_specs/V8b.md` e `docs/tasks/_worker_specs/COMMON.md`.
- Referência de precisão: `docs/reference/mlx-0.32.2-quantized-dispatch.md` e o oráculo aprovado `engine/crates/model/src/mlx_emu.rs` (`qk::forward`, `qk::gather`, `qk::choose_split_k`).
- Referência MTPLX read-only: `/tmp/mtplx-clean-v2/mtplx/models/qwen4_exp.py` e `/tmp/mtplx-clean-v2/mtplx/moe_packed_projections.py`.
- Código atribuível à V8b:
  - `engine/crates/gpu/src/k_qmm.rs`;
  - `engine/crates/gpu/kernels/k_qmm.metal`;
  - `engine/crates/gpu/tests/v8b_qmm.rs`.
- Artefatos: `docs/tasks/TASK-003-artifacts/{compare_V8b.json,bench_V8b.json}` e `docs/tasks/TASK-003-artifacts/ratchet_pending/V8b.json`.

O relatório obrigatório do worker, `docs/tasks/_worker_reports/V8b.md`, **não existe**. O log `docs/tasks/_logs/V8b-worker-015412.log` mostra que a sessão terminou por timeout/sobrecarga do provedor antes do `worker_done`; por isso julguei pelo código, pelos artefatos e pela reprodução integral dos gates.

## 2. Sumo executivo

Todos os gates obrigatórios e todos os critérios numéricos da V8b passaram quando executados por mim. O veredito é **PASS**. Não encontrei trapaça numérica nem violação das proibições da §2 do plano.

| Critério | Medido pelo juiz | Resultado |
|---|---:|---|
| `cargo test --workspace` | exit 0; 69 resultados `ok`, 0 `FAILED` | **ok** |
| Gate V8b sob `lockf` + `--release` | exit 0 | **ok** |
| T0 de `qmm`, M ∈ {13, 23, 64, 156, 512} | 15/15 casos, `mismatch_frac=0`, `max_ulp_bf16=0`, `rel_l2=0` | **ok** |
| T0 de `gather_qmm_rhs` | R=1024, E=256, `mismatch_frac=0`, `max_ulp_bf16=0`, `rel_l2=0` | **ok** |
| Split-k | sk=1/2/16/32/64 exercitados; todos T0 | **ok** |
| Determinismo | qmm e gather bit-idênticos em duas execuções | **ok** |
| TFLOPS, M=1024/K=2048/N=8192 | **0,9423717653 TFLOPS** (mediana de 3 processos) | **ok** (o plano exige medição, não um piso) |
| Ratchet | `RATCHET OK`, nenhuma REGRESSION | **ok** |
| Artefatos e ratchet pendente | existem, `pass=true` e batem com o medido | **ok** |

A pendência do relatório do worker está registrada como problema de processo na §7; ela não viola nenhum gate nem critério de aceite numérico.

## 3. Preflight e escopo do diff

### 3.1 Ambiente

```bash
ollama ps
pmset -g batt
lsof /tmp/llmh-pack.lock
```

Trechos:

```text
NAME    ID    SIZE    PROCESSOR    CONTEXT    RUNNER    UNTIL
Now drawing from 'AC Power'
```

Não havia modelo Ollama carregado e o lock estava livre.

### 3.2 Atribuição das mudanças

`git diff pre-V8b` também contém mudanças concorrentes das fatias V10, V11a, V11b, V13b e do coordenador. Atribuição pelo escopo da V8b:

| Caminho | Atribuição | Observação |
|---|---|---|
| `engine/crates/gpu/src/k_qmm.rs` | V8b | implementação Rust |
| `engine/crates/gpu/kernels/k_qmm.metal` | V8b | kernels Metal |
| `engine/crates/gpu/tests/v8b_qmm.rs` | V8b | gate e sintéticos |
| `docs/tasks/TASK-003-artifacts/compare_V8b.json` | V8b | artefato obrigatório |
| `docs/tasks/TASK-003-artifacts/bench_V8b.json` | V8b | artefato obrigatório |
| `docs/tasks/TASK-003-artifacts/ratchet_pending/V8b.json` | V8b | métrica pendente obrigatória |

Não encontrei arquivo de código fora dessa lista atribuível à V8b. A linha `pub mod k_qmm;` já estava reservada pela V0b e não precisou ser editada. O `docs/benchmarks/ratchet.json` foi alterado posteriormente pelos commits de V10/V11a, não pela V8b; a V8b criou a métrica isolada em `ratchet_pending/V8b.json`, como exigido.

## 4. Comandos executados pelo juiz e saídas

### 4.1 Workspace obrigatório

Como o workspace inclui testes Metal sintéticos não ignorados, também o serializei sob o lock do pack:

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
lockf -k /tmp/llmh-pack.lock cargo test --workspace
```

Exit **0**. Saídas relevantes:

```text
running 80 tests
...
test k_qmm::tests::grids_cover_tails_and_partitions ... ok
test k_qmm::tests::source_has_all_paths_and_no_forbidden_hardware_or_atomics ... ok
test k_qmm::tests::split_k_rule_matches_the_oracle ... ok
...
Running tests/v8b_qmm.rs
running 3 tests
test v8b_qmm_gate ... ignored, pack realinhado, GPU e dumps; executar sob lockf com --ignored
test synthetic_gather_qmm_rhs_matches_cpu ... ok
test synthetic_qmm_and_splitk_match_cpu ... ok
test result: ok. 2 passed; 0 failed; 1 ignored
...
test result: ok. 16 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out
```

Contagem no log completo: **69** linhas `test result: ok.`, **0** linhas `test result: FAILED`.

### 4.2 Gate exato da fatia

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
export LLMH_PACK=$HOME/.cache/llm-homelab/pack-aligned \
       LLMH_DUMPS=$HOME/.cache/llm-homelab/dumps/v2
lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu \
  --test v8b_qmm -- --ignored --nocapture
```

Exit **0**. Saídas relevantes:

```text
paridade: in_proj_qkv q4/g64 (8192x2048)         M=13  sk=2  mismatch=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
paridade: in_proj_qkv q4/g64 (8192x2048)         M=23  sk=2  mismatch=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
paridade: in_proj_qkv q4/g64 (8192x2048)         M=64  sk=1  mismatch=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
paridade: in_proj_qkv q4/g64 (8192x2048)         M=156 sk=1  mismatch=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
paridade: in_proj_qkv q4/g64 (8192x2048)         M=512 sk=1  mismatch=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
paridade: q_proj q8/g64 (8192x2048)              M=13  sk=2  mismatch=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
...
paridade: q_proj q8/g64 (8192x2048)              M=512 sk=1  mismatch=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
paridade: q_proj q4/g32 MTP (8192x2048)          M=13  sk=2  mismatch=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
...
paridade: q_proj q4/g32 MTP (8192x2048)          M=512 sk=1  mismatch=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
gather RHS: R=1024 E=256 512x2048 k_gather_qmm_rhs_q4 mismatch=0.000e0 ulp=0 rel_l2=0.000e0 CB=1 dispatch=1 determinismo=true pass=true
```

Os três processos de desempenho mediram:

```text
qmm M=1024 K=2048 N=8192: 0.942 TFLOPS, 36.494 ms p50
qmm M=1024 K=2048 N=8192: 0.944 TFLOPS, 36.385 ms p50
qmm M=1024 K=2048 N=8192: 0.942 TFLOPS, 36.461 ms p50
=== V8b gate (N = 3 processos, mediana) ===
qmm 1024x2048x8192: 0.942 TFLOPS (mediana de p50)
paridade T0: 15 casos reais + gather R=1024 = true
determinismo: qmm e gather bit-idênticos = true
V8b gate: PASS (T0 15/15 + gather R=1024; 0.942 TFLOPS)
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 2 filtered out
```

### 4.3 Sintéticos em release, não ignorados

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu \
  --test v8b_qmm -- --nocapture
```

Exit **0**. Foram exercitados 15 casos sintéticos: q4/q8, g32/g64, N com cauda, qmm direto, split-k 16/32/64 e gather R=64/E=16. Todas as linhas tiveram:

```text
mismatch=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
test result: ok. 2 passed; 0 failed; 1 ignored
```

### 4.4 Ratchet obrigatório

```bash
cd /Users/shibuka/Projetos/llm-homelab
python3 docs/tasks/_runner/ratchet.py check
```

Exit **0**:

```text
machine 05f31e0b530b Apple M3 Max 48GB P12/E4 GPU40 macOS27 power=AC
...
V7.qsa_decode_layer_us_kL1k  best=131.792  now=131.313  improved
V7.sdpa_2pass_vs_dense_rel_l2_max  best=0.00200987  now=0.00116313  improved
V7.sdpa_2pass_over_mlx_floor_max  best=1.94227  now=0.862014  improved
...
RATCHET OK
```

Nenhuma REGRESSION.

### 4.5 Artefatos após o run

Resumo independente por Python:

```text
compare pass=True rows=16 all_t0=True all_pass=True
max_mismatch=0.0 max_ulp=0 max_rel_l2=0.0
bench pass=True parity_cases=15 parity_pass=True gather_pass=True determinism=True
metric=0.9423717653190126
runs tflops=[0.9415206907007576, 0.9443315169063764, 0.9423717653190126]
ratchet=V8b.qmm_1024_tflops best=0.9423717653190126 direction=max matches=True
```

## 5. Critérios de aceite, um a um

| # | Critério | Limiar/contrato | Evidência medida | Resultado |
|---:|---|---|---|---|
| 1 | Gate da V8b | `cargo test --release -p gpu --test v8b_qmm -- --ignored`, com lock e pack/dumps reais | exit 0; 15/15 qmm + gather T0; 3 processos de bench | **ok** |
| 2 | Workspace | `cargo test --workspace` verde | exit 0; 69 resultados ok; zero falhas | **ok** |
| 3 | Ratchet global | nenhuma REGRESSION | `RATCHET OK` | **ok** |
| 4 | T0 de `qmm` | rows {13,23,64,156,512}, mismatch=0 contra `qk::forward` | 3 matrizes reais × 5 rows = 15/15; mismatch 0, ULP 0, rel_l2 0 | **ok** |
| 5 | Cobertura de bits/grupos | q4 e q8, g64 e g32 | q4/g64, q8/g64 e q4/g32 MTP no pack real; sintéticos q4/q8 e g32/g64 | **ok** |
| 6 | `qmm_splitk` | `choose_split_k` do MLX e redução de coluna BF16 | sk=2 nos casos reais M=13/23; sintéticos sk=16/32/64, inclusive dois passos por lane; todos T0 | **ok** |
| 7 | `gather_qmm_rhs` | R≥64, R/E≥4, rows ordenadas por expert | R=1024, E=256, R/E=4; mismatch 0; 1 command buffer e 1 dispatch | **ok** |
| 8 | Determinismo | duas execuções bit-idênticas | qmm e gather: `deterministic=true`; os 8.388.608 outputs do bench foram comparados bit a bit | **ok** |
| 9 | Forma GEMM e TFLOPS | medir 1024×2048×8192 | 0,9415206907 / 0,9443315169 / 0,9423717653 TFLOPS; mediana **0,9423717653** | **ok** |
| 10 | Artefatos | `compare_V8b.json` e `bench_V8b.json` | ambos existem, `pass=true`; compare tem 16 linhas, todas T0/pass | **ok** |
| 11 | Ratchet pendente | `ratchet_pending/V8b.json`, nome/direction/path corretos | `V8b.qmm_1024_tflops`, direction `max`, best igual ao bench, path `metrics.V8b.qmm_1024_tflops` | **ok** |
| 12 | Sem NAX/simdgroup_matrix | não usar recursos de gen≥17 no M3 gen15 | não há `simdgroup_matrix` nem `nax` no fonte; teste unitário também os rejeita | **ok** |
| 13 | Sem atomics em redução | proibido | não há `atomic_` no Metal; reduções split-k são escalar/determinística | **ok** |
| 14 | Sem peso f32 materializado | pesos devem continuar quantizados/no-copy | o Metal decodifica `s*q+b` por elemento e arredonda a BF16; não há buffer de peso f32 | **ok** |
| 15 | Sem cópia da referência como saída | candidato deve vir da GPU | `expected` vem do oráculo CPU; `candidate` vem de `y_a.as_f32()`, lido do buffer Metal | **ok** |
| 16 | Sem limiar relaxado | T0 exige mismatch=0/ULP=0 | usa `Tier::T0` do harness, com `mismatch_frac_limit=0` e `max_ulp_bf16=0` | **ok** |

## 6. Fidelidade à referência e auditoria de trapaças

### 6.1 Aritmética MLX/MTPLX

A implementação segue os pontos da §4 do plano:

- **Peso do qmm:** `engine/crates/gpu/kernels/k_qmm.metal:34-54` calcula `bf16(f32(scale*q + bias))`; isso corresponde à tabela da receita MLX para `qmm_t`/`qmm_t_splitk`.
- **Ativação:** `k_qmm.metal:90-91` arredonda x a BF16 antes do produto.
- **Acumulação:** `k_qmm.metal:59-119` mantém um acumulador f32 por saída e percorre k em ordem crescente; BK=32 só divide o staging e não altera a ordem.
- **Saída:** um arredondamento BF16 em `k_qmm.metal:141`.
- **Split-k:** `k_qmm.metal:170-197` grava cada partição já arredondada a BF16; `k_qmm.metal:229-271` reproduz `col_reduce_small` para sk<32 e `col_reduce_looped`/borbolinha XOR para sk≥32, com os mesmos pontos de arredondamento do oráculo CPU.
- **Gather RHS:** `k_qmm.metal:278-318` decodifica o expert, percorre k sequencialmente e grava uma única saída BF16 por par.

No MTPLX read-only, `models/qwen4_exp.py:1690-1705` usa `mx.quantized_matmul(..., transpose=True, mode="affine")`; no M3, sem NAX, a rota de prefill densa não se aplica. `moe_packed_projections.py:203-217` faz o sort quando `indices.size >= 64` e chama `gather_qmm(..., sorted_indices=True)`, coerente com a regra R≥64 / R/E≥4 usada pela V8b. Não encontrei divergência entre esse contrato e o kernel.

### 6.2 Vetores de trapaça

| Vetor | Verificação | Resultado |
|---|---|---|
| Teste vazio ou tautológico | compares comparam todos os elementos; T0 real e sintético; métricas vêm de `harness_io` | não encontrado |
| Limiar relaxado | T0 do harness intacto; nenhuma constante de aceitação foi diminuída | não encontrado |
| Stub fingindo passar | o gate termina com `ensure!(pass, ...)`; há `ensure!(row.pass, ...)` em cada caso | não encontrado |
| `#[ignore]` indevido | somente o gate real é ignorado; os sintéticos não ignorados rodaram no workspace e em release | correto |
| Resultado hard-coded | pesos e entradas sintéticas são gerados por LCG; saídas esperadas vêm do oráculo CPU | não encontrado |
| Cópia da referência para o buffer candidato | os buffers GPU são preenchidos pelo kernel; a referência só entra na comparação | não encontrado |
| Arquivo fora do escopo | seis caminhos V8b delimitados acima; demais mudanças atribuídas a fatias concorrentes/coordenador | não encontrado |
| f32 materializado >64 MB | maior buffer f32 do gate é o scratch split-k de ~32 MiB; pesos nunca são expandidos em f32 | não encontrado |
| `+1` indevido em norma | fora do escopo desta fatia | n/a |
| Atomics/reordenação dependente de scheduler | nenhum atomic; comparações bit-idênticas | não encontrado |

## 7. Problemas encontrados

| # | Severidade | Local | Descrição | Correção |
|---:|---|---|---|---|
| 1 | **média, processo** | `docs/tasks/_worker_reports/V8b.md` (ausente) | O `worker_done` exigido pela spec não foi escrito: o log do worker termina após sucessivos 503/timeout do provedor. Não há modelo worker, lista de arquivos, comandos ou desvios documentados. | **Exigida antes do commit `V8b PASS`:** criar o relatório com `Modelo worker: nvidia/moonshotai/kimi-k3.1-pro`, arquivos, gates, números e desvios. Não bloqueia este veredito porque todos os gates/aceites foram reproduzidos pelo juiz. |
| 2 | baixa, operacional | `docs/tasks/TASK-003-artifacts/ratchet_pending/V8b.json` (`eps=0.0`) | Métrica de desempenho ruidosa com tolerância zero: a rodada anterior do worker mediu 0,943233 e a minha 0,942372 TFLOPS. Uma remedição futura com variação normal pode virar REGRESSION após o merge. | Coordenador: considerar `eps` de 1–2% para esta métrica ou congelar o baseline com a medição do juiz. |

O segundo item é recomendação; o primeiro é uma pendência documental de processo.

## 8. Conclusão

A implementação da V8b é numericamente fiel ao oráculo MLX aprovado e ao contrato do MTPLX: qmm/qmm_splitk/gather_qmm_rhs atingem T0 bit a bit nos shapes exigidos, o split-k reproduz a redução BF16, o gather respeita R≥64 e R/E≥4, o resultado é determinístico e o desempenho foi medido no protocolo prescrito. Workspace, gate específico e ratchet passaram quando repetidos pelo juiz; os três artefatos existem e coincidem com o medido. Não encontrei trapaça nem violação numérica. Resta somente regularizar o relatório obrigatório do worker e considerar uma tolerância para a métrica ruidosa de TFLOPS.

VERDICT: PASS
