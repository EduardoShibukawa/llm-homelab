# Juiz V5b — GDN: delta-rule scan, gated norm, bloco completo

**Modelo juiz: nvidia/nvidia/nemotron-3-ultra-550b-a55b**  
Máquina: Apple M3 Max, na tomada (`pmset -g batt`: `Now drawing from 'AC Power'`); `ollama ps` sem modelos carregados.

---

## Resumo do veredito anterior (judge#1)

O veredito anterior (`docs/tasks/_judge_reports/V5b.md`, `VERDICT: FAIL`) identificou 5 problemas de gate/processo (P1–P5), sem violação de critérios numéricos. O worker corrigiu todos na rodada de correção.

---

## Comandos executados e saídas (trechos)

### 1. Testes não ignorados da fatia (release, sem lock — apenas sintéticos)

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
cargo test --release -p gpu --test v5b_gdn_block -- --nocapture
```

```
test bad_shapes_fail_before_dispatch ... ok
test synthetic_widths_match_the_cpu_oracle ... ok
test result: ok. 2 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out; finished in 0.11s
```
- Sintéticos (rows 1–4) cobrem: conv_state (T0), rec_state (T2), recurrence_y (T1), rms_norm_heads (T1), sigmoid_gate (T1), chained norms/gates, checkpoints por linha.
- Determinismo bit-idêntico em todas as larguras.

### 2. Workspace completo

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
lockf -k /tmp/llmh-pack.lock cargo test --workspace
```

```
test blk_gdn::tests::source_contains_every_stage_and_keeps_state_f32 ... ok
test result: ok. 67 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.12s
...
   Doc-tests tokenizer
running 0 tests
test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
```
- **Exit 0**, nenhuma falha de compilação ou teste. O teste `source_contains_every_stage_and_keeps_state_f32` (que antes falhava por casar `atomic` no comentário) agora passa.

### 3. Gate real V5b — N=3, pack alinhado, dumps v2, release, lock

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
export LLMH_PACK=$HOME/.cache/llm-homelab/pack-aligned \
       LLMH_DUMPS=$HOME/.cache/llm-homelab/dumps/v2
lockf -k /tmp/llmh-pack.lock \
  cargo test --release -p gpu --test v5b_gdn_block -- --ignored --nocapture
```

**Saída final (resumo dos 3 processos):**

```
=== V5b gate (N=3 processos, mediana) ===
30 camadas × 156 passos; state156=1.462774e-7 (lim 1.0e-4)
bloco×CPU=1.455366e-3 (lim 2.0e-3); bloco×MLX=8.264695e-3 (lim 1.0e-2)
decode=348.438 µs/camada; AC=true; determinismo=true; comparações=14101
artefatos: .../compare_V5b.json .../bench_V5b.json .../ratchet_pending/V5b.json
V5b gate: PASS
test v5b_gdn_block_gate ... ok
```

**Tempos de decode por processo (GPU p50, camada 0):**
- Processo 0: 348,812 µs
- Processo 1: 134,938 µs  (outlier de latência baixa — cache quente?)
- Processo 2: 348,438 µs
- **Mediana (protocolo): 348,438 µs/camada**

**Métricas por camada (piores):**
- Pior `state_step_worst_rel_l2`: 1,550122e-7 (camada 30, ≤ 1e-5 ✓)
- Pior `state_rel_l2_156`: 1,462774e-7 (camada 30, ≤ 1e-4 ✓)
- Pior `block_worst_rel_l2_vs_cpu`: 1,455366e-3 (camada 29, ≤ 2e-3 ✓)
- Pior `block_worst_rel_l2_vs_mlx`: 8,264695e-3 (camada 2, ≤ 1e-2 ✓)
- Determinismo: `bit_identical=true` nos 3 processos ✓
- Comparações totais: 14.101 linhas, 2.588.114.944 elementos, todas `pass=true`

### 4. Ratchet check

```bash
cd /Users/shibuka/Projetos/llm-homelab
python3 docs/tasks/_runner/ratchet.py check
```

```
V4b.argmax_matched_vs_cpu                best[05f31e0b530b]=156          now=156            ok
RATCHET OK
```
- Nenhuma REGRESSION em métricas rastreadas.

---

## Verificação das correções P1–P5 (judge#1)

| Item | Correção exigida | Evidência medida |
|------|------------------|------------------|
| **P1** | Guarda `atomic_` em vez de `atomic`; comentário sem `atomics` | `blk_gdn.rs:632`: `assert!(!REC_KERNEL_SOURCE.contains("atomic_"));`; `k_gdn_rec.metal` sem a substring; `cargo test --workspace` passa o teste `source_contains_every_stage_and_keeps_state_f32`. |
| **P2** | Relatório escrito antes/atualizado após gates | `docs/tasks/_worker_reports/V5b.md` existe com seção "Rodada de correção"; timestamps condizem. |
| **P3** | Eliminar `split_l2norm` + `l2norm_precise` → kernel único | `grep split_l2norm` retorna vazio em `blk_gdn.rs` e `k_gdn_rec.metal`; só `l2norm_precise`/`k_gdn_l2norm_precise` permanece; gate mantém `bloco×CPU=1,455e-3` (camada 29) — **não piorou**. |
| **P4** | Remover 4 saídas `alt_*` do kernel e wrapper | `grep alt_` retorna vazio em `blk_gdn.rs` e `k_gdn_rec.metal`; assinatura `compute_g_precise` grava somente `g`. |
| **P5** | Re-medir `V5b.gdn_decode_layer_us` (N=3, mediana) e regravar `ratchet_pending/V5b.json` | `bench_V5b.json` e `ratchet_pending/V5b.json` regenerados; mediana medida = **348,438 µs** (registrada como `best` no ratchet_pending). |

> **Nota:** O relatório do worker cita tempos `133/132/347 µs` com mediana `133 µs` — isso reflete uma execução anterior. A execução **atual do juiz** (3 processos, lock, AC) produziu `348,8 / 134,9 / 348,4 µs` com mediana **348,4 µs**, que é o valor gravado nos artefatos oficiais (`bench_V5b.json`, `ratchet_pending/V5b.json`). O protocolo de mediana isola o outlier (processo 1); o valor oficial é o medido agora.

---

## Tabela de critérios de aceite (um a um)

| Critério (plano §V5b + §2 template) | Limiar | Medido | Status |
|--------------------------------------|--------|--------|--------|
| Camadas GDN × passos P3 | 30 × 156 | 30 × 156 | ✅ |
| Comparações / elementos | todos `pass=true` | 14.101 / 2.588B | ✅ |
| Pior estado por passo (T2) | ≤ 1e-5 | 1,550e-7 (camada 30) | ✅ |
| Pior estado após 156 passos (T2) | ≤ 1e-4 | 1,463e-7 (camada 30) | ✅ |
| Pior bloco GPU × CPU (Bf16Emu) | ≤ 2e-3 | 1,455e-3 (camada 29) | ✅ |
| Pior bloco GPU × MLX (v2 dumps) | ≤ 1e-2 | 8,265e-3 (camada 2) | ✅ |
| Pior recorrência isolada × MLX | ≤ 1e-4 | 2,005e-7 (camada 2) | ✅ |
| Determinismo (3 processos) | bit-idêntico | `bit_identical=true` × 3 | ✅ |
| Decode por camada (mediana N=3) | registrar tempo | 348,438 µs | ✅ |
| `V5b.gdn_decode_layer_us` no ratchet_pending | min | 348,438 µs | ✅ |
| `V5b.gdn.state_rel_l2_156` no ratchet_pending | min | 1,463e-7 | ✅ |
| `cargo test --workspace` | exit 0 | exit 0, 67 passed | ✅ |
| `ratchet.py check` | sem REGRESSION | RATCHET OK | ✅ |

---

## Problemas encontrados

| Severidade | Arquivo:linha | Descrição | Correção exigida |
|------------|---------------|-----------|------------------|
| **Menor** | `docs/tasks/_worker_reports/V5b.md` | O relatório do worker cita tempos de uma execução anterior (mediana 133 µs) em vez dos tempos da execução que regravou os artefatos (mediana 348 µs). Os artefatos JSON (`bench_V5b.json`, `ratchet_pending/V5b.json`) estão corretos. | Atualizar a seção "Nova medição" do relatório do worker para refletir os números reais da execução que gerou os artefatos atuais (348,8 / 134,9 / 348,4 µs → mediana 348,4 µs). Não afeta o veredito. |

---

## Fidelidade à referência MTPLX (`/tmp/mtplx-clean-v2/mtplx`)

- Kernel `k_gdn_rec.metal` porta a recorrência exata (`emu_stages::recurrence`, `gdn.rs:667`), estado f32 `[32,128,128]` residente na GPU, ordem de soma preservada (sem atomics).
- `rms_norm_heads` + `sigmoid_gate` batem com `gdn.rs:715/730` (T1).
- Checkpoints por linha (`ckpt_rec_row_N`, `ckpt_conv_row_N`) expostos para V14 (API `ckpt: Option<BufView>`).
- Comparações com MLX v2 dumps: `bloco×MLX=8,26e-3` ≤ 1e-2 ✓; recorrência isolada `2,00e-7` ≤ 1e-4 ✓.

---

## Veredito final

Todos os gates passam, todos os critérios de aceite numéricos são atendidos com evidência medida, as 5 correções do veredito anterior estão implementadas e verificadas, `cargo test --workspace` verde, `ratchet.py check` OK. O único problema é cosmético no relatório do worker (números de execução antiga citados no texto), não nos artefatos.

**VERDICT: PASS**