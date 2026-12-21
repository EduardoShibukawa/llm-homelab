# Spec — S8: GPU Top-K Sampling para Decode Especulativo Não-Greedy (`T > 0`)

**Data:** 2026-12-21
**Hardware:** Apple M3 Max 48 GB (AC Power)
**Motivação (medida em `bench/run_llmh.py`, 20 tarefas de código):**

| Config | Pass | `gen_tok_s` (E2E) | `avg_out` | Wall | Delta vs `T=0.0` |
|---|---:|---:|---:|---:|---:|
| `T=0.0` (greedy, `CopyLogits::No`) | `18/20` | **`101.50 tok/s`** | `497` | `~98 s` | baseline |
| `T=0.2, top_p=0.95, top_k=20` | **`19/20`** | `74.12 tok/s` | `590` | `159.2 s` | **`-27.0%`** |
| `T=0.6, top_p=0.95, top_k=20` | `18/20` | `69.39 tok/s` | `558` | `161.0 s` | **`-31.6%`** |

---

## 1. Causa Raiz (Exata, `file:line`)

- **Greedy (`T=0.0`)**: `verify_tokens_greedy` (`engine/crates/gpu/src/metal_engine.rs`) usa `CopyLogits::No`. A GPU roda `k_argmax_block` → `k_argmax_reduce` (`engine/crates/gpu/kernels/blk_top.metal:74,114`) e devolve só **`4` IDs (`16 bytes/step`)**.
- **Não-greedy (`T>0`, ex. `pi` default `T=0.6`)**: `verify_tokens` (`engine/crates/gpu/src/metal_engine.rs:2376`, `engine/crates/gpu/src/verify/state/execute.rs:23`) usa `CopyLogits::Yes`:
  - Copia **`(1 + depth) × 248,320 × 4 B ≈ 4 MB/step`** da GPU para a CPU.
  - Em seguida, `shaped_distribution_sparse` (`engine/crates/model/src/sampler.rs:169`) varre `248,320` floats na CPU até 4–7× por step para descartar `99.99%` deles (`top_k = 20`)!

---

## 2. Arquitetura Proposta (Espelha `k_argmax_block` → `k_argmax_reduce`)

1. **Kernel 1 (`k_topk_block` em `blk_top.metal`)**:
   - Grid: `(chunks, rows)`, mesmo padrão de `k_argmax_block`.
   - Cada threadgroup mantém os **`K` (<= 64)** melhores `(val, idx)` em `float`/`uint` (parcial por chunk) usando `simd_max` iterativo ou min-heap/insertion em registradores + `threadgroup` shared.
   - Saída intermediária: `cand_val[rows, chunks, K]`, `cand_idx[rows, chunks, K]`.
   - **Nota de penalidade (`presence_penalty` / `repetition_penalty`)**: quando **não** houver penalidade (`presence_penalty == 0 && frequency_penalty == 0 && repetition_penalty == 1`), o `top-k` é **exato**! Se houver penalidade ou `logprobs` habilitado, faz fallback automático para `CopyLogits::Yes`.
2. **Kernel 2 (`k_topk_reduce` em `blk_top.metal`)**:
   - Grid: `(rows)`, reduz `chunks × K` candidatos para os **`K` finais ordenados desc** por linha.
   - Saída final para host: `topk_val[rows, K]` + `topk_idx[rows, K]` = **`160 B/linha` para `K=20`** (`6,200×` menos tráfego GPU→CPU que `993 KB/linha`!).
3. **Wrapper Rust (`blk_top.rs` + `plan.rs` + `verify/state/execute.rs`)**:
   - Adicionar `CopyLogits::TopK(usize)` (ou caminho paralelo `verify_tokens_topk(tokens, k)`), mantendo `CopyLogits::No` e `CopyLogits::Yes` intactos.
   - Em `spec/engine.rs` / `spec/policy.rs`: quando `temperature > 0`, `1 <= top_k <= 64`, sem penalidades e sem `logprobs`, despachar `verify_tokens_topk` e fazer `top_p` + rejection sampling direto nos `K` candidatos!
4. **Cuidado extra (se `T>0` continuar com aceitação baixa)**:
   - Instrumentar e registrar a **taxa de aceitação MTP3** em `T=0.0` vs `T=0.2` vs `T=0.6` — para separar exatamente quanto dos `-27%..-32%` é **cópia/varredura de logits** vs **menor aceitação do rejection sampling**!

---

## 3. Checklist de Tarefas (S8a → S8d)

| Status | Tarefa | Escopo | Critério de aceitação |
|---|---|---|---|
| [x] | **S8a** | Instrumentar breakdown `T=0.0` vs `T=0.2` vs `T=0.6` (copy/sample ms vs accept rate) | Concluído via **`spec_prof:` (S8e-0, `85b5446` + `c4d066e`)** |
| [x] | **S8b** | Implementar `k_topk_block` + `k_topk_reduce` (`K <= 64`) em `blk_top.metal` + wrapper em `blk_top.rs` + `rw` masks em `plan.rs` | `gpu --lib` **154/154 PASS**; `synthetic_topk_matches_the_cpu_full_sort` pronto para GPU |
| [x] | **S8c** | Plugar `verify_tokens_topk` em `metal_engine.rs` + `spec/engine.rs` + `sampler.rs` (com fallback limpo para penalidade/`logprobs`/`top_k == 0`) | `gpu --lib` + `server --lib` PASS; `bench_coding_agent.py` `quality` `5/5` |
| [x] | **S8d** | Rodar A/B em `bench/run_llmh.py` (`T=0.2`, `T=0.6`, `top_k=20`, `top_p=0.95`) + atualizar guia | **Com fix `ThinkingTokenPolicy` (`3dacd00`): `T=0.2`: `74.12 → 84.14 tok/s` (`+13.5%`, `19/20`)**; **`T=0.6`: `69.39 → 81.45 tok/s` (`+17.4%`, `19/20`)** |

---

## 3.1. Resultado S8d (com `spec_prof:` e fix `ThinkingTokenPolicy` `3dacd00`)

A telemetria `spec_prof:` (S8e-0, `85b5446` + `c4d066e`) revelou que `ThinkingTokenPolicy` não estava encaminhando `topk_verify_k` / `verify_draft_topk` / `sample_bonus_topk` no `serve` (por isso o primeiro A/B ficou em `74.70 / 73.17` com `accept_host_ms = 746.9 ms`).

Após o fix (`3dacd00`), **`accept_host_ms` caiu `1,082×`** (`746.90 → 0.69 ms` em `T=0.2`, `765.27 → 0.78 ms` em `T=0.6`):

| Métrica (`511 tok`, `spec_prof:`) | `T=0.0` | `T=0.2` (antes → depois) | `T=0.6` (antes → depois) |
|---|---:|---:|---:|
| `accept_host_ms` | `0.34 ms` | `746.90 →` **`0.69 ms`** | `765.27 →` **`0.78 ms`** |
| `draft_ms` | `411.81 ms` | `1,214.86 → 1,073.29 ms` | `1,331.21 → 1,192.15 ms` |
| `decode_tok_s` | `129.93` | `89.06 →` **`99.00`** | `78.12 →` **`93.15`** |

E2E `bench/run_llmh.py` (20 tarefas, `top_p=0.95, top_k=20`):
- **`T=0.2`**: `74.12 →` **`84.14 tok/s` (`+13.5%`, `19/20`, `avg_out=539`)**
- **`T=0.6`**: `69.39 →` **`81.45 tok/s` (`+17.4%`, `19/20`, `avg_out=536`)**

**Próxima fatia (S8e-1 — `docs/tasks/S8e1_draft_topk.md`, worker local `pi/llmh`):**
Eliminar os `+661–780 ms` remanescentes em `draft_ms` (`1,073–1,192 ms` vs `412 ms` greedy): reusar `blk_top::topk_rows` no `FastMtp::draft_one_topk`, usar `draft_probs` esparso (`Vec<(usize, f64)>`) e `shaped_distribution_from_topk` em `sample_draft_topk` / `verify_draft_topk_sparse` (com forwarding explícito em `ThinkingTokenPolicy`).

---

## 4. Regras de Execução
- AC Power, `lockf -k /tmp/llmh-pack.lock`, 1 processo GPU por vez.
- Não tocar `docs/benchmarks/ratchet.json` nem `docs/tasks/TASK-003-artifacts/compare_V12.json`.
- Sem push/deploy.
