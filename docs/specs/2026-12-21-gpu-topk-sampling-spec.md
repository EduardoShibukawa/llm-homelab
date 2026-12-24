# Spec — S8: GPU Top-K Sampling for Non-Greedy Speculative Decode (`T > 0`)

**Date:** 2026-12-21
**Hardware:** Apple M3 Max 48 GB (AC Power)
**Motivation (measured in `bench/run_llmh.py`, 20 coding tasks):**

| Config | Pass | `gen_tok_s` (E2E) | `avg_out` | Wall | Delta vs `T=0.0` |
|---|---:|---:|---:|---:|---:|
| `T=0.0` (greedy, `CopyLogits::No`) | `18/20` | **`101.50 tok/s`** | `497` | `~98 s` | baseline |
| `T=0.2, top_p=0.95, top_k=20` | **`19/20`** | `74.12 tok/s` | `590` | `159.2 s` | **`-27.0%`** |
| `T=0.6, top_p=0.95, top_k=20` | `18/20` | `69.39 tok/s` | `558` | `161.0 s` | **`-31.6%`** |

---

## 1. Root Cause (Exact, `file:line`)

- **Greedy (`T=0.0`)**: `verify_tokens_greedy` (`engine/crates/gpu/src/metal_engine.rs`) uses `CopyLogits::No`. The GPU runs `k_argmax_block` → `k_argmax_reduce` (`engine/crates/gpu/kernels/blk_top.metal:74,114`) and returns only **`4` IDs (`16 bytes/step`)**.
- **Non-greedy (`T>0`, e.g. `pi` default `T=0.6`)**: `verify_tokens` (`engine/crates/gpu/src/metal_engine.rs:2376`, `engine/crates/gpu/src/verify/state/execute.rs:23`) uses `CopyLogits::Yes`:
  - Copies **`(1 + depth) × 248,320 × 4 B ≈ 4 MB/step`** from the GPU to the CPU.
  - Then `shaped_distribution_sparse` (`engine/crates/model/src/sampler.rs:169`) scans `248,320` floats on the CPU up to 4–7× per step to discard `99.99%` of them (`top_k = 20`)!

---

## 2. Proposed Architecture (Mirrors `k_argmax_block` → `k_argmax_reduce`)

1. **Kernel 1 (`k_topk_block` in `blk_top.metal`)**:
   - Grid: `(chunks, rows)`, same pattern as `k_argmax_block`.
   - Each threadgroup keeps the **`K` (<= 64)** best `(val, idx)` in `float`/`uint` (partial per chunk) using iterative `simd_max` or min-heap/insertion in registers + `threadgroup` shared.
   - Intermediate output: `cand_val[rows, chunks, K]`, `cand_idx[rows, chunks, K]`.
   - **Penalty note (`presence_penalty` / `repetition_penalty`)**: when there is **no** penalty (`presence_penalty == 0 && frequency_penalty == 0 && repetition_penalty == 1`), the `top-k` is **exact**! If there is a penalty or `logprobs` is enabled, it automatically falls back to `CopyLogits::Yes`.
2. **Kernel 2 (`k_topk_reduce` in `blk_top.metal`)**:
   - Grid: `(rows)`, reduces `chunks × K` candidates to the **final `K` sorted desc** per row.
   - Final output to host: `topk_val[rows, K]` + `topk_idx[rows, K]` = **`160 B/row` for `K=20`** (`6,200×` less GPU→CPU traffic than `993 KB/row`!).
3. **Rust wrapper (`blk_top.rs` + `plan.rs` + `verify/state/execute.rs`)**:
   - Add `CopyLogits::TopK(usize)` (or a parallel path `verify_tokens_topk(tokens, k)`), keeping `CopyLogits::No` and `CopyLogits::Yes` intact.
   - In `spec/engine.rs` / `spec/policy.rs`: when `temperature > 0`, `1 <= top_k <= 64`, no penalties and no `logprobs`, dispatch `verify_tokens_topk` and do `top_p` + rejection sampling directly on the `K` candidates!
4. **Extra care (if `T>0` keeps low acceptance)**:
   - Instrument and record the **MTP3 acceptance rate** at `T=0.0` vs `T=0.2` vs `T=0.6` — to separate exactly how much of the `-27%..-32%` is **logit copy/scan** vs **lower rejection-sampling acceptance**!

---

## 3. Task Checklist (S8a → S8d)

| Status | Task | Scope | Acceptance criterion |
|---|---|---|---|
| [x] | **S8a** | Instrument the `T=0.0` vs `T=0.2` vs `T=0.6` breakdown (copy/sample ms vs accept rate) | Done via **`spec_prof:` (S8e-0, `85b5446` + `c4d066e`)** |
| [x] | **S8b** | Implement `k_topk_block` + `k_topk_reduce` (`K <= 64`) in `blk_top.metal` + wrapper in `blk_top.rs` + `rw` masks in `plan.rs` | `gpu --lib` **154/154 PASS**; `synthetic_topk_matches_the_cpu_full_sort` ready for GPU |
| [x] | **S8c** | Plug `verify_tokens_topk` into `metal_engine.rs` + `spec/engine.rs` + `sampler.rs` (with a clean fallback for penalty/`logprobs`/`top_k == 0`) | `gpu --lib` + `server --lib` PASS; `bench_coding_agent.py` `quality` `5/5` |
| [x] | **S8d** | Run A/B in `bench/run_llmh.py` (`T=0.2`, `T=0.6`, `top_k=20`, `top_p=0.95`) + update the guide | **With the `ThinkingTokenPolicy` fix (`3dacd00`): `T=0.2`: `74.12 → 84.14 tok/s` (`+13.5%`, `19/20`)**; **`T=0.6`: `69.39 → 81.45 tok/s` (`+17.4%`, `19/20`)** |

---

## 3.1. S8d Result (with `spec_prof:` and the `ThinkingTokenPolicy` fix `3dacd00`)

The `spec_prof:` telemetry (S8e-0, `85b5446` + `c4d066e`) revealed that `ThinkingTokenPolicy` was not forwarding `topk_verify_k` / `verify_draft_topk` / `sample_bonus_topk` in `serve` (which is why the first A/B stayed at `74.70 / 73.17` with `accept_host_ms = 746.9 ms`).

After the fix (`3dacd00`), **`accept_host_ms` dropped `1,082×`** (`746.90 → 0.69 ms` at `T=0.2`, `765.27 → 0.78 ms` at `T=0.6`):

| Metric (`511 tok`, `spec_prof:`) | `T=0.0` | `T=0.2` (before → after) | `T=0.6` (before → after) |
|---|---:|---:|---:|
| `accept_host_ms` | `0.34 ms` | `746.90 →` **`0.69 ms`** | `765.27 →` **`0.78 ms`** |
| `draft_ms` | `411.81 ms` | `1,214.86 → 1,073.29 ms` | `1,331.21 → 1,192.15 ms` |
| `decode_tok_s` | `129.93` | `89.06 →` **`99.00`** | `78.12 →` **`93.15`** |

E2E `bench/run_llmh.py` (20 tasks, `top_p=0.95, top_k=20`):
- **`T=0.2`**: `74.12 →` **`84.14 tok/s` (`+13.5%`, `19/20`, `avg_out=539`)**
- **`T=0.6`**: `69.39 →` **`81.45 tok/s` (`+17.4%`, `19/20`, `avg_out=536`)**

**Next slice (S8e-1 — `docs/tasks/S8e1_draft_topk.md`, local worker `pi/llmh`):**
Remove the remaining `+661–780 ms` in `draft_ms` (`1,073–1,192 ms` vs `412 ms` greedy): reuse `blk_top::topk_rows` in `FastMtp::draft_one_topk`, use sparse `draft_probs` (`Vec<(usize, f64)>`) and `shaped_distribution_from_topk` in `sample_draft_topk` / `verify_draft_topk_sparse` (with explicit forwarding in `ThinkingTokenPolicy`).

---

## 4. Execution Rules
- AC Power, `lockf -k /tmp/llmh-pack.lock`, 1 GPU process at a time.
- Do not touch `docs/benchmarks/ratchet.json` nor `docs/tasks/TASK-003-artifacts/compare_V12.json`.
- No push/deploy.
