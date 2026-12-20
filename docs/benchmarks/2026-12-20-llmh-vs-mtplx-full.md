# `llm-homelab` (Qwen4-35B-A3B HF) vs `MTPLX` — Full Token, Task, Effort & Multi-Agent Report (2026-12-20)

## Configuration

- **Hardware**: Apple M3 Max (48 GB unified memory), AC power, `lockf -k /tmp/llmh-pack.lock`, `local.mtplx.qwen4` stopped/disabled.
- **`llm-homelab`**: `~/.cache/llm-homelab/qwen4-hf-q4pack` (`PLE ON`, `MTP3 + adaptive`, `SamLookup`, `QSA indexer`, `PrefixCache=exact`, `store_system`, `batched prefill`).
- **`MTPLX` reference**: frozen repo baseline from [2026-12-10-decode-referencia.md](file:///Users/shibuka/Projetos/llm-homelab/docs/benchmarks/2026-12-10-decode-referencia.md) and [results_llama.jsonl](file:///Users/shibuka/Projetos/llm-homelab/bench/results_llama.jsonl).
- **Swap delta across ALL runs** (including 11-minute 80-task sustained suite): **`0.0 MB`**.

---

## 1. Per-Token Official Repo Benchmark (`bench/decode_bench.py`, `decode_1k`, `max_tokens=256`, `T=0`)

| Variant | MTPLX Frozen Ref | `llm-homelab` | Delta vs MTPLX | Cached TTFT |
|---|---:|---:|---:|---:|
| `off` | `101.1 tok/s` | **`116.25 tok/s`** | **`+15.0%`** | `0.003 s` |
| `thinking low` | `88.9 tok/s` | **`113.19 tok/s`** | **`+27.3%`** | `0.003 s` |
| `thinking high` | `84.9 tok/s` | **`88.07 tok/s`** | **`+3.7%`** | `0.003 s` |
| `thinking xhigh` | *(unmeasured)* | **`75.29 tok/s`** | — | `0.003 s` |

- First cold `off` run (discarded warmup): `122.27 tok/s`, `ttft_s = 1.21 s`.
- `llm-homelab` beats the frozen MTPLX reference on **every measured effort tier**.

---

## 2. Per-Task Coding Benchmark (`bench/run_llmh.py`, 20 Tasks)

### A. Head-to-Head vs MTPLX

| Engine / Run | Sampling | Pass | `gen_tok_s` | `avg_out` | Failed |
|---|---|---:|---:|---:|---|
| `mtplx` (repo) | `T=0.2` | `18/20` | `84.89` | `543` | `n_queens, rle` |
| `mtplx-t0` (repo) | `T=0.0` | `20/20` | `93.83` | `474` | — |
| `mtplx-t0` (40 tasks, repo) | `T=0.0` | `40/40` | `87.58` | `494` | — |
| `llmh-t0` (previous, repo) | `T=0.0` | `20/20` | `89.52` | `379` | — |
| **`llmh-hf-mtp3-sam-t0` (new)** | **`T=0.0`** | **`19/20`** | **`93.46`** | `519` | `fizzbuzz_list`* |

*\*`fizzbuzz_list` returned logically correct code using lowercase `"fizz"/"buzz"` instead of `"Fizz"/"Buzz"`.*

### B. Effort × Optimal Sampling Matrix (`llm-homelab`, 20 Tasks Each)

| Config | Pass | `gen_tok_s` | `avg_out` | `avg_reason` | Wall | Failed |
|---|---:|---:|---:|---:|---:|---|
| `off-t0` (`T=0.0`, no thinking) | **`19/20`** | **`49.8`** | **`159`** | `0` | **`63.8 s`** | `lru_cache` |
| `low-t0.6` (`T=0.6`, `k=20`, `p=0.95`) | `18/20` | `37.3` | `187` | `0` | `100.4 s` | `n_queens, rle` |
| `high-t1.0-k20` (`T=1.0`, `k=20`, `p=0.95`) | **`19/20`** | `43.4` | `546` | `212` | `251.6 s` | `parse_expr` |
| `xhigh-t1.0-k20` (`T=1.0`, `k=20`, `p=0.95`) | **`19/20`** | `42.7` | `523` | `229` | `245.0 s` | `rle` |

### Key Findings from the Task Matrix
1. **`T=0.0` (greedy) vs `T>0` (sampled) — ROOT CAUSE FOUND & FIXED**: Under the original dense `shaped_distribution`, every call allocated `~8.5 MB` + sorted all `248,320` vocab elements (`O(V log V)`) + ran `248,320` `f64::exp()` calls (up to 7× per speculative step!). Replacing it with the exact single-pass `O(V)` sparse top-k fast path `shaped_distribution_sparse` in `engine/crates/model/src/sampler.rs` delivered an immediate **`1.87×` speedup** on `T=0.6, k=20, p=0.95` and **`1.72×` speedup** on `T=1.0, k=20, p=0.95` (measured on 256-token Dijkstra prompt, HTTP E2E):
   - `T=0.0` (greedy): `92.7 tok/s` (`2.76 s`) → `91.3 tok/s` (`2.80 s`)
   - **`T=0.6, k=20, p=0.95`**: `47.1 tok/s` (`5.43 s`) → **`88.2 tok/s` (`2.90 s`, `+87.3%`)**
   - **`T=1.0, k=20, p=0.95`**: `48.8 tok/s` (`5.25 s`) → **`83.7 tok/s` (`3.06 s`, `+71.5%`)**
2. **Quality vs wall time**: `off-t0` finishes all 20 tasks in **`63.8 s`** (`19/20`, `3.9×` faster wall than `high`/`xhigh` because `avg_out=159` vs `523–546`). `high` and `xhigh` both score `19/20` and spend ~212–229 tokens on reasoning.

---

## 3. Multi-Agent Concurrent Serving (`queued` vs `LLMH_BATCH_DECODE=1`)

| Workload | Mode | Wall | Agg Tok/s | p50 | p95 | Swap Delta |
|---|---|---:|---:|---:|---:|---:|
| `BatchEngine` kernel `B=2` | `4×512` pool | — | **`115.4`** | — | — | `0.0 MB` |
| `BatchEngine` kernel `B=3` | `4×512` pool | — | **`147.5`** | — | — | `0.0 MB` |
| `BatchEngine` kernel `B=4` | `4×512` pool | — | **`161.4`** | — | — | `0.0 MB` |
| HTTP `multi256` `n=2` | `queued` | `10.99 s` | `46.6` | `5,468 ms` | `10,994 ms` | `0.0 MB` |
| HTTP `multi256` `n=2` | **`batched`** | **`10.19 s`** | **`50.3`** | `10,186 ms` | **`10,187 ms`** | `0.0 MB` |
| HTTP `multi256` `n=4` | `queued` | `23.64 s` | `43.3` | `17,307 ms` | `23,637 ms` | `0.0 MB` |
| HTTP `multi256` `n=4` | **`batched`** | **`18.75 s`** | **`54.6`** | `18,753 ms` | **`18,753 ms`** (`-4.89 s`, `1.26×`) | `0.0 MB` |
| HTTP `multi64` `n=8` | `queued` | `10.66 s` | `48.0` | `6,634 ms` | `10,660 ms` | `0.0 MB` |
| HTTP `multi64` `n=8` | **`batched`** | **`9.20 s`** | **`55.7`** | **`5,795 ms`** | **`9,195 ms`** (`-1.47 s`, `1.16×`) | `0.0 MB` |
| HTTP `n=8` shared `810t` system | `off` | `11.33–11.59 s` | `32.9–33.6` | `6,864–7,299 ms` | `11,318–11,590 ms` | `0.0 MB` |
| HTTP `n=8` shared `810t` system | **`store_system`** | **`9.47–9.54 s`** | **`40.1–40.3`** | **`6,260–6,363 ms`** | **`9,470–9,536 ms`** (`1.20×`) | `0.0 MB` |
| HTTP `n=8` LRU pool hit (`835t`) | **`exact` LRU** | **`6.55 s`** | **`78.2`** | **`4,066 ms`** | **`6,547 ms`** | `0.0 MB` |
