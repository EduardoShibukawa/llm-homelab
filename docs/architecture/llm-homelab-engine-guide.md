# llm-homelab Engine Guide — Architecture, Verified Optimizations & Configuration

**Hardware:** Apple M3 Max, 48 GB unified memory (AC power).
**Model:** `Qwen4-35B-A3B HF` (`~/.cache/llm-homelab/qwen4-hf-q4pack`), PLE ON, QSA sparse indexer ON.
**Last consolidated:** 2026-12-21 (`main`).

This guide consolidates the engine architecture, the theory/rationale/implementation of every optimization verified on `main`, the optimizations that were tried and rejected (with evidence), an objective comparison against reference engines, and recommended configuration profiles. It is the "future refactoring tab" index: before touching code, read this plus `CONTRIBUTING.md`.

---

## 1. Runtime architecture (layered)

The engine is a layered Rust 2024 workspace (`engine/Cargo.toml`). Authority: `docs/ADRs/006-engine-layered-runtime.md`; the canonical code map is `engine/ARCHITECTURE.md`. Dependency order (each layer depends only on those below):

```text
server      HTTP/SSE, thinking, toolcalls, detok          engine/crates/server/src/
  ↓
runtime     metal_engine: KV/GDN/PLE state, lifecycle, commit/rollback
  ↓
strategies  decode · prefill · verify · spec (MTP, DepthController, FRSpec)
  ↓
plans       DecodePlan: capture once, replay per step
  ↓
blocks      blk_gdn · blk_qsa · blk_moe · blk_hc · blk_ple · blk_top
  ↓
kernels     k_* (one source of truth per kernel; MSL in its own file)
  ↓
backend     Metal: Recorder (capture/replay), no-copy mmap, arena
  ↓
loader/pack weights, safetensors shards, mmap, PLE sidecar
```

`model` (CPU `f64`/Bf16Emu) sits **outside** the chain: it is the frozen reference oracle used only by parity tests (`engine/crates/gpu/src/lib.rs:7-10`). Two invariants govern every change:

- **Determinism**: no atomics in kernels; argmax uses a total order (tie → lowest index) (`blk_top.rs:24-29`).
- **MSL arithmetic**: `#pragma METAL fp contract(off)`, no `fast::`, no `rsqrt`, a single `fma(`, `simd_sum` (xor tree) where MLX also uses a tree.

### 1.1 Component map

| Component | Where | One-line responsibility |
|---|---|---|
| **`pack`** | `engine/crates/gpu/src/pack.rs`, `loader/` | mmaps page-aligned `safetensors` shards directly as `MTLBuffer`s — **zero weight copies**; q4/q8 packed weights (`switch_mlp` zero-copy tensors, ~21.6 GB for Qwen4-35B-A3B). |
| **`metal_engine`** | `engine/crates/gpu/src/metal_engine.rs` | Runtime: owns KV/GDN/PLE state, request lifecycle, `commit`/`commit_deferred`/rollback, chunked prefill pipeline. |
| **QSA sparse indexer** | `blk_qsa.rs`, `k_index.rs`, `k_attn.rs` | Sparse long-context attention indexer: score a subset of positions, then run full attention over top-k — raises context from the 2048 dense path to 32K → 256K. |
| **GDN** | `blk_gdn.rs`, `k_gdn.rs` | Gated Delta Network recurrent block (30 layers): `conv1d` + recurrent `[32,128,128]` f32 state. State is f32 (recurrent boundary). |
| **PLE** | `blk_ple.rs`, `k_ple.rs` | Memory/pooling layer (1 layer, `[9,8192]` conv + history), gathered CPU-side as a sidecar. |
| **MoE** | `blk_moe.rs`, `verify/` | 35B-parameter mixture-of-experts with ~3B active (A3B): router select, `gate+up` swiglu, `down`, combine. |
| **MTP / SamLookup** | `mtp.rs`, `spec/` (`lookup.rs`, `depth.rs`, `fast_mtp/`) | Speculative decoding: MTP draft (depth 1–3, adaptive) verified by `verify`, plus CPU suffix-automaton `SamLookup` prompt-lookup drafting. |
| **`PREFIX_CACHE=exact`** | `engine/crates/server/src/engine_thread.rs` | Bounded LRU prefix cache (snapshot + restore) with exact-hit and `extend_hit` multi-turn paths. |
| **`paged_kv`** | `paged_kv.rs`, `kernels/paged_kv.metal` | Paged KV allocator: `PAGE_TOKENS=64` pages, `refcount`, `fork_prefix`, `cow_if_shared`, budget-derived KV cap. |
| **`BatchEngine`** | `batch_engine.rs`, `batch_slots.rs`, `kernels/batch_slots.metal` | Row-batched continuous batching: `B=2..8` slots sharing a single weight read per decode step. |

### 1.2 Decode and speculative pipeline

`DecodePlan` captures ~2,052 dispatches once at open, schedules concurrent waves by RAW/WAW/WAR hazards, and replays per token without pipeline lookups (`plan.rs:1-16`). The speculative path is `mtp` (draft) → `verify` (r ∈ {2,3,4} with checkpoints) → `spec` (acceptance/commit/rollback) → `metal_engine::commit`. Parity is measured by **tiers** T0/T1/T2 (`harness.rs:34-94`): T0 = bit-identical at BF16 granularity; T1 = ≤1 ULP BF16; T2 = recurrent f32 state (`rel_l2`).

---

## 2. Verified optimizations on `main` — theory, rationale, implementation

### 2.1 Long-context foundation (QSA + 256K + paged KV)

- **QSA sparse indexer fix** (`395888a`). The QSA sparse indexer was being skipped for `qwen4_moe` packs (guarded by `is_hf_qwen35_moe`). Re-attaching it for packs that carry indexer weights restores sparse long-context attention; verified `5/5` needle-in-a-haystack up to 7,500 tokens. Without it, `serve` silently falls back to 2048 dense context.
- **256K context** (`074499c`). `LONG_CONTEXT`/`MAX_KV_CAP` raised `32K → 256K`. This is a *ceiling*, not a free default — real 256K is gated by KV memory (see `paged_kv` and the KV-quant path in §2.6/§3).
- **Paged KV** (`3f710f8`, `e4f3697`). `PAGE_TOKENS=64` pages with `refcount` + `fork_prefix` + `cow_if_shared`, and a dynamic `qsa_context_cap_for_model` derived from `max_position_embeddings` and `LLMH_KV_BUDGET_MB`. GPU parity `max_abs < 1e-4` PASS. This is the substrate for prefix sharing and future cold tiers.

### 2.2 Sparse-attention `int8` decode speedups (GQA=8 staging + O(1) cursor sync)

- **`k_attn_sparse_2pass_1_i8` GQA=8 staging + binary search** (`91f6d21`). The 2-pass sparse attention kernel for the `int8` KV path gained GQA=8 staging and binary-search indexing, removing per-head redundant work.
- **O(1) `int8` cursor sync (R3)** (`305e9d2`). `sync_qsa_cache_lengths` was O(n²) per decode step; fixing it to O(1) removed a quadratic host stall on the `int8` path.

**Measured:** `8K` `int8` decode went **`68.5 → 86.5 → 92.4 tok/s`** (`+34.9%`, peak **`96.0`**). Note `int8` here is the *opt-in* KV dtype; `bf16` remains the single-request default (see §3.4).

### 2.3 Q/K `RMSNorm + partial RoPE` fusion (S2)

**Theory/rationale:** in QSA layers, `q_norm`/`k_norm` and the partial RoPE ran as separate kernels over the same tensor. Fusing them removes one dispatch + one intermediate read/write per QSA layer per step.

**Implementation** (`6de3bc3`): fused `k_norm_rope_partial`.

**Measured:** `v7_qsa` parity **T0 bit-exact** (`ulp=0`, `6/6`). `32K→44K` warm: TTFT `1.42–1.82s → 1.23–1.44s` (**`-12%..-21%`**), decode `80.3–86.5 → 96.5–113.0 tok/s` (**`+20%..+36%`**).

### 2.4 Resident prefix restore + cached prefill weights (R1 + R2)

**Theory/rationale:** warm agent turns are dominated by *incremental prefill over a cached prefix* (`Δin ≈ 500–1,200 tok`). Two host-side costs waste that: (1) re-copying a resident prefix snapshot host→GPU on every turn, and (2) rebuilding per-layer prefill weights inside the chunk loop.

- **Zero-copy resident prefix restore (R1)** (`305e9d2`): `restore_prefix_snapshot` skips the copy when the prefix is already resident on GPU. `gpu --lib` **146/146 PASS**; `32K→44K` warm `1.32–1.90s / 97.6–110.7 tok/s`, **0 bytes copied** host→GPU.
- **Cached `PrefillLayerWeights` (R2)** (`e187814`): cache per-layer prefill weights and hoist `LLMH_V12_DEBUG_LAYERS` out of the chunk loop.

**Measured (combined):** `32K→42K` warm TTFT **`1.42–1.56s → 1.11–1.23s` (`-22%`)**; warm decode **`80.3–86.5 → 98.0–106.5 tok/s` (`+23%`)**. R2 warm checkpoints: T2 `1.11s/104.9`, T3 `1.12s/98.0`, T4 `1.23s/106.5`.

### 2.5 `BatchEngine` multi-agent throughput (B=8 + register-pressure fixes + AMX)

- **B=8 expansion** (`bd22b5f`): `BatchEngine`/`MAX_ROWS`/`engine_thread::MAX_BATCH_SLOTS` `4 → 8` slots, with MoE `n_active ∈ {5..8}` tiled into chunks of ≤4. Scaling became monotonic `B=1 (65.8 tok/s AR) → B=8 (174.3 agg tok/s, 2.65×)`.
- **`v14_moe_*_lowreg`** (`a73fbef`): replaced the 2× weight-reread tiling for `n_active ∈ {5..8}` with a single-pass kernel that streams one active entry at a time, eliminating the register spill (`B=6` divergent `53.86 → 36.70 ms`, `+46.8%`).
- **Vectorized `wide_qmv`** (`2d98351`): `uchar4` + hardware `dot(float4,float4)` for q8, native `bfloat` + `fma` for q4 `VECS>4` — new all-time peaks `B=6 same_prompt 181.1 agg tok/s`.
- **AMX `k_verify_qmv_q8_sgm_m8`** (`41e577a`): `simdgroup_matrix` (8×8×8 BF16→FP32) `lm_head` for `out >= 16384`; `B=8 same_prompt` `178.5 → 180.9 agg tok/s` (default `LLMH_Q8_SGM=lm_head`).

### 2.6 KV quantization: i8 group-8, and the u8 asymmetric oracle (S3-cpu)

- **Group-8 f16 scales + `rint`** (`bb7eeed`): dropped `kl_mean` `-62.4%`, `kl_p99` `-76.1%` on the `int8` KV path (reported `kl_mean = 0.0129`, median `~0` at the `80e354c` baseline; Nibbler-style target `≤ 0.005`).
- **`u8` asymmetric `GROUP=16` oracle (S3-cpu)** (`1245663`): CPU-only roundtrip oracle in `kv_quant.rs` (`quantize_u8_group16_asym` / `dequantize_u8_group16_asym`). Maps each group's `[min,max]` linearly to `0..255`, so the unsigned range isn't wasted on shifted distributions (the typical case for post-RoPE K). At the same **`1.25 B/elem`** footprint, it reaches **~`825×` lower MSE** than i8 group-8 on shifted `[2..5]` inputs. This is the design evidence for the eventual GPU `u8` KV path; it has **not** been promoted to a kernel yet.

### 2.7 Telemetry and the real coding-agent benchmark (S0a/S0b)

- **`cached_tokens` telemetry (S0a)** (`6f0b8ad`): `serve` now emits `usage.prompt_tokens_details.cached_tokens` on `PREFIX_CACHE=exact` hits (`cp_len`), omitted when `0`. `server --lib` **16/16 PASS**.
- **`scripts/bench_coding_agent.py` (S0b)** (`eee3ba9`, `f4e1461`, `13c0d85`): realistic coding-agent harness (Scenario A warm `pi` session, Scenario B multi-agent, Scenario C structured tool-call quality via `scripts/quality_gate.py`). Baseline: `8K→17K` T1 `9.97s/103.2`, warm `1.03–1.27s/91.6–108.0` (hit `91.9–94.4%`); `32K→44K` T1 `42.93s/84.4`, warm `1.42–1.82s/80.3–86.5` (hit `97.7%`, swap `0.0 MB`). This is the *primary* before/after gate for the whole optimization track — cold `ab_ttft.py` on random words is not representative of agent load.

### 2.8 `BatchEngine` adaptive speculative decoding (S4a)

**Theory/rationale:** the pre-S4a `LLMH_BATCH_SPEC_PACKED=1` path lost to `nospec` because (1) in `B=8` with `max_depth=3`, `sum(1 + draft_len) ≤ 32 > MAX_BATCH_DECODE_ROWS (16)` never entered packed mode, and (2) any rejection replayed the full GDN/PLE snapshot.

**Implementation** (`fe2c0d8`): per-slot acceptance **EMA** (`BATCH_SPEC_ACCEPT_EMA_ALPHA = 0.5` in `batch_spec.rs`) plus a **16-row packed draft budget** (`sum(1 + draft_len) <= MAX_BATCH_DECODE_ROWS`); slots with low acceptance are parked/trimmed.

**Measured:** `batch_engine_smoke` **5/5 PASS**. `B=8` warm **`~134 → ~145.5 agg tok/s`** (beats `nospec ~143`), `B=4` warm **`~116 → 136.8`**.

---

## 3. What was tried and rejected (with evidence)

| Attempt | Verdict | Evidence |
|---|---|---|
| **S1 GDN `norm+gate+out_proj` fusion** (`caa205c`) | **NO-GO** | `out_proj` is `q8/g64 [2048,4096]` (512 TGs); fusing forces `64×–512×` recompute or `32–128 KB` staging. Earlier `M=1` attempt (`k_fused_gdn_out`) already regressed `+0.635 ms/tok`. |
| **`LLMH_PREFILL_CHUNK_ADAPTIVE=1` at `8K`** | **Neutral** | `5.329s` vs default `5.282s` — no RAM pressure at 8K, so the adaptive chunk gains nothing. |
| **`LLMH_BATCH_SPEC_PACKED=1` before S4a** | **Regression** | `-20%` at `B=4`, `-7%` at `B=8` vs `nospec`. Root cause addressed by S4a (§2.8). |
| **`LLMH_KV_DTYPE=int8` as single-request default** | **Rejected** | `bf16` is still faster in `8K` decode and has lower `kl_mean`. `int8` stays opt-in for capacity, not speed, on the single-request path. |
| **MTPLX M4/M5 tensor-unit kernels** | **Not portable** | M4/M5 tensor units don't exist on the M3 Max; the M3 Max is memory-bandwidth bound (~260 GB/s effective, `14.3 ms/tok` AR). |

---

## 4. Objective comparison vs reference engines (M3 Max 48 GB)

> **Rule: no fabricated numbers.** Everything below cites existing repo benchmarks in `docs/benchmarks/` and `docs/reference/`. Engines on different hardware are compared by **method**, not by absolute numbers.

### 4.1 MTPLX (same model, same host, side-by-side)

Source: `docs/benchmarks/2026-12-20-llmh-vs-mtplx-full.md`, `docs/reference/llmh-vs-mtplx-findings.md`.

| Scenario | `llm-homelab` | MTPLX | Delta |
|---|---:|---:|---:|
| `decode_1k` official bench, `off` | **`116.25 tok/s`** | `101.1` | `+15.0%` |
| `decode_1k` `thinking low` | **`113.19`** | `88.9` | `+27.3%` |
| `decode_1k` `thinking high` | **`88.07`** | `84.9` | `+3.7%` |
| `1k` warmup decode (median) | **`110.65`** | `61.85` | `+78.9%` |
| `1k` warmup TTFT | `0.97s` | **`0.92s`** | `+5%` |
| `8k` warmup decode | **`97.38`** | `66.97` | `+45.4%` |
| `8k` warmup TTFT | `7.55s` | **`7.24s`** | `+4%` |
| `32k` | **`88.29 tok/s` / `34.81s`** | **OOM** | — |

**Reading:** `llm-homelab` wins steady-state decode at every context length, and is the only one of the two that completes 32K (MTPLX OOMs). MTPLX retains a small warm-TTFT edge at 1K/8K. Cold TTFT is `llm-homelab`'s remaining weakness (see §5.3).

### 4.2 oMLX

No side-by-side decode benchmark exists in the repo — oMLX is a **technique source**, not a scored competitor. Techniques audited (source: `docs/reference/2026-12-20-ref-engines-optimization-audit.md` §2) and their status here:

- Paged KV with **CoW prefix sharing + SSD cold tier** → hot tier implemented (`paged_kv`); cold disk tier still missing.
- `TurboQuant` KV quantization → not adopted; superseded by our own i8/u8 KV path (§2.6) behind the quality gate.
- `SpecPrefill` admission/scoring, `DFlash` block-diffusion speculative decoding → direction covered by MTP + S4a.

### 4.3 Nibbler (C++/CUDA, NVIDIA RTX Spark N1X — **different hardware**)

Source: `docs/reference/nibbler-analysis.md`. Nibbler runs a single model on a single NVIDIA chip; its absolute numbers (`~280 GB/s`, `4.84 GiB/token`, `KV 21.760 B/token`) are **not comparable** to the M3 Max. What transfers is the **method**, which this repo has adopted selectively:

- **Byte-budget-per-token as the design metric** → ported conceptually (memory-bandwidth-bound framing in §4.1/§5).
- **KL/top1/NLL quality gate with forced routing + bootstrap** → partially: `scripts/quality_gate.py` (`kl_mean`, `kl_p99`) exists; no bootstrap corpus gate yet.
- **Reproducible A/B B/A harness** → `bench/decode_bench.py` + `bench/analyze_ab.py` exist; alternated A/B with GPU lock is the project rule.
- **Paged KV + refcount + partial-page CoW** → implemented (`paged_kv`).
- **Prompt-lookup CPU drafting** → `SamLookup` (suffix automaton) covers part of this.

### 4.4 Strata (C++/CUDA, method source)

Source: `docs/reference/strata-analysis.md`, `docs/reference/2026-12-20-ref-engines-optimization-audit.md` §4. Not a scored competitor (different hardware). Adopted methods: `--kv int8` (opt-in), prefix reuse + `extend_hit`; deferred: expert residency tiers (only pays on a 16 GB target), streaming/quant KV per context range.

---

## 5. Recommended configuration profiles

Flags are read once (not from env in the hot path); see `docs/reference/rust-perf-conventions.md`. GPU work always runs on **AC power** under `lockf -k /tmp/llmh-pack.lock`, one process at a time.

### 5.1 `pi` single-agent (default)

The dominant bottleneck is warm decode in `16K–74K` with `PREFIX_CACHE=exact` hits (95–98% prefix overlap). Recommended:

```
LLMH_BACKEND=metal LLMH_QSA_INDEXER=1
LLMH_MTP_DEPTH=3 LLMH_MTP_ADAPTIVE=1 LLMH_LOOKUP_DRAFT=1
LLMH_PREFIX_CACHE=exact LLMH_PREFIX_CACHE_SLOTS=16 LLMH_PREFIX_CACHE_MAX_MB=6144
LLMH_MAX_QUEUE=32 LLMH_PREFILL_PATH=batched LLMH_KV_DTYPE=bf16
```

- Keep **`bf16` KV** (faster 8K decode, lower `kl_mean`). Use `int8` only for capacity.
- `max_tokens` is clamped to `context_limit - prompt_tokens` (no artificial 256 ceiling), and the server raises the floor to **4096** when the request has tools (avoids truncated tool-call blocks).

### 5.2 Long context `64K+`

- `LLMH_QSA_INDEXER=1` is mandatory (context is 2048 without it).
- `paged_kv` derives the KV cap from `LLMH_KV_BUDGET_MB`; budget KV explicitly for 64K+ and watch swap (`swap_delta` must stay `0.0 MB`).
- Consider `LLMH_KV_DTYPE=int8` (or the eventual `u8` asymmetric path, §2.6) to halve KV memory when capacity, not decode speed, is the constraint.
- Prefill is chunked+pipelined (`LLMH_IDXP_PREFILL_PIPE`); prefer default chunking unless a memory-pressure A/B shows otherwise (§3: `CHUNK_ADAPTIVE` was neutral at 8K).

### 5.3 Multi-agent `B=4` / `B=8`

- Enable `LLMH_BATCH_DECODE=1` (or `make serve-batch`), with `slots`/`cap` sized to the number of concurrent agents.
- **`B=4` is the safer default** for high-collision prompts: `B=8` re-reads expert weights when `n_active > 4` unless the `lowreg` kernels are active, and `B=4` (`105.4 agg tok/s`) beat `B=8` (`93.3`) on identical prompts before the lowreg fixes.
- **`B=8` shines on shared/dense prompts** after the register-pressure fixes (`180.9 agg tok/s` with AMX `lm_head`).
- Pair with `LLMH_BATCH_SPEC_PACKED`-era adaptive drafting (S4a): `B=8` warm `~145.5 agg tok/s` beats `nospec`.
- Known remaining cost: admitting a new agent runs a cold prefill that dominates wall time (n=4 cold: prefill `4 × ~0.7s`); see "overlap prefill" in the roadmap.

### 5.4 Antipatterns to avoid

- Running the CPU backend by accident: always `LLMH_BACKEND=metal` (a restart without it falls back to CPU and saturates the host).
- Setting `LLMH_PREFIX_CACHE_MAX_MB=2048` for long coding-agent sessions: on M3 Max 48 GB, sessions above `73,727` tokens (`1,998.4 MB`) hit a cache eviction cliff and re-prefill every turn (`TTFT` spiked to `111.9s`); use `4096` or `6144`.
- Benchmarking cold TTFT on random-word prompts and treating it as representative — use `scripts/bench_coding_agent.py` instead.
- Comparing against yesterday's numbers across sessions (Nibbler: ~10% clock drift); use A/B in the same session.

### 5.5 Non-greedy speculative sampling (S8b–S8d)

- `k_topk_block` + `k_topk_reduce` (`K<=64`, `f20a291`, `synthetic_topk_matches_the_cpu_full_sort` PASS `0.80s`) and zero-copy verify `CopyLogits::TopK(k)` (`a7ae647`) are wired with automatic fallback for `top_k==0`, `top_k>64`, active penalties, or `logprobs`.
- `bench/run_llmh.py` (20 code tasks, `top_p=0.95, top_k=20`):
  - `T=0.2`: `74.12 → 74.70 tok/s` (`+0.8%`, `18/20`, `avg_out=630`)
  - `T=0.6`: `69.39 → 73.17 tok/s` (`+5.4%`, `18/20`, `avg_out=508`)
- Draft-side fusion (**S8e-1/S8e-2**, `7381c8b`, `10ac70d`): `FastMtp::draft_one_topk` with sparse `draft_probs` (`160 B/draft`) and fused `pending_mtp_history` + `draft_0` in 1 CB raised non-greedy decode to `T=0.2`: **`97.96 tok/s`**, `T=0.6`: **`99.97 tok/s`**.
- GDN `recurrence → norm+gate` fusion (**S9**, `4d66289`): bit-exact (`max_abs == 0.0`), promoted **default ON** (`LLMH_VERIFY_GDN_FUSE=1`), A/B 3/3 `+1.4%..+1.9%`.
- Vision acceleration (**S10a/S10b**, `b6c742b`, `f7f512c`): Accelerate `cblas_sgemm` (`1280×800` encode `51–65s → ~4.6s`) + batched `prefill_vision` (`21,025 → 1,350 ms`, `15.6×`). **S10c** (Metal `VisionEncoder::encode`) deferred as low ROI for now.

### 5.6 Post-S8/S9/S10 validation (2026-12-21, AC Power, `:8011`)

Measured against live `serve` (`--no-start`, `LLMH_PREFIX_CACHE_MAX_MB=6144`, `LLMH_VERIFY_GDN_FUSE=1`, `MTP_DEPTH=3`, `BF16` KV):

| Run | Turn 1 | Warm TTFT (med, range) | Warm decode (med, range) | Cache hit | Swap Δ |
|---|---|---|---|---|---|
| `post_s10` (`8K→17K`, mixed) | `1.161s / 101.2 tok/s` (warm cache hit `1.0`) | **`2.028s`** (`1.266–2.498s`) | **`95.5 tok/s`** (`91.2–104.2`) | `91.5–94.4%` | `-2,613.1 MB` |
| `post_s10_32k` (`32K→46K`, mixed) | `55.504s / 98.3 tok/s` (cold, `cached=704`) | **`1.586s`** (`1.479–3.055s`) | **`95.8 tok/s`** (`84.4–108.3`) | `97.5–97.9%` | `+669.8 MB` |

- `greenfield_visual.py --max-rounds 2 --temperature 0.0`: generation ran at `91.8 tok/s` (r1) / `65.6 tok/s` (r2), but both rounds exhausted `8192` tokens inside `reasoning_tokens` (leaving empty HTML); vision critique ran in **`17.76s` (r1) / `20.8s` (r2)** and correctly scored `1/10` with blank/empty-screen issues.
- Artifacts: `/tmp/bench_coding_agent_post_s10.json`, `/tmp/bench_coding_agent_post_s10_32k.json`, `/tmp/greenfield_pomodoro.meta.json`.

### 5.7 Extensible engine refactor (R1–R6) & `response_format` JSON (2026-12-21)

- **Structured JSON output (`b56b2a7`):** `serve` now supports OpenAI `response_format` (`json_object` and `json_schema`), unblocking local `$0` `agentsview recall extract` (`probe: ok`, `470 prompt + 67 completion tokens`) and Analyze-then-Judge scoring (`scripts/bench_greenfield_suite.py`).
- **Modularization & OCP foundation (`d7fa2a3`, `347ce0f`, `4c3290c`, `22b661c`, `d8ef575`, `eb3caad`):**
  - `server/src/engine_thread.rs` (`2,096 → 1,163`) + `prefix_cache.rs` (`576`) + `batch_rt.rs` (`416`).
  - `backend/src/caps.rs` (`DeviceFamily`, `PreferredKvDtype`, `DeviceCaps`), exposed on `MetalContext::caps()` and `MetalEngine::caps()`.
  - `gpu/src/metal_engine/` (5 submodules), `gpu/src/prefill/` (6 submodules), `gpu/src/plan/` (5 submodules), `gpu/src/batch_engine/` (3 submodules).
  - Workspace gates: `cargo check --release --workspace --tests` (**0 warnings / 0 errors**), **282/282** lib tests PASS, `arq3_arch_layers` **4/4 PASS**.
- **Post-refactor regression (`:8011`, AC Power, `--no-start`):**
  - `quality`: **`5/5 PASS`**.
  - `8K` warm TTFT med **`1.354s`** (`1.223–1.575s`), cache hit `91.8–94.0%`, decode med `78.3 tok/s` (`spec_prof:` `verify_ms/step=22.9ms`, `accept_host_ms=0.07–0.21ms`; delta vs `post_s10` driven by `accept_rate=0.59–0.64` after prompt-file split).
  - `32K` cold T1 **`48.339s`** (`93.2 tok/s`), warm TTFT med **`1.704s`**, cache hit `97.6–97.8%`, decode med `80.8 tok/s`.
- **Greenfield multi-domain suite V1 (`87350b0`, `cad27e8`, `61583f9`, `ad711ea`):** 5 domains (`web_kanban` 7/10, `d2c_pomodoro` 9/10 vs `ref_pomodoro.png`, `svg_landscape` 7/10, `game_snake` 6/10, `spec_lru` 9/10 with `text_judge` + unit tests).

---

## 6. Index for the refactoring tab

- **Authoritative architecture:** `docs/ADRs/006-engine-layered-runtime.md`, `engine/ARCHITECTURE.md`.
- **Where the time goes / how to measure:** `docs/reference/rust-perf-conventions.md`.
- **Kernel families & parity tiers (T0/T1/T2):** `docs/reference/kernel-conventions.md`, `engine/crates/gpu/src/harness.rs`.
- **Numeric tolerances / f32 vs BF16 / determinism:** `docs/reference/numeric-conventions.md`.
- **Extensible engine refactor spec (R1–R6, completed):** `docs/specs/2026-12-21-extensible-engine-refactor-spec.md`.
- **Optimization plan & slice checklist (S0–S7):** `docs/specs/2026-12-21-coding-agent-optimization-plan.md`.
- **Reference-engine audit:** `docs/reference/2026-12-20-ref-engines-optimization-audit.md`.
- **BatchEngine architecture:** `docs/architecture/row-batched-continuous-batching.md`.
- **PR checklist:** `CONTRIBUTING.md` (repo root).
