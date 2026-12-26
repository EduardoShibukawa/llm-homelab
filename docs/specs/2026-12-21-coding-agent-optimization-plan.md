# Plan & Spec — Optimizations for a Real Coding Agent (`llm-homelab`)

**Date:** 2026-12-21
**Hardware:** Apple M3 Max 48 GB (AC Power, Unified Memory)
**Model:** `Qwen4-35B-A3B HF` (`~/.cache/llm-homelab/qwen4-hf-q4pack`, PLE ON, QSA sparse indexer ON)
**Base HEAD:** `80e354c` (`main`)
**Scope:** Execute and measure all remaining high-ROI optimizations found in the audit of the references (`MTPLX`, `MTPLX-perf-qwen4`, `omlx`, `nibbler`) cross-checked with real usage in `agentsview`, **before** the code refactor/cleanup (postponed to another tab).

---

## 1. Real Workload (Extracted from `agentsview`)

Analysis of 10 real sessions using `llmh` (8 in `pi`, 2 in `opencode`):

| Profile (`pi`, 8 sessions / 144 turns) | Observed values |
|---|---|
| Initial prompt (turn 1, cold) | `7,954 – 9,416` tok (`~8K`) |
| Peak context | `15,072 – 74,154` tok (`pi:01a2966e`: 69 turns in `10m54s` = `9.5s/turn`) |
| Median `Δin` per warm turn | `339 – 1,812` tok (typical `~500–811` tok) |
| Prefix overlap rate | **`95–98%`** (with `PREFIX_CACHE=exact`) |
| Median output per turn (`out`) | `69 – 334` tok (typical `~220–270` tok; bursts up to `1,260`) |
| Tool failures | `0` in 7/8 sessions (`1` in 1 session) |

*(`opencode` sessions reached peaks of `251K` and `578K`, with median `Δin` `208–223` tok and median `out` `140–151` tok.)*

**Implication:** The dominant bottleneck in a real agent is **not** a cold `ab_ttft.py` at `8K` with random words, but rather:
1. **Decode at `16K–74K`** (`~70–85%` of the session's wall time).
2. **Incremental prefill (`Δin ≈ 500–1,200` tok)** over a cached prefix of `16K–74K`.
3. **Memory/KV at `32K–74K+`** (and in multi-agent `B=2..8`) without falling into swap.
4. **Precision of tool calls / JSON / diffs** (any regression in `kl_mean` costs entire turns).

---

## 2. Current Verified Baseline (`main` @ `80e354c`)

| Metric | Current value | Note |
|---|---|---|
| `1K` single (`cache=off`, 5 runs) | `bf16`: `0.833s / 101.6 tok/s` · `int8`: `0.807s / 111.7 tok/s` | Slice A (`91f6d21`) |
| `8K` single (`prompt=5949`, `cache=off`, 5 runs) | `bf16`: `5.901s / 108.7 tok/s` · `int8`: `5.261s / 86.5 tok/s` | `int8` TTFT `-37.5%` vs `8.417s`; decode `+26.3%` vs `68.5` |
| `32K` formal suite (`bf16`, `cache=off`) | TTFT `23.202s` · decode `77.4 tok/s` | No OOM |
| `BatchEngine` (`1K`, `64 tok`, 4 reqs, warm) | `B=4 nospec`: `~146` vs `spec+packed`: `~116` (`-20%`) · `B=8 nospec`: `~143` vs `spec+packed`: `~134` (`-7%`) | Flags not promoted |
| `int8` KV quality (`bb7eeed`) | `kl_mean = 0.0129` (median `~0`) | Nibbler target: `<= 0.005` |
| `LLMH_PREFILL_CHUNK_ADAPTIVE=1` (`8K`) | `5.329s` vs default `5.282s` | Neutral at `8K` (no RAM pressure) |

---

## 3. Technical Spec per Slice (S0 → S7)

### S0 — `cached_tokens` Telemetry + Real Coding Agent Benchmark
- **Goal:** Measure optimizations against the real `pi` workload and make `agentsview` accurate.
- **Changes:**
  1. Emit `usage.prompt_tokens_details.cached_tokens` in the `serve` HTTP/SSE response when `PREFIX_CACHE=exact` has a hit (`cp_len`).
  2. Create `scripts/bench_coding_agent.py`:
     - **Scenario A (warm `pi` session):** initial prompt `~8K` from real `.rs` files + tool schemas, 10 incremental turns `Δin ≈ 800` tok (`8K → 16K`) and a long scenario (`32K → 40K`), `out = 256` tok, `PREFIX_CACHE=exact`. Reports: cold TTFT (T1), incremental TTFT med/p95 (T2..N), median decode `tok/s`, `cached_tokens` hit rate, RSS/swap delta.
     - **Scenario B (multi-agent):** `2` and `4` concurrent sessions at `8K–16K` with `out = 128` tok (`agg tok/s`, p95 latency per turn).
     - **Scenario C (tool-call quality):** structured smoke (5 prompts with JSON/edit) + `scripts/quality_gate.py` (`kl_mean`, `kl_p99`).
- **Acceptance:** Script runs under `lockf` in `< 3 min` and produces reproducible JSON in `/tmp/bench_coding_agent_<label>.json`.
- **Risk:** Zero (telemetry + script only).

### S1 — GDN `norm + gate + out_proj` fusion (verify & batch)
- **Theory & rationale:** Today the GDN path issues separate dispatches for `RMSNorm(y) * SiLU(z)` and the `out_proj` projection. Fusing them into 1 kernel removes **1 dispatch + 1 memory roundtrip per GDN layer** (~30 layers in `Qwen4-35B-A3B`).
- **Ref:** `MTPLX/mtplx/kernels/gdn_out_fused.py:1-35`
- **Targets:**
  - `engine/crates/gpu/kernels/k_gdn.metal` (new kernel `k_gdn_norm_gate_out_proj` for `M=1..16`, or fusion of `norm+gate` with inline quantization/staging)
  - `engine/crates/gpu/src/verify/state.rs:527-545`
  - `engine/crates/gpu/src/batch_engine.rs:1522-1584`
- **Acceptance:** Numerical parity (`max_abs <= 1e-4`, `rel_l2 <= 1e-4` vs separate), `v5b_gdn_block` PASS, `bench_coding_agent.py` with no regression and a measured gain in decode at `16K–32K` (and/or `B=4`).
- **Rollback:** Keep the old path behind a flag/env in case of regression on the M3 Max.

### S2 — Q/K `RMSNorm + partial RoPE` fusion (verify & batch QSA)
- **Theory & rationale:** In the QSA layers, `q_norm`/`k_norm` and `partial RoPE` run as separate kernels in sequence over the same tensor. Fusing them reduces launch latency and intermediate reads/writes.
- **Ref:** `MTPLX/mtplx/kernels/qwen4_m4_rope.py:1-45`, `qwen4_verify_glue.py:13-24`
- **Targets:**
  - `engine/crates/gpu/kernels/k_attn.metal`
  - `engine/crates/gpu/src/verify/state.rs:559-573`
  - `engine/crates/gpu/src/batch_engine.rs:1587-1693`
- **Acceptance:** Parity `<= 1e-5` in `v7_qsa` / `idxj_verify_identity`, no regression in `bench_coding_agent.py`.

### S3 — Quantized KV Overhaul (asymmetric `u8` + end of dual-write + quality `<= 0.005`)
- **Theory & rationale:**
  1. Asymmetric `u8` `GROUP=16` (`scale` + `min` in `f16`) keeps **exactly `1.25 bytes/elem`** (same footprint as the current `i8` `GROUP=8`, `1.60×` vs `bf16`) while using the full `0..255` range and accommodating shifted activations (post-RoPE K outliers).
  2. In the dot product: `q · (q_u8 * scale + min) = scale * (q · q_u8) + min * sum(q)`, where `sum(q)` is precomputed **once per lane** outside the token loop (~zero cost in the inner loop).
  3. Remove unnecessary **dual-write** when in quantized mode and evaluate `raw int8/u8 dot` + `fp32`/group scale as in `MTPLX`.
- **Ref:** `MTPLX/mtplx/kernels/sdpa_gqa_packed_quant.py:1-24`, `docs/reference/nibbler-analysis.md:26,92`
- **Targets:**
  - `engine/crates/gpu/src/kv_quant.rs` (CPU oracle + roundtrip tests)
  - `engine/crates/gpu/kernels/k_attn.metal:1544-1986`
  - `engine/crates/gpu/kernels/paged_kv_i8.metal`
  - `engine/crates/gpu/src/blk_qsa.rs:136-154,524-617`
- **Acceptance:**
  - `quality_gate.py`: `kl_mean <= 0.005` (Nibbler target, below the current `0.0129`).
  - GPU parity + `5/5` needle-in-a-haystack up to `7.5K+`.
  - `bench_coding_agent.py` `32K→40K`: lower memory and decode equal to or better than `bf16` (or a clear gain at `64K`/multi-agent).
  - If it does not hit `kl_mean <= 0.005`, keep `bf16` as default and document the exact trade-off (e.g. `K` in `bf16` / `V` in `u8` or `i8`).

### S4 — Real `BatchEngine` Speculative Decoding
- **Theory & rationale:** Today `LLMH_BATCH_SPEC_PACKED=1` loses `-20%` at `B=4` and `-7%` at `B=8` because:
  1. At `B=8` with `max_depth=3`, `sum(1 + draft_len) <= 32 > MAX_BATCH_DECODE_ROWS (16)` → **it does not even enter packed mode** and falls into the serial loop (`1 + max_draft` passes + full snapshot of all 8 slots).
  2. At `B=4`, any rejection restores the full snapshot (GDN/PLE) and does a **serial replay** of `[last] ++ emitted[..len-1]`.
  3. There is no adaptive per-slot policy (slots with low acceptance waste verify rows).
- **Ref:** `omlx/patches/mlx_lm_mtp/batch_policy.py:13-150`, `omlx/patches/mlx_lm_mtp/cache_rollback.py:69-170`
- **Sub-slices:**
  - **S4a:** Adaptive per-slot policy (`park / no-spec` when the acceptance EMA < threshold; dynamic depth `0..3` guaranteeing `sum(1 + draft_len) <= MAX_BATCH_DECODE_ROWS`).
  - **S4b:** Undo log / incremental rollback for KV + only save GDN/PLE when `draft_len > 0` (avoids a full snapshot in slots without a draft).
  - **S4c:** Evaluate raising `MAX_BATCH_DECODE_ROWS` `16 → 24/32` (measuring VRAM/latency/occupancy on the M3 Max).
- **Targets:** `engine/crates/gpu/src/batch_engine.rs:49-50,351-420,1005-1255`, `engine/crates/gpu/src/batch_spec.rs`, `engine/crates/server/src/engine_thread.rs:1013-1021`
- **Acceptance:** `B=4` and `B=8` `spec+packed` **beat** `nospec` (`~146` / `~143 agg tok/s`) on the real code workload (`bench_coding_agent.py` Scenario B) with exact greedy parity (`batch_engine_smoke`).

### S5 — MoE Stage3 Fusion (verify)
- **Theory & rationale:** Fusing `down / route / shared-down / combine` in the verify MoE stack reduces roundtrips and dispatches per layer.
- **Ref:** `MTPLX/mtplx/kernels/qwen4_m4_defaults.py:20-35`, `qwen4_m4_stage3.py:88,117`
- **Targets:** `engine/crates/gpu/src/verify/state.rs:778-860`, `engine/crates/gpu/src/plan.rs:339-342`
- **Acceptance:** `v2b_moe_block` parity + measured gain (`>= 3%` decode) in `bench_coding_agent.py`; otherwise discard.

### S6 — PLE Prefill Lookahead / Prefetch (Conditional on Profiling)
- **Theory & rationale:** Only tackle it if the profile of the cold `8K` prefill (T1) or incremental `Δin=1K` shows a real host stall in the PLE gather.
- **Ref:** `MTPLX/mtplx/ple_prefill_lookahead.py:13-43`
- **Targets:** `engine/crates/gpu/src/prefill.rs:1355-1390`, `engine/crates/gpu/src/metal_engine.rs:1367-1488`
- **Acceptance:** The profile beforehand confirms a stall > `5%` of TTFT; after the patch, TTFT drops >= `3%` with no quality regression.

### S7 — Final Technical Documentation + Engine Comparison (M3 Max 48 GB)
- Create `docs/architecture/llm-homelab-engine-guide.md` consolidating:
  1. Complete engine architecture (`pack`, `metal_engine`, `QSA sparse`, `GDN`, `PLE`, `MoE`, `MTP/SamLookup`, `PREFIX_CACHE`, `paged_kv`, `BatchEngine`).
  2. **Theory, rationale and implementation** of each optimization applied (and also of the rejected/reverted ones, with data!).
  3. **Final comparison on the Apple M3 Max 48 GB**: initial baseline vs optimized `llm-homelab` vs `MTPLX` / `omlx` (and M3 Max hardware limitations vs M4/M5 tensor units).
  4. Recommended configuration guide per profile (`pi` single-agent, long context `64K+`, multi-agent `B=4/B=8`).

---

## 4. Execution Checklist

| Status | Slice | Description | Commit | Before → After (summary) |
|---|---|---|---|---|
| [x] | **S0a** | Emit `prompt_tokens_details.cached_tokens` in `serve` | `6f0b8ad` | `server --lib` 16/16 PASS; omitted when `0`, emitted when `> 0` |
| [x] | **S0b** | Create `scripts/bench_coding_agent.py` and run the **real baseline** | `eee3ba9` | `8K→17K`: T1 `9.97s/103.2`, warm `1.03–1.27s/91.6–108.0` (hit `91.9–94.4%`); `32K→44K`: T1 `42.93s/84.4`, warm `1.42–1.82s/80.3–86.5` (hit `97.7%`, swap `0.0MB`) |
| [x] | **S1** | GDN `norm + gate + out_proj` fusion (verify & batch) | *no-go* | **Rejected at design (`ctx_8a1080ccfa94`)**: `out_proj` is `q8/g64 [2048,4096]` (512 TGs); fusing forces `64×–512×` recompute or `32–128 KB` staging; an earlier M=1 attempt (`k_fused_gdn_out`) already regressed `+0.635 ms/tok` |
| [x] | **S2** | Q/K `RMSNorm + partial RoPE` fusion (verify & batch QSA) | *pending* | `v7_qsa` T0 **bit-exact** (`ulp=0`, 6/6); `32K→44K` warm: TTFT `1.42–1.82s → 1.23–1.44s`, decode `80.3–86.5 → 96.5–113.0 tok/s` |
| [x] | **R1** | Zero-copy `restore_prefix_snapshot` when the prefix is already resident on the GPU (`metal_engine.rs:1113-1178`) | *pending* | `gpu --lib` 146/146 PASS; `32K→44K`: T1 `41.18s/100.5`, warm `1.32–1.90s / 97.6–110.7 tok/s` (0 bytes copied host→GPU) |
| [x] | **R2** | Cache prefill weights + `LLMH_V12_DEBUG_LAYERS` outside the chunk loop (`metal_engine.rs:1586-1742`) | `e187814` | `32K→42K`: T1 `47.66s/103.6`; warm **T2 `1.11s/104.9`, T3 `1.12s/98.0`, T4 `1.23s/106.5`** (**`-22%` TTFT, `+23%` decode vs S0b!**) |
| [x] | **R3** | Fix O(n²) `int8` `sync_qsa_cache_lengths` (`metal_engine.rs:2756-2789`) | *pending* | `8K` `int8` decode: `86.5 → 92.4 tok/s` (peak `96.0`, **`+34.9%`** vs the initial `68.5`!) |
| [x] | **R4** | `decode_greedy` without copying `248K f32` logits on the AR/fallback path (`metal_engine.rs:2030,2247`) | `797160e` | `CopyLogits` in `forward_token_planned/legacy`; `gpu --lib` 154/154 PASS |
| [x] | **S3** | KV quant overhaul (asymmetric `u8` `GROUP=16`, `1.25 B/elem`) | `1245663`, `762b110` | `8K` **`68.5 → 94.5 tok/s` (`+38.0%`, peak `96.9`)**; `32K→42K` warm `91.8–97.9 tok/s`; `max_abs=0.00171` == Python `0.00172` |
| [x] | **S4a** | `BatchEngine`: adaptive per-slot policy + budget `<= MAX_BATCH_DECODE_ROWS` | `fe2c0d8` | `batch_engine_smoke` **5/5 PASS**; `B=8` warm `~134 → ~145.5` (**beats `nospec` `~143`!**); `B=4` warm `~116 → 136.8` (S4b still missing) |
| [x] | **S4b** | `BatchEngine`: reuse `SlotStateSnapshot` buffers (`63.09 MiB/slot`) | `3b71564` | `batch_engine_smoke` **5/5 PASS**; `B=4` `113.4/109.3`, `B=8` `134.9/139.0` (alloc was not the bottleneck — what remains is physical `memcpy` / GPU blit) |
| [x] | **S4-blit** | `BatchEngine`: snapshot/restore via `MTLBlitCommandEncoder::copyFromBuffer` (`StorageModePrivate`) | `d75293c` | `batch_engine_smoke` **5/5 PASS** (`174.9` vs `161.2`, `+8.5%`); HTTP `2.6K` Rust: **`B=4` `+14.6%`** (`59.0` vs `51.5`), **`B=8` `+10.8%`** (`74.0` vs `66.8`)! |
| [x] | **S5** | MoE stage3 fusion (verify) — validate ROI | *no-go* | **Rejected at design:** `MOE_GATE_UP_SWIGLU`/`MOE_DOWN` (`8,192` TGs)/`SHARED_GATE_UP` already run concurrently; fusing `down+combine` would require atomics or a grid collapse; `shared_down+combine` saves only `~0.2ms/step` (`<0.5%`) while duplicating 24 `qmv_wide` specializations |
| [x] | **S6** | Profile PLE prefill → lookahead/prefetch if stall > `5%` | *no-go* | **Measured (`LLMH_V12_PROFILE_LAYERS=1`, `9,022` tok cold, `9.586s`):** `layer 18 moe` `0.589s` vs `layer 10` `0.191s` → **`delta=0.398s` (`4.15%` < `5%` gate; `0%` in warm turns/decode)** |
| [x] | **S7** | Final documentation (`docs/architecture/llm-homelab-engine-guide.md`) + M3 Max comparison | *pending* | `llm-homelab-engine-guide.md` (225 lines) + `CONTRIBUTING.md` (102 lines); 18 hashes verified |
| [x] | **S8b–d** | GPU top-k verify (`CopyLogits::TopK(k)`, `blk_top::topk_rows`, `ThinkingTokenPolicy`) + A/B | `a7ae647`, `f20a291`, `3dacd00` | `accept_host_ms` **`746.9→0.69ms`**; `T=0.2`: **`84.14 tok/s (+13.5%, 19/20)`**, `T=0.6`: **`81.45 tok/s (+17.4%, 19/20)`** |
| [x] | **OPS-1** | Raise `LLMH_PREFIX_CACHE_MAX_MB` `2048 → 6144` (`Makefile:78`) | *pending* | Removes the eviction cliff at `73,727` tok (`1,998.4 MB`, TTFT `111.9s`) on the M3 Max 48 GB |
| [x] | **S8e-0** | Emit `spec_prof:` (`SpecStats` per request) in `serve` (`engine_thread.rs`) | *pending* | Local worker **`ctx_bbed2d334734` (`pi/llmh`) ~1 min**, 3 files `+35` lines, `server --lib` 16/16 PASS |
| [x] | **S8e-1** | Non-greedy draft with GPU `topk_rows` + sparse `draft_probs` (`Vec<(usize, f64)>`) + `shaped_distribution_from_topk` | `7381c8b` | Local worker **`ctx_6df2662affd2` (`pi/llmh`)**, 5 files `+451/-62`, `gpu --lib` **157/157**, `server --lib` **16/16** |
| [x] | **S8e-2** | Fuse `pending_mtp_history` + `draft_0` + `topk_rows` into 1 CB (`T>0`) | `10ac70d` | Local worker **`ctx_408f8ae17c8e` (`pi/llmh`, ~4.5m)**; `T=0.2`: **`97.96`**, `T=0.6`: **`99.97 tok/s`** (`accept_host_ms` `0.54–0.59ms`) |
| [x] | **S9** | GDN `recurrence → norm+gate` fusion (opt-in `LLMH_VERIFY_GDN_FUSE=1`) | `bfd1ac8`, `4e7cc47` | Local worker **`ctx_ef4d28491ca1` (`pi/llmh`)**; GPU parity **`max_abs==0.0` (`0.07s`)**; **`OUTPUT_BIT_IDENTICAL=True`**; A/B 3/3: **`+1.4%..+1.9%` (`121.2→123.1`, `114.2→116.2`, `113.1→114.7 tok/s`), `verify_ms -52..-92ms`** |
| [x] | **S10a** | Speed up `VisionEncoder::attn` with Accelerate `cblas_sgemm` (`vision.rs`) | `b6c742b` | Local worker **`ctx_fdf4eb7a4276` (`pi/llmh`, ~3.5m)**; `model --lib vision` **7/7**; `1280×800` encode **`51–65s → ~5.1s` (`~10×`!)** (lazy load `1.26s`) |
| [x] | **S10b** | Optimize `prefill_vision` via `prefill_batched_chunk` (`metal_engine.rs`) | `beedb65` | Local worker **`ctx_813864ae8acb` (`pi/llmh`, ~3.5m)**; **`vision_prefill_ms`: `21,025 → 1,350 ms` (`15.6×`!)**; E2E `1280×800` warm **`6.27s`** (cold **`7.59s`**) |
| [x] | **S3-q** | `quality_gate.py` teacher-forced `kl_mean` on `u8 group-16` (`LLMH_KV_DTYPE=int8`) | *measured* | `top1_exact=97.78%` (`441/451`), `nll_delta=+0.00067`, `kl_median=8.7e-5`, **`kl_mean=0.0135` (`>0.005`, FAIL)** → keep **`bf16` as default**, `u8` opt-in for capacity |

---

## 5. Execution Rules & Governance
- **Hardware:** GPU exclusively on **AC Power**, **1 GPU process at a time** under `lockf -k /tmp/llmh-pack.lock`, coordinating port `:8011` with the `OC` tab.
- **Safety:** No `git push`/deploy. **Do not touch** `docs/benchmarks/ratchet.json` nor `docs/tasks/TASK-003-artifacts/compare_V12.json`.
- **Promotion criterion:** Only what **beats the baseline in `bench_coding_agent.py`** with numerical parity/quality preserved becomes the default in the `Makefile` / code. Whatever regresses or stays neutral is documented and reverted or kept opt-in.
- **Orchestration:** Independent CPU/design slices may run in Orca workers; the GPU is always serial.
- **Out of scope for this track:** Removal of legacy paths (e.g. single server) and structural refactoring — they are left for the dedicated tab after S0–S7 are closed.
