# llmh vs MTPLX — findings and improvements (long-horizon)

Goal: llmh better than MTPLX in every respect. Update every cycle.

## Benchmarks (same model Qwen4-35B-A3B-MTPLX-Bare-Speed, run_decode.py)

| config | llmh decode tok/s | llmh TTFT | MTPLX decode tok/s | MTPLX TTFT |
|---|---:|---:|---:|---:|
| 1k, no warmup (1 run) | 95.41 | 7.39s | 70.77 | 0.995s |
| 1k, warmup+3 runs (median) | 110.65 | 0.97s | 61.85 | 0.92s |
| 8k, warmup+2 runs (median) | 97.38 | 7.55s | 66.97 | 7.24s |
| 8k, chunk=2048 | 94.23 | 8.46s | - | - |

Real tasks (20, temp 0.2): llmh 20/20 pass, 41.06 tok/s.

Reading: llmh steady-state decode already > MTPLX (1k). Warm TTFT ~equal (1k). Cold TTFT and 8k TTFT worse. Needs 8k/32k confirmed side by side.

| 32k, warmup+2 runs (median) | 88.29 | 34.81s | OOM (host memory) | OOM |

## Measured bottleneck (HOST_PROF, 8k)
- `vf_commit_wait` ~36ms/step, `vf_gpu` ~36ms/step, `vf_encode` 0.8ms/step. The host is not the bottleneck; the GPU is.

## MTPLX subagent findings (code ~/Projetos/MTPLX)
1. Prefill chunk adaptive by memory (2k/4k/8k), chosen by admission (`settle_wide_prefill_chunk`, `_wide_prefill_pressure_fraction` 0.97 of the Metal limit). Our chunk is fixed.
2. Block-aligned prefix/session KV cache + restore of the longest common prefix (session_bank). Reduces TTFT for repeated agent/chat.
3. Chat encode cache + per-segment memo (SHA256, LRU) avoids retokenizing history.
4. Dense/contiguous KV on the hot path up to a safe ceiling; paged only above it (performance cliff).
5. MTP/speculative decode as a first-class path (generate_mtp*, batched decode). Ours has MTP but compare effectiveness.
6. MoE A3B specialized/fused route + packed weights + numeric self-checks.
7. Verify compiled/fixed for fixed shapes; block verification on the host (NumPy) with no extra GPU cost.
8. Draft head avoids the full-vocab 248k scatter (operates on 65k and maps ids).
9. Cooperative scheduler: separates prefill/decode/postcommit, coalesces decode, admission by memory.
10. Warmup of compiled paths/caches at startup; TTFT metrics per phase.

## GitHub engines subagent findings
- Prefix caching by blocks/hash (mistral.rs/vllm-metal/oMLX). 
- Persistent on-disk prompt cache (oMLX SSD tier; MLX-LM cache_prompt).
- Paged KV + memory budget (mistral.rs --gpu-memory-utilization).
- Chunked prefill (`--prefill-step-size`) for peak/TTFT.
- Spec decode (built-in MTP, draft model, n-gram) — bigger gain at low concurrency.
- Kernel fusion for paged/varlen attention (vllm-metal), dequant+matmul/MoE combine.
- KV quant/compression (FP8, Affine4) for capacity.

## Fixes already made in llmh (this session)
- Serve default QSA indexer on (32k) instead of 2048.
- Dynamic clamp of max_tokens by (context_limit - prompt_tokens); default without the artificial 256 ceiling (it broke xhigh reasoning/agent loop).
- min 4096 for tool calls.
- Serve --model/profile (ARQ9a) to accept non-MTPLX packs.
- hf2pack skeleton + merge/rename + classifier + q4 quant (WIP).

## Next improvements (priority)
1. Confirm a fair 8k/32k benchmark vs MTPLX (warmup).
2. Instrument TTFT per phase (encode, prefill, 1st decode token) in llmh.
3. Prefill chunk adaptive by memory (MTPLX-style).
4. Prefix KV cache (biggest gain for agents).
5. Optimize GPU prefill (hot kernel / MoE fusion) — profile-guided.
6. Evaluate MTP acceptance/real gain in llmh.

## Execution plan (autonomous)

### P0 done (partial)
- [x] Startup warmup (PSO/page-in) — done, cold request TTFT 1.38s. Pending: avoid rebuild after warmup (reset state).

### P0 next
- [ ] Prefix KV cache LCP 1 slot (engine_thread + snapshot/restore in metal_engine). Gain: TTFT ~0 on a repeated prefix.
- [ ] Instrument TTFT per phase (encode, prefill, 1st decode) with HOST_PROF/trace.

### P1
- [ ] Prefill chunk adaptive by memory/prompt_len (replace the static OnceLock).
- [ ] Full CPU/GPU overlap in simple prefill (generalize IDXp) + reuse arena/workspace.

### P2
- [ ] Prime/pin prefill lane kernels (bf16/gather/scan) at warmup + lane telemetry.

### Rule
- Measure before/after (run_decode.py 1k/8k, 3 runs warmup). Do not regress decode. GPU under lock. Log in learnings.

### Next (after TTFT)
- [ ] Check end-to-end context compaction/management (server + pi/agent): no "ran out of context" error; study MTPLX/llama.cpp/mlx-lm.
- [ ] Use llmh as the executor of the project's specs (operational goal).

## Engines subagent findings (GitHub code)
- llama.cpp server-context.cpp: prompt_save/load, update_prompt_cache, get_reuse (SWA-aware), KV checkpoints RAM+disk. Prefix reuse reduces prefilled tokens.
- mlx-lm generate.py: prefill_step_size (chunked), mx.eval per chunk, cache_prompt. Controlled overlap/materialization.
- vLLM kv_cache_manager.py + scheduler.py: block-level prefix cache, chunked prefill, batching.
- llama.cpp ggml-metal-ops.cpp: flash_attn_ext batched path for prefill (ne1>1) reduces dispatch.
- Conclusion for our gap: the bench uses a nonce (no prefix hit), so the gain comes from prefill kernel/overlap/dispatch, not from cache. Cache helps real agents.

## 2026-12-18 — PrefillConfig injected into the engine (no from_env on the hot path) + Strategy per stage

### Code
- `engine/crates/gpu/src/prefill.rs`
  - `PrefillConfig` now includes `moe: MoeLaneStrategy` (besides chunk/pipe/gdn_scan).
  - `MoeLaneStrategy::{Bf16,F32}` with explicit toggle `LLMH_PREFILL_MOE_LANE=bf16|f32` (compat `LLMH_IDXR_MOE_BF16`).
  - `idxr::apply_config(&PrefillConfig)` applies the GDN/MOE flags once (no env on the hot path).
  - `idxr::refresh_flags()` becomes a no-op when the config was already applied (keeps env compat when not injected).
  - `GdnScanStrategy::as_str()` for observability.
- `engine/crates/gpu/src/metal_engine.rs`
  - field `prefill_cfg: PrefillConfig` in `MetalEngine`, initialized in `open_with_context()`; `apply_config()` called at open.
  - `next_chunk_rows()` uses `self.prefill_cfg.chunk` (removes `from_env()` from the hot path).
  - pipeline decision uses `self.prefill_cfg` (removes per-request `from_env()`).
  - A/B setters: `set_prefill_pipeline()` syncs the config; new `set_prefill_config()`/`prefill_config()`.

### Proofs (no numeric change)
- `cargo check -p gpu --release` OK.
- `cargo test -p gpu --release --lib -- prefill::strategy_tests` OK (2 passed).
- G-ident (GPU, lockf, AC, `--test-threads=1`): `idxj_verify_identity` PASS.
  - `IDXj ident prompt=decode_1k total=f33bb1fa13d4e76b` (24 iters, post_decode hash=93b827a9b4209199).

### Bench before/after (same host/model, 8k, warmup+2 runs, `run_decode.py --ctx 8k --runs 2 --warmup 1 --max-tokens 64`)
- Before (logged baseline): decode median 97.38 tok/s, TTFT median 7.55s.
- After (this refactor, default config bf16/pipe on/gdn l16/chunk 2048): decode median 96.14 tok/s, TTFT median 7.63s (runs: TTFT 7.63/7.62s, decode 90.67/101.60 tok/s). Within noise; no regression.

### A/B toggle (real selection per stage)
- A (default): `PrefillConfig` default = chunk=Fixed(2048 env/default), pipe=On, gdn_scan=l16, moe=bf16.
- B (MOE lane f32): `LLMH_PREFILL_MOE_LANE=f32` (server restarted) -> 8k warmup+1 run: TTFT 7.51s, decode 101.85 tok/s (1 run, noisy; the historical bf16 vs f32 A/B already favored bf16: "IDXR_MOE_BF16=0 (8k): TTFT 7.95s, decode 92.06"). New toggle confirmed working.
- Available toggles: `LLMH_PREFILL_MOE_LANE=bf16|f32`, `LLMH_IDXP_PREFILL_PIPE=0/1`, `LLMH_IDXR_GDN_SCAN=0|l4|l8|l16`, `LLMH_PREFILL_CHUNK`.

### Operational note
- When restarting serve for a bench, use `LLMH_BACKEND=metal` (the default is `cpu`); a restart without it fell into the CPU warmup (Qwen4Model emu) and saturated the CPU. Server restored to metal/default after the A/B.

## 2026-12-18 — Prefill path A/B (token vs batched) + idxn config without env on the hot path

### Code
- `engine/crates/gpu/src/prefill.rs`: `PrefillPathStrategy::{TokenByToken,Batched}` (`LLMH_PREFILL_PATH=token|batched`, default token to preserve parity). `PrefillConfig.path` added. `idxn::apply_config()` + `refresh_flags()` no-op when configured.
- `engine/crates/gpu/src/metal_engine.rs`: `prefill_impl()` routes to `prefill_batched_with_hidden_from(ids, usize::MAX)` when `path=batched` (reuses the batched/pipelined pipeline). `idxn::apply_config()` called at open.

### Proofs
- `cargo check -p gpu --release` OK. `prefill::strategy_tests` 2 passed.
- G-ident (default token path) PASS: `total=f33bb1fa13d4e76b`.

### A/B bench (metal server, QSA 32k, same model)
- 8k token (post-refactor, baseline of this round): median 96.14 tok/s / TTFT 7.63s.
- 8k batched (`LLMH_PREFILL_PATH=batched`, warmup+2): median 99.22 tok/s / TTFT 7.48s (small TTFT improvement ~0.15s; still > MTPLX 7.24s).
- 1k batched (warmup+3): median 103.10 tok/s / TTFT 0.94s (ok vs MTPLX 61.85/0.92; decode below the 110.65 baseline, noise).
- 32k batched (warmup+1, 1 noisy run): 83.34 tok/s / TTFT 42.25s (worse than the 88.29/34.81s baseline; needs re-measurement).
- Real tasks temp=0 (1 sample, 20): 19/20 pass, 73.45 tok/s, avg_out 379, failed `lru_cache` (regression vs baseline 20/20 89.52 tok/s). Points to a numeric difference in the batched path.

### Reading
- Batched prefill improves 8k TTFT modestly (~0.15s) but is **not bit-identical** to the token path (tasks 19/20) and 32k 1-run got worse. Default kept at `token`. Batched stays as an A/B toggle for investigation.
- Goal not yet reached: 8k TTFT 7.48s (best A/B) > MTPLX 7.24s; 32k/tasks not confirmed as superior in every scenario.

## 2026-12-18 — Prefix cache 1-slot (architecture + code, A/B) — wiring pending

### Code (compiles)
- `engine/crates/model/src/engine_api.rs`: trait `LmEngine` gained `take_prefix_snapshot()/restore_prefix_snapshot()/prefill_continue()` (compat defaults).
- `engine/crates/gpu/src/metal_engine.rs`: `PrefixSnapshot` (GDN conv/rec + QSA lens + PLE conv/history + history); `prefix_snapshot()/restore_prefix_snapshot()`; trait impl (snapshot/restore/continue).
- `engine/crates/gpu/src/spec/engine.rs` + `spec/engine/step.rs`: snapshot/restore/continue delegation to the trunk in SpecMetalEngine; `spec_*` methods on the SpecLmEngine trait.
- `engine/crates/server/src/engine_thread.rs`: `PrefixCachePolicy` (`LLMH_PREFIX_CACHE=off|exact`, default off), 1-entry slot (prompt_ids+logits+snapshot), `prefill_with_cache()` + integration into generate/generate_spec (exact hit / extension).

### Quick test (metal server, `LLMH_PREFIX_CACHE=exact`, same prompt 3x)
- dt=0.94/0.56/0.59s but the log only showed `prefill_ms` (841->442->459ms), with no `prefix_cache=store/hit` and `has_slot=false` on the 2nd/3rd. The observed drop is consistent with warmup, **it does not prove a cache hit**.
- Diagnosis: the snapshot was not stored on the real path (take_prefix_snapshot returned None on the observed path). Needs debugging of the dispatch/wiring (likely: the default trait method being called on the spec/dyn path) — not concluded.

### Next step
- Debug why `take_prefix_snapshot()` returns None on the real engine (add a unit/integration test on the gpu/spec path, or use the snapshot via a concrete method in engine_thread). Then prove: log `prefix_cache=exact_hit` + TTFT ~0 on the 2nd identical request + G-ident.

## 2026-12-18 — Prefix cache 1-slot (A/B) — WORKING (exact hit)

### Wiring fix
- Cause of "snapshot not stored": the real engine on the spec path is `ThinkingSpecCore` (wrapper) containing `SpecMetalEngine`; generate_spec used a downcast to `SpecMetalEngine` and failed silently. LmEngine trait overrides were not observable on the path either.
- Fix: `ThinkingSpecCore` delegates `spec_take_prefix_snapshot/spec_restore/spec_prefill_continue` to the inner; `generate_spec` uses the trait's `spec_*` methods (works for both wrapper and engine). `as_any/as_any_mut` added to `SpecLmEngine` (for future debug/downcast).

### Proof (metal server, `LLMH_PREFIX_CACHE=exact`, same prompt, 3 requests)
- req0: `prefill_ms=753.92 prompt_tokens=31` + `prefix_cache=store prefix_tokens=31` (dt ~0.92s)
- req1: `prefix_cache=exact_hit prefix_tokens=31` (no prefill) dt ~0.135s
- req2: `prefix_cache=exact_hit prefix_tokens=31` dt ~0.150s
- Log: `engine_slot=spec`, `has_slot=false` -> store -> `has_slot=true` -> exact_hit.

### Notes
- Default stays `LLMH_PREFIX_CACHE=off` (compat). Extension (growing prefix) supported in the code (`extend_hit` path), but not measured here.
- Snapshot debug prints still present (noise); clean up later.
- Next: measure real extension (multi-turn chat) + G-ident/bench with no regression.

## 2026-12-18 — Prefix cache extend_hit (multi-turn) — proven

### Proof (metal server, `LLMH_PREFIX_CACHE=exact`, growing conversation)
- req1 (pt=27): miss `prefill_ms=704.20 prompt_tokens=27` + `prefix_cache=store prefix_tokens=27`
- req2 (pt=77, prefix=req1): `prefix_cache=extend_hit prefix_tokens=27 delta_tokens=50 prefill_ms=712.18` + store 77
- req3 (pt=126, prefix=req2): `prefix_cache=extend_hit prefix_tokens=77 delta_tokens=49 prefill_ms=669.30` + store 126

### Reading
- Extend_hit works (does not redo the prefix). The current `prefill_continue` is token-by-token (correct, but a large delta may be slow) — future optimization: batched prefill_continue.
- Exact hit (identical prompt) proven earlier: 0.92s -> 0.135s. Default off.
