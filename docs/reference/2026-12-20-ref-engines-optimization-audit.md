# Reference Inference Engine Audit — 2026-12-20

Focused audit of `llm-homelab` (Rust+Metal, Qwen4-35B-A3B, M3 Max 48 GB) against the
reference engines: **MTPLX / MTPLX-perf-qwen4**, **oMLX**, **Nibbler**, **Strata**.
Sources: `docs/reference/llmh-vs-mtplx-findings.md`, `nibbler-analysis.md`,
`strata-analysis.md`, `inference-engine-ideas.md`, `docs/benchmarks/2026-12-20-batch-engine.md`
and targeted inspection of the sibling repos (read-only).

Current starting state (baseline of this audit):
- Single-user decode: `SpecMetalEngine` MTP3 + SamLookup, **137–151 tok/s** (1k).
- Multi-agent: `BatchEngine` B=8 with `lowreg` MoE + streaming `wide_qmv` + vectorized
  `q8 dot(float4)` + AMX `simdgroup_matrix` `lm_head`: **180.9 agg tok/s** (B=8,
  `same_prompt`), 2.71× vs AR, step-1 top-1 4/4 exact.
- Remaining bottleneck: **GPU-bound prefill/TTFT** (8k: `prefill_ms ~7.38s`) and long-context
  capacity (32k: TTFT 34.8s, MTPLX OOM).
- A multi-slot LRU prefix cache already exists (`engine_thread.rs`: `LLMH_PREFIX_CACHE`,
  `_SLOTS`, `_MAX_MB`, exact hit + `extend_hit` proven), **default off**, with no
  block alignment and no disk.
- **Post-audit updates (2026-12-20)**:
  - **Paged KV hot tier (Phases 1–3)** implemented and validated on the GPU in `3f710f8` +
    `e4f3697` (`engine/crates/gpu/src/paged_kv.rs` + `kernels/paged_kv.metal`,
    `PAGE_TOKENS=64`, `refcount` + `fork_prefix` + `cow_if_shared`, dynamic cap
    `qsa_context_cap_for_model` via `max_position_embeddings` and `LLMH_KV_BUDGET_MB`,
    GPU parity `max_abs < 1e-4` PASS). What remains is the cold on-disk tier and the default
    wiring in `BlkQsa`/`BatchSlotPool`.
  - **Adaptive MTP (`LLMH_MTP_ADAPTIVE=1`)** already exists and is enabled in `serve`
    (besides the fixed `depth=2/3` of the benchmarks).
  - **QSA sparse indexer in `qwen4_moe`** reactivated in `395888a` (it used to be skipped
    by `is_hf_qwen35_moe`), with needle-in-a-haystack `5/5` up to `7,500` tok and the ceiling
    raised to `256K` (`074499c`).

Status legend: `have` / `partial` / `missing`. Effort: S (<1 day) / M (1–3 days) / L (>3 days).

---

## 1. MTPLX / MTPLX-perf-qwen4

Repo `MTPLX` (main branch) + `MTPLX-perf-qwen4` (branch `perf/qwen4-moe-cpp-metal`,
native Metal kernels + compiled lanes). Same Qwen4-35B-A3B model, measured side by side
in `llmh-vs-mtplx-findings.md`.

### 1.1 Prefill chunk adaptive by memory — `missing`
- **Technique/file:** `settle_wide_prefill_chunk` + `_wide_prefill_pressure_fraction`
  (admission at 0.97 of the Metal limit), `MTPLX/mtplx/generation.py`,
  `MTPLX/mtplx/server/prefill_safety.py`, test
  `tests/test_wide_prefill_chunk_after_reclaim.py`.
- **llmh state:** **fixed** chunk 2048 (`engine/crates/gpu/src/prefill.rs:231`
  `static CHUNK: OnceLock<usize>`, `LLMH_PREFILL_CHUNK`). Finding #1 of the findings doc,
  not yet ported ("Our chunk is fixed").
- **Expected impact:** eliminates OOM at 32k (MTPLX hit OOM where llmh ran), reduces
  TTFT variance under memory pressure; enables larger chunks when there is headroom.
- **Sketch:** in `prefill.rs`, replace `PrefillChunkStrategy::Fixed` with a
  `MemoryAdaptive` variant that queries the `MetalEngine` resident budget (arena +
  Metal context already exist in `metal_engine.rs::open_with_context`) and picks 2k/4k/8k by
  admission; `next_chunk_rows()` already consumes `prefill_cfg.chunk`. **S/M, low risk**
  (path already parameterized, only the policy changes).

### 1.2 Session bank / block-aligned prefix KV + restore of the longest prefix — `partial`
- **Technique/file:** `MTPLX/mtplx/session_bank.py`, `mtplx/cache_bank/cold_tier.py`,
  `mtplx/prefill_plan.py` (block-aligned KV, restore of the longest common prefix, cold tier).
- **llmh state:** a 1→N-slot prefix cache with a full snapshot (GDN conv/rec + QSA +
  PLE + history) exists and was proven (exact hit 0.92s→0.135s; multi-turn
  `extend_hit`). Missing: **block alignment** (sharing partial prefixes between
  diverging conversations), **default on** for agents, and batched `prefill_continue`
  (token-by-token today — noted in the findings doc 2026-12-18).
- **Expected impact:** TTFT ~0 in repeat/agent loops; `extend_hit` with a large delta
  pays token-by-token prefill today — a batched continue would cut delta prefill ~Nx.
- **Sketch:** `engine_thread.rs::PrefixCache` already has `find_longest_prefix_idx`;
  add `prefill_batched_with_hidden_from` on the `extend_hit` path
  (`metal_engine.rs` already exposes this method for the batched path) + flip the
  `LLMH_PREFIX_CACHE=exact` default for serve-agent. **M, medium risk** (requires G-ident on the
  batched path — we already know batched ≠ bit-identical to the token path, tasks 19/20;
  first resolve the numeric parity of the batched path).

### 1.3 MoE packed gate+up projections (dispatch reduction) — `have` (kernel) / `partial` (single-request)
- **Technique/file:** `MTPLX/mtplx/moe_packed_projections.py` — concatenates gate+up at
  load time, one matmul instead of two per MoE; the gain is **dispatch count**, not
  arithmetic ("several hundred kernel launches... far below the memory-bandwidth
  roofline").
- **llmh state:** the BatchEngine already fuses in a kernel (`KERNEL_MOE_GATE_UP_SWIGLU`,
  `batch_engine.rs`); the single-request `verify` path uses `k_batch_moe_gate_up_swiglu`
  too (tile n≤4). Equivalent reached via kernel fusion instead of weight
  packing. **Have** on the batched decode path.
- **Impact:** already captured; keep as a reference when the single-request path
  diverges.

### 1.4 Fixed-M compiled verify lane (capture/compile fixed shapes) — `missing`
- **Technique/file:** `MTPLX/mtplx/qwen4_fixed_verify.py` — a bank compiles one forward
  per length; lane default-on after an M3 Max A/B ("compiled replay beat the eager
  verifier at every measured context with zero probe failures");
  `MTPLX-perf-qwen4`: commit `bfd3be01` "qwen4 fixed-M verify as a native-engine
  replay site", `3c9c67de` "compiled Qwen4ExpMTP draft tail" (mx.compile of the
  post-QSA tail **only after a bitwise parity probe** against the eager one).
- **llmh state:** decode already has `plan.rs` (DAG of ~2,052 pre-resolved dispatches,
  replay without alloc) — the analogue of "compiled replay" exists for the trunk; what is missing is
  **compiling the verify/draft window per shape** (MTP depth 2 => fixed shapes) and the
  **"compile behind parity probe" pattern** of the perf branch.
- **Expected impact:** single-user decode latency (137–151 tok/s today; MTPLX decode
  61–70 tok/s — we already win, but the dispatch headroom is the same principle).
- **Sketch:** extend `verify/` with a bank per (depth, rows); mandatory parity probe
  (`parity_s*` tests infra already exists). **M, medium risk** (fixed shapes; eager fallback).

### 1.5 GDN fused conv+norm parameterized by geometry — `partial`
- **Technique/file:** `MTPLX-perf-qwen4` commit `3c9c67de`: GDN kernels with C/KEY/QK
  as template params, geometries (8192,2048) and (10240,2048), bitwise selfcheck per
  geometry (`mtplx/kernel_selfcheck.py`).
- **llmh state:** `blk_gdn.rs` + `k_gdn.rs` exist with `MAX_ROWS` extended to B=8
  (`batch_slots.metal` has `k_batch_gdn_conv1d`/`k_batch_gdn_recurrence`), but without
  geometry parameterization + a bitwise probe per geometry.
- **Impact:** portable as a **discipline** (selfcheck per geometry) more than as
  code; our target model has fixed shapes.
- **Sketch:** add a geometry probe in the `kernel_selfcheck` equivalent
  (per-shape parity `cargo test`). **S, low risk.**

### 1.6 Chat encode cache (SHA256 + LRU) — `missing` (low value for us)
- **Technique/file:** `MTPLX/mtplx/chat_encode_cache.py` (per-segment memo avoids
  retokenizing history).
- **llmh state:** tokenization in the server is cheap vs GPU prefill (HOST_PROF:
  `vf_encode 0.8ms/step`); negligible measurable gain. **Do not prioritize.**

### 1.7 Memory plan / OS admission — `partial`
- **Technique/file:** `MTPLX/mtplx/memory_plan.py`, `os_memory.py`,
  `system_memory.py`, `thermal.py` (admission by pressure, thermal sidecar).
- **llmh state:** `arena.rs` (bump allocator, no per-step alloc) + prefix cache byte budget
  (`LLMH_PREFIX_CACHE_MAX_MB`) + a mention of a byte budget in `engine_thread.rs`.
  Missing: an admission policy based on macOS memory pressure (48 GB unified memory,
  safety ceiling of 22–26 GB per session — see AGENTS.md).
- **Impact:** multi-agent stability + 32k; avoids silent OOM.
- **Sketch:** check `os_proc_listraced`/pressure sources at request admission in
  `engine_thread.rs`; reduce slots/chunk before refusing. **S/M, low risk.**

---

## 2. oMLX

Repo `~/Projetos/omlx` (MLX-based fork, Apple Silicon, multi-model server).

### 2.1 Paged KV cache in 2 tiers: GPU hot (CoW + prefix sharing) + SSD cold — `missing`
- **Technique/file:** `omlx/cache/paged_cache.py` + `omlx/cache/paged_ssd_cache.py`
  (blocks in safetensors, dir per hash, LRU, startup scan; "restored from disk instead
  of recomputed... even after a server restart" — README L188–191). vLLM inspiration.
- **llmh state:** **hot tier (Phases 1–3) ready and validated on the GPU** (`3f710f8` +
  `e4f3697`: `paged_kv.rs` + `paged_kv.metal`, `PAGE_TOKENS=64`, `refcount`,
  `fork_prefix`, `cow_if_shared`, `qsa_context_cap_for_model`). Missing: default wiring
  in `BlkQsa`/`BatchSlotPool` and the **cold on-disk tier** (the current prefix cache is
  RAM-only).
- **Expected impact:** (a) TTFT ~0 after a serve restart for agents (always cold
  prefill today); (b) RAM: today the prefix cache snapshot copies the whole KV per slot
  (`PrefixCacheSlot.logits` + snapshot); shared pages would eliminate copies
  between conversations that share a system prompt; (c) 32k+ context with a larger pool.
- **Sketch:** biggest piece on the list. Phases: (1) 256-token block + page table per
  conversation in `metal_engine.rs` KV; (2) refcount + CoW of a partial page; (3) optional disk
  tier. **L, medium-high risk** (correctness requires G-ident per page; start
  only at context >N).

### 2.2 TurboQuant KV quantization — `missing`
- **Technique/file:** `omlx/turboquant_kv.py` (`mlx_vlm.turboquant` wrapper +
  `BatchTurboQuantKVCache` for the continuous batching scheduler).
- **llmh state:** zero KV quant (`rg -i "kv.?quant"` empty in the engine).
- **Expected impact:** RAM/capacity: bf16 KV for Qwen4 ≈ 21.7 KB/token (analogous Nibbler
  numbers) → int8 cuts ~2×; 32k ctx and more prefix cache slots fit in the
  2 GB budget. Decode reads less KV → a small bandwidth gain at long ctx.
- **Sketch:** behind the quality gate (§4.1): quantize KV to int8 with a
  power-of-two scale per 32 (Nibbler gate D2 evidence: passes); kernel in
  `k_batch_kv_append`/sdpa already isolated in `batch_slots.metal`. **M, quality
  risk** — only with gate PASS.

### 2.3 SpecPrefill: draft admission/scoring in prefill — `missing`
- **Technique/file:** `omlx/specprefill/{policy,planning,draft,target}.py` — decides
  which prompt tokens to score/draft with a threshold + `keep_pct`, excluding the
  cached system prefix.
- **llmh state:** prefill is always-full; there is no policy for "how much of the prompt
  really needs a score". Low priority vs 2.1/2.2.
- **Impact:** marginal TTFT on long prompts with a cached prefix. **M, low risk.**

### 2.4 DFlash block-diffusion speculative decoding — `partial` (direction covered by MTP)
- **Technique/file:** `omlx/speculative/dflash/{drafter,kernels,selection,depth}.py`
  (credit to dflash-mlx); the README cites fused DSA prefill ~30× (845 vs ~29 tok/s M3
  Ultra) as proof of fused kernels.
- **llmh state:** MTP depth 2 + SamLookup on single-request; **batched spec decode is
  item #1 of "Remaining Work"** in the 2026-12-20 benchmark ("200–300+ agg tok/s").
- **Impact:** it is the highest decode ceiling of our own roadmap (§5 priority #2).
- **Sketch:** see §5.2. **L, medium risk.**

### 2.5 Custom quant kernels (trellis/oQh, lowbit, nax skinny qmm) — `missing` (exploratory)
- **Technique/file:** `omlx/custom_kernels/{trellis,lowbit,quant_matmul,nax_*}`,
  `docs/oQ_Quantization.md`, `affine4.md`, `affine8.md`.
- **llmh state:** our own packed q4/q8 (`pack.rs`, `hf2pack`); no trellis/trellis-like.
- **Impact:** only if we decide to change the weight format; today the MTPLX-Bare-Speed pack
  already gives us 21.6 GB with approved quality. **Do not prioritize** (L, high risk).

---

## 3. Nibbler

Consolidated analysis in `docs/reference/nibbler-analysis.md` (C++/CUDA repo, one model,
one machine; we port the **method**, not the code).

### 3.1 Byte budget per token as design metric no. 1 — `missing`
- **Technique:** `T_round(W) = (B_dense + B_experts + B_draft + B_state)/280GB/s +
  t_fixed`; GiB/token table per component; every optimization declares "bytes removed".
- **llmh state:** none (`rg bytes_per_token` only in docs). There is a conceptual
  `roofline_profile` in MTPLX (`mtplx/roofline_profile.py`) but nothing of ours.
- **Impact:** not a direct speedup; it is the criterion that makes each proposal below
  auditable. **S, zero risk.**

### 3.2 KL/top1/NLL quality gate + forced routing + bootstrap — `partial`
- **Technique:** Nibbler's `tests/gate`: corpus of 35 docs/34.8k positions, top-256
  logprobs, forced routing isolates arithmetic error from routing chaos, thresholds
  (mean KL ≤0.005, p99 ≤0.05, top1 decided ≥99.9%), `compare.py` PASS/FAIL.
- **llmh state:** we have **bitwise/numeric parity per stage** (an extensive suite
  `engine/crates/gpu/tests/parity_s*.rs`, `bf16emu_*`) and `bench/gate/run_gate.py`
  (LiveBench-style, Newcombe interval) — but there is **no** KL/NLL gate with bootstrap over
  a token corpus for lossy changes (KV quant, new formats).
- **Impact:** unblocks §2.2 (KV quant) and future lossy kernels safely.
- **Sketch:** new runner in `bench/gate/`: our own corpus (chat/code/agent/copy),
  score mode on the current engine as the stage-1 reference, KL/top1/NLL metrics +
  per-doc bootstrap. **M, low risk** (test infra).

### 3.3 Reproducible A/B B/A harness — `partial`
- **Technique:** alternates A B B A in the same session, fixed seed, warmup, p50/p95, logs
  noise (~10% drift between sessions).
- **llmh state:** `bench/decode_bench/run_decode.py` + `bench/analyze_ab.py`
  (cluster-bootstrap per task) exist; missing the alternating protocol with the GPU lock
  (`lockf /tmp/llmh-pack.lock` is already a project rule) and a variance report.
- **Sketch:** a `bench/ab/run_ab.sh` wrapper around run_decode + analyze_ab.
  **S, low risk.**

### 3.4 Paged KV + refcount + partial-page CoW — `missing`
- Identical to the conclusion of §2.1 (oMLX/Nibbler/vLLM/mistral.rs convergence). Extra
  source of evidence: a prefix fork costs ≤5.6 MB / ~40 µs of copying.
- **L, medium-high risk.** See §5.

### 3.5 Prompt-lookup drafting (CPU) — `partial`
- **Technique:** suffix matcher over the prompt+output itself, calibration per match
  class, cost policy; great for edit/rewrite/copy.
- **llmh state:** `SamLookup` in the spec engine covers part of it (lookup per sample); there is no
  dedicated suffix matcher with E/T calibration.
- **Impact:** decode on code-editing tasks (our real tasks). **M,
  low risk** (pure CPU, fallback = no draft).

### 3.6 Layer-by-layer chunked prefill with interleaved decode — `partial`
- **Technique:** 4-layer sub-graphs; between sub-graphs the host runs 1 decode round;
  the writer waits ≤1 sub-graph (~60 ms), not the whole chunk.
- **llmh state:** chunked+pipelined prefill exists (`LLMH_IDXP_PREFILL_PIPE`,
  `PrefillPathStrategy::Batched`); **interleaving with decode is missing** — relevant when
  `BatchEngine` has active slots and a new agent joins (item #3 of the benchmark's "Remaining Work":
  "Overlap / reduce prefill cost when admitting new agents").
- **Impact:** p95 in multi-agent (today n=4 cold: prefill 4×0.7s dominates wall).
- **M/L, medium risk.**

### 3.7 Batch planner by measured E/T cost — `missing`
- **Technique:** measures T(rows,slots,ctx) on the device, picks window/drafts by marginal
  gain; prunes drafts with many slots.
- **llmh state:** fixed B 1..8; no planner. We already know about the expert collision cliff
  at B=5..8 (2× tiling rereads weights) — a planner that **prunes B when the union of
  experts grows** is the direct remedy for the logged "B=4 > B=8 on colliding prompts".
- **M, low risk** (policy above the kernel).

### 3.8 2-stage head screen (int16 2-plane, exact top-K) — `missing`
- **Technique:** pass 1 reads the high plane + a proven screen; pass 2 re-evaluates only candidates
  whose upper bound reaches top-K.
- **llmh state:** `lm_head` already optimized (AMX `simdgroup_matrix` + `dot(float4)`);
  the head is no longer the measured bottleneck (lm_head SGM gave only -0.6/-0.87 ms). **Do not
  prioritize** until a profile shows the head at the top.

---

## 4. Strata

Analysis in `docs/reference/strata-analysis.md` (C++/CUDA; tiers + expert cache +
cost-based spec controller).

### 4.1 Expert residency manager (3 tiers + persistent profile) — `missing` (low priority on the current host)
- **Technique:** `{GpuResident, RamResident, FileBacked}` per expert, static ranking +
  decayed counters, `--resident-budget-gib`, profile saved per workload.
- **llmh state:** weights 100% resident (21.6 GB of the pack); on an M3 Max 48 GB with a
  22–26 GB ceiling that fits. Real value would be on a 16 GB Mac (target cited in the Strata
  Compact 11.49 GB packs). **L, high effort; only if there is a 16 GB target.**

### 4.2 KV streaming/quant by context range — `missing`
- **Technique:** `--kv int8` default; `--kv-streaming auto` from 64K (KV in RAM,
  hot window in VRAM); `--kv-grow` returns VRAM to the expert cache.
- **llmh state:** KV always resident, bf16. Converges with §2.2/§3.4.
- **M, quality risk** (gate first).

### 4.3 Real prefix reuse + on-disk session cache — `partial`
- **Technique:** "keeps the conversation and reads only what is new"; save/restore
  `POST /slots/0?action=save|restore`; opt-in conversation cache on disk.
- **llmh state:** `extend_hit` proves delta-prefill in RAM; disk persistence is missing
  (same conclusion as the §2.1 cold tier). **M (disk), medium risk.**

### 4.4 Working-set-oriented prefill chunk planner — `missing`
- **Technique:** chunk/ring = the maximum that keeps the pipeline full without thrashing; planner by
  RAM/IO.
- **llmh state:** fixed 2048; converges with §1.1 (our version: a planner by
  Metal memory pressure, not by PCIe). **S/M, low risk.**

### 4.5 Cost-based spec controller with EMA (MTP vs lookup vs none) — `partial`
- **Technique:** `engine/src/spec/controller.cpp`: `step_ms = dense + cpu_miss + sync +
  draft`; compares `E/step_ms` vs min_gain; EMA per position (`mtp_p_`) and match
  bucket (`lookup_q_`); drafts verified as MTP => quality preserved.
- **llmh state:** `LLMH_MTP_ADAPTIVE=1` already exists in `serve` (adaptive depth);
  SamLookup exists; missing the explicit `E/step_ms` controller with EMA per position
  (`mtp_p_`) and match bucket (`lookup_q_`) to turn off drafting when acceptance drops.
- **Impact:** robust decode on diverging tasks (draft always on today). **M,
  low risk** (does acceptance telemetry already exist in the spec engine?).

### 4.6 issue/collect for sidecar IO — `n/a` today
- **Technique:** `ple_reader.cpp`: direct 4KB reads, page dedup, set-associative row
  cache; hides SSD latency under embedding/layer0.
- **llmh state:** PLE runs as a CPU sidecar gather in `plan.rs` (RAM); there is no 28.8 GB SSD
  table in our pack. Pattern only if we adopt a PLE/Engram artifact.

### 4.7 Tier/hit-rate telemetry — `partial`
- **Technique:** expert hit rate, bytes read from RAM/file, drafts offered/accepted.
- **llmh state:** `host_prof.rs` (SRV_EMIT) covers latency per phase; missing exported prefix cache
  hit rate and draft acceptance. **S, low risk.**

---

## 5. Top-5 Priority Queue (ROI × lowest risk)

| # | Item | Origin | Status | Effort | Risk | Expected gain |
|---|---|---|---|---|---|---|
| 1 | **Finish the prefix cache for agents**: default-on in serve-agent + **batched** `prefill_continue` in `extend_hit` + resolve the numeric parity of the batched path (tasks 19/20 → 20/20) | MTPLX session_bank + our own findings doc | partial | M | medium | TTFT of the 2nd+ request ~0.9s→~0.15s (proven); multi-turn delta prefill Nx smaller |
| 2 | **Batched speculative decode on top of `BatchEngine`** (MTP depth 1–2 + SamLookup per slot, verification in 1 pass) — already item #1 of "Remaining Work" in the 2026-12-20 bench | Nibbler A13/A14 + Strata controller + oMLX dflash | missing | L | medium | 180.9 → **200–300+ agg tok/s** at B=4..8 (target of the benchmark doc itself) |
| 3 | **Prefill chunk adaptive by memory pressure** (replace the fixed `OnceLock` with 0.97-style admission) + telemetry of the chosen chunk | MTPLX `settle_wide_prefill_chunk` + Strata planner | missing | S/M | low | 32k without OOM, 8k/32k TTFT with less variance; enables a larger chunk under headroom |
| 4 | **Quality gate (KL/top1/NLL + bootstrap) + A/B B/A harness + byte budget per token** — infra that unblocks everything lossy and makes each optimization auditable | Nibbler §3 (gate, A/B, byte model) | partial/missing | M | low | safety for #5 and future kernels; eliminates rework from non-reproducible A/B |
| 5 | **KV int8 behind the gate** (power-of-two/32 scale, Nibbler gate D2 evidence) for 32k+ capacity and more prefix cache slots within the budget | oMLX TurboQuant + Strata `--kv int8` + Nibbler KV8 | missing | M | medium (mitigated by #4) | ~2× KV capacity; 32k comfortable; +prefix cache slots in the 2 GB; a small bandwidth win in long decode |

**Non-goals of this queue** (and why): expert residency/3 tiers (§4.1 — only makes
sense for a 16 GB target; our host has 48 GB with the model resident), 2-plane head screen
(§3.8 — the head stopped being a bottleneck after AMX SGM), trellis/new quant format (§2.5 —
current pack approved), chat encode cache (§1.6 — 0.8 ms/step, irrelevant), PLE SSD
sidecar (§4.6 — no artifact in the pack).

**Execution rule** (from the repo itself): 1 hypothesis at a time, A/B toggle, G-ident
(`idxj_verify_identity`), bench 1k/8k/32k with `run_decode.py` warmup, tasks temp=0
before/after, GPU under `lockf -k /tmp/llmh-pack.lock`, no push/deploy.
