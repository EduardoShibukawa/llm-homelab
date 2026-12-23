# Strata (Niko1221/Strata) — analysis for llm-homelab (Rust+Metal)

Analysis date: 2026-12-19
Repo: https://github.com/Niko1221/Strata (C++/CUDA/HIP/SYCL/partial Metal engine; the focus here is on the engine design)

## TL;DR (what matters most for Qwen 35B MoE on limited hardware)

Strata treats a large MoE as a *working set* problem: it keeps in VRAM only what is hot (attention/KV/residents + adaptive expert cache), leaves **all experts in RAM** (or mapped on SSD) and computes expert misses on the CPU in parallel with the GPU. For long context/large prompts, it reduces VRAM pressure with **KV streaming/quantization/on-demand growth** and does prefill in **large chunks with an expert ring streamed over PCIe**. For decode, it combines **MTP (the model's internal draft) + prompt-lookup/suffix drafting**, chosen by a **cost model with an acceptance EMA**. Their "ngram" is not textual speculative decoding: it is a **28.8 GB PLE table on SSD** read by direct IO (4KB) with an `issue/collect` API to overlap the read with embedding/layer0.

## Sources (concrete)

- README (models, requirements, overview): https://github.com/Niko1221/Strata/blob/main/README.md
- HOW_IT_WORKS (tier architecture, draft/check): https://github.com/Niko1221/Strata/blob/main/docs/HOW_IT_WORKS.md
- DETAILS (technical reference: memory modes, KV, prefill, decode, perf knobs): https://github.com/Niko1221/Strata/blob/main/docs/DETAILS.md
- MODELS (what fits in memory, picks by RAM/VRAM): https://github.com/Niko1221/Strata/blob/main/docs/MODELS.md
- QWEN36 (Qwen3.6-35B-A3B path, batching, chunk, vision): https://github.com/Niko1221/Strata/blob/main/docs/QWEN36.md
- N-gram PLE reader (SSD direct IO, row cache, issue/collect): https://github.com/Niko1221/Strata/blob/main/engine/src/ngram/ple_reader.cpp
- PLE reader header (contract/overlap): https://github.com/Niko1221/Strata/blob/main/engine/include/strata/ngram/ple_reader.hpp
- Suffix/prompt-lookup drafter: https://github.com/Niko1221/Strata/blob/main/engine/src/spec/suffix_drafter.cpp
- Draft source composition: https://github.com/Niko1221/Strata/blob/main/engine/src/spec/draft_source.cpp
- Spec controller (cost model + EMA + MTP vs lookup choice): https://github.com/Niko1221/Strata/blob/main/engine/src/spec/controller.cpp
- HY4 Engram reader (sidecar on SSD, another "engram" pattern): https://github.com/Niko1221/Strata/blob/main/engine/src/ngram/hy4_engram_reader.cpp
- Relevant layout/execution code: https://github.com/Niko1221/Strata/tree/main/engine/src/core , https://github.com/Niko1221/Strata/tree/main/engine/src/plan , https://github.com/Niko1221/Strata/tree/main/engine/src/prefill , https://github.com/Niko1221/Strata/tree/main/engine/src/qwen35

## 1) mmap/lazy load, RAM/SSD offload, per-layer/per-expert placement

### What Strata does
- **Explicit tiers (Qwen3.8-Flash-Next 24,576 experts, 10 active/token):** the GPU holds attention/DeltaNet/gates/routers/shared experts/head/MTP draft + KV (or its hot part) + an adaptive **expert cache**; RAM holds **all experts** pinned; SSD holds the 28.8 GB n-gram table (rows on demand). (HOW_IT_WORKS)
- **Memory rule of thumb:** "RAM >= experts + ~10 GB" for normal mode; download/shard and footprint per quantization documented (MODELS/DETAILS).
- **Low-RAM modes (automatic selection):**
  - `--mmap-experts`: maps experts from the pack's `experts.bin` (or GGUF in place) into the OS file cache; good with a large GPU/small RAM, but with a small GPU it becomes very slow (SSD-bound). 
  - `--resident-experts`: copies to RAM only the experts the GPU does not hold; no SSD in steady state.
  - `--resident-budget-gib N`: copies the hottest N GiB (ranking by profile) and reads the rest from the file; used for UD-Q4_K_XL on 64GB.
  (DETAILS: "Memory modes")
- **Adaptive expert cache:** a VRAM cache filled with the most used experts and updated as the conversation goes (`--adapt-every`, `--adapt-swaps`, `--adapt-decay`); can save the learned profile (`expert_profile_save`) and reuse it at boot; routing dump to reorder the profile.
- **Per-layer/per-expert placement:**
  - The GPU runs cached experts; the CPU computes misses in place simultaneously (AVX-512/AVX2/ggml). 
  - `--pcie-frac` controls the fraction of misses sent over PCIe vs CPU; auto-tuned from the real latency of the CPU pool.
  - In a multi-GPU split, reserves RAM for the stages' "lend regions" so the prompt does not fall onto SSD (with the knob `STRATA_SPLIT_LEND_RESERVE`).
  - `--kv-grow` / VMM (HIP) lets KV grow on demand and return VRAM to the expert cache when the context is small.
- **Linux file tier (very relevant for SSD):** zero-copy when pages are in the page cache (`STRATA_COLD_OVERLAP`), io-prefetch threads, decode gate, `STRATA_EXPERTS_SEQ_READAHEAD=1` (madvises SEQUENTIAL for expert mappings) with large gains in follow-ups when the working set does not fit in the page cache; chunk/ring planner based on host memory.
- **Qwen3.6-35B-A3B (dedicated path):** "keeps every expert it can on the graphics card and computes the rest on the CPU"; batch slots cost ~1.5 GB/slot at 32K (fp32 KV of the attention layers + MTP) — an explicit tradeoff between parallelism and expert VRAM.

### Application to our engine (Rust+Metal)

- Our equivalent bottleneck: Apple unified VRAM + memory pressure with 35B MoE. The "GPU cache of hot experts + CPU/ANE? (or CPU) for misses" design maps well to Apple Silicon (unified memory eliminates PCIe, but *bandwidth* and *working set* remain critical; copying/reactivating weights and layout still matter).
- The most portable idea: an **explicit budget per tier** (GPU resident/metal heap, RAM resident, mmap/file-backed) + a **heat profile per expert/layer** persisted per workload.
- The "resident-budget by profile" is an excellent middle ground between pure mmap (high latency) and loading everything.

## 2) ngram/engram sidecar, KV cache, prefix reuse

### What Strata does
- **PLE n-gram table as a sidecar on SSD (not RAM):** 28.8 GB table (320,001,536 rows; 90B IQ4_NL or 160B FP8). Split API:
  - `issue(rows)` as soon as the token id is known (before embedding+layer0);
  - `collect(ticket)` before layer 1 consumes the rows.
  This hides SSD latency under embedding/layer0. Implementation: direct unbuffered 4KB reads (`DirectFile`), page dedup, ordering by offset, `max_inflight` limit, set-associative row cache (8 ways, bounded, round-robin) for reuse within a prompt/session (not the whole table), optional keepalive to avoid the SSD wake penalty (e.g. SN7100). (ple_reader.hpp/.cpp)
- **Engram (Hy4):** `hy4_engram_reader.cpp` indicates an Engram sidecar (67.6 GB in the Hy4 model) streamed from SSD — a separate pattern from the n-gram PLE.
- **KV cache:**
  - `--kv int8` default; `--kv q4_0` (Hadamard rotation) and `--kv k8v4` (8b keys, rotated 4b values) to reduce the footprint.
  - `--kv-streaming on|off|auto` from 64K: KV resident in RAM and only the most-read window in VRAM (`--kv-resident 32768`), cost ~13.7 KB/token in RAM; frees VRAM for experts.
  - `--kv-grow`: KV allocates VRAM on demand; freed slots go back to the expert cache; useful on 24GB- with contexts >=128K (CUDA 1-GPU; HIP with VMM).
- **Prefix reuse / conversation reuse:**
  - "After the first message, Strata keeps the conversation and reads only what is new, so follow-ups start in seconds." (HOW_IT_WORKS)
  - Opt-in on-disk conversation cache for Inkling (DETAILS section "Inkling-2-Mini conversation cache on disk").
  - Session save/restore (`POST /slots/0?action=save|restore`).
  - Prompt-lookup drafting reuses the suffix of the previous context/prompt to draft when repetition is detected (code edits, quoted text) — it is a form of reuse to speed up decode, not a global KV prefix tree.

### Application to our engine
- For us, **prefix/KV reuse** is the most direct product gain (chat with follow-ups, coding agent). Strata proves the value of "read only the delta" + an optional persistent cache.
- The PLE n-gram sidecar is interesting, but depends on a specific format/model (table in the GGUF/pack and a consuming kernel). It is only worth porting if our stack/target model has that artifact.
- `issue/collect` is an excellent design pattern for any IO-bound sidecar (engram/ngram/logit bias tables): decouple the *submit* from the *need*.

## 3) prefill/decode optimizations, chunking, overlap

### What Strata does
- **Chunked prefill:** up to 8192 tokens per chunk (`--prefill auto`; 32768 opt-in on gfx12). "The experts of the next layer stream to the GPU over PCIe while the current layer's attention runs" (HOW_IT_WORKS/DETAILS).
- **Expert ring in bytes, auto-sized:** `STRATA_RING_BYTES` / auto picks the largest chunk that keeps the ring full. The planner considers RAM/PCIe/SSD in the Linux file tier.
- **CPU+GPU share in prefill:** the CPU pool computes experts that few tokens route to while the GPU processes the rest; auto per layer, with limits based on PCIe/link/pool (`STRATA_PREFILL_CPU_SHARE*`). Goal: maximize tokens per expert read (MoE likes large chunks) without blowing up latency.
- **Overlap/pipelining:**
  - Streaming of next-layer experts over the current layer's attention.
  - `--pipeline-windows` in multi-GPU / layer split.
  - Overlap of adaptive swaps (`STRATA_ADAPT_OVERLAP`), async launch of the verify window, side mixer on branches.
  - Batch windows for multiple requests (joint decode).
- **Decode/speculation:**
  - The model's **MTP draft layer**: up to 3 tokens, verification in 1 pass over 48 layers; 2.4-3.2 tokens/pass on average.
  - **Prompt lookup / suffix drafter**: up to 5 tokens from an earlier copy when acceptance/cost pays off (code edits/quoted text).
  - The **controller** chooses `None | Lookup | MTP` by cost: `step_ms = dense + cpu_miss + sync + draft`; compares `expected_tokens / step_ms` with a minimum gain; updates acceptance by EMA (`mtp_p_` per position, `lookup_q_` per match length bucket). (controller.cpp)
  - Drafts are verified like MTP => final quality preserved.
  - Numeric progression draft (numeric suffix) as a cheap heuristic.
- **KV/compute chunking:** chunked GDN, chunked scoring etc., but with tradeoffs per arch.

### Application to our engine
- In Metal, the analogue of the "PCIe ring" is "IO/UMA staging + residency + command-buffer overlap". The transferable pattern: a **pipeline of (prefetch layer N+1 weights) || (compute layer N)** and **prefill chunking to amortize expert loading**.
- A speculation controller based on real cost is more robust than a fixed heuristic (especially on Apple, where CPU/GPU contention varies).

## 4) Qwen4-35B-A3B support and memory requirements

### What the README/MODELS say
- **Qwen4-35B-A3B (Strata packs, README):** Strata Compact 11.49 GB (12 GiB GPU), Balanced 22.64 GB (24 GiB GPU), Ultra 28.08 GB (32 GiB GPU). "Every pack starts on a 6 GiB graphics card or a Mac with 16 GiB, and runs faster with more memory." (README)
- **Qwen3.6-35B-A3B (Unsloth GGUF, MODELS/QWEN36):** UD-Q4_K_XL 22.9 GB (plan for 32 GB RAM), UD-Q6_K_XL 32.6 GB (44 GB), Q8_0 37.8 GB (52 GB); mmproj 0.9 GB; runs on NVIDIA/AMD (not Intel Arc/Mac engine on that path, according to the docs). The engine keeps as many experts as possible on the GPU and the rest on the CPU.
- **Practical implication:** for 35B-A3B on consumer hardware, Strata depends on aggressive quantization + partial expert offload + enough RAM for the expert working set (or mmap with a penalty). On a 16GB Mac, the "Compact" packs are the target; performance scales with available memory.

### Application to our target (llm-homelab)
- Our target (Qwen4 35B on limited hardware, Apple/consumer) matches the "Mac 16GB / 6GB GPU" range of the Compact packs — but we need to validate the weight format supported by our engine (Rust+Metal) and the real cost of KV+scratch.
- We need to measure **effective bytes/token** (active weights + KV + temporaries) and not just file size.

## Applicable ideas/learnings (prioritized)

### P0 (high impact, low/medium risk, fits our stack)
1. **Memory budget in 3 tiers (VRAM/Metal resident, RAM, file/mmap) with automatic selection.**
   - Implement modes equivalent to `resident-experts` and `resident-budget-gib` before pure mmap.
   - Criterion: `free_RAM >= experts_off_GPU + headroom` (Strata uses ~10GB/4GB depending on the mode).
   - Links: https://github.com/Niko1221/Strata/blob/main/docs/DETAILS.md#memory-modes

2. **Adaptive expert cache with a persistent profile per workload.**
   - Keep a static ranking (profile) + decayed counters per decode window; swap N pairs per window.
   - Persist the learned profile (opt-in) separated by "type of use" (chat/coding/agent) as Strata recommends.
   - Links: DETAILS "Expert profile save" / HOW_IT_WORKS "expert cache".

3. **KV streaming + KV quantization staged by context.**
   - Policy: KV int8 default; above N tokens, turn on streaming (KV in RAM, hot window in VRAM) or k8v4/q4.
   - Expose a KV bytes/token metric and VRAM freed for experts.
   - Links: DETAILS "KV cache".

4. **Real prefix reuse (delta prefill) with a session cache.**
   - Ensure that a follow-up reuses the identical prefix (hash of tokens+state) and processes only the new suffix.
   - Optional on-disk persistence for long sessions.
   - Links: HOW_IT_WORKS "After the first message..." ; DETAILS session save/restore.

5. **Working-set-driven prefill chunk planner (not a fixed chunk).**
   - Choose chunk/ring as the maximum that keeps the pipeline full without RAM/page cache thrash.
   - On Apple/Metal: the chunk that maximizes expert reuse per layer and keeps IO/prefetch overlapped.
   - Links: DETAILS "Chunk follows the host's memory", "Prompt chunk" (QWEN36).

### P1 (medium impact, requires careful measurement)
6. **CPU/GPU share in prefill for sparse MoE (or a UMA-aware equivalent).**
   - On Apple Silicon, the "CPU" can help with misses/cold experts while the GPU runs hot ones; measure unified bandwidth contention.
   - Gate by per-layer measurement (Strata measures and only enables it if it pays).
   - Links: DETAILS "STRATA_PREFILL_CPU_SHARE*".

7. **Spec decode with an adaptive cost model (MTP + prompt-lookup).**
   - Implement a controller that chooses the draft source by `E[tokens]/ms` with EMA per position/match bucket and min_gain.
   - Prompt-lookup is cheap and very good for code editing/copy-edit; a good fit for our use.
   - Links: controller.cpp, suffix_drafter.cpp, DETAILS "Speculation".

8. **Explicit prefetch-next-layer/attention-current-layer overlap.**
   - In Metal: use buffers/heap residency + command queues to preload weights of the next layer/predicted experts.
   - Instrument with traces (compute time vs weight wait).
   - Links: HOW_IT_WORKS/DETAILS prefill streaming.

9. **Analogous tier/hit-rate/pcie-share telemetry.**
   - Expose: expert hit rate, bytes read from RAM/file, drafts offered/accepted, prompt/decode tok/s per context range.
   - Without it, cache/chunk knobs become guesswork.
   - Links: DETAILS "Reading the tiers", /metrics.

### P2 (exploratory / depend on format/model)
10. **n-gram/engram sidecar via issue/collect (if the model ships the artifact).**
    - Only if we adopt a model/format with PLE/Engram. IO pattern: direct 4KB read, per-page dedup, bounded row cache, keepalive.
    - Links: ple_reader.hpp/.cpp, hy4_engram_reader.cpp.

11. **Save/restore KV/session and conversation parking.**
    - Useful for agent/IDE; reduces context cold start.
    - Links: DETAILS session files / conversation cache.

## Proposed action items (concrete)

1. **[P0][measurement]** Instrument the current baseline (target Qwen4 35B): RSS/Metal footprint, KV bytes/token, prefix reuse hit, prefill/decode tok/s at 1K/4K/32K, % of time waiting for weights. (No code in Strata; use it as the acceptance criterion.)
2. **[P0][design]** Define an "Expert Residency Manager" in Rust: states `{GpuResident, RamResident, FileBacked}` per expert, with static ranking + decayed counters; API `plan(step)` -> swaps. Take inspiration from `--resident-budget-gib`/adapt tier. Ref: DETAILS memory modes.
3. **[P0][KV]** Implement a KV policy per context range: int8 default + "KV in RAM / hot window in VRAM" mode for long contexts; measure the VRAM gain for the expert cache. Ref: DETAILS KV cache.
4. **[P0][prefill]** Add a prefill chunk auto-tuner (start conservative, go up until it stops gaining) and log the chosen chunk + reason (memory/throughput). Ref: QWEN36 "Prompt chunk", DETAILS host-memory planner.
5. **[P1][spec]** Prototype a prompt-lookup drafter (suffix match) before full MTP: history window, batch verification, gate by observed acceptance. Ref: suffix_drafter.cpp, controller.cpp.
6. **[P1][spec]** Add a draft policy controller (cost/benefit) with EMA; turn off automatically when min_gain is not met. Ref: controller.cpp.
7. **[P1][io]** If we use mmap/file-backed experts: implement sequential readahead and a prefetch thread pool on macOS (conceptual equivalent of `STRATA_EXPERTS_SEQ_READAHEAD`/io prefetch), with A/B measurement. Ref: DETAILS Linux file tier.
8. **[P2][format]** Evaluate the feasibility of a native `experts.bin`-style pack (layout friendly to mapping/residency) vs pure GGUF for our Rust loader. Ref: DETAILS `--mmap-experts` (pack experts.bin).

## Risks / fidelity notes

- Strata is C++ and mostly CUDA/HIP; several optimizations are GPU/driver-specific (CUDA graphs, HIP VMM, PCIe). On Apple Silicon there is no host<->GPU PCIe, but there is unified memory contention and residency/command submission costs.
- The n-gram PLE depends on a model/format-specific artifact/table; do not assume that Qwen4-35B-A3B in our format will have the same table.
- "Qwen4-35B-A3B" appears in the README with Strata packs (11.49/22.64/28.08 GB). "Qwen3.6-35B-A3B" appears in MODELS/QWEN36 as the Unsloth GGUF family with a dedicated path; treat them as distinct families/formats when planning support.
- Strata's performance numbers depend on hardware/version (see the History section in DETAILS); use them as evidence of direction, not as an absolute target.

## What I would do first in llm-homelab

1. Measure the baseline + instrument tiers/KV/reuse (P0.1/P0.2/P0.3).
2. Implement the expert residency manager + budget per profile (the biggest lever for 35B MoE in 16GB).
3. Close out prefix reuse/delta prefill.
4. Only then invest in speculative decoding (prompt-lookup first, MTP later).
