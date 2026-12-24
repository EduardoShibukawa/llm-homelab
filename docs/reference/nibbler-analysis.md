# Nibbler — analysis and transferable ideas (llm-homelab / Qwen4 / Rust+Metal)

Source analyzed (2026-12-19, branch main `2278754`):
- `README.md`, `BENCHMARKS.md`
- `docs/design/00-architecture.md` (decision document: byte model, F1-F5, A1-A19, gate, milestones)
- `docs/spec/05-nvfp4.md` (NVFP4/FP8 format, W4A16/W4A8/W4A4, numeric verification)
- `tests/gate/README.md` (KL/top1/NLL gate, forced routing, M-A/kv8/W8A8 results)
- `src/engine/{cache,batch,lookup,policy,memplan}.{h,cpp}` (paged cache+snapshots+host tier, batching, prompt lookup, planner/cost, memory plan)

Nibbler context: C++/CUDA engine (~47k LOC) for **one model** (Qwen4-35B-A3B, NVIDIA NVFP4 checkpoint) on **one machine** (RTX Spark N1X sm_121a, 128 GB LPDDR5X shared CPU/GPU, Windows). Stated goal: “run this model on this chip at the speed the memory delivers the weights”.

## 1) Memory / weights / quant architecture (bytes per token, RAM vs VRAM)

### What it is
- **Bytes-first model** (`docs/design/00-architecture.md` §1): decode is bound by weight reads.
  - Measured read ~279-283 GB/s (`cudaMalloc` in the share) / 286-297 GB/s in a PDL graph; host-mapped ~240 GB/s (shares ~257 GB/s with the device).
  - **4.84 GiB per token** (as shipped, 1 row): linear attn 1.88 + head 0.95 + HC/router/others 0.72 + full attn 0.53 + routed experts 0.53 + shared 0.24. Drafter round 1.456 GiB (0.509 own + 0.947 target head).
  - Round formula: `T_round(W) = (B_dense + B_experts(W) + B_draft + B_state) / 280GB/s + t_fixed`, `tok/s = AL_eff / T_round`. The expert union grows with W/slots: `E_union(W) <= 256*(1-(1-8/256)^W)`.
- **“Don't shrink the model” principle**: routed experts stay in the checkpoint's NVFP4 (byte for byte). The gain comes from (a) a stream without pauses, (b) fewer bytes where the gate allows, (c) more tokens per pass (drafts).
- **Precision by stages/groups** (A6):
  - Faithful stage 1: everything as in the checkpoint (NVFP4 experts, BF16 the rest) — reference.
  - Stage 2 (behind a gate): GDN proj, HC, head, attn q/k/v/o (selective per layer), shared expert (selected layers), `moe_y` f16, KV int8, drafter int8; router/indexer/norms/gates/PLE/embedding/n-gram kept. Formats only decode **exactly** to f16 (A1).
  - Stage 2 head: fixed int16 in 2 planes (high/low), 1 copy; pass 1 reads the high plane and does a proven screen; pass 2 re-evaluates only candidates whose upper bound reaches top-K. Exact for top-K.
  - KV: stage 1 BF16 (21,760 B/token, 287,700 tokens in the pool); stage 2 int8 (11,840 B/token, 528,800). KV8 reduces capacity/memory pressure, little effect on bytes read per short round.
- **NVFP4 (spec/05)**: weight = `E2M1(code) * E4M3(block_scale_byte) * weight_scale_2` (f32). Block of 16 values along the input axis; 2 codes/byte; UE4M3 scales; `weight_scale_2` per matrix. 4.5 effective bits/weight (4 + 8/16). 30,720 expert matrices = 18.12 GB; FP8 n-gram table = 20.48 GB. `input_scale` exists (calibrated W4A4) but runtime activation depends on the path; Nibbler uses W4A16/K3 (exact f16 decode) and measured A4/A8/MXFP8 (M-A: A16 stayed; 2 NVFP4 terms passed the gate but the real gain was small).
- **W8A8/W4A8 evidence (gate README)**: D2 (int8 activation, power-of-two scale per 32, dense) passes; D1 per-row fails marginally; MXFP8 dense fails badly (KLD/p99). For experts, weight transcode alone is cheap; the real cost is MXFP8 activation (h worse than x). H4 (h int8/32, down weights int8/32, gate+up W4A8 E2-style) is the best viable “fast” option at the gate; still sensitive.

### Where it lives (RAM/VRAM) — Nibbler (analogues for us)
- **Device arena (share/VRAM), allocated first and verified** (F2/A9/A19): all weights read per round, paged KV, GDN states, staging, rings. Nothing allocated/mapped/freed after start.
- **Host pinned/mapped (RAM, GPU-accessible)**: BF16 embedding (0.95 GiB, 1 row per token), drafter codebooks (2×121 MiB), 19.07 GiB n-gram table, snapshot pool, control/loader buffers. Embedding/n-gram stay on the host because access is sparse (TLB/gather) and it frees share.
- **Budget (8 slots, 32 rows, 4K chunk, 29.7 GiB usable share)**: text weights 21.19 + drafter 0.50 + prompt scratch ~1.00 + window/logits 0.10 + graphs 0.15 + states 0.63 + reserve 0.30 = 23.87 GiB fixed; **the rest (~5.83 GiB) becomes the KV pool** (287k tokens BF16 KV, 528k with KV8). Host pinned ~24.33 GiB.
- **Automatic memory plan** (`memplan.*`): computes KV/snapshots from free RAM/share, driver/display reserve, headroom; shrinks KV down to a floor before failing; gives minimum/maximum share advice (Windows RAM + mappable shared segment). A memory failure becomes a retry with smaller pools.

### Transfer to Apple/Metal (Qwen4)
- Map the “verified device arena” to **resident MTLHeap buffers** with an explicit budget; in Apple unified memory “VRAM vs RAM” is a single pool, but **residency/working set and pressure** remain real (and host-mapped = same DRAM, but with pattern/TLB/cache cost).
- Keep **hot weights contiguous/stable**; sparse things (embedding rows, giant tables) can stay in a separate/host-resident buffer without polluting the hot working set.
- **Byte accounting per token** should be design metric no. 1 (GiB/token × GB/s = ceiling). For Qwen4, compute B_dense/B_experts/B_kv/B_state per mode (decode/prefill).
- Nibbler's specific NVFP4 is tied to `mxf4nvf4`/Blackwell fragment order; in Metal that does NOT port. What ports: the *hierarchy* (4-bit weights, 8/16 activations per the gate, quantized KV for capacity), and the discipline “only change format with a gate”.

## 2) KV cache / prefix reuse / chunked prefill / batching / spec decode

### KV cache + prefix reuse (A17, `cache.*`)
- **Paged KV**: pages of 256 tokens; page table per conversation; **refcounted** pages; a shared-prefix fork shares full pages and copies only the partial page (<=5.6 MB, ~40 µs). Pool shared across conversations.
- **Non-KV state snapshot** in pinned host (73.2 MiB): GDN states + conv history, n-gram (9 rows + p1,p2), QSA TAILs, drafter ring. Restores at ~240 GB/s (~0.3 ms). Does not keep duplicate KV.
- **Snapshot points**: end of the system prompt (root); end of the last user/tool turn before the response header; end of the response. (Reason: templates may drop reasoning; (2) is the last point the next request certainly repeats.)
- **Match**: longest common prefix of token-ids (with `cache_salt` separating contexts); resumes from the newest snapshot <= the common prefix whose KV pages exist; reads the rest by prefill. “Re-spelling”: if ids differ but decoded bytes are equal, compares bytes (no 131k limit).
- **Takeover/fork**: an exact continuation of the idle conversation reuses pages; a fork shares the prefix.
- **LRU eviction** over idle conversations (pages+snapshots together). No KV spill to host in v1; but there is a **host tier**: KV pages + snapshots of an evicted conversation are copied to pinned RAM (LRU there too) and brought back async when a future match pays off. Copies run alongside the rounds (non-blocking `prepare()`; the batch waits when needed).
- **Exactness**: resume produces the same bits as a fresh read (F4); snapshots/pool with no allocation on the request path.

### Chunked prefill (A16)
- Chunks of up to 4096 tokens (buckets 64/256/1024/4096), **layer by layer** over the whole chunk (weight read 1x per chunk). Same arithmetic as decode (F4/A1) for identity.
- A short prompt (<4096) may use the 4-bit path; >=4096 uses the 8-bit path (faster; and in their case closer to the no-shortcut path in KL). `prompt_k8` is a documented exception to bit-for-bit identity across shapes (can be turned off).
- **Interleaving** (D8): each chunk becomes subgraphs of 4 layers; between subgraphs the host can run 1 decode round — writers wait at most one subgraph (~60 ms on a 4K chunk), not the whole read.
- Prompt commit: GDN state in place at the end of the chunk; KV/group keys/TAIL/n-gram ring; drafter ring of the last 2047; the last token becomes row 0 of the first decode window.
- Short reads (tool results) use bucket 64, same path.

### Batching (A18, `batch.*`)
- Up to 8 slots by default (up to 32 in a window; 16 in M8). Rows from all active slots in one **row table**, one window per round; the slot id per row selects state/KV pages/sampling. Dense weights read 1x for all rows.
- **Joint planner** (A13/`policy.*`): calibrates draft survival by `q` bins (greedy/sampled) online; measures `T(R)` (table by rows/slots + EWMA offset / factor). Chooses rows maximizing `E/T` (expected tokens per ms), with real marginal cost (the expert union grows with slots/rows). With many slots, the planner prunes drafts.
- Prompt reads interleaved with decode (sub-graph), one stream; admits requests into free slots; cancels per request between rounds.
- Drafter: 1 block pass + 1 candidate head pass for all drafted slots (limited); above 16 slots only some draft.
- **Identity**: output does not depend on the load/order of other slots (A1-A4).

### Spec decode (A13/A14, `lookup.*`)
- **Two draft sources**, chosen by `E/T`:
  - DFlash 2: block of 8 rows (anchor+7 mask) × 5 layers; reads the committed ring; target head on rows 1..7 -> top-16; a greedy walk produces d1..d7 and shares q. Small drafter weights (0.27-0.51 GB) but an expensive target head.
  - Prompt lookup (host, CPU): the longest recent suffix match in the sequence itself (prompt+output) proposes a continuation; calibrates acceptance by match-length class (geometric per class, EWMA/limited memory) + cost policy. Good for rewrites/edits/copies.
- **Wide copy rounds**: on confirming a long copy (>=16 match and many drafts accepted), allows larger windows (up to 128 rows / 127 drafts) with a “copy run” survival model (Pareto + observations from the request) instead of pure geometric.
- **Draft tree / leaves**: can add leaves (alternatives at the 1st draft) when E/T pays off (separate calibration).
- **Exact acceptance** (A14): sample-and-match (token sampled from the target per row; keeps drafts while equal). Greedy = argmax. With A1-A5, logits equal to decode alone => identical output with/without draft. Counter-based Philox generator (draw per absolute position) => determinism/replay/cache-restore safe.
- **rs mode (optional)**: speculative sampling for sampling (exact distribution, not token-identical); the default remains match.
- **No-undo invariant** (A11): KV written per position (never read above the row's position); GDN/n-gram/drafter/TAIL only commit after knowing `k` accepted. `k==0` is legal (cancel). Cancellation only at the boundary between rounds.

### Transfer to Apple/Metal
- **Paged KV + refcounted prefix sharing** is directly applicable and high value (agent loops repeat a huge prefix). In Metal, pages can be suballocated `MTLBuffer`s; copy-on-write of the partial page likewise.
- **Non-KV state snapshot**: very useful if Qwen4/a variant has recurrent state (Mamba/GDN/conv) besides KV; separate “small reconstructible/restorable state” from paged KV.
- **Host tier** (pinned RAM) maps to unified memory/pressure tiers on macOS: keep “warm” conversations compressed/outside the working set and bring them back async.
- **Layer-by-layer chunked prefill** + **interleave with decode**: essential for TTFT and to avoid stalling concurrent generation. In Metal, use smaller command buffers/encoders per sub-chunk.
- **Prompt lookup** is 100% portable (CPU). Very low risk, great for code edit/rewrite/copy.
- **Planner by measured cost (E/T)**: port the concept (measure ms per shape/rows/slots on the real device, calibrate acceptance online). Do not copy the numbers.
- **Spec decode with a small drafter**: portable as an idea, but DFlash2 is specific to the model/checkpoint; validate the cost of the “target head pass” in our stack.

## 3) How they measure quality (KL/top1 gate) and performance (A/B)

### Quality
- **Internal gate (A7, `tests/gate`)** — compares candidate vs the **faithful stage-1 reference** (same engine, no shortcuts) in score mode.
  - Corpus G: 35 docs / 34,860 positions (chat, score, copy, agent), 30,112 after dedup of repeated prefixes; includes long docs (>2k tokens) to exercise QSA selection.
  - Per position it stores top-256 logprobs + remaining mass + logp of the real token; also routed experts.
  - **Forced routing**: replay of the reference's experts to isolate arithmetic error from “routing chaos” (a small weight difference changes routing and blows up apparent KL). Free routing reported with limits only where it makes sense.
  - Metrics: KL(F||C) (mean/p99, 95% bootstrap by blocks/docs), top-1 agreement (overall and “decided” margin>=1 p>=0.5), delta NLL of the real token; cumulative for all stage-2 together. The drafter is judged by AL (acceptance length), not by output KL.
  - Thresholds (single): mean KL <=0.005, p99 <=0.05, top1 decided >=99.9%, delta NLL <=+0.003; cumulative mean KL <=0.02 and golden/copy preserved.
  - Outputs: `compare.py` gives PASS/FAIL; it also measures null candidates (sensitivity) and format emulation (fake quant) before implementing a kernel.
- **External fidelity validation**: `llama-perplexity --kl-divergence` against the **original Qwen BF16 in llama.cpp** (wikitext + their own code), same tokenization/positions; reports KL mean/median/p99, same-top, perplexity delta, RMS Δp. Also compares llama.cpp NVFP4 GGUF. Transparent about limits (top-256 partition for Nibbler, 4K chunks, no task benchmark, drafts not measured).
- **Operational rule**: every lossy change passes the gate; “semantically equal” speedups must be bit-identical.

### Performance
- **A/B within the same session** (AGENTS): alternates A B B A; never compares with yesterday's number. Acknowledges noise: ~10% clock drift between sessions, ±5% run-to-run from draft/timing, 15% between prompts.
- Measures with the **server's own timings** (`timings`), real coding agent scenarios (new code, rewrite, agent edit, tests, think-then-code; C++/C#/JS; prose; prefill 4K..1M; 1/2/4/8 concurrent). Fixed seed, prompt cache off, fresh mark in prefill.
- “Correct before fast”: bit-for-bit identity tests (decode window vs token-by-token; chunked prefill vs windows; resume vs fresh; 8 slots vs 1). Large suite (~48 runs) before merge.
- Planning by **byte model** + measured priors (`policy.RoundCost`/tables) and online calibration.

### Transfer to Apple/Metal
- Adopt **our own gate** in llm-homelab: reference = the most faithful path (BF16/FP16 or baseline kernel) + representative corpus (chat, code, agent/tool traces, copy/rewrite, long context). KL/top1/NLL metrics with bootstrap.
- Separate **kernel/quant error** from **routing/MoE nondeterminism** (forced routing / fixed routing replay) — this avoids false negatives/positives.
- For speed: standardize **A/B B/A** with a GPU lock, same prompt/seed, warmup, and a variance report. In our case also record AC/thermal.
- Bit-identity tests for “neutral” optimizations (fusion, layout, chunking, cache reuse) — perfect for Metal kernels.

## 4) Prioritized ideas / action items (for llm-homelab, Qwen4, Rust+Metal)

### P0 — high impact, low/medium risk, portable now
1. **Formalize the byte budget per token (decode/prefill)** for Qwen4 in our engine.
   - Deliver: B_dense/B_attn/B_experts/B_kv/B_state/B_draft table + GB/s ceiling measured on the Mac.
   - Use: every optimization must declare “bytes removed” or “fixed ms removed”.
2. **Automated quality gate (KL/top1/NLL + bootstrap)**.
   - Reference: current faithful implementation; corpus: our real prompts + code + agent/copy; “forced routing” mode if MoE.
   - Rule: no new quant/layout without PASS; cumulative, versioned.
3. **Reproducible A/B B/A harness** (script) with noise/variation.
   - Fix the seed, controlled cache off/on, warmup, N alternating runs, p50/p95, tokens/s and TTFT.
4. **Prompt lookup drafting (CPU)** for edit/rewrite scenarios.
   - Implement a suffix matcher + conservative policy per match class; fallback to no draft.
   - Measure on “edit file / copy snippet / tool loop” tasks.
5. **Prefix/KV reuse by common prefix (hash/id match) + light snapshot**.
   - Start with exact token id matching; snapshots at turn points; invalidate safely.
   - Measure TTFT in a multi-turn agent conversation.

### P1 — high impact, requires correctness care
6. **Paged KV with refcount + fork/copy-on-write of the partial page**.
   - Reduces fragmentation and allows shared prefixes (system prompt/few-shot/agent scaffold).
7. **Layer-by-layer chunked prefill with interleaved decode**.
   - Limit the chunk by a latency budget; guarantee identity vs decode-step (bit-for-bit test / defined tolerance).
8. **Batching planner by measured cost (E/T) instead of a fixed heuristic**.
   - Measure T(rows,slots,context) on Metal; choose window/drafts by real marginal gain.
9. **Quantized KV (int8/FP8) behind a gate** for capacity/long context.
   - Prioritize capacity and long-context stability; validate quality at long positions.
10. **Cancellation/atomic commit policy** (no-undo invariant).
   - Only commit state after acceptance; cancel at the boundary => consistent, reusable state.

### P2 — medium term / dependent on the Metal/Qwen4 profile
11. **Separate “hot” vs “cold/sparse” weights** (embedding, tables, codebooks) into distinct buffers/strategies.
12. **Two-stage head screen** (Metal equivalent) if the head becomes a bottleneck.
    - Idea: cheap shortlist + exact top-K rescore; prove exactness.
13. **Evaluate spec decode with a drafter** (only after measuring the target's cost on our path).
    - Only adopt if the real `E/T` goes up; keep the exact mode (sample-and-match/greedy identity).
14. **Automatic memory plan** (working set, KV floor/max, snapshots) with an actionable message.
    - On macOS: consider memory/thermal pressure; shrink KV before OOM.
15. **Format emulation before the kernel** (fake-quant on the score path) — copy the gate's method.
    - Use it to decide W8A8/W4A8/KV8/FP8 on Metal before investing in a kernel.

### What NOT to port literally (CUDA-specific)
- PDL/CUDA graphs, `griddepcontrol`, spin-wait on a mapped word, `mxf4nvf4` fragment layout/sm_121a-specific PTX `mma`, Win32 BITS/VirtualAlloc nuances.
- Absolute numbers (GB/s, tok/s, bucket sizes) — only the method.

## 5) Risks / observations
- Nibbler is **single-model + single-machine**; several decisions assume fixed shapes and NVIDIA-specific NVFP4. Our engine needs to generalize a bit more, but we can keep a “Qwen4 fast path”.
- Bit-for-bit exactness across chunked/prompt/decode is powerful but expensive; in Metal it may be necessary to define “bitwise when possible, otherwise numeric tolerance with a gate”.
- The W4A8 gain depends on the real kernel (in Nibbler, some shapes passed the gate but did not give enough speedup). Measure the isolated kernel first.
- Spec decode can get worse at low acceptance; it needs an adaptive policy (E/T) and a fallback.
- Cache reuse requires invalidation discipline (salt/template/version/sampling parameters when relevant to the state).

## 6) Suggested implementation checklist (short)
- [ ] Instrument bytes/token and effective GB/s per phase (decode, prefill, draft).
- [ ] Create an equivalent `tests/gate` (corpus + compare + thresholds + forced-routing when applicable).
- [ ] Create `bench/ab` (A/B B/A, fixed seed, CSV).
- [ ] Prototype prompt-lookup + acceptance metrics.
- [ ] Prototype paged KV + prefix reuse + turn snapshots.
- [ ] Add interleaved chunked prefill and measure TTFT vs throughput.
- [ ] Only then experiment with activation/KV quantizations with fake-quant + gate.
