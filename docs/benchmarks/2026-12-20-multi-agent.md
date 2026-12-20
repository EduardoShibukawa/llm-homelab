# Multi-Agent Concurrent Serving — Qwen4-35B-A3B HF (2026-12-20)

## Summary

Added multi-agent concurrent serving on top of the tuned single-user Metal engine (`PLE ON`, `MTP3 + adaptive`, `SamLookup`, `batched prefill_continue`, zero-copy `switch_mlp`), without breaking the existing single-flight HTTP 429 contract (`LLMH_MAX_QUEUE=0`).

### What was implemented

1. **Portable QSA KV + Indexer Snapshots** (`engine/crates/gpu/src/k_attn.rs`, `k_index.rs`, `blk_qsa.rs`, `metal_engine.rs`, `model/src/engine_api.rs`, `gpu/src/spec/engine.rs`, `server/src/thinking.rs`):
   - `KvCacheGpu::snapshot_kv_bytes` / `restore_kv_bytes` copy raw BF16 `[keys || values]` slices directly from shared `MTLBuffer`s.
   - `IndexerCache::snapshot` / `restore` preserve `raw`, `pooled`, and `pooled_bf16` QSA indexer buffers and cursors.
   - `PrefixSnapshot` captures full portable KV+indexer state via `prefix_snapshot_full()`, reporting `byte_size()` and `has_full_kv()`.
   - When `LLMH_PREFIX_CACHE_MAX_MB=0`, `PrefixCache` falls back to the zero-copy monotonic prefix chain.

2. **Bounded FIFO Fair Queue + Portable LRU Prefix Pool** (`engine/crates/server/src/engine_thread.rs`):
   - `LLMH_MAX_QUEUE` (library default `0` preserving `api_mock::second_request_is_429_while_the_engine_is_occupied`; `Makefile` default `32`).
   - Returns HTTP 429 only when the bounded queue is full.
   - Logs `ttft_prof: queue_wait_ms=... queue_depth=...` per request.
   - `PrefixCache` upgraded to a memory-bounded LRU pool (`LLMH_PREFIX_CACHE_SLOTS`, `LLMH_PREFIX_CACHE_MAX_MB`, default `2048 MB`) when snapshots carry full KV bytes, so **divergent** concurrent agent conversations coexist without evicting each other's prefixes.

3. **Makefile Defaults** (`Makefile`):
   - Exposed `LLMH_PREFIX_CACHE_SLOTS ?= 16`, `LLMH_PREFIX_CACHE_MAX_MB ?= 2048`, `LLMH_MAX_QUEUE ?= 32` across `make serve`, `make serve-fast`, and `make serve-mtplx`.

---

## Hardware & Configuration

- Host: Apple M3 Max (48 GB unified memory), AC power, `lockf -k /tmp/llmh-pack.lock`, no swap (`local.mtplx.qwen4` stopped/disabled).
- Pack: `~/.cache/llm-homelab/qwen4-hf-q4pack` (6 shards, 16 KB aligned, 2,116 zero-copy `switch_mlp` tensors, `ple_layer_ids: [2]`).
- Server flags:
  - `LLMH_BACKEND=metal LLMH_QSA_INDEXER=1`
  - `LLMH_MTP_DEPTH=3 LLMH_MTP_ADAPTIVE=1 LLMH_LOOKUP_DRAFT=1`
  - `LLMH_PREFIX_CACHE=exact LLMH_PREFIX_CACHE_SLOTS=16 LLMH_PREFIX_CACHE_MAX_MB=2048`
  - `LLMH_MAX_QUEUE=32 LLMH_PREFILL_PATH=batched LLMH_NO_WARMUP=1`
- Client flags: `temperature=0.0`, `enable_thinking=false`, `stream=false` (exact `usage.completion_tokens`).

---

## Results

### Startup & Memory

- Server startup: **`0.215 s`** (`0.121 s` listen log)
- Swap before: **`349.2 MB`**
- Swap after load: **`349.2 MB`**
- Swap after 33 concurrent requests: **`349.2 MB`** (**`delta = 0.0 MB`**)
- Memory footprint per cached slot: **`~64 MB`** (short prompt ~33–48 tok: GDN/PLE state) to **`~79 MB`** (long prompt ~835 tok: GDN/PLE + QSA KV/indexer).

### Divergent Switch Determinism (`A → B → A`)

| Step | Prompt | Output Tokens | Latency | Speedup |
|---|---|---:|---:|---:|
| `A1` (cold) | Rust ownership benefits | 26 | `934 ms` | `1.00×` |
| `B1` (cold) | Capital of Japan | 8 | `585 ms` | — |
| `A2` (LRU hit after `B1`) | Rust ownership benefits | 26 | **`249 ms`** | **`3.74×`** |

- **`exact_match = True`**: byte-for-byte identical output after switching to a completely divergent conversation `B` and restoring `A`.

### Concurrent Waves (`1, 2, 4, 8` Agents)

#### A. Cold Divergent Prompts (`max_tokens = 64`, 0 cache hits)

| Agents (`n`) | OK | 429 | Err | Wall | Total Tokens | Agg Tok/s | Latency p50 | Latency p95 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 0 | `1.26 s` | 59 | `47.0` | `1,254 ms` | `1,254 ms` |
| 2 | 2 | 0 | 0 | `2.42 s` | 111 | `45.9` | `1,128 ms` | `2,416 ms` |
| 4 | 4 | 0 | 0 | `5.23 s` | 251 | `48.0` | `3,874 ms` | `5,230 ms` |
| 8 | 8 | 0 | 0 | `10.20 s` | 479 | `47.0` | `6,333 ms` | `10,198 ms` |

#### B. Portable LRU Pool Hits (`~835`-token prompts, `max_tokens = 64`, 8 distinct slots)

| Agents (`n`) | OK | 429 | Err | Wall | Total Tokens | Agg Tok/s | Latency p50 | Latency p95 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 0 | `0.79 s` | 64 | **`81.0`** | `790 ms` | `790 ms` |
| 2 | 2 | 0 | 0 | `1.61 s` | 128 | **`79.5`** | `808 ms` | `1,609 ms` |
| 4 | 4 | 0 | 0 | `3.16 s` | 256 | **`81.0`** | `2,347 ms` | `3,161 ms` |
| 8 | 8 | 0 | 0 | `6.55 s` | 512 | **`78.2`** | `4,066 ms` | `6,547 ms` |

*(Prime wave of 8 cold 835-token prompts with `max_tokens=32`: `9.90 s`, `0` 429s, `256` tokens.)*

#### C. Turn-1 Shared System-Prompt Checkpointing (`store_system` + `extend_hit`, `n = 8` brand-new agents)

Eight **distinct** first-turn requests sharing an `810`-token `system` prompt (`delta = 28` unique user tokens per agent, `max_tokens = 64`, `temperature = 0.0`, `enable_thinking = false`):

| Mode | OK | 429 | Wall | Total Tokens | Agg Tok/s | Latency p50 | Latency p95 | Swap Delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `LLMH_PREFIX_CACHE=off` | 8 | 0 | `11.33–11.59 s` | 381 | `32.9–33.6` | `6,864–7,299 ms` | `11,318–11,590 ms` | `0.0 MB` |
| `LLMH_PREFIX_CACHE=exact` (`store_system`) | 8 | 0 | **`9.47–9.54 s`** | 382 | **`40.1–40.3`** | **`6,260–6,363 ms`** | **`9,470–9,536 ms`** | **`0.0 MB`** |

- Agent 0 checkpoints the leading `system` block (`prefix_tokens=810`, `78.9 MB`, skipping the 12-token Qwen4 control preamble via `detect_system_prefix_end`).
- Agents 1–7 all hit `extend_hit` (`delta_tokens=28`, `prefill_ms = 452–480 ms` vs `~774 ms` cold).
- **Speedup**: **`1.20–1.21×` faster end-to-end** on an `810`-token system prompt (savings scale linearly with system/repo prompt length).
- Note on text parity: `OFF` vs `ON` are both coherent and semantically equivalent, with minor wording differences because `delta=28 < MIN_BATCH_ROWS (128)` runs serial `prefill_continue` (different GEMM rounding order than batched `prefill(838)`).

---

## Analysis & Next Steps (True Continuous Batching)

Current multi-agent serving uses **FIFO fair queueing + portable LRU prefix snapshots** on a single active GPU decode slot:
- **Wins today**: 0% HTTP 429s, 0.0 MB swap delta, `3.74×` faster divergent agent resumption, **`1.68×` higher aggregate throughput** (`78–81 tok/s` vs `47 tok/s`) when agent prompts hit the LRU pool, and full single-user MTP3 + SamLookup speed (`137–151 tok/s` decode).
- **Limitation**: Decode steps are still serialized across queued agents (`lat_p95` grows linearly with `n`). Because Qwen4-35B-A3B decode is memory-bandwidth bound at ~260 GB/s effective (`14.3 ms/tok` AR), each queued agent reads model weights independently.

### True Row-Batched GPU Decode Roadmap (Out of Scope for This Pass)

To break past linear `n` scaling for simultaneous decode on a 48 GB M3 Max:
1. **Per-slot state table**: allocate `S` GDN recurrent/conv slots (`S * ~66 MB`), `S` PLE conv/history slots (`S * <1 MB`), and paged QSA KV blocks (`20 KB/tok`). On 48 GB unified memory, `S = 8` at 4K ctx fits in `~1.2 GB`.
2. **Batched decode kernels with `slot_id[row]`**: update GDN, QSA, and PLE kernels to index per-row state via `slot_id[row]` so 2–8 active agents share a single dense/MoE weight read per decode step.
3. **Continuous batching scheduler**: admit/retire finished agents per step without stalling in-flight slots, keeping MTP/SamLookup optional per slot.
4. **Shared system-prompt prefix checkpointing**: automatically capture a checkpoint right after `system` message tokens so divergent user prompts sharing a large repo/system prompt get `extend_hit` instead of full cold prefill on the first turn.
