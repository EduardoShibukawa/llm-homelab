# M2b — Research / hypotheses (perf-loop) — 2026-12-21

## Measured bottleneck (local evidence)
- 4x8192 cold (r1, default): ok=4/4 wall=52.79s TTFT staircase 13.3/26.6/39.1/51.9s; log shows serial prefill ~12.6/11.7/11.9s per request; wave prefill_ms=38777ms, steps=0 toks=0 (accounting). (`docs/benchmarks/2026-12-21-m2b-c5-4x8192-r1.json`, `/tmp/llmh_serve.log`)
- 4x8192 warm (r2/r3): wall ~3.7s TTFT ~3.0s decode ~77-78 tok/s cache hit. Same 0-tok prefill-only (accounting, not a stall).
- Conclusion: the cold bottleneck = **blocking serial prefill** for a concurrent burst; warm decode is healthy. The 0-tok wave was metric noise (confirmed).

## Refs (known) and mapping

| Ref | Claim | Condition | Mapping here | How to test |
|---|---|---|---|---|
| vLLM (Kwon et al., PagedAttention, SOSP 2023) | continuous batching + KV paging increase throughput under concurrency | concurrent serving, KV fragmentation | we already have batch decode (B=8) + prefix cache; helps decode, does not remove serial prefill | baseline already measured |
| Sarathi-Serve (Agrawal et al., OSDI 2024, "Taming Throughput-Latency Tradeoff...") | **chunked-prefills + stall-free scheduling**: split prefill into chunks and interleave them with decode to bound stall/TBT and improve TTFT under a prefill+decode mix | long prefill blocks in-flight decodes | hits the symptom directly: 8k serial prefill blocks too much; our code already has `PrefillBudget`/`admission_stride`/interleaved (`batch_rt.rs:27-110`) but runs showed `interleaved=false` | A/B: `LLMH_PREFILL_CHUNK_TOKENS` (>0) + default stride vs 0 (default) on the same 4x8192; measure TTFT max/avg, wall, decode tok/s, 0-tok, swap |
| SGLang (Zheng et al., RadixAttention) | radix/prefix reuse reduces prefix recomputation | shared prefix | we already have exact+radix prefix cache; warm proves it (3.7s, cache hit 0.94) | already validated (r2/r3) |
| llama.cpp server continuous batching | `--cont-batching` interleaves prompt processing with generation | mixed CPU/GPU, parallel slots | analogous to chunked prefill; confirms the direction | same A/B |

## Prioritized hypotheses (next cycle)
1. **H1 (highest leverage): enable interleaved chunked prefill** (`LLMH_PREFILL_CHUNK_TOKENS` and stride already exist). Expectation: reduces TTFT max/staircase at cold 4x8192, with a possible small cost in total wall; should not regress warm decode. Risk: switching/fragmentation overhead.
2. **H2: fix admitted/steps accounting** (slice in progress). Does not change perf, but makes the metric reliable (prerequisite for promoting H1).
3. **H3: swap backpressure (`LLMH_ADMIT_MAX_SWAP_MB`)** only under real swap pressure (r1 had 4923MB). Test when swap>threshold.
4. **H4 (product): warmup/prefix prewarm** to eliminate the cold staircase in real scenarios.

## H1 promotion criterion
- Same workload: 4x8192, 3 runs, AC, lockf, clean queue, same binary.
- Promote only if: median TTFT max drops vs baseline AND decode tok/s does not worsen >5% AND no OOM/stuck queue AND swap does not materially worsen.
- No regression: if TTFT worsens, do not promote.
