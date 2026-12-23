# S8 — CPU engine baseline and optimization

Date: 2026-12-12  
Hardware: MacBook Pro M3 Max, 48 GB unified  
Profile: Rust `release`, real Qwen4 pack, idle machine and `lockf -k /tmp/llmh-pack.lock`

## Protocol

The test `engine/crates/model/tests/bench_s8.rs` runs each repetition in a new process. That way, only one model is loaded at a time and the maximum RSS from `/usr/bin/time -l` belongs to a single mode/repetition.

- Modes: `Precision::Bf16Emu` and `Precision::F32`.
- N=3 per mode; the order of the modes alternates on each repetition to reduce order/page-cache bias.
- Prefill: real P3, 156 tokens.
- Decode: one greedy warm-up step, excluded from the measurement, followed by exactly 64 timed decodes. The argmax stays outside the timed region.
- Startup: `Qwen4Model::open_with_precision`; does not include the first forward.
- Aggregation: median of the three runs for every metric, RSS included.
- RSS: `maximum resident set size` in bytes, converted to decimal GB (`bytes / 1e9`).
- Full artifact, with every run: `docs/tasks/TASK-002-artifacts/dumps/v2/compare_S8.json`.

## Before and after `QLinear`

“Before” is the same N=3 benchmark run immediately before the change, kept during the work at `/tmp/compare_S8_before_qlinear.json`. Bf16Emu does not use the optimized scalar path and serves as a control; small differences in that mode are measurement noise.

| Mode | Metric | Before | After | Change |
|---|---|---:|---:|---:|
| Bf16Emu | decode, tok/s | 1.597727 | **1.578166** | -1.22% |
| Bf16Emu | prefill P3, tok/s | 4.084319 | **4.080347** | -0.10% |
| Bf16Emu | startup, s | 0.005991 | **0.006049** | +0.96% |
| Bf16Emu | peak RSS, GB | 13.723304 | **13.724369** | +0.01% |
| Bf16Emu | startup+prefill+first decode, s | 38.821842 | **38.857388** | +0.09% |
| F32 | decode, tok/s | 1.344123 | **2.055977** | **+52.96%** |
| F32 | prefill P3, tok/s | 1.479344 | **2.276620** | **+53.89%** |
| F32 | startup, s | 0.006733 | **0.006617** | -1.72% |
| F32 | peak RSS, GB | 13.853114 | **13.812498** | -0.29% |
| F32 | startup+prefill+first decode, s | 106.170577 | **69.004030** | **-35.01%** |

### Final runs

| Mode | Repetition | Decode tok/s | Prefill tok/s | Startup s | Peak RSS GB |
|---|---:|---:|---:|---:|---:|
| Bf16Emu | 0 | 1.629392 | 4.072803 | 0.022639 | 13.723582 |
| Bf16Emu | 1 | 1.578166 | 4.080347 | 0.006049 | 13.724369 |
| Bf16Emu | 2 | 1.549694 | 4.085476 | 0.005323 | 13.724385 |
| **Bf16Emu** | **median** | **1.578166** | **4.080347** | **0.006049** | **13.724369** |
| F32 | 0 | 2.135155 | 2.289106 | 0.005946 | 13.812498 |
| F32 | 1 | 2.055977 | 2.276620 | 0.006617 | 13.780582 |
| F32 | 2 | 2.034582 | 2.212958 | 0.006946 | 13.817594 |
| **F32** | **median** | **2.055977** | **2.276620** | **0.006617** | **13.812498** |

The startup outlier of Bf16Emu repetition 0 includes initial mmap faults; the median keeps it from dominating the result. Startup up to opening the model is small because mmap is lazy. That is why we also measure startup+prefill+first decode: **38.857 s in Bf16Emu** and **69.004 s in F32**. A `/health` that only binds does not represent the time to the first token.

## Optimization applied

`engine/crates/model/src/qlinear.rs`:

1. Rayon tasks of 64 output rows (with a smaller tail only in the last chunk), instead of one task per row;
2. scale/bias loaded once per group;
3. one `u32` read for eight q4 nibbles, with fixed shifts, and for four q8 values;
4. four f32 accumulators in the dot product;
5. a conservative fallback for synthetic groups not aligned to the packed word;
6. weights stay mmapped and are dequantized per row, without materializing large f32 tensors and without pre-converting HC BF16.

Existing official microbenchmark, `qlinear_bench_lm_head`, on the real pack:

| Version | Time for 3 iterations | Bandwidth | Speedup |
|---|---:|---:|---:|
| Before | 0.248717 s | 6.517589 GB/s | — |
| After | 0.095316 s | **17.007001 GB/s** | **2.609×** |

The plan's informational target, ≥3 tok/s of CPU decode, **was not reached**: the best mode in this gate came in at 2.056 tok/s. This is not a blocking criterion for S8 and no threshold was changed.

## Parity and interpretation of the modes

The official S5a/S5b regressions passed after the optimization:

- S5a Bf16Emu: P1 bit-exact; P2 40/40, worst `rel_l2=0,0012604219938350805`; P3 eligible `KL=0,1777126187962956`, top-1 `0,8993288590604027`, seven near-ties excluded. The gate numbers are identical to the approved ones.
- S5b: F32 cache `rel_l2=0`, `max_abs=0`; states preserved; greedy Bf16Emu 32/32, `first_divergence=null`.

S5a's **informational F32** diagnostics changed because four accumulators change the reduction order and MoE routing amplifies rounding differences. They are not part of the E1 gate: the final F32 report had P1 `rel_l2=0,0633051`, P3 `rel_l2=0,1866998` and 19 P2 layers above the informational threshold of 0.01. No Bf16Emu gate result changed. S5b's structural F32 invariance stayed exact. This distinction is made explicit so as not to confuse “F32” with proven parity against a high-precision oracle (S9, deferred).

Final comparison F32 versus Bf16Emu:

- decode: **+30.28%** in F32;
- prefill P3: **-44.21%** in F32;
- time to first token: **+77.58%** in F32;
- RSS: +0.64% in F32.

So F32 has an advantage in isolated decode, but a significant prefill/initial-latency cost. The production recommendation and the GPU route are in `docs/ADRs/003-rota-gpu-mvp.md`.
