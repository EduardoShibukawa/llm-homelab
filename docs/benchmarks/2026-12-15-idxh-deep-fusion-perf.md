# IDXh — ablation of deep fusions and decode

**Date:** 2026-12-15  
**Slice:** T-IDXh  
**Machine:** Apple M3 Max, 48 GB, AC; Metal GPU under `lockf -k /tmp/llmh-pack.lock`.

## Fusions and parity

`idxc_plan` compares the output after 32 prefill tokens and 8 teacher-forced steps
with the `LegacySerial` reference. The production plan, with the indexer, stays at
946 dispatches/token: unfused bit-exact (`bit_diffs=0`) and fused
`rel_l2=2.865e-7`. The dense V9 count is 896 dispatches/token.

| Deep fusion in isolation on top of production | Dispatches | rel_l2 | Gate `<2e-2` |
|---|---:|---:|---|
| Optimized HC read | 946 | 2.865e-7 | PASS |
| QMV quad Q4 | 856 | 2.865e-7 | PASS |
| QSA prep-all | 856 | 2.957e-2 | FAIL |
| Sparse 2-pass attention + gate | 936 | 2.865e-7 | PASS |
| GDN recurrence + norm + gate | 916 | 2.865e-7 | PASS |
| QMV Q8 + HC write | 906 | 3.127e-2 | FAIL |
| MoE deep | 866 | 2.865e-7 | PASS |
| All deep fusions | 606 | 2.065e-2 | FAIL |
| All except QSA prep-all and QMV Q8 + HC write | **736** | **2.865e-7** | **PASS** |

The error is not explained by the observed rounding floor: the variants that
passed have `rel_l2=2.865e-7` (equal to the production fused reference), while
the two problematic fusions in isolation exceed `2e-2`. The production
configuration enables no deep fusion. The smallest plan with proven parity
in this ablation is 736; the `<500` target is still not met.

## Decode

Protocol: Metal release server, `LLMH_QSA_INDEXER=1`, `LLMH_KV_CAP=32768`,
pack `pack-aligned`, port 8112; client
`python3 bench/decode_bench/run_decode.py --port 8112 --ctx 1k 8k 32k --runs 3 --warmup 1`.
Every response completed 64 tokens with `finish_reason=length` and `error=null`.

| Context | Previous decode (IDXf, tok/s) | IDXh samples (tok/s) | IDXh median |
|---|---:|---|---:|
| 1K | 95.936 | 48.892 / 55.303 / 60.638 | 55.303 |
| 8K | 47.523 | 46.330 / 49.169 / 55.430 | 49.169 |
| 32K | 49.940 | 52.508 / 55.428 / 57.091 | 55.428 |

The previous references come from the IDXf round (SSE client, one discard and three
measurements); they are not an alternated A/B with the current client. The production fusions
did not change in this slice, so I do not attribute decode differences to the new code.
Raw IDXh JSON: `/tmp/idxh-decode.json`.

## Gates

- `idxb_sparse`: PASS, sparse×dense `rel_l2=3.633e-3`; pooling `3.987e-6`.
- `idxc_plan`: PASS for production and for the 736-dispatch candidate; unfused
  bit-exact and fused within `2e-2`.
- V9 E2E: PASS. V9 benchmark N=3: dispatches 896; decode
  68.038 / 66.569 / 66.492 tok/s (median 66.569); RSS 0.282 GB,
  median startup 0.081 s.
- `cargo test --workspace` under the lock: exit 0.
- `ratchet.py check`: pre-existing FAIL on `V9.metal.peak_rss_gb` (0.282 vs
  0.265 GB) and `V9.metal.startup_s` (median 0.081 vs ceiling 0.052 s); no
  new metric was changed in the ratchet.

## Round 2 — tensor diagnostics and production selection

The `idxc_plan` replay confirmed the 736-dispatch candidate configuration
(`rel_l2=2.865e-7`) and now prints/asserts it as production via
`FusionConfig::all_enabled()`. Production enables optimized HC read, QMV quad Q4,
sparse attention + gate, GDN recurrence + norm + gate and MoE deep; it leaves QSA prep-all
and QMV Q8 + HC write off.

In-process A/B measurement, no server: identical prefill outside the timer; 64 tokens
per replay; five alternated pairs 946→736, after warming up both
configurations. Median cost per token:

| Configuration | Dispatches | Wall (µs/token) | GPU (µs/token) |
|---|---:|---:|---:|
| V11b | 946 | 15,037.8 | 14,142.7 |
| Production candidate | 736 | 14,761.2 | 13,988.0 |

The candidate cut the wall median by 1.84% and GPU by 1.09% in this replay. I did not
run decode through the server in this round; the integrated measurement is left to
coordination.

The per-layer/tensor diagnostics and the f64 oracles are recorded in
`docs/tasks/_worker_reports/IDXh.md`. Summary: QSA (the flag groups QMV quad Q8 and
prep-all) first diverges at `q_proj` of layer 8, element 2255: serial
`-0.00093460083`, fused `-0.00093078613`; BF16 oracle `-0.00093460083`, with
f64 absolute error `1.84594e-6` serial and `1.96876e-6` fused. Every earlier tensor
and the compared KV/index caches are bit-exact. QMV Q8 + HC write
first diverges at layer 15, QMV output element 86 (`in=4096`, `out=2048`,
`group_size=64`), inherited by three HC streams; the oracle sits on the BF16 boundary
and the fused value is marginally closer to f64. There is no evidence of a
stride/offset or WAR error: it is a one-element f32→BF16 rounding difference,
amplified by the recurrence. Since both fail the end-to-end gate, they stay
off in production. The full combination stays at 606 dispatches with
`rel_l2=2.065e-2`; 736 is the smallest approved configuration and no parity was found
below 500.
