---
id: BENCH-2026-12-10-DECODE-PRELIM
title: "decode_bench — preliminary 2026-12-10"
type: benchmark
status: approved
layer: "8. Benchmarks & Empirical Performance"
updated: 2026-12-10
---

# decode_bench — preliminary 2026-12-10

Source: `decode_bench_20261210T045143Z_preliminar-v2-servidor-quente.json`.

**Caveat:** MTPLX was not restarted before this round and the decode_bench uses
the same prompt across runs; the decode TTFT (~0.01 s) is prefix cache and does not
serve as a reference. Prefill uses a nonce per run and measures real prefill. The
item 16 reference requires a freshly started server (see `CHECKLIST.md`).

| Variant | decode 1K (tok/s) | TTFT 1K (s) | TTFT 8K (s) | TTFT 32K (s) |
|---|---:|---:|---:|---:|
| thinking off | 92.34 | 0.895 | 6.98 | 35.35 |
| reasoning_effort=low | 100.59 | 0.935 | 7.12 | 41.46 |

- Median of 5 runs after 1 discard; `temperature 0`; 256 tokens in decode.
- Actual prompt tokens: 1,053 / 8,107 / 32,280.
- `/health`: context 65,536, depth 2, thermal nominal, AC power, no other
  server on the port.
- Decode numbers fall in the range of the plan's "110 tok/s"; they do not yet replace
  the reference.
