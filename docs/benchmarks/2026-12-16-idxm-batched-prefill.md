# IDXm — batched prefill with the QSA indexer (2026-12-16)

Machine: M3 Max (05f31e0b530b), on AC, with no other GPU process, GPU under `lockf -k /tmp/llmh-pack.lock`.

`serve` server on port 8116, with `LLMH_QSA_INDEXER=1`, `LLMH_KV_CAP=32768` and MTP depth 2 spec (adaptive). Client `bench/decode_bench/run_decode.py` (T-IDX v1 protocol), 64 tokens, N=3 + 1 warmup per context and server.

- **Base:** `pre-IDXm` = 254a562, built from `git archive`.
- **New:** the IDXm working tree.
- **Clock:** IOReport (`/tmp/idxl/gpufreq.py`), because `sudo`/powermetrics are not available.
- **Peak memory:** `/usr/bin/time -l` (peak memory footprint).

Raw data in `docs/tasks/TASK-003-artifacts/bench_IDXm.json`, per request and with the `spec:` lines (drafted/steps/ms per step).

## A/B 1 — 1K/8K/32K

Order base_a, new_a, new_b, base_b, new_c (32K). MTP seeding through the per-row plan.

| Context | TTFT base | TTFT new | new/base | decode base | decode new |
|---|---|---|---|---|---|
| 1K | 10.03 s | 1.613 s | 0.161 | 92.45 tok/s | 94.82 tok/s |
| 8K | 75.33 s | 11.69 s | 0.155 | 88.20 | 88.12 |
| 32K | 299.3 s | 47.24 s | 0.158 | 94.45 | 90.82 |

- **Clock** (average MHz with the GPU busy): base_a 1120, new_a 1260, new_b 1123, base_b 1154, new_c 1128.
- **Peak memory:** base 19.08 GB; new 18.48–18.50 GB.
- **32K:** 12 requests on 3 new servers, 0 errors, 0 SIGKILL.

## A/B 2 — 1K/8K, after batched MTP seeding

Order base_a, new_a, new_b, base_b.

| Context | TTFT base | TTFT new | new/base | decode base | decode new |
|---|---|---|---|---|---|
| 1K | 9.262 s | 1.378 s | 0.149 | 93.14 tok/s | 94.90 tok/s |
| 8K | 69.40 s | 11.20 s | 0.161 | 98.41 | 89.12 |

- **Clock:** base_a 1292, new_a 1284, new_b 1167, base_b 1075 MHz.
- **New per server:** new_a did 1K in 1.30–1.32 s and 8K in 10.3–10.9 s; new_b did 1K in 1.44–1.45 s and 8K in 11.2–11.9 s.
- **Error in the base:** base_b had 1 incomplete UTF-8 error at the 64-token cut, from the base binary.
- **Peak memory:** base 6.68 GB; new 6.11 GB.

## Decode: ms per step, median summing both A/Bs

| Context | base | new | steps (median) base / new |
|---|---|---|---|
| 1K | 18.56 | 18.41 | 36 / 36 |
| 8K | 18.31 | 18.85 | 37 / 38 |
| 32K | 18.52 | 19.14 | 35.5 / 34 |

The effect at 8K/32K is mixed per server. It is open in the report (`docs/tasks/_worker_reports/IDXm.md` §7.3).

## Breakdown of the new TTFT (trace, before batched seeding)

| Prompt | trunk | MTP seeding |
|---|---|---|
| 1K | 1.47 s | 0.17 s |
| 8K | 11.45 s | 0.25 s |

With batched seeding, seeding 1024 rows drops from 143 to 35 ms of GPU (wall ~166 → ~54 ms) and the MTP cache stays bit-identical.

## Observations

- The spec's absolute targets (1K ≤ 1.5 s, 8K ≤ 10 s, 32K ≤ 45 s) depend on the clock. The main number is the new/base ratio, ~0.15–0.16.
- In an earlier measurement, with a higher clock, the new one did 1.34 / 9.6 / 41.6 s, and the base was also ~20% faster.
