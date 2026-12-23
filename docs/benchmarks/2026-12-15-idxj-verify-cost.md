# 2026-12-15 — IDXj: verify cost and adaptive MTP depth

Machine: M3 Max, on AC power, quiet window (09:43–11:47, −03), with no other GPU process. Base: `a840583`. Full report: `docs/tasks/_worker_reports/IDXj.md`.

## Server (common protocol, port 8114, depth 2, N=3, client median, tok/s)

| Config | 1K | 8K | 32K |
|---|---|---|---|
| base `a840583` (k=2) | 86.9 / 83.7 | 94.8 / 80.3 | — |
| IDXj, fixed k=2 (`LLMH_MTP_ADAPTIVE=0`) | 78.7 / 84.3 | 84.2 / 86.7 | — |
| **IDXj, adaptive (production)** | 67.5 ¹ / **95.6** | 92.2 / **91.9** | **88.5** |

The two rounds of each cell (a / b) alternated the configurations. ¹ Anomaly: GPU verify of 24–26 ms in every run of that process; in round b, ~16 ms.

Cost per emitted token (ms/step ÷ tokens/step, server logs, round b):

| ctx | Base | fixed k=2 | Adaptive |
|---|---|---|---|
| 1K | 11.86 | 11.64 | **10.52** |
| 8K | 12.11 | 11.10 | **10.47** |
| 32K | — | — | 11.03 |

The target (1K ≥ 100, 8K ≥ 95) requires ≤ 10.0 and ≤ 10.5 ms per token. It was not reached.

## Verify r=3, 1K (sum of kernels in isolated replay)

21.30 ms → 19.47 ms:
- router 1.04 → 0.58 ms;
- qmv_wide q8 5.67 → 4.45 ms;
- qmv_wide q4 3.24 → 2.68 ms.

In the concurrent plan the difference stays close to the noise: verify3/decode1 from 1.347 to 1.362 between morning and afternoon, with decode also ~0.35 ms slower in the afternoon. The output is bit-identical to the base (hash `f04a2a63e7bba900`).

## In-process 32K, adaptive

| Prompt | Depth 0 | Adaptive | Tokens/step |
|---|---|---|---|
| `prefill_32k` | 63.0 | 101.2 | 1.97 |
| code (IDXg) | 63.2 | 95.1 | 1.75 |
