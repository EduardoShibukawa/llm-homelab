# IDXi — host overhead in server decode (2026-12-15)

Full report: `docs/tasks/_worker_reports/IDXi.md`, section "Fase 2".

## Protocol

- Common T-IDX: release `serve` with `LLMH_BACKEND=metal LLMH_QSA_INDEXER=1 LLMH_KV_CAP=32768`, aligned pack and `lockf`.
- Client: `bench/decode_bench/run_decode.py --port 8113 --runs 3 --warmup 1`, 64 tokens, with nonce.
- Quiet machine (MTPLX unloaded), on AC, with a 60 s pause between takes.
- Base `2b96962` and new (IDXi phase 2) were alternated.
- The PLE sidecar was between 4% and 13% resident in the page cache.

## Result (median N=3, tok/s)

| Context | base `2b96962` | IDXi phase 2 |
|---|---:|---:|
| 1K depth 2 | 53.0 (51.8 / 53.0 / 63.0) | **84.0** (85.6 / 83.8 / 84.0) |
| 1K depth 0 | 52.3 (49.5 / 52.3 / 55.3) | **68.4** (69.0 / 68.4 / 67.6) |
| 8K depth 2 | 61.2 (78.8 / 61.2 / 36.9) | **79.0** (79.0 / 78.2 / 94.3) |
| 32K depth 2 | — | **74.3** (84.9 / 71.7 / 74.3) |

## Cause and fix

- **Cause:** the gather of the PLE n-gram sidecar (12.8 GB via mmap) touched cold SSD pages serially, at about 0.19 ms each. That came to 48 pages per AR token and 144 per verify, or 3 to 17 ms per step.
- **Fix:** `madvise(MADV_WILLNEED)` of all pages before the gather. The gather dropped to 0.2–0.6 ms.
- **Smaller gains:**
  - greedy sampler without the f64 vocabulary rows: 1.0 → 0.35 ms/token;
  - verify encode overlapped with the draft: −0.57 ms/step.

## Remaining limit

- The 3-row verify costs 18–21 ms of GPU.
- With 1.8–2.1 tokens/step, this leaves the server at about 97 tok/s even with zero host.
- To reach 100 (1K) and 95 (8K), it takes:
  - verify ≤ 16 ms of GPU, or
  - acceptance ≥ 2.2 tokens/step.
