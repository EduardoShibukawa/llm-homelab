# Controlled BF16 Checkpoint — 2026-12-21

Harness: `scripts/ab_ttft.py` (`LLMH_PREFIX_CACHE=off`, `LLMH_BACKEND=metal`,
`LLMH_QSA_INDEXER=1`, `LLMH_MTP_DEPTH=3`, `LLMH_MTP_ADAPTIVE=1`,
`LLMH_LOOKUP_DRAFT=1`, `LLMH_PREFILL_PATH=batched`, `LLMH_BATCH_DECODE=0`,
`LLMH_KV_DTYPE=bf16`, `max_tokens=64`, 5 runs each, GPU under
`lockf -k /tmp/llmh-pack.lock`).

| Context | Runs | TTFT mean | TTFT median | TTFT range | Decode mean | Decode range |
|---|---:|---:|---:|---:|---:|---:|
| **1K** (`1024` target) | 5 | **0.7023 s** | **0.6939 s** | 0.694–0.719 s | **111.72 tok/s** | 108.1–115.2 tok/s |
| **8K** (`8192` target) | 5 | **5.4581 s** | **5.5362 s** | 5.048–5.693 s | **108.72 tok/s** | 106.2–111.4 tok/s |

Notes:
- 8K TTFT improved from the audit baseline (`~7.38 s`) down to **`5.46 s` mean** (**-26%**).
- Decode remains flat between 1K (`111.7 tok/s`) and 8K (`108.7 tok/s`, -2.7%).
- Serve preset restored on `127.0.0.1:8011` with `LLMH_PREFIX_CACHE=exact` (`/health` ok).


## 32K (controlado, PREFIX_CACHE=off, 3 runs, 32 tok)
- TTFT mean **21.471s** (med 21.609s; runs 20.251/21.609/22.554s)
- decode mean **78.3 tok/s** (77.5/81.0/76.2)
- Sem OOM. Serve default bf16 (M3 Max 48GB).
