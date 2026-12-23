# Formal decode/TTFT checkpoint (2026-12-21, M3 Max 48GB, AC)

Conditions: default serve (`make serve PORT=8011`), `LLMH_PREFIX_CACHE=off`, prompts varying by seed, AC power. Harness: `scripts/ab_ttft.py`.

## 1K (5 runs, 64 tok)
- TTFT mean **0.687s** (med 0.688s)
- decode mean **103.0 tok/s**

## 8K (5 runs, 64 tok)
- TTFT mean **5.075s** (med 5.031s)
- decode mean **100.0 tok/s**

## 32K (3 runs, 32 tok)
- TTFT mean **23.202s** (med 23.644s)
- decode mean **77.4 tok/s**
- No OOM.

Notes: baseline audit 8K TTFT ~7.38s; this checkpoint 8K 5.08s (-31%). Thermal variation observed at 32K vs the previous checkpoint (21.47s).
