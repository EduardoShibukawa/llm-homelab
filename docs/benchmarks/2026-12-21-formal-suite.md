# Formal decode/TTFT checkpoint (2026-12-21, M3 Max 48GB, AC)

Condições: serve default (`make serve PORT=8011`), `LLMH_PREFIX_CACHE=off`, prompts variando por seed, AC power. Harness: `scripts/ab_ttft.py`.

## 1K (5 runs, 64 tok)
- TTFT mean **0.687s** (med 0.688s)
- decode mean **103.0 tok/s**

## 8K (5 runs, 64 tok)
- TTFT mean **5.075s** (med 5.031s)
- decode mean **100.0 tok/s**

## 32K (3 runs, 32 tok)
- TTFT mean **23.202s** (med 23.644s)
- decode mean **77.4 tok/s**
- Sem OOM.

Notas: baseline audit 8K TTFT ~7.38s; este checkpoint 8K 5.08s (-31%). Variação térmica observada em 32K vs checkpoint anterior (21.47s).
