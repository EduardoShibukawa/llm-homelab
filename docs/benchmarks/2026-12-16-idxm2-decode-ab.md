# IDXm2 — decode after the new × legacy batched prefill (2026-12-16)

Machine: M3 Max, 48 GiB, on AC power. Binary: HEAD `8fbc360` (`judge-IDXm`). Full report: `docs/tasks/_worker_reports/IDXm2.md`.

## Result

There is no decode regression attributable to the new prefill. A × B (new × `LLMH_IDXM_LEGACY_QSA=1`), paired step by step in the same process (`tests/idxm2_decode_ab.rs::decode_paired`), median of the A/B ratio:

| Ctx | decode M=1, forced tokens | decode greedy | verify k=2 |
|---|---|---|---|
| 1K, A/A control | 1.0145 | 0.995 | 0.989 |
| 1K, A × B (2 runs) | 1.014–1.016 | 0.948–0.991 | 0.996–1.016 |
| 8K, A × B | 0.992 | 1.006 | 0.996 |

## Why the A/B between binaries looked like a regression

- **GPU clock:** 807–1261 MHz across servers on the same afternoon.
- **Effective depth of the adaptive controller:** varies per process.
- **DVFS right after prefill:** the longer legacy prefill leaves the GPU in a higher P-state when decode starts.
- **Different greedy text:** the prefill numerics change the text, and with it the MoE and the acceptance.

With `LLMH_MTP_DEPTH=1` on the server, acceptance is identical between A and B.

## Recommended protocol for differences < 5% in decode

1. Paired per step in the same process (`decode_paired`), with forced tokens for pure cost.
2. A/A control in the same window.
3. On the server, pin `LLMH_MTP_DEPTH=1` and record the clock.
