# IDXl — GPU time variance in the speculative loop (2026-12-16)

Machine: M3 Max, 48 GiB, on AC power; Ollama with no model loaded. Base `5140c27` (`judge-IDXk`). Full report: `docs/tasks/_worker_reports/IDXl.md`.

## Causes

1. **Stuck adaptive depth controller (main).** In the server requests, verify_gpu ≈ 11.6 + 4.7 × drafts/step (ms), with r = 0.85: depth explains ~72% of the variance. The controller is not reset between requests and only re-measures the maximum depth, so it stayed at k=2 (worst on the server prompts) for an entire process.
2. **GPU DVFS (secondary, not controllable).** Under continuous load the governor keeps the GPU in P7/P9, not P13. Verify is ~10–17% slower in P7 than in P13. With 2 ms idle per step the GPU stays 87% in P13 and the decode p99 drops from 17.7 to 14.7 ms, with no gain in the median.
3. **Ruled out:** memory pressure (level 1, 0 swapouts, pageins with no effect on the step), thermal (no pmset warning) and other GPU processes.

## Mitigation

The periodic probe of the `DepthController` now runs the depth that has gone unchosen the longest (`spec.rs`; `LLMH_MTP_PROBE_OTHER=0` reverts to the old one). Validated by E1(b) in `v15_spec`. Identity at fixed depth remains bit-for-bit.

Server, port 8115, median of the 6 measurements (2 alternating rounds × N=3), same binary:

| | 1K | 8K | 32K |
|---|---|---|---|
| old probe | 96.84 | 89.89 | 92.23 |
| **new probe** | **99.30** | **94.67** | **94.69** |
| GPU verify spread across rounds, old / new | 1.4% / 1.7% | 3.4% / 0.3% | 12.0% / 7.8% |

Requests stuck at k≈2: 6 → 3 out of 22. Gates: `v14_verify` PASS (1.278×), `v15_spec` PASS (103.26 tok/s).

## Protocol

Record per request the effective depth (`drafted/steps`) and the GPU verify, and per round the P-state residency and GPU power (`gpufreq.py`, IOReport, no sudo). Compare only rounds with similar depth and residency. Alternating A/B on the same binary, with an env switch, for differences below 5%.
