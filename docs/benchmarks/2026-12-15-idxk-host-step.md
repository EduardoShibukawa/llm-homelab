# IDXk — host cost per speculative step (2026-12-15)

Machine: M3 Max, 48 GiB, on AC power (pmset recorded before each round). Base `641e117` (`judge-IDXij`). Full report: `docs/tasks/_worker_reports/IDXk.md`.

## Change

Deferred GDN rollback (C1). The CB that restores the GDN state after a rejection is committed without waiting; Metal's single queue guarantees it finishes before the trunk's next CB, and every host access to the trunk state goes through `settle_restore()`. The greedy output is bit-identical: hash `56e71f8c2d52a7a1` in the base, in the new one and in the new one with `LLMH_IDXK_SYNC_ROLLBACK=1`.

## Numbers

- Commit per step on the server: 0.21–0.40 ms → 0.014–0.026 ms.
- Time off the GPU per step, in-process: base 0.93–1.66 ms, new 0.75–1.19 ms; the new one is 0.18–0.50 ms lower in all 6 pairs.
- Server, port 8115, median N=3, alternating A/B:

| | 1K | 8K | 32K |
|---|---|---|---|
| base a / b | 94.61 / 79.85 | 92.26 / 88.56 | 90.60 / 92.47 |
| new a / b | 81.19 / 89.92 | 91.35 / 79.70 | 89.58 / 87.45 |

GPU verify per step swung from 15.5 to 21 ms between rounds of the same binary, and this dominates tok/s. The base × new difference stays within the noise.

## Probes (GPU, no pack)

- A committed CB waiting for a flag written by the host never sees it (299/300 timeouts): there is no CPU→GPU gate inside a CB.
- Overhead per CB (commit → end, minus GPU time): 213–324 µs with back-to-back work; 721 µs after 2 ms of idle GPU.
- Waiting on an empty CB: blocking 16–17 µs, spin on `status()` 19 µs, that is, no gain.
- FRSpec with the whole vocabulary: GPU draft 2.3–2.8 ms versus 1.2–1.3 ms with 64K, with the same acceptance.

## Next lever

Fuse the draft into the verify CB, which saves one CB and the idle pause between them (~0.2–0.25 ms per step). It requires the history rows and the PLE gather of the draft rows to be done on the GPU.
