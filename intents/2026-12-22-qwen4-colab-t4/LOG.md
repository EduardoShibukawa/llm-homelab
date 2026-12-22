# LH-I002 iteration log

One entry per measured step, newest last. Numbers link to the run that produced them;
benchmark JSON stays out of git.

```markdown
## <date> — <SPEC> — <short name>
- Intent: the hypothesis, and the paper, engine or profile it comes from.
- Change: what differs between A and B (flag `LLMH_*`, commit).
- Run: workflow run link; session fingerprint (GPU, driver).
- Result: A and B medians of 3, delta, quality gate.
- Why: what the counters or the profile say about the result.
- Decision: promote | keep behind the flag | discard; what comes next.
```

## 2026-12-22 — LH-I002-S01 — probe, session 1 of 2
- Intent: measure the free T4 box before any fit or speed choice (SPEC scope items 2 and 3).
- Change: none (measurement only), `scripts/colab/probe.py` at `ac04809`.
- Run: [cuda (Colab T4) probe (lh-i002-s01-probe1)](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/51125323933), started 17:38Z; Tesla T4, cc 7.5, driver 580.82.07, CUDA 13.0.
- Result: VRAM 15,360 MiB (14,913 free); host RAM 12,975 MiB (11,904 available); 2 vCPUs (Xeon 2.00 GHz); 252.9 GB free disk. Device copy 237.7 GB/s; H2D 12.3 GB/s pinned, 6.3 pageable; D2H 13.1 pinned, 4.2 pageable; FP16 GEMM 4096³ 47.9 TFLOPS. Disk (O_DIRECT, 2 GB file): 4,019 MB/s sequential, 55,823 IOPS at 4 KiB QD1. Official checkpoint `Qwen/Qwen4-35B-A3B`: 33 safetensors shards, 113.6 GB (BF16). One 1.78 GB shard downloaded at 88.0 MB/s; `hf2pack` build 173 s, conversion 8.9 s (199.5 MB/s) to 0.80 GB.
- Why: the 113.6 GB BF16 download dominates the weight time: about 22 min of download plus 10 min of conversion per session at these rates, if shards are converted one at a time (disk is not the limit). Host RAM leaves ~11.6 GB for pinned expert copies (F2).
- Decision: all fields non-null (G1 half met). Probe 2 at another time of day; the per-session weight time and the F1/F2/F3 table go to the results doc (task 8).
