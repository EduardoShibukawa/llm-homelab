---
id: BENCH-2026-12-23-COLAB-T4-BASELINE
title: "Free Colab T4: machine specs, ceiling, references and fit plan for Qwen4-35B-A3B"
type: benchmark
status: draft
layer: "8. Benchmarks & Empirical Performance"
updated: 2026-12-24
---

# Free Colab T4 baseline (LH-I002-S01)

Results of [LH-I002-S01](../../intents/2026-12-22-qwen4-colab-t4/S01-measure-and-set-the-bar.spec.md).
Every number links to the run that produced it; the iteration log with intent, result and
why is in [LOG.md](../../intents/2026-12-22-qwen4-colab-t4/LOG.md). Benchmark JSON stays out
of git; each run prints it as the `LLMH_COLAB_RESULT` annotation of its job. Lines marked
**model** come from `scripts/byte_budget.py`, not from a measurement.

Status: machine specs and R2 measured; R1 (Strata) and R2 run 3 (fourth repetition, G2) pending.

## 1. Machine specs (G1)

Two sessions, [probe 1](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/51125323933)
(2026-12-22 17:38Z) and [probe 2](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/51271283821)
(2026-12-23 06:59Z).

| Field | Probe 1 | Probe 2 |
|---|---|---|
| GPU | Tesla T4, cc 7.5, driver 580.82.07, CUDA 13.0 | same |
| VRAM total / free | 15,360 / 14,913 MiB | 15,360 / 14,913 MiB |
| Host RAM total / available | 12,975 / 11,904 MiB | 12,975 / 11,906 MiB |
| vCPUs | 2 × Xeon @ 2.00 GHz | same |
| Free disk (`/content`) | 252.9 GB | 252.9 GB |
| Device copy (read + write) | 237.7 GB/s | 238.8 GB/s |
| H2D pinned / pageable (256 MB) | 12.30 / 6.32 GB/s | 12.31 / 6.59 GB/s |
| D2H pinned / pageable | 13.07 / 4.19 GB/s | 13.08 / 4.03 GB/s |
| FP16 GEMM 4096³ (tensor cores) | 47.9 TFLOPS | 46.9 TFLOPS |
| Disk sequential read, O_DIRECT, 2 GB | 4,019 MB/s | 4,608 MB/s |
| Disk 4 KiB random read, QD1 | 55,823 IOPS | 56,907 IOPS |

GPU, PCIe and disk repeat within 2% between sessions (disk within 15%). The device copy
reaches 74% of the T4's 320 GB/s data-sheet peak and the GEMM 73% of its 65 TFLOPS.

## 2. Weight source (owner's answer to INTENT question 1)

| Item | Probe 1 | Probe 2 |
|---|---|---|
| `Qwen/Qwen4-35B-A3B` safetensors | 33 shards, 113.6 GB (BF16) | same |
| Download, one 1.78 GB shard | 88.0 MB/s | 154.9 MB/s |
| `hf2pack` build (release, 2 vCPUs) | 173 s | 167 s |
| `hf2pack --quant q4`, that shard | 199.5 MB/s (to 45% of the size) | 221.5 MB/s |

**Per session** (shards converted one at a time, deleted after conversion): download
12.2–21.5 min plus conversion 8.6–9.5 min plus the 3 min build, so **24–34 min** before
the first token, every session. Disk is not a limit (252.9 GB free against ~51 GB of
q4 output plus one 4.6 GB shard in flight). This fits a 12-hour session, so question 1
stays as answered; S02 can still shorten it (section 6).

## 3. Parameters and the T4 ceiling (model)

From the official `config.json` (probe 2) with `byte_budget.py`:

| Part | Parameters |
|---|---|
| Routed experts (256 × 40 layers) | 32.21 B, of which 1.01 B active per token (top-8) |
| Trunk (attention, shared experts, routers) | 1.43 B |
| Embedding / LM head (untied) | 0.51 B / 0.51 B |
| MTP layer | 0.85 B |
| Total main weights | 35.5 B (the release post says ~35B; the engram's ~20.5 B are apart) |

The release post gives ~3.8 B active per token; this count gives 2.9 B (trunk + active
experts + LM head). The gap (hyper-connection and indexer projections, PLE layer) is
small next to the experts and does not change the options below, but it makes the
ceiling an upper bound.

Ceiling at 4.5-bit trunk and 2.5-bit experts, 4K context, with the measured device
bandwidth (238 GB/s) and GEMM throughput (47.4 TFLOPS):

- **Decode:** 1.49 GB read per token, so at most **~160 tok/s** without MTP.
- **Prefill:** 6.6 GFLOP per token, so at most **~7,200 tok/s**.

## 4. References

### R2: llama.cpp

llama.cpp `v1.2.0` built for `sm_75`, FlashAttention on, q8_0 KV, engram on the CPU (mmap,
lazy), MTP draft 2, greedy 256 tokens; median of 3 (tok/s).

| Run | Candidate | Placement | pp512 | pp4096 | tg128 | MTP code edit | MTP prose | PPL | VRAM | RAM |
|---|---|---|---|---|---|---|---|---|---|---|
| [1](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/51273076537) | UD-IQ3_XXS | 13 MoE layers on CPU | 76.0 | 122.0 | 8.0 | 9.0 | 8.2 | 7.522 ± 0.304 | 12.9 GiB | 2.7 GiB |
| [1](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/51273076537) | UD-IQ2_M | 8 MoE layers on CPU | 108.0 | 130.5 | 13.7 | 13.9 | 15.0 | 7.515 ± 0.300 | 12.7 GiB | 2.7 GiB |
| [2](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/51641247795) | UD-IQ2_M | 2 MoE layers on CPU | 132.0 | 143.5 | 28.4 | 36.9 | 37.9 | 7.515 ± 0.300 | 14.5 GiB | 2.7 GiB |
| [2](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/51641247795) | UD-IQ2_M | all experts on CPU + 12.8 GiB GPU expert cache | — | — | — | **38.9** | **42.8** | same file | 14.5 GiB | 2.7 GiB |
| [3](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/51699419869) | UD-IQ2_M | 2 MoE layers on CPU | 116.9 | 140.7 | 28.4 | 40.0 | 38.1 | 7.515 ± 0.300 | 14.5 GiB | 2.6 GiB |
| [3](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/51699419869) | UD-IQ2_M | all experts on CPU + 12.8 GiB GPU expert cache | — | — | — | **40.8** | **42.1** | same file | 14.5 GiB | 2.6 GiB |

Run 1's prompts were 1,038 and 1,370 tokens and its first repetition ran cold; run 2 cuts
them to 512 tokens and drops one warm-up request. Perplexity: `llama-perplexity`, first 16
chunks of 512 tokens of WikiText-2 raw test (zip sha256
`ef7edb566e3e2b2d31b29c1fdb0c89a4cc683597484c3dc2517919c615435a11`).

**R2 = UD-IQ2_M with the GPU expert cache:** 38.9 / 42.8 tok/s MTP decode on the free T4,
the same as the published High-RAM run (~42 tok/s), at about a quarter of the ceiling.
Run 3 repeats the setup with 4 repetitions (G2): medians within 3% of run 2's on decode
(40.8 / 42.1 tok/s with the cache, 40.0 / 38.1 without), prefill 512 is 11% lower (116.9 against
132.0). Decode spreads stay above 5% (tg128 15%, MTP 17–31%), so G2 takes its other branch: the 4
repetitions are recorded. The MTP repetitions alternate between two levels (code edit without the
cache: 43.6, 36.7, 43.4, 36.6), with the same drafts accepted each time (157 of 195), so the
variation is the host's timing, not the model's path. Run 3 also keeps R2's greedy output text
per prompt (the reference of LH-I002-S09's agreement check).

### R1: Strata

Pending: the first session builds Strata and records how its server starts (it has no
one-shot command line); the second measures the Compact pack.

## 5. Fit options (model)

Free VRAM 14.9 GiB, host RAM available 11.6 GiB, PCIe 12.3 GB/s pinned. Bits are
effective (scales included); decode ceilings are bandwidth bounds, not predictions.

| Option | Experts | VRAM | Host RAM | Fits | Decode ceiling |
|---|---|---|---|---|---|
| F1 all in VRAM | 2.5 bits | 12.7 GB | 0.5 GB | yes | 160 tok/s |
| F1 all in VRAM | 3.0 bits | 14.7 GB | 0.5 GB | yes, ~1 GB spare | 153 tok/s |
| F1 all in VRAM | 3.5 bits | 16.7 GB | 0.5 GB | no | — |
| F2 GPU expert cache, all experts in host RAM | 3.0 bits | 15.6 GB | 12.6 GB | no (host RAM) | — |
| F2 | 2.5 bits | 15.6 GB | 10.6 GB | yes, but F1 already holds every expert | — |
| F3 hot experts at 4.5 bits in VRAM (72% of them), 2.5-bit copies for misses | mixed | 15.6 GB | 10.6 GB | yes | 53 / 84 / 118 tok/s at 50 / 80 / 95% hit rate |

The engram stays on disk for all three: one row per token, and the disk does 56K random
4 KiB reads per second.

## 6. Recommendation for S02

Pending R1 and R2 run 2. Provisional reading: **F1 with ~2.5–3 bit experts** is the only
option that keeps every expert byte on the 238 GB/s side; F2 cannot hold 3-bit experts in
11.6 GB of host RAM, and every F3 miss crosses a 12.3 GB/s link, 19x slower than VRAM.
llama.cpp confirms the cost of the host side: 8 of 40 MoE layers on 2 vCPUs decode at 14 tok/s,
2 layers at 28 tok/s, and its GPU expert cache (only misses go to the host) reaches 39–43 tok/s
with MTP, a quarter of the ceiling.
