---
id: BENCH-2026-12-22-QWEN4-T4-REFS
title: "Qwen4-35B-A3B on a free Colab T4: reference engines, published numbers and research"
type: benchmark
status: draft
layer: "8. Benchmarks & Empirical Performance"
updated: 2026-12-24
---

# Qwen4-35B-A3B on a free Colab T4: references and research

Input for [LH-I002](../../intents/2026-12-22-qwen4-colab-t4/INTENT.md). Every number below
is copied from the source linked next to it, read on 2026-12-22. Nothing here was measured
by us; the first measurement on our own free T4 is [LH-I002-S01](../../intents/2026-12-22-qwen4-colab-t4/S01-measure-and-set-the-bar.spec.md).
Lines marked **estimate** are our arithmetic, not a source.

## 1. The box

| Item | Value | Source |
|---|---|---|
| GPU | Tesla T4 (Turing, `sm_75`), 16 GB GDDR6, 320+ GB/s, 65 TFLOPS FP16 (tensor), 130 TOPS INT8, 260 TOPS INT4, 8.1 TFLOPS FP32, PCIe Gen3 x16, 70 W | [NVIDIA T4 page](https://www.nvidia.com/en-gb/data-center/tesla-t4) |
| Usable VRAM | ~15 GB (ECC), no native bf16 | [CUDA spec §2.1](../specs/2026-12-22-cuda-backend-colab-validation-spec.md) |
| Host RAM | "standard system memory profile" on the free tier; no number published. The CUDA spec cites ~12 GB. | [Colab FAQ](https://research.google.com/colaboratory/faq.html) |
| Disk | Not published | [Colab FAQ](https://research.google.com/colaboratory/faq.html) |
| Session | at most 12 h, idle timeout, limits not published and variable | [Colab FAQ](https://research.google.com/colaboratory/faq.html) |

Consequence: RAM, disk, PCIe and download throughput are unknown on our account. S01
measures them before any design choice depends on them.

## 2. The model

From the [Hugging Face release post](https://raw.githubusercontent.com/huggingface/blog/main/qwen4.md):
~35B main parameters, ~3.8B active per token, plus ~20.5B parameters in the per-layer n-gram
embedding (PLE / "engram"); 40 layers in a 4-layer pattern (3 Gated DeltaNet, 1 Qwen Sparse
Attention); 256 routed experts, top-8 plus one shared expert; hidden size 2048 with four
residual streams; 1M context; MTP drafter; Apache-2.0; BF16 and FP8 checkpoints released.

From our own Mac measurements ([2026-12-20 report](2026-12-20-qwen4-hf-p0-p2.md) §5): with the
q4/g64 pack, a decode step reads ~3.05 GB of dense trunk plus ~0.58 GB of routed experts
(top-8 × 40 layers), ~1.8 GB of experts at verify width 4; the monolithic pack is 21.6 GB and
the PLE sidecar 12.8 GB (CPU mmap, 0.1–0.2 ms per step).

From the [Unsloth GGUF page](https://unsloth.ai/docs/models/qwen4-35b-a3b): the engram alone is
41.0 GB in BF16, 21.8 GB in Q8_0, 15.4 GB in Q5_1, 11.5 GB in IQ4_NL; whole downloads with an
IQ4_NL engram go from 21.3 GB (UD-IQ1_S) through 23.4 (UD-IQ2_XXS), 26.6 (UD-IQ2_M),
28.7 (UD-IQ3_XXS) to 35.2 GB (UD-Q4_K_M). So the main weights (without the engram) are about
12 GB at ~2 bits and about 24 GB at ~4 bits (**estimate**: download minus 11.5 GB).

## 3. Reference engines and their published numbers

### 3.1 On a T4

| Engine, setup | Prefill | Decode | Source |
|---|---|---|---|
| llama.cpp, Qwen4-35B-A3B UD-IQ3_XXS, T4 **High-RAM (~51 GB RAM)**, `cpu-moe` + 8.7 GB GPU expert cache, engram on CPU (mmap, lazy), MTP draft 2, q8_0 KV, FA on, 128K ctx | 273 tok/s (short turn); 190–275 (72–77K ctx) | 41.96 tok/s (1024-token synthetic, solo); 41.5–43.8 (~3K ctx); 29.2–33.5 (72–77K ctx); VRAM 14.2/15.0 GiB | [FakhriF/qwen4-35b-colab-t4-optimized](https://github.com/FakhriF/qwen4-35b-colab-t4-optimized) |
| llama.cpp, Llama 2 7B Q4_0 (3.6 GB of weights), T4 | pp512 1219 (no FA), 1310 (FA) | tg128 46.4 (no FA), 44.0 (FA) | [llama.cpp discussion #15013](https://github.com/ggml-org/llama.cpp/discussions/15013) |
| llama.cpp b11699, Gemma 4 E2B, T4 | not reported | Q4_0 93.6, Q4_K_M 84.1, Q8_0 64.3, BF16 40.0 tok/s | [AWS builder article](https://builder.aws.com/content/3LN86FouUu7Hk2R7IjgUQoLyJzM/performance-vs-quality-gemma-4-e2b-quantization-on-an-nvidia-l4-and-a-tesla-t4) |
| Mixtral-8x7B offloading (LRU expert cache + speculative expert loading, HQQ 4-bit attention, 2-bit experts), free Colab T4 | — | 2.09 tok/s (naive offload 0.66) | [Eliseev & Mazur, arXiv 2312.17238](https://arxiv.org/html/2312.17238v1), Table 2 |

The only published Qwen4-on-T4 number needs ~51 GB of host RAM, which the free profile does
not have (that README itself warns against the 12 GB option). No published number exists for
Qwen4 on the free T4. S01 measures llama.cpp there; that run, not the table above, is the bar.

**Estimate.** llama.cpp's 46.4 tok/s on 3.6 GB per token means ~167 GB/s, about 52% of the
T4's 320 GB/s. Our decode step reads ~3.4 GB if the trunk stays q4/q8 and the experts drop to
~2.5 bits (3.05 + 0.58 × 2.5/4.5). At 52% of peak that is ~49 tok/s; at 70% ~66 tok/s; the
bandwidth ceiling is ~94 tok/s. MTP raised decode 1.7–2.3× on the Mac
([2026-12-20 report](2026-12-20-qwen4-hf-p0-p2.md) §1), so the room above llama.cpp is real
but has to be measured.

### 3.2 Strata (the owner's first target)

Strata is a C++/CUDA engine (MIT) built for large MoE models on small GPUs; the repo already
uses it as a reference ([analysis](../reference/strata-analysis.md)). Its README lists the
NVIDIA RTX 20 series among supported cards and ships three Qwen4-35B-A3B packs: Compact
11.49 GB (12 GiB card), Balanced 22.64 GB (24 GiB), Ultra 28.08 GB (32 GiB); "every pack
starts on a 6 GiB graphics card or a Mac with 16 GiB"
([README](https://raw.githubusercontent.com/Niko1221/Strata/main/README.md)). Its community
benchmarks have no T4 row; the Qwen4 rows on 16 GB cards
([COMMUNITY_BENCHMARKS](https://raw.githubusercontent.com/Niko1221/Strata/main/docs/COMMUNITY_BENCHMARKS.md)):

| Card, host RAM | Quant | Prefill | Decode |
|---|---|---|---|
| Radeon VII 16 GB, 126 GiB | UD-IQ3_XXS, native-experts pack | 478.9 tok/s (4K), 515.1 (16K) | 49.9 tok/s short chat |
| RX 9070 XT 16 GB, 31.6 GB | UD-IQ3_XXS + BF16 MTP sidecar | 2,268 tok/s median at 30K | 142–146 tok/s |
| RX 6900 XT 16 GB, 64 GB | Q6_K derivative | 2,105.5 (4K) | 103.8 chat |

Turing rows exist for other models: 2× TITAN RTX 24 GB (`sm_75`), Flash-Next IQ3_S, 70.9 tok/s
decode and 868.9 tok/s prefill at 4K. How Strata gets there (from its docs, via our
analysis): expert tiers GPU/RAM/file with an adaptive expert cache, misses computed on the
CPU, the PLE table on SSD with direct 4 KiB reads overlapped with layer 0, prefill in large
chunks with the next layer's experts streamed over PCIe, and MTP plus prompt-lookup drafts
chosen by a cost model. Every row above had far more host RAM than the free Colab, so S01
measures Strata on the free T4 itself.

### 3.3 Other GPUs (for scale, not for gates)

| Engine, setup | Prefill | Decode | Source |
|---|---|---|---|
| llama.cpp, UD-Q3_K_XL, RTX 4060 Ti 16 GB, `n-cpu-moe 25`, 1.5 GB expert cache, MTP 2 | ~650 tok/s | ~46 tok/s at 48K ctx, ~42 at 86K | [HF discussion #43](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/discussions/43) |
| llama.cpp, UD-Q4_K_XL, RTX 5090 | — | 174.9 tok/s; 224.0 with MTP depth 1 | [Unsloth](https://unsloth.ai/docs/models/qwen4-35b-a3b) |
| llama.cpp expert cache (`--moe-cache-mib`), 16 GB VRAM | — | 127 tok/s with the cache, 70 without | [Unsloth](https://unsloth.ai/docs/models/qwen4-35b-a3b) |
| vLLM, BF16, MTP 2, one H200 141 GB | ~90 ms TTFT | ~330 tok/s single request | [HF release post](https://raw.githubusercontent.com/huggingface/blog/main/qwen4.md) |
| SGLang, same setup | ~80 ms TTFT | ~260 tok/s single request | [HF release post](https://raw.githubusercontent.com/huggingface/blog/main/qwen4.md) |
| Our engine, Metal, q4 pack, M3 Max | ~690 tok/s (471 tokens) | 65.8 AR; 137.6 MTP3 adaptive; 150.8 with lookup draft | [2026-12-20 report](2026-12-20-qwen4-hf-p0-p2.md) |

vLLM and SGLang do not fit Qwen4 into 15 GB (no BF16/FP8 fit, no expert offload in the
published recipes), and FlashAttention-2 does not support Turing: "Ampere, Ada, or Hopper
GPUs", with a separate `flash-attention-turing` project for a core subset
([flash-attention README](https://github.com/dao-ailab/flash-attention)). On the free T4,
llama.cpp is the engine to beat.

### 3.5 LocalMaxxer (added 2026-12-24, owner's pointer)

[LocalMaxxer](https://github.com/LocalMaxxer/LocalMaxxer) (MIT) is a desktop app for
Qwen4-35B-A3B (chat, agent tools, image and video generation) on its own engine, written from
scratch in Rust and Vulkan, with an Electron interface. Read on 2026-12-24 from its README; no
code of it was run.

| Item | What the README says |
|---|---|
| GPUs | Vulkan only ("doesn't need CUDA or ROCm"); built and benchmarked on AMD Radeon, NVIDIA through the same Vulkan path; Windows and Linux installers; no Apple Silicon yet (CPU kernels are AVX2) |
| Minimum | 4 GB GPU and 8 GB RAM; ideal 8 GB GPU and 32 GB RAM |
| Weights | its own builds at 2, 4, 5 and 8 bits (Compact 2-bit 23.4 GB, Standard 4-bit 32.9 GB) |
| Techniques | hot experts kept in VRAM with a cache re-ranked per chat, cold experts computed on the CPU in parallel with the GPU, PCIe streaming for long prompts, a separate DFlash2 drafter (790 MB) for speculative decoding ("Turbo") |
| Numbers | RTX 3050 8 GB (224 GB/s): 70 tok/s chat, 50 agent, 240 tok/s prefill; the FAQ says Compact 2-bit at 40 tok/s on an 8 GB GPU |

All numbers are self-reported, without prompt length, context, driver or settings, and the
README's tables do not say which rows were measured. The project is small (14 commits).

What it means for LH-I002:

- **A possible third bar.** If its 70 tok/s on a 224 GB/s card holds, the T4 (238 GB/s
  measured) would decode above llama.cpp's 39–43 tok/s, so it could raise the bar R1 and R2
  set. It is not in S01's scope; measuring it on the free T4 needs a Vulkan driver in the Colab
  runtime and a way to run its engine without the desktop interface, neither shown in the
  README.
- **The same levers as Strata and llama.cpp's expert cache:** hot experts on the GPU, misses on
  the host. Two independent engines now point at the GPU expert cache (F2/F3 in the
  [baseline](2026-12-23-colab-t4-baseline.md)) as the way past the CPU-bound offload.
- **DFlash2 drafter:** Strata's help also lists `--draft dflash2`; a second engine using it
  makes it a candidate next to MTP for LH-I002-S07.

### 3.4 How llama.cpp gets its T4 number

From the sources above: weight-only low-bit GGUF quants (IQ2/IQ3 for experts); the engram
kept off the GPU and read from mmap on demand (`-ot per_layer_token_embd=CPU`,
`--lazy-mode on`); a GPU cache of hot experts with the rest on the CPU (`--moe-cache-mib`,
`--n-cpu-moe`); MTP drafts; q8_0 KV; FlashAttention on; and CUDA Graphs for batch-1 decode,
which removed per-kernel launch gaps (up to 1.2× on small models and fast GPUs;
[NVIDIA blog](https://developer.nvidia.com/blog/optimizing-llama-cpp-ai-inference-with-cuda-graphs)).

## 4. Research that maps to our problems

| Problem in the engine | Paper (opened) | Claim | Condition | How it maps to the T4 |
|---|---|---|---|---|
| Model larger than VRAM | Eliseev & Mazur, "Fast Inference of MoE LMs with Offloading" ([arXiv 2312.17238](https://arxiv.org/html/2312.17238v1)) | LRU expert cache + loading next-layer experts early; 3.2× over naive offload on a Colab T4 | batch 1, PCIe-bound | expert residency policy; prefetch with the next layer's router on the current hidden state |
| Same | Pre-gated MoE ([arXiv 2308.12066](https://arxiv.org/abs/2308.12066)) | a gate that picks the next block's experts hides the transfer; ~1.5× over on-demand | needs fine-tuning of the pre-gate | only the idea (predict one layer ahead); we do not retrain |
| Same | Fiddler ([arXiv 2402.07033](https://arxiv.org/abs/2402.07033)) | run missing experts on the CPU instead of copying them; 1.26× single batch | strong host CPU | Colab has few vCPUs (S01 measures); likely loses to PCIe copy, test only if S01 says so |
| Same | HOBBIT ([arXiv 2411.01433](https://www.arxiv.org/abs/2411.01433)) | load a low-precision copy of a cache-miss expert; up to 9.93× over offloading systems | built on llama.cpp, edge devices | mixed precision: hot experts higher-bit in VRAM, cold experts low-bit |
| Same | Survey of MoE inference ([arXiv 2412.14219](https://arxiv.org/pdf/2412.14219)) | taxonomy: offloading, prefetching, caching (LRU/LFU/mixed precision), CPU assist, quantization | — | checklist of options; also AdapMoE, EdgeMoE, ProMoE, MoE-Infinity, SiDA |
| How low expert weights can go | MoQE ([arXiv 2310.02410](https://arxiv.org/html/2310.02410v1)) | expert weights hold to 3-bit without training (−0.3 BLEU) and lose 1.8 BLEU at 2-bit PTQ; dense FFN collapses at 3-bit | a 5.3B MT model, not an LLM | experts lower than the trunk; keep the trunk at 4/8 bits |
| Low-bit weight quality | AWQ ([arXiv 2306.00978](https://arxiv.org/abs/2306.00978)) | protect ~1% salient channels via activation-aware scaling; 4-bit at >3× FP16 speed | calibration data | scaling before quantizing experts |
| Same, below 3 bits | AQLM ([arXiv 2401.06118](https://arxiv.org/abs/2401.06118)) | additive quantization, Pareto-optimal below 3 bits, GPU kernels match FP16 speed | codebook lookup cost | candidate if plain 2-bit loses too much quality |
| Disk-resident weights (engram) | LLM in a flash ([arXiv 2312.11514](https://arxiv.org/abs/2312.11514)) | windowing + row-column bundling; 20–25× over naive GPU loading for models twice the DRAM | flash storage, sparse access | engram rows read from disk with large contiguous reads and a reuse window |
| Attention IO | FlashAttention ([arXiv 2205.14135](https://arxiv.org/abs/2205.14135)) | IO-aware tiling, exact; up to 3× on GPT-2 | — | tiled QSA prefill kernel written for `sm_75` (FA2 does not support Turing) |
| Linear attention layers | Gated DeltaNet ([arXiv 2412.06464](https://arxiv.org/abs/2412.06464), ICLR 2025) | gating + delta rule; hardware-efficient parallel training algorithm | — | 30 of 40 layers; chunked prefill for GDN, fixed-size state in decode |
| KV memory | PagedAttention ([arXiv 2309.06180](https://arxiv.org/abs/2309.06180), SOSP 2023) | paged KV, 2–4× serving throughput | concurrency | later, if we serve more than one slot on the T4 |
| Same | KIVI ([arXiv 2402.02750](https://arxiv.org/abs/2402.02750)) | 2-bit KV (per-channel K, per-token V), 2.6× less peak memory | — | only 10 QSA layers keep KV; matters at long context |
| Decode passes | Speculative decoding ([arXiv 2211.17192](https://arxiv.org/abs/2211.17192), ICML 2023) | 2–3× with the same output distribution | good draft acceptance | MTP already in the engine; on the T4, verify width raises the experts read per pass, so depth is a measured trade-off |

## 5. What this means for LH-I002

1. The free T4 can hold Qwen4 only if the experts drop to ~2–3 bits, or part of them live
   in host RAM with a GPU cache, and the engram stays on disk. Which one wins depends on host
   RAM, PCIe and disk numbers nobody has published for the free tier: S01 measures them.
2. The bar is Strata (first, by the owner's choice) and llama.cpp, both measured by us on
   the same free T4 with the same prompts; then the T4 ceiling (bandwidth for decode, FP16
   tensor-core throughput for prefill). Speed only counts at equal or better quality.
3. The levers, in the order the sources suggest: weights that fit (expert bits, residency
   policy), CUDA Graphs for the decode step, MTP depth tuned for the T4, engram reads from
   disk, then prefill kernels on the FP16/INT8 tensor cores with a tiled attention for `sm_75`.
