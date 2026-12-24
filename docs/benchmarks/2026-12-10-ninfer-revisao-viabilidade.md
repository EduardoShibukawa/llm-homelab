---
id: BENCH-2026-12-10-NINFER-VIABILIDADE
title: "ninfer (Neroued/ninfer) — feasibility review as an inference engine reference"
type: benchmark
status: approved
layer: "8. Benchmarks & Empirical Performance"
updated: 2026-12-10
---

# ninfer (Neroued/ninfer) — feasibility review as an inference engine reference

Date: 2026-12-10
Author: Buffy (freebuff)

## What it is

`Neroued/ninfer` is a **native C++/CUDA** inference engine, single-GPU, for an explicit set of model checkpoints (mainly Qwen and GLM variants), served through a local CLI or OpenAI- and Anthropic-compatible HTTP.

Unlike MLX/oMLX/MTPLX (Apple Silicon, Metal), ninfer is built on CUDA and is **usable only on NVIDIA hardware**: RTX 5090 (`sm_120a`) or DGX Spark (`sm_121a`). The repo also ships a Docker build container (`docker build --tag ninfer:local .`) and per-hardware/model deployment TOML configuration.

Source: https://github.com/Neroued/ninfer

## Supported models (selection relevant to our scope)

- **Qwen4-35B-A3B** (Qwen4 MoE) — RTX 5090 with resident experts + Host RAM PLE (single-device) or 1 DGX Spark with resident weights + Device PLE. Supports MTP or DFlash2 as the speculative backend.
- **Qwen3.6-35B-A3B** — RTX 5090, resident or CPU expert offload; MTP or DFlash with companion weights.
- Also: Qwen3.6/3.8-27B, GLM-5.3-Flash, Inkling-2-Mini.

## Qwen4-35B-A3B artifact and representation

- **Artifact**: `Qwen4-35B-A3B-NInfer` (Hugging Face `neroued/Qwen4-35B-A3B-NInfer`), single-file **v3 of ~31.86 GiB**.
- Calibration: **W4A4 NVFP4 routed MoE experts** (`AllowA4`) + **FP8 row-scaled linear/shared/embedding/Main** + **NF4 10M-row PLE table (~10.73 GiB)** + Vision encoder + **native 1-layer MTP** + (optional) Q4 proposal head + 5-layer causal sliding-window **DFlash2 draft model** (block_size=8, sliding_window=2048, mixed Q8/BF16).
- Toc: tokenizer + chat template (`qwen4.jinja`) + generation config + PLE hash controls + embedded image/video configs. Extension `.ninfer`.
- The `ple_placement = "auto"` placement on the RTX 5090 puts the PLE table in Host RAM for **zero MoE expert CPU offload** on the 32 GiB card.

Source: https://github.com/Neroued/ninfer/blob/master/model-cards/Qwen4-35B-A3B-NInfer/README.md

## Deploy and API

- TOML configurations in `examples/configs/` (e.g. `rtx5090-qwen4-35b-a3b.toml`): RTX 5090, context limit 262,144, active requests 8, speculation DFlash2 (K=7).
- OpenAI/Anthropic-compatible HTTP service; also the `ninfer` and `ninfer-serve` CLIs (RTX 5090 release binary).
- Features: CUDA Graph decode, speculative decoding, shared-prefix caching, resident-request capacity, vision, tools, constrained output, offline perplexity scoring.

Source: https://github.com/Neroued/ninfer/blob/master/docs/cli.md and `examples/configs/README.md`

## Declared numbers (RTX 5090, zero MoE expert CPU offload, measured on 2026-12-05)

- **DFlash2 K=7 decode saturation (structured JSONL decode)**: 1,288.6 tok/s at C=1; 9,197.5 tok/s at C=32 (acceptance 79.3–92.1%, scaling 7.14×).
- **C++ copy-edit saturation**: 860.3 tok/s at C=1; 6,210.5 tok/s at C=32 (scaling 7.22×).
- **Corpus 75-request makespan (fixed corpus)**: 661.5 tok/s at C=1 (subsets: Code 859.0 tok/s, Structured 993.7 tok/s); 1,993.6 tok/s at C=8 (2.97× makespan speedup).
- **DGX Spark (one Spark)**: DFlash2 K=7 for Qwen4-35B-A3B, see the performance page `performance/qwen4-35b-a3b.md`.

Source: https://github.com/Neroued/ninfer/blob/master/docs/performance/qwen4-35b-a3b.md

## Our baseline (signposting for context contrast)

In our local bench (Apple Silicon, MTPLX/oMLX, Qwen4-35B-A3B-MTPLX-Bare-Speed, `model_type=qwen4_moe`, thinking high, cold):

- Decode s2_kv_wal: ~125–144 tok/s (samples in this pilot: 125.0 / 127.4 / 138.9 / 144.3 tok/s); adopted sliced reference session of ~101 tok/s (off) and ~88–89 tok/s (thinking low); thinking high measured cold ~84.9 tok/s (token for the gate timeout).
- Context: our goal is **correctness + timing in the pi harness** with low operating cost on Apple HW — ninfer focuses on **NVIDIA throughput on CUDA**.

## Feasibility as a gate arm (now)

**At this moment: not viable for active integration into the gate.**

Reasons:

1. **Platform**: ninfer depends on CUDA and requires NVIDIA hardware (RTX 5090 or DGX Spark). Our machine is Apple Silicon; there is no MLX/CUDA port and no possible execution here.
2. **Artifact**: the ninfer artifact is a converted representation of the checkpoint (NVFP4 + FP8 + PLE + DFlash2), not our MTPLX pack (`Youssofal–Qwen4-35B-A3B-MTPLX-Bare-Speed`, model_type qwen4_moe). To compare the "same model" we would need to convert the BF16 Qwen4-35B-A3B checkpoint to the ninfer artifact or download Neroued's artifact and run it on NVIDIA — which we do not have.
3. **Service**: since it is served over OpenAI-/Anthropic-compatible HTTP, it could be a gate arm (like MTPLX). But it would require (a) an NVIDIA GPU + an engine build, (b) the artifact available, (c) an |arm| wrapper in `run_gate.py` able to talk to the endpoint with a suitable model field. That is additional infrastructure work.

## Value as an external reference

Useful as an **external reference point for SOTA throughput on different hardware**, to document in the docs that Qwen4-35B-A3B MoE on CUDA Blackwell + DFlash2 reports up to ~860–1289 tok/s C=1 (and scaling up to 6200–9197 tok/s with C=32) — to put it in context, not to invalidate our gate, since goals and infrastructure differ. Our gate measures timing/correctness on Apple Silicon for the plan's purpose (the decision on whether or not to implement our own engine). ninfer does not replace our local benchmark and does not take part in the gate for now.

## If we want to investigate ninfer later

Minimum work to bring it into the bench plan (if an NVIDIA GPU is available, for example a DGX Spark in staging, or on another machine):

1. Get access to NVIDIA hardware (RTX 5090 or DGX Spark) with the appropriate CUDA driver (RTX 5090: CUDA 13.4; DGX Spark: sm_121a).
2. Download the ninfer build/release (binary or Docker build `ninfer:local`) + the artifact `Qwen4-35B-A3B-NInfer` (~31.86 GiB) — from Hugging Face `neroued/Qwen4-35B-A3B-NInfer` (artifact ID 43b22931feef47d8a8ad5ea9fd6f37fb).
3. Serve with the `rtx5090-qwen4-35b-a3b.toml` configuration (or the equivalent for DGX Spark), exposing the OpenAI-compatible HTTP endpoint.
4. Adapt/add an arm in `run_gate.py` (for example `--arm ninfer`) with:
   - the ninfer endpoint's base_url,
   - ninfer's model identifier for the `model` field in pi (e.g. `ninfer/qwen4-35b-a3b` — to be confirmed with the engine's API),
   - sampling keeping `--effort high` and thinking high for comparability with our protocol.
5. Define the artifact comparability policy:
   - If the intent is to measure the **same checkpoint**, convert the BF16 `Qwen/Qwen4-35B-A3B` with ninfer's conversion tool (`python3 -m tools.convert --model ... --recipe qwen4_35b_a3b_a16 --components text,vision,mtp,dflash2 --proposal`) and generate the local artifact; but that requires active offline calibration and is heavy work.
   - If the intent is to measure an **external reference artifact**, use Neroued's artifact as it is, with the caveat that it is a different representation (NVFP4/FP8/etc.) — and document that difference in the limitations.
6. Run the **cold protocol** with a clean session-bank and measure cold (ASR-001 L87), with the same `n` and seed logic we use for MTPLX (pilot N=6 → final N after the scope decision).
7. Document in `docs/benchmarks/` with the same format, and record it as an alternative reference arm to MTPLX.

## Current decision (documented)

**Keep ninfer as a documented external strategic reference, without integrating it, without changing the engine's livebench/scenario, and it does not take priority over the current gate.** We bring it into the lab as a possible future arm in case there is NVIDIA hardware, without blocking the ongoing N=6 pilot or the MTPLX summary.

## References

- Repo: https://github.com/Neroued/ninfer (reviewed commit `22fefbb3784a7416c15b3995a0c1365311b95777`; performance docs for Qwen4-35B-A3B)
- Qwen4-35B-A3B artifact model card: `model-cards/Qwen4-35B-A3B-NInfer/README.md`
- Performance: `docs/performance/qwen4-35b-a3b.md` and `docs/performance.md` (DGX Spark)
- CLI/docs: `docs/cli.md`, `examples/configs/README.md`, `docs/weight-conversion.md`
