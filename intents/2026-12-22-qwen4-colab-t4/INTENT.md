---
kind: intent
id: LH-I002
title: "Qwen4-35B-A3B on the free Colab T4, as optimized as we can make it"
state: active          # open | aligning | active | done | dropped
priority: 2            # owner, question 5
requested_at: 2026-12-22
source: "owner chat, 2026-12-22 (cmsg_01UxSukBWj4nVfUtqr2oC2zETS9B4vskp86a7BPUmGRZq7, cmsg_01UxSukBWj4nVfUtqr2oC2zEE2K3bPgxrYvP5E99xVncgw, cmsg_01UxSukBWj4nVfUtqr2oC2zEAkWq5hxXb66NVmEstJiWTg, cmsg_01UxSukBWj4nVfUtqr2oC2zEMW7G6g9oLo3BT3LAQzHPHU, cmsg_01UxSukBWj4nVfUtqr2oC2zEADMGVUTKrNhXJvfHZj5y5E)"
milestones:            # only group SPECs, for progress summaries
  - id: M1
    title: "measure the box and set the bar"
    specs: [LH-I002-S01, LH-I002-S09]
  - id: M2
    title: "first tokens on the T4"
    specs: [LH-I002-S02, LH-I002-S03, LH-I002-S04, LH-I002-S05]
  - id: M3
    title: "beat the reference"
    specs: [LH-I002-S06, LH-I002-S07, LH-I002-S08]
updated: 2026-12-22
---

# LH-I002 — Qwen4-35B-A3B on the free Colab T4

> Read with [`docs/INTENT.md`](../../docs/INTENT.md) (direction, merge, `pause`, secrets) and
> [`intents/README.md`](../README.md) (format, approval, executor).

## Goal

Run Qwen4 on Colab now, with as many optimizations as we can make, trying to beat the
inference engines we know: understand how they got their numbers, read their docs and the
research papers, and use them to solve the engine's problems. *(owner, 2026-12-22)*

Develop it the way we already work: one step at a time, each iteration measured and checked
against the previous one, writing down the intent, the result and the why. The architecture
is good today; refactor when needed and consider design patterns. *(owner, 2026-12-22)*

It has to move in parallel with M2b (LH-I001); if the code does not allow that, refactor it
without losing performance. *(owner, 2026-12-22)*

Reference to beat on CUDA: Strata's metrics first, then optimize until we reach the T4's
ceiling. The free T4 shows which GPU it is and how much memory it has, so we get the
machine's specs. *(owner, 2026-12-22, cmsg_01UxSukBWj4nVfUtqr2oC2zEADMGVUTKrNhXJvfHZj5y5E)*

## For whom

The owner: Qwen4 on our own engine without the Mac, on the free GPU anyone can get, and a
second backend that keeps the engine honest about its design.

## Context

- **CUDA backend started.** C0 (Linux build, #8) is on `main`; C2 (crate `cuda`, NVRTC, the
  4-bit GEMV at 0 ULP on a real T4, the `cuda (Colab T4)` workflow that the Mac runner uses
  to drive the official Colab CLI) merged in #10 (2026-12-22). Plan:
  [CUDA spec](../../docs/specs/2026-12-22-cuda-backend-colab-validation-spec.md).
- **That spec says the full model does not fit the free T4** (§1, §3.4) and puts end-to-end
  decode on a ≥ 24 GB paid GPU (C5, C6). This INTENT replaces that: the research shows two
  ways to fit, low-bit experts (~12 GB of main weights at ~2 bits) and a GPU expert cache
  with the rest in host RAM, with the engram (PLE table) on disk. Question 6.
- **References and research:** [2026-12-22 research note](../../docs/benchmarks/2026-12-22-qwen4-t4-references-and-research.md).
  - **Strata** (C++/CUDA, MIT; already a reference here, [analysis](../../docs/reference/strata-analysis.md)):
    built for MoE on small GPUs (expert tiers, expert cache, PLE table on SSD, MTP +
    lookup drafts). Its Qwen4 "Compact" pack is 11.49 GB, made for a 12 GiB card. Its
    community benchmarks have no T4 row; the closest 16 GB rows are a Radeon VII
    (IQ3_XXS, 478.9 tok/s prefill at 4K, 49.9 tok/s decode) and an RX 9070 XT (IQ3_XXS,
    ~2,268 tok/s prefill, 142–146 tok/s decode), both with ≥ 31 GB of host RAM.
  - **llama.cpp** on a T4: ~42 tok/s decode and ~273 tok/s prefill, but on a High-RAM
    runtime with ~51 GB of host RAM.
  - No number exists for the free profile (~12 GB RAM, disk not published).
- **On the Mac** the same model runs at 65.8 tok/s AR and 137.6 tok/s with MTP3 adaptive
  ([2026-12-20 report](../../docs/benchmarks/2026-12-20-qwen4-hf-p0-p2.md)); kernels,
  blocks, plans and strategies live in `gpu` and are Metal-only.

## Done when

- [ ] **Runs:** text generation from Qwen4-35B-A3B on the free Colab T4 with our engine
      (CUDA), batch 1, prompts up to 32K tokens, greedy output deterministic across two
      runs. *(S05)*
- [ ] **Machine specs and ceiling recorded:** GPU, VRAM, host RAM, disk, PCIe, device
      bandwidth and FP16 tensor-core throughput of the free box, and from them the T4 ceiling
      for decode (bytes per token ÷ bandwidth) and prefill (FLOPs per token ÷ throughput).
      *(S01)*
- [ ] **Bar measured, not copied:** on the same free T4, measured by us, 3 repetitions:
      **R1 = Strata** (owner's first target) and **R2 = llama.cpp** (prefill, decode,
      VRAM/RAM peaks, perplexity where the engine has a tool for it). *(S01)*
- [ ] **Quality first:** our perplexity on the same text ≤ R2's, and greedy top-1 agreement
      with our Mac engine on a fixed prompt set ≥ the references' where they can be
      measured. Speed only counts with this met. *(S05; question 2)*
- [ ] **Beats the references:** decode and prefill (4K prompt) ≥ 1.1× R1 first, and
      ≥ 1.1× R2, medians of 3, same prompts, same session. Stretch: decode ≥ 1.5× the
      faster reference. *(S07, S08; question 3)*
- [ ] **Toward the ceiling:** after that, S07 and S08 keep iterating and report each
      result as a percentage of the T4 ceiling; a loop stops when two iterations in a row
      each gain under 3%, or when you stop it. *(S07, S08)*
- [ ] **Every iteration recorded:** intent (hypothesis and source), change, result (numbers,
      run link), why, decision, in [`LOG.md`](LOG.md) and the PR's Decision section.
- [ ] **Parallel with M2b:** no LH-I002 PR edits a file that an open M2b PR edits; where
      the CUDA engine needs code that lives in the Metal crate, it is moved out first, with
      the Mac's identity hashes unchanged and decode not slower. *(S01 map, S06)*
- [ ] **Architecture decided on purpose:** an ADR for how the CUDA engine sits next to the
      Metal one, with the patterns used and why; later refactors cite it. *(S01, then as
      needed)*

## Gates

| Gate | Command or job | Where | Limit |
|---|---|---|---|
| Box probe | `cuda (Colab T4)`, `job=probe` | Colab via Mac runner | all fields measured |
| References R1 (Strata), R2 (llama.cpp) | `cuda (Colab T4)`, `job=ref-strata`, `job=ref-llamacpp` | Colab via Mac runner | 3 reps, spread ≤ 5% |
| Kernel and block parity | `cuda (Colab T4)`, `job=parity` | Colab via Mac runner | T0/T1/T2 tiers vs the CPU oracle |
| Quality | perplexity + top-1 agreement (S05 defines the job) | Colab + Mac runner | perplexity ≤ R2; top-1 agreement ≥ R1 and R2 where measured |
| Speed A/B | `cuda (Colab T4)`, `job=bench`, A and B alternated in one session | Colab via Mac runner | SPEC rule, 3 reps |
| CI | `engine-linux`, `secret-scan` | cloud | green |

## Constraints

- **No money.** Only the free T4. No High-RAM, no compute units, no paid GPU.
- **Free Colab rules** ([CUDA spec §2.2](../../docs/specs/2026-12-22-cuda-backend-colab-validation-spec.md)):
  on demand only, no SSH, tunnel or server inside Colab, the runtime stops at the end of
  every job, nothing scheduled. One Colab job at a time.
- **Parity does not bend.** Kernels match the CPU oracle at their declared tier; a lossy
  change (low-bit experts, tensor cores) passes the quality gate instead of loosening a tier.
- **Process** (owner): one hypothesis per iteration, behind an `LLMH_*` flag; A/B on the T4
  with the previous best as A; promote only with a measured gain and no regression beyond
  the SPEC's limit; write down intent, result and why.
- **Architecture** (owner): the current layering ([ADR 006](../../docs/ADRs/006-engine-layered-runtime.md))
  stays; refactor when a SPEC needs it, with the reason and the pattern written down. No
  abstraction for one user.
- **Parallel with M2b** (owner). Each LH-I002 SPEC lists the paths it may edit. Today the
  split is clean: M2b edits `engine/crates/gpu` (KV, batch, paged KV) and
  `engine/crates/server` (admission, prefix cache, metrics) and the bench scripts; S01–S05
  edit `engine/crates/cuda`, `scripts/colab/`, the `cuda (Colab T4)` workflow,
  `scripts/byte_budget.py` and the `hf2pack` binary, and only read `model`, `loader` and
  `tokenizer`. The one overlap ahead is S07: MTP on the T4 needs the backend-neutral logic in
  `gpu/src/spec/` (`policy`, `depth`, `math`, `lookup`, ~1,900 lines that never touch
  Metal but only compile on macOS). S06 moves it to a neutral crate first, when no M2b PR
  touches those files.
- **Metal stays untouched** unless a SPEC says otherwise; any shared change is bit-identical
  on the Mac and does not slow it down.
- No secrets, IPs, hostnames, ports or home paths in files, PRs or job logs; weights and
  benchmark JSON stay out of git.

## Non-goals

- Vision, multi-slot serving, the HTTP server inside Colab.
- Bit-identity with the Metal engine (the oracle is the reference, as in the CUDA spec).
- Training or fine-tuning anything (for example a pre-gate).
- Changing the Mac production path.

## Assumptions

- The free tier keeps giving us a T4 through the Colab CLI (it did on 2026-12-22).
- Host RAM is ~12 GB and the disk can hold the engram; S01 checks both.
- HF downloads inside Colab and `hf2pack` on the Colab CPU are fast enough to build the
  pack every session; S01 checks.
- Strata's Compact pack starts on the free box (12 GiB card target, host RAM unknown); S01
  checks, and records the error if it does not.

## Open questions

| # | Question | Blocking | Answer |
|---|---|---|---|
| 1 | Where do the weights come from in each Colab session? (a) the official HF checkpoint, converted in the session; (b) a T4 pack we build once and keep in a Hugging Face repo of yours (needs your account and a token in Colab Secrets); (c) Google Drive (15 GB free: main weights fit, the engram does not). S01 measures download and conversion time and recommends one. | yes for S02 | Same as on the Mac: the official checkpoint converted with `hf2pack` in the session. *(owner, 2026-12-22, cmsg_01UxSukBWj4nVfUtqr2oC2zEADMGVUTKrNhXJvfHZj5y5E)* If S01 finds it too slow or too big for the free disk, this comes back to you with the numbers. |
| 2 | Quality bar: our perplexity ≤ the reference's and top-1 agreement with the Mac engine ≥ the reference's. OK? | yes for S05 | OK. *(owner, 2026-12-22, same message)* |
| 3 | Speed bar: firm ≥ 1.1× the reference on decode and 4K prefill; stretch 1.5× on decode. OK? | yes for S07 | OK; Strata's metrics are the first target, then optimize until the T4's ceiling. *(owner, 2026-12-22, same message)* |
| 4 | Scope: text only, batch 1, up to 32K tokens. OK, or do you want longer context or more slots? | no | OK. *(owner, 2026-12-22, "Ok para tudo", cmsg_01UxSukBWj4nVfUtqr2oC2zEQ92mcGpnDp6PbEkCxHS3ZP, confirmed for this INTENT in cmsg_01UxSukBWj4nVfUtqr2oC2zEQWPMjGLgtxmPqheANUXydb)* |
| 5 | Priority 2, in parallel with M2b (LH-I001), as you asked? Colab jobs do not use the Mac GPU, but they share the runner queue (one job at a time). | no | Parallel OK. *(owner, 2026-12-22, same message; cmsg_01UxSukBWj4nVfUtqr2oC2zEAkWq5hxXb66NVmEstJiWTg, cmsg_01UxSukBWj4nVfUtqr2oC2zEMW7G6g9oLo3BT3LAQzHPHU)* |
| 6 | This INTENT replaces the CUDA spec's "full model does not fit the free T4" and the ≥ 24 GB plan for C5/C6. S01 updates that spec to point here. OK? | yes for S01 | OK. *(owner, 2026-12-22, same message)* |
| 7 | Free Colab budget: one session per iteration (A and B in the same session), at most 4 sessions a day, stop for the day on a quota error. OK? | no | OK. *(owner, 2026-12-22, same messages as question 4)* |

## SPECs

| SPEC | Title | State | Depends on |
|---|---|---|---|
| [LH-I002-S01](S01-measure-and-set-the-bar.spec.md) | Measure the free T4 and its ceiling, set the bar with Strata and llama.cpp, decide fit and architecture | approved | — |
| LH-I002-S02 | T4 pack: weights that fit (expert bits and residency), built from the source chosen in question 1; loader into VRAM, pinned host RAM and disk | sketch | S01 |
| LH-I002-S03 | CUDA kernels for every block, synthetic data, at their tiers (CUDA spec C3) | sketch | S01 |
| LH-I002-S04 | Real-layer parity on the T4 with layers from the T4 pack (CUDA spec C4) | sketch | S02, S03 |
| LH-I002-S05 | First tokens: end-to-end greedy decode and prefill, quality gate vs R1 and R2 | sketch | S04 |
| LH-I002-S06 | Refactor: move the backend-neutral speculative logic (`gpu/src/spec/` `policy`, `depth`, `math`, `lookup`) to a neutral crate that `gpu` and `cuda` both use. Gates: Metal identity hashes (`idxk_spec_identity`, `idxj_verify_identity`) unchanged, `engine (Mac GPU)` green, `llmh bench` decode and TTFT A/B vs `main` within 2%, 3 reps | sketch | S05 |
| LH-I002-S07 | Decode speed loop: CUDA Graphs, expert residency and prefetch, MTP depth for the T4, engram reads | sketch | S06 |
| LH-I002-S08 | Prefill speed loop: FP16/INT8 tensor-core GEMMs, tiled QSA attention for `sm_75`, chunked GDN | sketch | S05 |
| [LH-I002-S09](S09-localmaxxer-reference.spec.md) | Measure LocalMaxxer on the free T4 as a third reference (R3), after Strata (owner, 2026-12-24) | questions | S01 |
