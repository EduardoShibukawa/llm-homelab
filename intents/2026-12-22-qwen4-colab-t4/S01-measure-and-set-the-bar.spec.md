---
kind: spec
id: LH-I002-S01
intent: LH-I002
milestone: M1
title: "Measure the free T4 and its ceiling, set the bar with Strata and llama.cpp, decide fit and architecture"
state: running         # draft | aligned | approved | running | blocked | done | dropped
exec: duet
priority: 2
depends_on: []         # PR #10 (workflow `cuda (Colab T4)` and run.sh) merged 2026-12-22
needs_mac: true        # Colab jobs are dispatched by the Mac runner; the Mac GPU is not used
draft: S01-measure-and-set-the-bar.draft.md
source: null
approval:
  by: owner
  at: 2026-12-22T16:30:17Z
  spec_hash: d031b88a835a7dc1ed0dc5371ad75618f6f425693fddf7d61577db06fe2bb8be
  evidence: chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEQWPMjGLgtxmPqheANUXydb
  quote: "Sim, vale para as duas"   # reply to "Esse \"ok para tudo\" vale também para as outras duas: ... e \"aprovo a S01\" do qwen4 (#18)?" (cmsg_01UxSukBWj4nVfUtqr2oC2zEWSssVags2K3LiNK1gcf3yb), which followed the owner's "Ok para tudo" (cmsg_01UxSukBWj4nVfUtqr2oC2zEQ92mcGpnDp6PbEkCxHS3ZP)
owner_only: true   # changes a workflow; dispatched through the owner's Mac runner
pr: https://github.com/EduardoShibukawa/llm-homelab/pull/26
updated: 2026-12-22
---

# LH-I002-S01 — Measure the free T4 and set the bar

## Why

Every later choice in LH-I002 depends on numbers nobody has published for the free Colab
tier: host RAM, disk, PCIe and download speed decide whether Qwen4 fits by low-bit experts,
by a GPU expert cache, or by both. And "beat the references" needs a reference measured on
the same box, not the High-RAM number from a README. The owner's order: Strata's metrics
first, then optimize until the T4's ceiling, so this SPEC measures both the references and
the ceiling. It covers the INTENT's "machine specs and ceiling", "bar measured, not copied"
and "architecture decided on purpose", and prepares S02–S05. It changes no engine code.

## Scope

In:

1. **Colab jobs on the runner.** The `cuda (Colab T4)` workflow (PR #10) gains a `job`
   input: `tests` (today's behavior, default), `probe`, `ref-strata` and `ref-llamacpp`.
   Each job prints one line
   `LLMH_COLAB_RESULT {json}` to the log and as a job annotation, so a cloud session can read
   it through the API, as the other runner jobs do. Timeout per job; the runtime stops on
   every exit path; output goes through the existing scrub (no e-mail, no home path).
2. **Machine specs** (`scripts/colab/probe.py`, runs inside the runtime), the spec sheet of
   the free box that the owner asked for: GPU name, driver, CUDA version, compute
   capability, VRAM total and free; host RAM total and available; free disk where we can
   write; vCPU count and model; device-to-device bandwidth (GB/s); FP16 tensor-core GEMM
   throughput (TFLOPS, 4096³, median of 5); host-to-device and device-to-host bandwidth,
   pinned and pageable (256 MB, median of 5); disk sequential read (MB/s) and 4 KiB random
   read (IOPS) on a 2 GB file. Two sessions, at different times of day.
3. **Weight source as on the Mac** (owner's answer to INTENT question 1): the official
   checkpoint converted by `hf2pack`. The probe also lists the checkpoint's files and sizes
   through the Hugging Face API, times the download of one ≥ 1 GB shard, and times `hf2pack`
   on that shard with the Colab CPU (all deleted afterwards). The results doc extrapolates the
   per-session time and the disk needed when shards are converted one at a time; if either
   does not fit a session, it goes back to the owner with the numbers.
4. **Reference R1: Strata** (owner's first target; `scripts/colab/ref_strata.py`): Strata at
   a pinned release, built in the session for CUDA `sm_75` (its README lists the RTX 20
   series), running its Qwen4 Compact pack (11.49 GB, made for 12 GiB cards) with its
   documented settings for that card size. 3 repetitions in one session: prefill of the 512
   and 4096-token fixed prompts, 256 greedy decode tokens on the code-edit and prose prompts
   with and without its MTP draft if it exposes the switch, perplexity if it has a tool for
   it, and VRAM and host RAM peaks. If it does not start on the free box (host RAM, disk,
   architecture), the job records the error and Strata's stated requirement, and the owner
   hears it before R2 becomes the only bar.
5. **Reference R2: llama.cpp** (`scripts/colab/ref_llamacpp.py`): llama.cpp at a pinned release,
   built in the session for `sm_75`, running Qwen4-35B-A3B from the public Unsloth GGUFs with
   the engram on disk (mmap, lazy) and the documented T4 flags (FlashAttention, q8_0 KV,
   GPU expert cache sized to the free VRAM). Two candidates: **UD-IQ2_M** (main weights fit
   in VRAM) and **UD-IQ3_XXS** (the quant of the published T4 run, with the expert cache).
   Per candidate, 3 repetitions in one session:
   - prefill: `llama-bench` pp512 and pp4096;
   - decode: `llama-bench` tg128 without MTP, and 256 greedy tokens with the MTP draft
     (draft 2) on two fixed prompts (code edit, prose) with its timing output;
   - perplexity: `llama-perplexity` on the first 16 chunks of 512 tokens of the WikiText-2
     raw test split (fetched in the session, sha256 recorded);
   - peaks: VRAM (sampled `nvidia-smi`) and host RAM (`/proc/meminfo`).
   **R2** is the candidate with the highest MTP decode that runs without OOM; its perplexity
   is the quality bar of the INTENT. Both rows are reported.
   The fixed prompts go into `scripts/colab/prompts/` with their sha256, so S05+ uses the
   same text.
6. **Budget, ceiling and fit plan.** `scripts/byte_budget.py` gains expert and trunk bit
   widths, FLOPs per token and a VRAM fit report, run on the official `config.json`. The
   results doc gives the **T4 ceiling** (decode: bytes per token ÷ measured device bandwidth;
   prefill: FLOPs per token ÷ measured FP16 tensor-core throughput), and per option the VRAM
   and host RAM it needs, the bytes read per decode token and its decode ceiling:
   - **F1** all weights in VRAM, experts at 2–3 bits, trunk at 4/8 bits;
   - **F2** GPU expert cache, the rest in pinned host RAM, loaded over PCIe with
     one-layer-ahead prefetch;
   - **F3** mixed precision: hot experts at higher bits in VRAM, low-bit copies for misses;
   - the engram on disk for all three, with the probe's disk numbers.
   Plus the per-session weight time from item 3. It ends with a recommendation for S02 and
   the rule behind it.
7. **Architecture review** → `docs/ADRs/007-cuda-engine-boundary.md`, status `proposed`.
   It evaluates where a second, very different backend plugs in (discrete memory, offload,
   low-bit experts) and compares:
   - **A.** shared blocks, plans and strategies over a device port (the CUDA spec's C1:
     refactor the 37 `gpu` files that touch `objc2`, validated on the Mac);
   - **B.** a separate CUDA engine behind the existing engine port
     (`model::engine_api::LmEngine`), sharing loader, config, oracle, tokenizer and
     `harness_io`, and extracting shared pure logic (speculative acceptance, depth control,
     sampling, PLE gather) only when the CUDA engine needs it;
   - **C.** B now, A later where the two engines turn out to repeat the same orchestration.
   For each pattern it proposes, the ADR says the problem it solves and the second user that
   justifies it: Ports and Adapters at the engine boundary; Strategy for expert residency
   (F1/F2/F3) and for the weight source; a recorded plan replayed as a CUDA Graph, mirroring
   `DecodePlan`. It gives a recommendation; the owner decides when reviewing the PR.
8. **Iteration log.** `LOG.md` of this INTENT gets one entry per measurement: intent, run,
   result, why, decision.
9. **CUDA spec pointer** (owner said yes to INTENT question 6): §1 and §6 of the CUDA spec
   point to LH-I002 for the full model on the T4.

Out: any engine change (S02+); our own perplexity and top-1 harness (S05); quality anchor
on the Mac (S05).

## Done when

- [ ] `job=probe`, `job=ref-strata` and `job=ref-llamacpp` run from the runner and print
      `LLMH_COLAB_RESULT`. *(G1, G2)*
- [ ] Machine specs: every field measured in two sessions, both in the results doc. *(G1)*
- [ ] R1 (Strata) measured with 3 repetitions, or its failure recorded with the log excerpt
      and Strata's stated requirement. *(G2)*
- [ ] R2 (llama.cpp): both candidates measured with 3 repetitions, or the failure (OOM,
      disk) recorded; R2 named with its prefill, decode, perplexity and peaks. *(G2)*
- [ ] Results doc `docs/benchmarks/<date>-colab-t4-baseline.md` with the machine specs, the
      T4 ceiling, R1, R2, the fit table F1/F2/F3, the per-session weight time and the S02
      recommendation. *(G3)*
- [ ] ADR 007 `proposed`, with options, patterns, recommendation and the contention map
      with M2b. *(review)*
- [ ] `LOG.md` entries for every run. *(review)*
- [ ] CI green; no secret, host, IP, port, e-mail or home path in files or job logs. *(G4)*

## Gates

| Gate | Command or job | Where | Passes when |
|---|---|---|---|
| G1 | `cuda (Colab T4)` with `job=probe`, 2 sessions | Colab via Mac runner | all probe fields non-null in both |
| G2 | `cuda (Colab T4)` with `job=ref-strata` (1 session) and `job=ref-llamacpp` (1 session, 2 candidates), 3 reps each | Colab via Mac runner | per engine and candidate: decode spread (max − min) / median ≤ 5%, or a fourth run and the spread recorded; or the failure recorded |
| G3 | `python3 scripts/byte_budget.py --config <official config.json> --vram-gb <probe> --json` plus its `unittest` | cloud | test green; numbers in the results doc |
| G4 | `engine-linux`, `secret-scan`; read of the two Colab job logs | cloud | green; logs clean |

## Decision (A/B)

No A/B here. R1 and R2 become the bar for every speed SPEC of LH-I002 (S07, S08), and the
T4 ceiling the end point. The iteration rule for those SPECs, from the owner: one hypothesis per iteration behind an
`LLMH_*` flag; A (previous best) and B alternated 3 times in the same Colab session, because
different sessions can land on different hosts; median per side; promote only with a gain
and no regression past the SPEC's limit; intent, result and why in `LOG.md` and in the PR.

## Risks and rollback

- **The free tier gives no T4 at that moment.** The job fails fast on `nvidia-smi`; retry
  later; the manual notebook path from the CUDA spec still works. No retry loop.
- **Usage limits.** Four sessions (two probes, one per reference); stop for the day on a
  quota error (INTENT question 7).
- **A candidate does not fit** (RAM or disk). That is a result: record it, keep the other.
- **The ref jobs run long** (build + 11.5 GB for Strata; build + ~27–29 GB per GGUF for
  llama.cpp). Timeouts are sized from the probe's download speed; builds use pinned tags.
- **Strata is a one-person project** with packs of its own format: pin the release and the
  pack's sha256, and keep llama.cpp as R2 so the bar never rests on one engine.
- **Rollback:** the workflow change is one input with `tests` as default; scripts are new
  files; revert the PR.

## Questions for the owner

| # | Question | Blocking | Answer |
|---|---|---|---|
| 1 | INTENT question 6: this INTENT replaces the CUDA spec's "does not fit the free T4" and the ≥ 24 GB plan for C5/C6. OK? | yes | OK. *(owner, 2026-12-22, cmsg_01UxSukBWj4nVfUtqr2oC2zEADMGVUTKrNhXJvfHZj5y5E)* |
| 2 | OK to build Strata and llama.cpp and download Strata's Compact pack (11.5 GB) and the public Unsloth GGUFs (about 27–29 GB each) inside Colab for the references? | no | Strata as the first reference came from you; the downloads are read as part of it. *(same message)* |
| 3 | ADR 007: you decide between A, B and C when reviewing the S01 PR. My starting view is C (separate CUDA engine now, shared orchestration later only where both engines repeat it), because the T4 memory model (offload, low-bit experts) differs from unified memory. | no | — |
