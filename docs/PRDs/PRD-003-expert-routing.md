---
id: PRD-003
title: "PRD-003: Expert Routing (Experiment)"
type: prd
status: approved
layer: "4. Product Requirements Documents (PRDs)"
updated: 2026-12-10
---

# PRD-003: Expert Routing (Experiment)

## Context

The video on optimizing Qwen 4 35B suggests increasing the experts per token (8→16) to improve math. However, the model was trained with top-8 and `norm_topk_prob=True`.

## Corrected facts

- The model has **256** experts (not 128)
- `num_experts_per_token=1 → greedy` mixes up concepts (greedy belongs to sampling, not to routing)
- `expert_load_balancing: aux_loss` is a **training** term (it does nothing at inference)
- `bias` at inference changes the model
- `top_p`/`adaptive` routing are research, not a feature

## Real cost in decode

- Expert: 3 × 2048 × 512 ≈ 3.1M params ≈ 1.8 MB (q4/g64)
- Top-8 × 40 layers: ~0.57 GB/token
- Top-16 × 40 layers: ~1.13 GB/token (+30% bytes)
- Impact: −20–25% tok/s in AR
- Worse MTP acceptance (draft head trained with top-8)
- More expensive verify (union of experts across k+1 tokens)

## Classification

**Experiment** — test on MTPLX before writing it into the engine.

- Hypothesis: top-16 improves pass@1 in math
- Eval: math subset + s2_kv_wal, N ≥ 3 seeds
- Measure: tok/s, pass@1, MTP acceptance
- If it shows a gain: model load configuration ("math" profile), not a request field
- If it shows no gain: discard

## Per-request changes break compiled graphs

MTPLX compiles per `top_k` (M4Geometry). Changing it per request complicates continuous batching. If the experiment shows a gain, do it as a load configuration.

## Acceptance criteria (experiment)

- [ ] top-16 vs top-8 in math: does pass@1 improve by ≥ 5 points?
- [ ] top-16 vs top-8: does tok/s drop by no more than 25%?
- [ ] top-16 vs top-8: does MTP acceptance drop by no more than 10%?
- If all yes → implement as a model profile
- If any no → discard