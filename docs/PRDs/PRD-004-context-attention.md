---
id: PRD-004
title: "PRD-004: Context Attention (QSA indexer_budget)"
type: prd
status: approved
layer: "4. Product Requirements Documents (PRDs)"
updated: 2026-12-10
---

# PRD-004: Context Attention (QSA indexer_budget)

## Context

The video on optimizing Qwen 4 35B suggests tuning attention over the context. However, Qwen4-35B-A3B **has no sliding window**. What it has is **QSA** (Qwen Sparse Attention): an indexer that selects blocks of tokens up to `indexer_budget` (2048). Above 2048 tokens, attention is **sparse** (top 512 blocks of 4 tokens + tail). Below 2048, it is **dense**. In a coding agent practically every prompt goes over 2K tokens, so the normal operating mode is sparse.

## Corrected facts

- Qwen4-35B-A3B **has no sliding window** — QSA (sparse) above 2048 tokens, dense below
- The GDN layers are recurrent and cannot be "full"
- What it has is **QSA**: an indexer with `indexer_budget` (default 2048, compress_ratio 4)
- **Attention sink (StreamingLLM)** only makes sense with discarded KV (sliding window). With the full KV, the first tokens are already attended to. Remove.
- **"chunked"** (attending to chunks separately) is an architecture change that needs training. At inference it makes things worse. Remove.

## The only real knob: indexer_budget

- `indexer_budget`: number of tokens the indexer selects
  - Default: 2048 (code)
  - Increase → more context attended to, more compute (O(n) in attention)
  - Turn selection off → dense attention (more compute, fewer hallucinations?)
  - Testable on MTPLX today

## YaRN > 262K

- Feasible; MTPLX already does static YaRN up to 1M
- KV memory:
  - Per token: ~25.5 KB (KV 20 KB + raw_keys 2.5 KB + pooled 0.6 KB + MTP head)
  - At 262K: ~6.6 GB
  - At 1M: ~25.5 GiB (requires q4 KV)
- Define KV quantization for long contexts

## Classification

**Experiment** — test on MTPLX before writing it into the engine.

- Hypothesis: increasing indexer_budget reduces hallucinations
- Eval: code + 3D subset + s2_kv_wal, N ≥ 3 seeds
- Measure: tok/s, pass@1, hallucinations
- Variants: default indexer_budget (2048) × 4× (8192) × dense (no selection)

## Acceptance criteria (experiment)

- [ ] indexer_budget 4× vs default: do hallucinations drop by ≥ 20%?
- [ ] indexer_budget 4× vs default: does tok/s drop by no more than 30%?
- [ ] indexer_budget dense vs default: do hallucinations drop by ≥ 30%?
- [ ] indexer_budget dense vs default: does tok/s drop by no more than 50%?
- If yes → the engine implements it as a load profile (fixed at load, see SPEC-001 › Load configuration fields); on MTPLX the experiment uses the request parameter
- If not → discard

## Removed (not applicable)

- ~~attention_sink~~ (no-op with full KV, degrades quality if implemented as eviction)
- ~~chunked attention~~ (architecture change, needs training)
- ~~sliding window~~ (the model does not have it)
- ~~full context attention~~ (does not exist; the default is sparse above 2048)