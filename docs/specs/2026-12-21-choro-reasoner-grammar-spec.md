---
id: SPEC-CHORO-REASONER-GRAMMAR
title: "<think>-Aware Constrained Decoding (reasoner_grammar_backend)"
type: spec
status: draft
layer: "5. Technical Specifications (Specs)"
updated: 2026-12-21
---

# Spec — `reasoner_grammar_backend` + Compressed FSM (`choro`)

Inspired by `sgl-project/sglang` (`reasoner_grammar_backend` + `XGrammar`/`LLGuidance`).

## Problem
Today `response_format` (`b56b2a7`) injects an instruction into the system prompt and extracts JSON in post-processing (`server/src/lib.rs`). This solves the common case, but:
- it does not prevent generation of invalid tokens in the middle of the JSON;
- it does not protect against `reasoning_tokens` consuming 100% of `max_tokens` (as seen in `greenfield_visual.py` with `T=0.0`).

## Scope (2 small slices)
1. **G1 — Output reserve for thinking (`server/src/thinking.rs`):**
   - When `enable_thinking` is active and `thinking_budget` is not given, reserve an explicit token ceiling for the visible content (e.g. close `</think>` before `max_tokens` runs out).
   - Unit test guaranteeing that no `response_format: json_*` request returns `content == ""` because thinking overflowed.
2. **G2 — Compressed FSM mask after `</think>` (`server/src/grammar.rs`):**
   - Integrate `llguidance` (pure Rust crate, zero Python) behind an optional flag/feature.
   - While the parser is inside `<think>...</think>`, do **not** mask logits; as soon as `</think>` closes (or when `enable_thinking: false`), apply the binary mask over the output vocab to guarantee 100% adherence to `json_schema`.
   - Mandatory benchmark: per-token overhead `< 1 ms` in `spec_prof:` and `agentsview recall extract doctor` + `bench_coding_agent.py --mode quality` (`5/5 PASS`).

## Acceptance criteria
- Zero regression in requests without `response_format` (zero overhead on the default path).
- `cargo check --release --workspace --tests` → **0 warnings, 0 errors**.
- `json_schema` 100% valid at `T=0.0` and `T=0.6` without retry/post-regex.
