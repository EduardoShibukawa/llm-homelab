---
id: PRD-002
title: "PRD-002: Thinking Budget (Reasoning Cap and Minimum)"
type: prd
status: approved
layer: "4. Product Requirements Documents (PRDs)"
updated: 2026-12-10
---

# PRD-002: Thinking Budget (Reasoning Cap and Minimum)

## Context

The video on optimizing Qwen 4 35B suggests setting a minimum budget of reasoning tokens (e.g. 25,000). However, the market convention (Qwen, Anthropic, OpenAI) is that `thinking_budget` is a **cap**.

**Evidence against the minimum hypothesis for agents:** on LiveBench (144 runs), `xhigh` (more reasoning) passed 52% and `low` passed 73%, because of timeouts. The minimum only makes sense for offline tasks.

## Requirements

### Cap (implement first)
1. **thinking_budget** / **reasoning.max_tokens**: cap on reasoning tokens
   - Default: null (no explicit cap; the server applies a per-effort cap only in the reference MTPLX arm with --agent-thinking-budget auto: low 1536 / high 6144 / xhigh 12288; in stock MTPLX, no cap). Qwen4 maps `medium` → `low`; `high` gets 6144 on the request path. In the reference arm the cap comes together with the thinking guard's novelty-close (closes the reasoning when a 24-gram repeats 3× in 4096 tokens, after 1024 tokens; ASR-001)
   - When set, the model stops reasoning after N tokens
   - Cut-off mechanism: injection of the end-of-reasoning token on reaching N (suppression of the continuation logit)
   - Convention: Qwen, Anthropic, OpenAI
   - Implement first (the useful case for agents)

### Minimum (extension, off by default)
2. **min_thinking_tokens**: minimum number of reasoning tokens
   - Default: null (no minimum)
   - When set, the model must use at least N tokens
   - "Hard" mechanism: suppress the end-of-reasoning token (logit −∞) until N tokens
   - "Soft" mechanism: when the model tries to close, inject "Wait"/a continuation (s1 budget forcing)
   - Off by default (experimental)

### Interaction with other parameters
- If `max_tokens` < `min_thinking_tokens`: which one wins? (to be defined)
- `reasoning_effort` ∈ {xhigh, high, low, off} (the encoder already has it)
- Risk of looping/repetition when reasoning is forced (measure the rate of repeated n-grams)

## Trade-offs

| Config | Latency | Quality | Use |
|---|---|---|---|
| thinking_budget=4096 (cap) | Limits to 4K tokens | Avoids overthinking | Agents with tool calls |
| min_thinking_tokens=25000 (minimum) | ~4 min/turn (100 tok/s) | More reasoning | Complex offline tasks |
| No cap or minimum | Default | Default | Chat |

## Acceptance criteria

- [ ] thinking_budget=4096 → model uses ≤ 4096 reasoning tokens
- [ ] thinking_budget=null → default per-effort cap (L13)
- [ ] min_thinking_tokens=25000 → model uses ≥ 25,000 tokens (if enabled)
- [ ] thinking="off" → thinking_budget and min_thinking_tokens ignored
- [ ] pass@1 on a defined eval (pending: there is no math eval in bench/) does not get worse with a cap
- [ ] loop rate < Y% with a minimum (measure repeated n-grams) — pending: define Y

## Classification

**Experiment** — test on MTPLX before writing it into the engine. Hypothesis: forcing reasoning improves pass@1 on complex tasks. Eval: math subset + s2_kv_wal, N ≥ 3 seeds.