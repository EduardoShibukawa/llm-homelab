---
id: SPEC-001
title: "SPEC-001: OpenAI-Compatible API"
type: spec
status: approved
layer: "5. Technical Specifications (Specs)"
updated: 2026-12-10
---

# SPEC-001: OpenAI-Compatible API

## Endpoints

### POST /v1/chat/completions
- Request: OpenAI chat completions format
- Response: SSE stream (stream=true) or JSON (stream=false)
- Supported fields: model, messages, temperature, top_p, top_k, min_p, presence_penalty, repetition_penalty, seed, max_tokens, stream, tools, tool_choice, thinking, thinking_budget, thinking_token_budget, min_thinking_tokens, reasoning_effort, enable_thinking, chat_template_kwargs, reasoning, depth (ignored), frequency_penalty (ignored)

### GET /v1/models
- Response: list of available models

### GET /health
- Response: { ok: true, model: string }

## Sampling parameters

Production defaults (mtplx_runtime.json): temp 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, seed null.
Gate test config: see ASR-001 › Comparability (temp 0.3, distinct seeds per run, the same list in both arms).

- temperature: 1.0
- top_p: 0.95
- top_k: 20
- min_p: 0.0
- presence_penalty: 0.0
- repetition_penalty: 1.0
- seed: null (random)

## Thinking parameters

- reasoning_effort: accepted as a direct field (OpenAI format). Its presence at the top level or in chat_template_kwargs decides on/off ("minimal"/"none"/"off"/"disable(d)" → off; others → on); the level is read only from the top level and only with thinking on. Mapping: "medium" → "low"; invalid value → 400
- enable_thinking: bool (top level of the request, OpenAI-compatible; MTPLX reads this one after reasoning_effort)
- chat_template_kwargs.enable_thinking: accepted (OpenAI format)
- thinking: "off" | "low" | "high" | "xhigh" (own extension, mapped to enable_thinking + reasoning_effort; below reasoning_effort in precedence)
  - "off" → enable_thinking=false
  - others → enable_thinking=true + reasoning_effort
- Precedence (on/off): reasoning_effort (top level, then chat_template_kwargs) > thinking (extension) > enable_thinking (top level) > chat_template_kwargs.enable_thinking > server default
- Ceiling: thinking_budget > thinking_token_budget > reasoning.max_tokens > chat_template_kwargs.thinking_budget > server default (per-effort ceiling only with `--agent-thinking-budget auto` and requests with tools; ASR-001) (only a positive integer counts; "0" does not turn it off)
- thinking_budget: null | int (ceiling on reasoning tokens, market convention)
- thinking_token_budget: accepted (OpenAI format)
- chat_template_kwargs.thinking_budget: accepted (OpenAI format)
- reasoning.max_tokens: accepted (OpenAI format)
- min_thinking_tokens: null | int (minimum, experimental, off by default)
- min_thinking_mode: "soft" | "hard" (default: "soft") — only for min_thinking_tokens

## Load configuration fields (not per request)

These parameters affect the KV cache or the load profile and cannot change per request (prefix cache already rotated):
- rope_scaling: "none" | "yarn" (default: "none") — only "none" and static "yarn"
- context_window_size: int | null (default: null, uses the engine default: 65,536, aligned with the server window in the ASR-001 protocol; configurable at load)
- num_experts_per_token: int (default: 8) — model profile, not a request field
- indexer_budget: int (default: 2048) — load profile, not a request field (per-query selection, does not invalidate the cache; a request parameter in MTPLX, but the engine fixes it at load for simplicity). See PRD-004 › Acceptance criteria

## Response format

### Non-streaming
- choices[0].message.content: generated text
- choices[0].message.reasoning_content: reasoning text (if thinking != off)
- choices[0].message.tool_calls: array of tool calls (if applicable)
- usage.completion_tokens: total generated tokens
- usage.completion_tokens_details.reasoning_tokens: reasoning tokens

### Streaming (SSE)
- data: { choices: [{ delta: { content: "..." } }] }
- data: { choices: [{ delta: { reasoning_content: "..." } }] }
- data: { choices: [{ delta: { tool_calls: [{ index, id, function: { name, arguments } }] } }] }
- data: { usage: { ... } } (if stream_options.include_usage)
- data: [DONE]

### Response fields
- finish_reason: "stop" | "length" | "tool_calls"
- usage.completion_tokens: total generated tokens
- usage.completion_tokens_details.reasoning_tokens: reasoning tokens
- usage.prompt_tokens: prompt tokens

### Errors
- 400: invalid parameter (e.g.: invalid reasoning_effort)
- 422: malformed request

## Tool-calling

- tools: array of tool definitions (OpenAI format)
- tool_choice: "auto" | "none" | { type: "function", function: { name: string } }
- Response includes tool_calls when the model decides to use tools
- Parser: 100% on the golden set (deterministic)
- End-to-end: non-inferiority of the success rate against MTPLX (see ASR-001: N ≥ 36, margin δ = 20 pp, Newcombe 90%)

## Removed (not applicable)

- ~~attention_sink~~ (no-op with full KV)
- ~~chunked attention~~ (architecture change, needs training)
- ~~expert_load_balancing: aux_loss~~ (training term)
- ~~expert_routing_strategy: top_p/adaptive~~ (research, not a feature)
- ~~context_attention_mode~~ (the model is sparse above 2048, dense below)
- ~~num_experts_per_token per request~~ (load profile)
- ~~rope_scaling per request~~ (invalidates the prefix cache)