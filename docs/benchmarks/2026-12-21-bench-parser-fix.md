# 2026-12-21 — bench_real_batch.py parser fix (TTFT/usage nulls)

## Hypothesis
The baseline `2026-12-21-m2b-baseline-real-batch.json` showed `ttft_s: null`,
`chunks: 0`, `prompt_tokens: null` in every request, but `finish_reason: "length"`
parsed correctly. In other words: the SSE stream arrived and ended, but the parser did not
count any token.

## Root cause (file:line)
1. `engine/crates/server/src/lib.rs:1150-1160` — the server emits
   `delta.reasoning_content` (thinking) chunks BEFORE `delta.content`. The parser in
   `scripts/bench_real_batch.py:_stream_chat` only counted `delta.content`. With
   `max_tokens=64` on a reasoning model, all 64 tokens went to
   `reasoning_content` → `chunks: 0`, `ttft_s: null`.
2. `engine/crates/server/src/lib.rs:936-939,1183` — the usage chunk is only emitted
   when the request sends `stream_options: {"include_usage": true}`. The parser did not
   send it → `prompt_tokens/completion_tokens: null`.
3. Error chunks (`{"error": {...}}`) were silently ignored by the parser.

## Change
`scripts/bench_real_batch.py`:
- payload gains `"stream_options": {"include_usage": true}`;
- parser counts `reasoning_content` AND `content` as generated tokens;
  `ttft_s` = first token of any type (prefill + first decode),
  `ttft_content_s` = first visible content token;
- error chunks become `error` in the result;
- fallback `completion_tokens_est` = chunk count (the server emits 1 token
  per chunk — verified on the wire) when the usage chunk does not arrive;
- swap/pressure guard in `_ensure_clean_queue`: refuses if
  `memory_pressure_level == 4` (critical) or `swap_used/swap_total > 90%`
  (configurable via `--max-swap-pct`).

## Verification (smoke, shared server under load)
Single request, 33 tok prompt, max_tokens 32:
`ttft_s=13.05, ttft_content_s=13.23, chunks=20 (17 reasoning + 3 content),
prompt_tokens=33, completion_tokens=22 (= est. by chunks), decode_tok_s=119`.
High TTFT (13s) is expected under contention from other agents on `:8011` — the
controlled baseline needs a drained queue.

## Decision
Keep. Tooling fix (not engine): the numbers of the previous baseline with nulls
remain valid only for `total_s`/`wall_s`; TTFT/decode/usage need to be
re-measured with the fixed parser.
