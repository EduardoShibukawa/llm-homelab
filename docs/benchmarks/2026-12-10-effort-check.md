---
id: BENCH-2026-12-10-EFFORT-CHECK
title: "Item 23 — runtime resolution of reasoning_effort"
type: benchmark
status: approved
layer: "8. Benchmarks & Empirical Performance"
updated: 2026-12-10
---

# Item 23 — runtime resolution of `reasoning_effort`

Confirmation made against the frozen service (plist sha256 `4cb1ee07…`, session of 2026-12-10 10:12Z), with `bench/effort_check.py`: each request declares one tool (`read_file`), `enable_thinking: true`, `temperature 0`, `max_tokens 48`. The result is read from `~/.mtplx/logs/request-log-8010.jsonl`, where MTPLX records the **resolved** effort and the thinking guard budget.

| Request | `request_reasoning_effort` | thinking | tools | `thinking_guard.budget_tokens` |
|---|---|---|---|---|
| `high` | `high` | on | 1 | **6144** |
| `medium` | `low` | on | 1 | 1536 |
| `minimal` | — | **off** | 1 | — |
| `low` | `low` | on | 1 | 1536 |
| `xhigh` | `xhigh` | on | 1 | 12288 |

JSON: `docs/benchmarks/effort_check_20261210T101248Z_mtplx-v12.json`.

## Conclusions

- The three predictions of item 23 are confirmed: `high` arrives as `high` with a ceiling of 6,144 tokens in a request with tools, `medium` becomes `low`, `minimal` turns reasoning off.
- The warning in item 23 is also confirmed: `/health` advertises `effort_levels = ["xhigh","medium","low"]` (backend codec) and does **not** list `high`, but `high` is accepted and resolved as `high` with a budget of 6,144. Reading `/health` to decide the arm's effort would have given the wrong answer — that is why the confirmation is in the `request-log`.
- Budget scope: `request_tool_count = 1` in every row. Without tools, the budget does not apply (`_agent_thinking_budget` exits early); the gate and the decode_bench therefore only have a ceiling when the harness sends tools.
- `xhigh` has a ceiling of 12,288: if an arm requests `xhigh`, the ceiling doubles relative to `high`.
