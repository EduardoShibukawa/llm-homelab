---
name: llmh-bench
description: Run llm-homelab benchmarks safely on the M3 Max — AC power check, single GPU process rule, lockf, and the canonical commands (coding-agent session/quality, 20-task E2E, greenfield visual, TTFT A/B). Use before promoting any flag or optimization.
---

# llmh-bench — benchmarking llm-homelab

## Preconditions (non-negotiable)

1. **AC power:** `pmset -g batt` must show `AC Power`. Timing tests abort on battery (`bench_guard()`); `LLMH_ALLOW_BATTERY=1` is debug-only and marks the JSON `valid: false`.
2. **Single GPU process:** no other GPU work while benchmarking — no local `pi/llmh` worker on `:8011`, no second benchmark, no second `serve`.
3. **GPU lock:** prefix GPU-touching commands with `lockf -k /tmp/llmh-pack.lock`.
   - If `serve` already holds the lock on `:8011`, use `--no-start` (do not start a second server).

## Commands

```bash
# Session (real coding-agent load, warm prefix cache) — primary promotion gate
python3 scripts/bench_coding_agent.py --no-start --label <tag> --mode session --mixed --base-tokens 8192
python3 scripts/bench_coding_agent.py --no-start --label <tag> --mode session --mixed --base-tokens 32768

# JSON/tool-call quality (floor 2048 tok)
python3 scripts/bench_coding_agent.py --no-start --label <tag> --mode quality

# 20 code tasks (E2E vs MTPLX) — appends to bench/results_llama.jsonl
TEMP=0.0 python3 bench/run_llmh.py <tag> 8011 1

# Greenfield web + local vision
python3 scripts/greenfield_visual.py --max-rounds 2 --temperature 0.0

# Micro A/B of kernel (cold TTFT)
python3 scripts/ab_ttft.py
```

## Rules

- **Never commit benchmark JSONs.** Run output goes to `/tmp/bench_coding_agent_<label>.json`; attach before/after JSONs to the PR as GitHub artifacts.
- Cold `ab_ttft.py` on random words is **not** representative of agent load — use `bench_coding_agent.py` for promotion decisions.
- Do not compare numbers across sessions (~10% clock drift); use alternated A/B in the same session.
