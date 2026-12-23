# Perf Loop — measure, understand, change (choro)

Mandatory loop for any performance/concurrency change. No metric delta, no promotion.

## Loop
1. **Instrument** — expose the metric that answers the question (log/`/metrics`/UI). If it can't be measured, the first step is M2/observability.
2. **Analyze** — reproduce (preferably with real load) and locate the bottleneck (prefill? decode/accept? queue? cache? swap/pressure? 0-tok wave?).
3. **Hypotheses (ours)** — what in our code explains it (with `file:line`).
4. **Hypotheses (references + scientific)** — how SGLang/vLLM/llama.cpp/mlx-lm solved it and what **scientific papers/articles** on inference serving say. For each paper/idea: extract the *claim*, the *condition* (hardware/load/model) and *how to test it here*; note the trade-off. Do not adopt for fame — only if the mechanism matches the measured bottleneck.
5. **Prioritize** — impact on the measured bottleneck × risk × effort. Record why.
6. **Spec + task** — small slice, acceptance criterion, gates (0 warnings).
7. **Execute** — worker, without masking (`#[allow]`/`--skip`).
8. **Verify and explain** — run the SAME workload (baseline vs after), record the delta and the **theory** (why it improved/got worse). Decide: keep / adjust / revert. Back to 1.

## Experiment record (paste into the PR/spec/bench)
- Hypothesis:
- Workload (command, concurrency, prompt sizes, AC/lockf):
- Baseline (metric + numbers):
- Change (commit/flag):
- Result (numbers):
- Delta (%/ms/tok/s):
- Theory (why):
- Decision: keep | adjust | revert
- Risks/side effects:

## Minimum metrics (batch/real case)
`decode_tok_s`, `accept_rate`, `rollbacks`, `prefill_ms` (and tok/s), `queue_wait_ms`/`queue_depth`, `active/free_slots`, `cache_hit` ram/disk, `disk_spill_count`, `cache_mb/%`, `ms_since_last_token`, `wave_wall_ms` with `batch_toks==0`, `swap_used/pressure`, `rss_mb`, `gpu_oom_errors`.

## Non-negotiable rules
- **Always document**: every perf change records DECISION + WHY + RESULT (numbers/delta) + theory. Without that, regressions become invisible.
- **Toggle first**: an uncertain change goes in behind a flag (`LLMH_*`/toggle), with the default preserving current behavior; measure A/B. Once validated, **remove the toggle** if there is no reason to keep it.
- **Never accept a regression**: if it got worse, do not promote. Iterate/optimize until reaching the target level (as in the previous loops). A regression only with an explicit owner decision.
- **Golden rule**: GPU benchmark only with a single owner (`lockf`), drained queue, AC — it measures, it does not compete. Real multi-agent load is the definitive gate.
