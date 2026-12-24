---
id: SPEC-AGENTSVIEW-IMPROVEMENT
title: "Implementation specs — AgentsView (llm-homelab)"
type: spec
status: approved
layer: "5. Technical Specifications (Specs)"
updated: 2026-12-10
---

# Implementation specs — AgentsView (llm-homelab)

Basis: `docs/agentsview-improvement-actions.md` and `docs/agentsview-metrics-deep-analysis.md`.

Each spec below is independent and can be delegated to a subagent.

---

## SPEC-A9 — Populate Recall with knowledge from successful sessions

### Goal
Reuse knowledge from successful sessions to speed up future tasks.

### Scope
- Configure recall extraction in AgentsView.
- Define eligible session criteria (success, grade A/B, low churn).
- Validate the quality of the extracted entries.

### Requirements
- Enable `[recall.extract]` with model and server.
- Create a recipe/filter for high-value sessions.
- Run extraction in a controlled batch.
- Review a sample (manual precision/recall).

### Tasks
1. Inspect the current configuration (`agentsview recall extract status/doctor`).
2. Choose the extraction model (local or remote) and server.
3. Enable extraction in dry-run/preview.
4. Define the eligible session filter.
5. Run extraction on a small batch.
6. Review 20 entries manually.
7. Document the recipe and metrics.

### Acceptance criteria
- Recall > 0 accepted entries.
- Sample of 20 entries with ≥80% useful.
- Documentation of the recipe and the re-run command.

### Success metrics
- Number of accepted entries.
- Manual usefulness rate.
- Extraction time per session.

### Risks
- Model cost.
- Noise/irrelevant entries.

---

## SPEC-A10 — Tune insights for active projects

### Goal
Make insights reflect active projects and avoid limit errors/empty data.

### Scope
- Filter insights by project with recent activity.
- Validate data before generating.
- Reduce limit errors.

### Requirements
- Identify active project (last 7/30 days).
- Generate insights only for those projects.
- Handle absence of data gracefully.

### Tasks
1. List active projects via AgentsView.
2. Adjust the insight command/flow to filter by project.
3. Test generation for 1-2 projects.
4. Document criteria and commands.

### Acceptance criteria
- Insights generated without limit errors for active projects.
- No empty insight published.

### Success metrics
- Useful insights per active project.
- Generation error rate.

### Risks
- AgentsView API/command change.

---

## SPEC-A11 — Model matrix per archetype

### Goal
Define a default model per task type (quick/standard/deep/marathon) to optimize cost/quality.

### Scope
- Map archetypes to local/remote models.
- Document trade-offs.
- Create a daily-use recommendation.

### Requirements
- Use real usage data (tokens, cost, latency).
- Separate exploration (cheap) vs decision (expensive).
- Include local (Ollama/MLX) and remote models.

### Tasks
1. Survey available models and metrics.
2. Create the archetype → model matrix.
3. Define fallback and switching criteria.
4. Document in a cheat-sheet.
5. Validate with 3 real tasks.

### Acceptance criteria
- Matrix documented and usable.
- At least 3 tasks validated.

### Success metrics
- Cost per success per model.
- p90 latency per archetype.

### Risks
- Overfit on specific tasks.

---

## SPEC-A12 — Cost-per-success benchmark + real-time UI

### Goal
Measure delivered value (cost per success) and visualize generation/metrics live.

### Scope
- Define the benchmark task set.
- Record success/cost/tokens.
- Simple UI to follow runs.

### Requirements
- Reproducible task set.
- Metrics collection per run.
- Real-time visualization (code, metrics, cost, context).

### Tasks
1. Define the task set (5-10 tasks).
2. Create the execution and collection harness.
3. Implement a minimal UI (terminal/web) for a live run.
4. Run a baseline with 2 models.
5. Document the results.

### Acceptance criteria
- Baseline with ≥2 models.
- UI showing live metrics.
- Cost-per-success report.

### Success metrics
- cost_per_success.
- tokens_per_success.
- success_rate.

### Risks
- UI scope may grow.

---

## SPEC-A13 — Regression fixtures from real traces

### Goal
Prevent regressions of known friction patterns.

### Scope
- Select representative traces.
- Convert them into reproducible cases.
- Run in CI/manually.

### Requirements
- Patterns: runaway loop, edit churn, compaction, venv/cwd, oldString, hook block.
- Minimal reproducible cases.

### Tasks
1. Select 1 trace per pattern.
2. Create a fixture (input + expected).
3. Implement a verification runner.
4. Document how to add new cases.

### Acceptance criteria
- ≥6 patterns covered.
- Runner executable locally.

### Success metrics
- Number of patterns covered.
- Suite execution time.

### Risks
- Traces may contain secrets (redact).

---

## SPEC-A14 — Cost dashboards

### Goal
Visualize cost per project/model/agent for management.

### Scope
- Export metrics from AgentsView.
- Generate a dashboard (script/HTML) or integration.

### Requirements
- 30 days of data.
- Grouping by project/model/agent.
- Simple refresh.

### Tasks
1. Define the export format (JSON/CSV).
2. Create the collection script.
3. Generate the visualization (table/simple HTML).
4. Document usage and scheduling.

### Acceptance criteria
- Dashboard executable with real data.
- Usage documentation.

### Success metrics
- Time to generate the dashboard.
- Data coverage.

### Risks
- Dependency on external tools.

---

## Suggested execution order

1. SPEC-A11 (matrix) — low risk, high daily value.
2. SPEC-A13 (fixtures) — protects against regressions.
3. SPEC-A14 (dashboards) — visibility.
4. SPEC-A9 (Recall) — requires configuration.
5. SPEC-A10 (insights) — depends on data.
6. SPEC-A12 (benchmark UI) — largest scope.
