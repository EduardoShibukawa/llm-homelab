---
kind: intent
id: LH-I006
title: "OpenTelemetry for the engine"
state: open            # open | aligning | active | done | dropped
priority: 3            # new topic; the owner sets the priority
requested_at: 2026-12-26
source: "owner chat, 2026-12-26"
milestones:            # only group SPECs, for the progress summary
  - id: M1
    title: "OTel core and the existing metrics"
    specs: []
  - id: M2
    title: "Per-request signals: timings in stream, request id, histograms, structured logs"
    specs: []
  - id: M3
    title: "OTLP destinations; Datadog as a plus"
    specs: []
  - id: M4
    title: "OTel for autoresearch: per-iteration traces, local export, the loop as a consumer"
    specs: []
updated: 2026-12-26
---

# LH-I006 — OpenTelemetry for the engine

> Read with the repo's general intent, [`docs/INTENT.md`](../../docs/INTENT.md) (direction,
> merge, `pause`, secrets), and [`intents/README.md`](../README.md) (format, approval,
> executor).

## Goal

The owner's words (2026-12-26): “podemos e um ponto importante nao deve perder performance
por causa da nossa observabilidade”, and the name they asked for: “OpenTelemetry for the
engine”. Datadog “e um plus”.

In English: the engine emits OpenTelemetry (metrics, logs and traces) to any OTLP
destination. Observability must not cost decode performance. Datadog is a destination we
support, not a dependency. The autoresearch loop also emits its own traces and uses them
as evidence for its next iteration.

## For whom

The owner, using the engine daily with pi and opencode, who needs to see why a session is
slow, stuck or failing; the agents and sessions that read request timings; and the
autoresearch loop, which emits per-iteration traces and reads its own telemetry as
evidence.

## Context

Validated against the code on 2026-12-26.

- **Metrics exist, in JSON**: `GET /metrics` (`engine/crates/server/src/metrics.rs`,
  `MetricsSnapshot`) has uptime, RSS, `phys_footprint`, CPU, load, memory pressure, swap,
  `gpu_busy_pct`, `gpu_oom_errors`, request counters, and `runtime`: queue/slots, cache,
  recent prefill/queue-wait/decode, waves (`waves_zero_tok_total`, prefill tok/s, steps
  lost), admission/rejection counters, cap, memory ledger. `GET /metrics/sessions`
  (`session_metrics.rs`) has per `x-llmh-session` counters and `last_*` values (TTFT,
  total, decode tok/s, tokens, cached, truncated error, `ms_since_last_token`), 256
  sessions max.
- **Logs are text**: `ttft_prof`, `spec_prof`, `batch_spec_prof`, `aviso:`/erro lines go
  through `eprintln!` and are parsed by the UI (`ui/server/metrics.ts`). There is no
  `tracing` or `log` crate in the engine (only `tokio`).
- **`timings` only in the non-stream response**: `lib.rs:789` adds `prompt_ms`,
  `predicted_ms`, speeds and `cached_tokens` when the response is not a stream. Agents use
  stream, so per-request TTFT/tok/s there live only in the text logs.
- **Gaps for real use**: no per-request distribution (only `last_*`), no request id or
  `traceparent`, errors not split by code (400/429/500/abort), logs without level or
  attributes. `gpu_busy_pct`, `cpu_percent` and `memory_pressure_level` exist in `/metrics`
  but the Metrics tab shows "indisponível" and does not show `runtime.*`.
- **Autoresearch is covered outside OTel**: hkit ledger, iteration reports with the
  expectation fixed before the run, A/A calibration, GPU clock (`bench/tools/gpufreq.py`)
  and AC power (`bench/autoresearch/paired_bench.sh`). What is missing is the link from an
  iteration to the engine: `paired_bench.sh` starts one `serve` per sample and deletes its
  log. `program.md` lists `env_passthrough`; the `serve` of the bench keeps OTel out of it.
  Without Datadog, OTel still adds two things: a per-iteration trace with the engine's
  state in each arm (read from `/metrics` at the end of the sample), exported to a local
  OTLP file; and the same trace as input to the loop's own diagnosis and next choice. The
  KEEP/REVERT rule stays with the bench and gates, never with telemetry.
- **OTel as the port**: the standard signals (traces = a request path with spans, metrics,
  logs) over OTLP. The destination comes from configuration, not from code. Datadog
  accepts OTLP natively (`https://otlp.<site>`, header `dd-api-key`, `/v1/metrics`,
  `/v1/logs`, `/v1/traces`, HTTP/protobuf; gRPC is not accepted) and requires **delta**
  temporality for counters and histograms. Its student offer (checked 2026-12-15: 10
  hosts, 500 GB logs/month, 1,000 browser tests, 2 years) has to be confirmed at redeem.
  Cardinality matters: every tag combination creates a series, so `session_id` and
  `request_id` go on spans and logs, never on metric tags.
- **Bun 1.5** is for the UI and tools (the repo pins 1.4.4 today in `mise.toml`,
  `ui.yml`, `bench-scripts.yml`, `spec-judge.yml`); the engine is Rust and is the main
  emitter.
- **Cofre**: the API key comes from the vault (LH-I005) or the environment, never from the
  repo.

## Done when

Each item names the SPEC that covers it; no SPEC exists yet.

- [ ] The engine has an opt-in `otel` feature and an environment switch, off by default:
      with them off, the release binary behaves as today and nothing is exported (S01).
- [ ] **Performance gate**: a paired `decode_bench` A/B with the feature on and off, and
      with the exporter on and off, shows decode tok/s and TTFT inside the measured noise
      (the threshold is fixed in S01 before the run); no per-token work is added to the
      decode loop and export runs off the hot path, batched (S01).
- [ ] The metrics already in `/metrics` are emitted as OTel metrics with stable names and
      a small fixed tag set; `/metrics` stays as it is for the dashboard (S01).
- [ ] Per request: `timings` in the final stream chunk, a request id and W3C `traceparent`
      propagation, one span per request with queue-wait, prefill and decode spans;
      histograms for TTFT, total, decode tok/s and tokens; errors counted by code (S02).
- [ ] Structured logs for lifecycle and error events (start/stop, config, OOM, 429, abort,
      stream error); no prompt, response content or token text; no secret, home path or
      real hostname/IP/port (S02).
- [ ] The OTLP destination is configurable (direct or through a collector) and works with
      no Datadog; Datadog as a plus: direct OTLP, dashboards and a small alert set within
      the student quota (S03).
- [ ] Autoresearch, without Datadog: one trace per iteration (rebuild, gates, bench A
      and B) with the engine state of each arm (rollbacks, accept rate, waves_zero_tok,
      memory, swap, read from `/metrics` at the end of the sample), exported to a local
      OTLP destination (file or JSONL next to the ledger); `serve` stays with OTel off
      during the bench; the loop reads its own trace as evidence to diagnose and choose
      the next iteration, without changing the KEEP/REVERT rule (S04).

## Gates

| Gate | Command or job | Where | Limit |
|---|---|---|---|
| Warnings | `cargo check --release --workspace --tests` | cloud | 0 warnings |
| Lib tests | `cargo test --release --workspace` (CPU part) | cloud | pass |
| Engine lib tests | `engine (Mac GPU)` on the PR | mac | pass |
| Decode cost | paired `decode_bench` A/B, telemetry off vs on, 3 reps | mac | within the noise threshold fixed in S01 |
| Exit path | `serve` with the feature on and no OTLP endpoint | cloud/mac | starts, serves, exports nothing |
| No leaks | `secret-scan` on the PR; logs and artifacts hold no prompt, key or home path | cloud | pass |

## Constraints

- **Performance first** (owner, 2026-12-26): observability must not cost decode or TTFT.
  No instrumentation inside per-token loops; only request boundaries and the counters that
  already exist; export off the hot path; feature off by default; the `serve` used in
  benchmarks keeps OTel out of `bench/autoresearch` `env_passthrough`.
- **The loop's verdict stays deterministic**: KEEP/REVERT comes from the bench and the
  gates; telemetry is evidence for diagnosis and the next choice, never the verdict.
- Parity is untouched: no kernel change, tiers unchanged (`AGENTS.md` rule 4).
- No prompt, response, token text, dump or weight in telemetry; no key, home path, real
  machine hostname, IP or port in logs or artifacts (repo is public).
- Datadog is a plus, never a dependency: the engine speaks OTLP; the destination is
  configuration. Delta temporality for Datadog metrics; bounded tag sets.
- The owner does the account, keys and keychain steps by hand; per `intents/README.md`,
  a SPEC that changes a secret, adds a dependency or component, or changes the Mac is
  `owner_only: true`.
- `serve` keeps `/metrics` and the existing UI working; no dashboard rewrite here.
- No `.sh` scripts for the new tooling: TypeScript (Bun) or Rust.

## Non-goals

- Replacing `/metrics`, the dashboard or the log parsers.
- Instrumenting the decode loop per token, or tracing inside Metal kernels.
- Prompts, responses, token text or conversation content in any signal.
- Datadog as a hard dependency, or a Datadog Agent on the Mac at first (OTLP direct).
- Changing the autoresearch contract, ledger or decision rule, or letting telemetry
decide KEEP/REVERT.
- Observability of the UI, the agent-harness or MongoDB (separate topics).
- Bumping Bun to 1.5 in CI as part of this INTENT (separate change).

## Assumptions

- The OpenTelemetry Rust crates (`opentelemetry`, `opentelemetry_sdk`, `opentelemetry-otlp`)
  build with the pinned toolchain and `tokio`; S01 confirms.
- A background task can export snapshots and per-request records without touching the
  decode path.
- The two A/B arms (telemetry off vs on) can be compared with the existing bench tooling
  and noise threshold.
- The Datadog student plan includes OTLP ingest; confirm at redeem.

## Decisions taken by default

| # | Topic | Decision |
|---|---|---|
| D1 | Where OTel lives | the engine (`server` crate, opt-in `otel` feature, background exporter); the Bun 1.5 UI and tools are not the first emitter |
| D2 | Scope of the INTENT | OTel first; Datadog is the last SPEC, marked plus |
| D3 | Autoresearch | a SPEC of this INTENT (S04): per-iteration trace, local OTLP export (no Datadog needed); the loop reads the trace as evidence; the `serve` of the bench stays with OTel off |
| D4 | Datadog path | direct OTLP ingest (no agent, no collector first); a collector can sit in between without code change |
| D5 | Cardinality | `session_id` and `request_id` on spans and logs only; metric tags are a fixed small set |
| D6 | Bun | 1.5 for UI and tools; bumping the pinned 1.4.4 is a separate change |
| D7 | Loop input | telemetry is evidence for diagnosis and the next choice; KEEP/REVERT stays with the bench and gates |

## Open questions

None for the INTENT. Each SPEC aligns its own; the owner answers before approval.

## SPECs

None yet (state `open`).

| SPEC | Title | State | Depends on |
|---|---|---|---|
