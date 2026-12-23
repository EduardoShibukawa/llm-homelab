---
id: SPEC-CHORO-OBSERVABILITY-SELF-TUNING
title: "Observability, Debug and Self-tuning — closed batch loop"
type: spec
status: draft
layer: "5. Technical Specifications (Specs)"
updated: 2026-12-21
---

# Spec — Observability, Debug and Self-tuning (`choro`)

> **Motivation (real incident on 2026-12-21):** 4 concurrent `pi` agents on
> `:8011` → swap 5GB→10GB (88% used), `queue_depth=7`, prompts of 16K–69K
> tokens, prefills of 38–116s, `disk_spill` to the SSD and a wave stuck for 331s with
> 0 tokens (`batch_rt: wave_start active=0`). The dashboard did not show *which*
> session was the culprit nor *why*. A synthetic bench never reproduces this — **real
> multi-agent load is the definitive test**.

## 1. Philosophy

1. **Batch is the default mode** (no longer "1 at a time"). N agents → *one single*
   `serve` process (continuous batching, `B=8`, `LLMH_BATCH_DECODE=1`).
2. **A single GPU owner** remains unconditional: `serve_process_count == 1`,
   never a 2nd concurrent `serve`/GPU benchmark (Metal architecture, not an optimization).
3. **Closed loop**: batch → telemetry → debug → suggestion → optimize → more batch.
   Concurrency is governed by telemetry, not by a fixed lock.

## 2. Governance (change in `AGENTS.md`)

- **BATCH:** several agents/sessions can use `:8011` at the same time.
  Back off (reduce concurrency) when: `memory_pressure_level == critical`,
  `swap_used_mb` > ~90% of the total, or `queue_depth` piling up without draining.
  `gpu_oom_errors` must stay `0`.
- **GPU benchmarks** stay serialized (`lockf -k /tmp/llmh-pack.lock`) and
  only with the queue drained — they measure, they do not compete with real load.
- `pi`/`llmh` (`$0` API) runs in batch (up to B=8, governed by telemetry);
  `opencode-go/*` in parallel on disjoint files.

## 3. Layers

### 3.1 Observability
- **Native metrics** (pure Rust, no shell-out — `ps`/`sysctl`/`pgrep` break
  under sandbox): `libc::getrusage` (CPU), `libc::sysctlbyname` (`vm.loadavg`,
  `hw.ncpu`, `vm.swapusage`, `kern.memorystatus_vm_pressure_level`),
  `mach2::host_statistics64` (free/active/inactive/wired/compressed pages),
  `libc::proc_pidinfo`/`proc_listallpids` (RSS and `serve` count).
- **GPU busy**: `gpu/src/host_prof.rs` — always-on accumulator of `ar_gpu` +
  `vf_gpu` (indices `AR_GPU`/`VF_GPU`) → `gpu_busy_pct` by wall delta.
- **Per-request traces** (`x-llmh-session`): span `queue → prefill → decode →
  sample` with timestamps, tying together today's loose `ttft_prof`/`spec_prof`.
- **Per session**: `/metrics/sessions` (TTFT/TPOT/tokens/prompt-size/queue per
  `x-llmh-session`), consuming `agentsview` for a friendly name/ID.

### 3.2 Debug — automatic root-cause attribution
Classification rules over metrics+traces:
- high `queue_depth` + dominant `prefill_ms` → **blocking prefill**.
- recurring `disk_spill` + full `cache_mb` → **KV cache pressure**.
- critical `memory_pressure` + high swap → **RAM thrash**.
- high `rollbacks` + low `accept_rate` → **rollback storm** (spec).
- `gpu_busy` ≈ 100% + high TPOT → **saturated GPU**.

### 3.3 Advisor — suggestion / self-tuning
Deterministic rules over metrics+config+traces, with cause and action (PT):
- `cache_mb ≥ 0.8×max` → increase `LLMH_PREFIX_CACHE_MAX_MB`.
- recurring `disk_spill` → raise RAM cache or reduce context/session.
- dominant prefill + queue → enable **chunked prefill** (IP2).
- critical `memory_pressure` → reduce `B`/slots.
- `gpu_oom > 0` → lower the KV cap.
- Evolution (M4): auto-tuner that proposes config, measures A/B and keeps it if it improves.

### 3.4 Real-load harness
N real agents (not a synthetic bench) as a regression gate + stress
playground (inject N agents with growing prompts until the breaking point is found).

## 4. References (engines + papers)

- **Sarathi-Serve (OSDI'24) / SGLang chunked prefill** → solves giant prefill
  blocking decode (our **IP2**).
- **vLLM PagedAttention + preemption** / **SGLang RadixAttention** → share
  sub-prefixes between divergent agents (our **RX2** + `paged_kv`).
- **Splitwise (ISCA'24) / DistServe (OSDI'24)** → disaggregate prefill/decode
  (roadmap, not immediate).
- **SpecInfer / Medusa / EAGLE / Sequoia** → spec decode; `accept_rate`/`rollbacks`
  are the thermometer (our MTP).
- **SGLang / vLLM `/metrics`** → shape of the metrics (TTFT/TPOT/ITL/queue/cache-hit).

## 5. Slices

| ID | Slice | Files (anchors) | State |
|----|-------|--------------------|--------|
| M1 | Native metrics + `/config` | `server/src/metrics.rs` (`MetricsSnapshot` :14), `server/src/lib.rs` (routes), `gpu/src/host_prof.rs` (`AR_GPU`=3, `VF_GPU`=9) | **running** (`ctx_945a08b5a36b`) |
| M2 | Traces + per-session | `server/src/lib.rs` (header `x-llmh-session`), new `server/src/session_metrics.rs`, `/metrics/sessions`; UI `SessionsTab` | queued |
| M3 | Advisor + Config tab | `ui/server/advisor.ts` (new) + `/api/advisor`, `ui/src/ConfigTab.tsx` (new), consumes `/config`+`/metrics`+`/metrics/sessions` | queued (after M1/M2) |
| M4 | A/B auto-tuner | `scripts/` + advisor (propose config → measure → keep) | later |
| M5 | Real-load harness | `scripts/` (N real agents) | later |
| G2 | Grammar FSM (`llguidance`) | see `docs/specs/2026-12-21-choro-reasoner-grammar-spec.md` | queued |
| RX2 | Radix + `paged_kv` | see `docs/specs/2026-12-21-choro-radix-prefix-cache-spec.md` | queued |
| IP2 | Interleaved prefill | see `docs/specs/2026-12-21-choro-interleaved-prefill-spec.md` | queued |

### Global gates (every slice)
- `cargo check --release --workspace --tests` → **0 warnings / 0 errors** (no
  `#[allow]`/`#[ignore]`/`--skip`).
- `cd ui && bun test && bun exec tsc --noEmit && bun run build` (UI slices).
- Do not commit `ui/node_modules/` / `ui/dist/`. No push/deploy.
- GPU only under `lockf`, AC, `serve_process_count == 1`.

## 6. Execution order

1. **M1** (running) + **RX2** + **IP2** (disjoint files, specs ready).
2. **M2** (after M1 frees `lib.rs`) + **G2** (new `grammar.rs`, sequential in `lib.rs`).
3. **M3** (after M1/M2 + integration of the UI V2 worker `ctx_01b6a799dde6`).
4. **M4/M5** (after M3 stabilizes).
