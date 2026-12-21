---
id: SPEC-CHORO-OBSERVABILITY-SELF-TUNING
title: "Observabilidade, Debug e Auto-ajuste — loop fechado de batch"
type: spec
status: draft
layer: "5. Technical Specifications (Specs)"
updated: 2026-12-21
---

# Spec — Observabilidade, Debug e Auto-ajuste (`choro`)

> **Motivação (incidente real de 2026-12-21):** 4 agentes `pi` concorrentes no
> `:8011` → swap 5GB→10GB (88% usado), `queue_depth=7`, prompts de 16K–69K
> tokens, prefills de 38–116s, `disk_spill` pro SSD e um wave travado 331s com
> 0 tokens (`batch_rt: wave_start active=0`). O dashboard não mostrava *qual*
> sessão era a vilã nem *por quê*. Bench sintético nunca reproduz isso — **carga
> real multi-agente é o teste definitivo**.

## 1. Filosofia

1. **Batch é o modo padrão** (não mais "1 por vez"). N agentes → *um mesmo*
   processo `serve` (continuous batching, `B=8`, `LLMH_BATCH_DECODE=1`).
2. **Um único dono da GPU** permanece incondicional: `serve_process_count == 1`,
   nunca 2º `serve`/benchmark de GPU concorrente (arquitetura Metal, não otimização).
3. **Loop fechado**: batch → telemetria → debug → sugestão → otimizar → mais batch.
   Concorrência é governada por telemetria, não por trava fixa.

## 2. Governança (mudança no `AGENTS.md`)

- **BATCH:** vários agentes/sessões podem usar `:8011` ao mesmo tempo.
  Recuar (reduzir concorrência) quando: `memory_pressure_level == critical`,
  `swap_used_mb` > ~90% do total, ou `queue_depth` acumulando sem drenar.
  `gpu_oom_errors` deve permanecer `0`.
- **Benchmarks de GPU** seguem serializados (`lockf -k /tmp/llmh-pack.lock`) e
  só com a fila drenada — medem, não competem com carga real.
- `pi`/`llmh` (`$0` API) roda em batch (até B=8, governado por telemetria);
  `opencode-go/*` em paralelo em arquivos disjuntos.

## 3. Camadas

### 3.1 Observabilidade
- **Métricas nativas** (Rust puro, sem shell-out — `ps`/`sysctl`/`pgrep` quebram
  sob sandbox): `libc::getrusage` (CPU), `libc::sysctlbyname` (`vm.loadavg`,
  `hw.ncpu`, `vm.swapusage`, `kern.memorystatus_vm_pressure_level`),
  `mach2::host_statistics64` (páginas free/active/inactive/wired/compressed),
  `libc::proc_pidinfo`/`proc_listallpids` (RSS e contagem de `serve`).
- **GPU busy**: `gpu/src/host_prof.rs` — acumulador sempre-ligado de `ar_gpu` +
  `vf_gpu` (índices `AR_GPU`/`VF_GPU`) → `gpu_busy_pct` por delta de wall.
- **Traces por request** (`x-llmh-session`): span `queue → prefill → decode →
  sample` com timestamps, amarrando os `ttft_prof`/`spec_prof` soltos de hoje.
- **Por sessão**: `/metrics/sessions` (TTFT/TPOT/tokens/prompt-size/fila por
  `x-llmh-session`), consumindo `agentsview` para nome/ID amigável.

### 3.2 Debug — atribuição automática de causa raiz
Regras de classificação sobre métricas+traces:
- `queue_depth` alto + `prefill_ms` dominante → **prefill bloqueante**.
- `disk_spill` recorrente + `cache_mb` cheio → **pressão de KV cache**.
- `memory_pressure` crítico + swap alto → **thrash de RAM**.
- `rollbacks` alto + `accept_rate` baixo → **tempestade de rollback** (spec).
- `gpu_busy` ≈ 100% + TPOT alto → **GPU saturada**.

### 3.3 Advisor — sugestão / auto-ajuste
Regras determinísticas sobre métricas+config+traces, com causa e ação (PT):
- `cache_mb ≥ 0.8×max` → aumentar `LLMH_PREFIX_CACHE_MAX_MB`.
- `disk_spill` recorrente → subir cache RAM ou reduzir contexto/sessão.
- prefill dominante + fila → ativar **chunked prefill** (IP2).
- `memory_pressure` crítico → reduzir `B`/slots.
- `gpu_oom > 0` → baixar cap de KV.
- Evolução (M4): auto-tuner que propõe config, mede A/B e mantém se melhorar.

### 3.4 Harness de carga real
N agentes reais (não bench sintético) como gate de regressão + playground de
estresse (injetar N agentes com prompts crescentes até achar o ponto de quebra).

## 4. Referências (engines + papers)

- **Sarathi-Serve (OSDI'24) / SGLang chunked prefill** → resolve prefill gigante
  bloqueando decode (nosso **IP2**).
- **vLLM PagedAttention + preemption** / **SGLang RadixAttention** → compartilhar
  sub-prefixos entre agentes divergentes (nosso **RX2** + `paged_kv`).
- **Splitwise (ISCA'24) / DistServe (OSDI'24)** → desagregar prefill/decode
  (roadmap, não imediato).
- **SpecInfer / Medusa / EAGLE / Sequoia** → spec decode; `accept_rate`/`rollbacks`
  são o termômetro (nosso MTP).
- **SGLang / vLLM `/metrics`** → shape das métricas (TTFT/TPOT/ITL/queue/cache-hit).

## 5. Fatias

| ID | Fatia | Arquivos (âncoras) | Estado |
|----|-------|--------------------|--------|
| M1 | Métricas nativas + `/config` | `server/src/metrics.rs` (`MetricsSnapshot` :14), `server/src/lib.rs` (rotas), `gpu/src/host_prof.rs` (`AR_GPU`=3, `VF_GPU`=9) | **em execução** (`ctx_945a08b5a36b`) |
| M2 | Traces + por-sessão | `server/src/lib.rs` (header `x-llmh-session`), novo `server/src/session_metrics.rs`, `/metrics/sessions`; UI `SessionsTab` | fila |
| M3 | Advisor + aba Config | `ui/server/advisor.ts` (novo) + `/api/advisor`, `ui/src/ConfigTab.tsx` (novo), consome `/config`+`/metrics`+`/metrics/sessions` | fila (após M1/M2) |
| M4 | Auto-tuner A/B | `scripts/` + advisor (propor config → medir → manter) | depois |
| M5 | Harness carga real | `scripts/` (N agentes reais) | depois |
| G2 | Grammar FSM (`llguidance`) | ver `docs/specs/2026-12-21-choro-reasoner-grammar-spec.md` | fila |
| RX2 | Radix + `paged_kv` | ver `docs/specs/2026-12-21-choro-radix-prefix-cache-spec.md` | fila |
| IP2 | Prefill interleaved | ver `docs/specs/2026-12-21-choro-interleaved-prefill-spec.md` | fila |

### Gates globais (toda fatia)
- `cargo check --release --workspace --tests` → **0 warnings / 0 errors** (sem
  `#[allow]`/`#[ignore]`/`--skip`).
- `cd ui && bun test && bun exec tsc --noEmit && bun run build` (fatias UI).
- Não commitar `ui/node_modules/` / `ui/dist/`. Não push/deploy.
- GPU só sob `lockf`, AC, `serve_process_count == 1`.

## 6. Ordem de execução

1. **M1** (em execução) + **RX2** + **IP2** (arquivos disjuntos, specs prontas).
2. **M2** (após M1 liberar `lib.rs`) + **G2** (novo `grammar.rs`, sequencial em `lib.rs`).
3. **M3** (após M1/M2 + integração do worker UI V2 `ctx_01b6a799dde6`).
4. **M4/M5** (após M3 estabilizar).
