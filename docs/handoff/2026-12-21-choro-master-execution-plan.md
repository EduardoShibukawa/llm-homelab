# Plano Mestre de Execução — `llm-homelab` → **`choro`** (Checklist Auto-Contido)

**HEAD base:** `393a7ba` (`main`, **sem `push`**)  
**Servidor vivo:** `http://127.0.0.1:8011` (`pid=9350`, **`LLMH_BATCH_DECODE=1`**, `B=8` slots, `LLMH_PREFIX_CACHE_MAX_MB=6144`, `LLMH_VERIFY_GDN_FUSE=1`, `MTP_DEPTH=3`, `log=/tmp/llmh_serve.log`).  
**Regra de custo:** delegar execução para **`--agent pi --model llmh/qwen4-mtplx`** (`$0` API) ou `opencode-go/*`; nunca `#[allow]`/`#[ignore]`/`--skip`; manter `cargo check --release --workspace --tests` com **0 warnings / 0 erros**.

---

## 1. Workers em andamento (coletar & comitar primeiro!)

Run Orca: `run_5c9090ba8dd5` (`orca orchestration check --run run_5c9090ba8dd5 --terminal <seu_terminal>`).

- [ ] **`ctx_317e96467332` (`pi/llmh`) — Dashboard UI MVP (`ui/`)**
  - Escopo: `ui/` (`Bun + Hono + Vite + React 19 + CSS tokens + <svg> inline` em `127.0.0.1:8012`).
  - Gate: `cd ui && bun test && bun run build` PASS.
  - Verificação visual obrigatória: subir `ui/server/index.ts`, tirar screenshots `1280×800` e `390×844` via Chrome headless, inspecionar PNGs + rodar juiz VLM local (`:8011`, `response_format: json_object`, `enable_thinking: false`).
  - Commit: `git add -f ui/ && git commit -m "feat(ui): add dashboard UI MVP (Bun+Hono+Vite+React 19)"` (sem `node_modules/` / `dist/`!).
- [ ] **`ctx_0b667d3dcba5` (`pi/llmh`) — `G1` (`engine/crates/server/src/thinking.rs`)**
  - Escopo: reserva automática de output para requests `response_format: json_*` sem `thinking_budget`.
  - Gate: `cargo check --release --workspace --tests` (0 warnings) + `cargo test --release -p server --lib -- --skip ignored`.
  - Commit: `feat(server): auto-reserve output tokens for JSON thinking requests (G1)`.
- [ ] **`ctx_59344881f96c` (`pi/llmh`) — `IP1` (`engine/crates/server/src/batch_rt.rs`)**
  - Escopo: struct `PrefillBudget` + parser `LLMH_BATCH_PREFILL_CHUNK` (default `0` = blocking).
  - Gate: idem acima.
  - Commit: `feat(server): add configurable PrefillBudget helper for BatchEngine (IP1)`.
- [ ] **`ctx_ada6b662046c` (`antigravity`) — `GET /metrics` JSON (`server/src/metrics.rs` + `lib.rs`)**
  - Escopo: `uptime_s`, `pid`, `rss_mb`, `swap_*_mb`, `serve_process_count`, `requests_*`, `gpu_oom_errors`.
  - Gate: idem acima.
  - Commit: `feat(server): add native GET /metrics JSON observability endpoint`.

---

## 2. Rebuild & Restart Único (após os 4 acima)

- [ ] `cd engine && cargo build --release --bin serve`
- [ ] `PORT=8011 mise x -- bun run scripts/serve.ts restart` *(já mata process group `-pid` e evita órfãos, fix `393a7ba`)*
- [ ] `curl -sf http://127.0.0.1:8011/health`
- [ ] `curl -sf http://127.0.0.1:8011/metrics` *(confirmar `serve_process_count == 1`, `swap_used_mb`, `gpu_oom_errors == 0`)*
- [ ] Verificar `/tmp/llmh_mem_watch.log` (monitor de 1 min × 10 ticks).

---

## 3. Próximas Fatias (Ordem de ROI)

### A. Superar SGLang (specs prontas em `docs/specs/`)
- [ ] **`G2`** (`docs/specs/2026-12-21-choro-reasoner-grammar-spec.md`): `llguidance` FSM comprimida pós-`</think>`.
- [ ] **`RX2`** (`docs/specs/2026-12-21-choro-radix-prefix-cache-spec.md`): ligar `RadixPrefixIndex` (`9d9f485`) ao `prefix_cache.rs` + `paged_kv` atrás de `LLMH_PREFIX_CACHE=radix` + A/B multi-agente.
- [ ] **`IP2`** (`docs/specs/2026-12-21-choro-interleaved-prefill-spec.md`): state machine de prefill interleaved no `BatchEngine` + A/B `tpot_p95_ms`.

### B. Dashboard UI (`docs/specs/2026-12-21-llmh-dashboard-ui-spec.md`)
- [ ] **UI V1:** aba **Sessões** (`agentsview` `:8080`, filtro `llm_homelab`) + aba **Benchmarks** (`/tmp/bench_coding_agent_*.json` + `/tmp/greenfield_suite_*.json`).
- [ ] **UI V2:** consumir `GET /metrics` nativo + aba **Playground** (`effort: off/low/high/xhigh`, `reasoning_tokens` vs `content_tokens`) + comparador visual lado a lado.

### C. Qualidade & AgentsView (opcional)
- [ ] Ajustar rubrica de `game_snake` em `bench/greenfield/tasks.json` (estado inicial).
- [ ] Parser real de JSONL `usage` para `--harness pi` em `scripts/bench_greenfield_suite.py` + rodar V1 em `pi`.
- [ ] `SPEC-A9`: rodar lote pequeno no `agentsview recall extract run` usando `llmh` local (`$0` API; `daemon stop` → run → `daemon start`).
- [ ] `SPEC-A10`: rodar `insight generate --project llm_homelab` quando o limite do Claude resetar.

### D. Split **`llm-homelab` → `choro`** (`docs/specs/2026-12-21-choro-repo-split-and-readme-plan.md`)
- [ ] Escolher slug final (`choro` vs `choro-engine` / `choro-rs`).
- [ ] Extrair allowlist limpo para `../choro` (`engine/`, `ui/`, `scripts/`, `bench/greenfield/`, `mise.toml`, `Makefile`, `AGENTS.md`, `CONTRIBUTING.md`, `.claude/skills/`, `docs/`).
- [ ] Criar `README.md` (`~120–150` linhas, landing page): hero + badges + *Música: Por que `choro`?* + quickstart + benchmarks M3 Max padrão `ripgrep` + `<details>Architecture</details>` + `CONTRIBUTING.md` + LinkedIn (*Open to Work*) + `.github/FUNDING.yml`.
- [ ] Rodar todos os gates no repo novo (`cargo check/test`, `arq3_arch_layers`, `bun test && bun run build`, `mise run serve:status`).

---

## 4. Já concluído hoje (não refazer)
- `d146ef3` Validação pós-S8/S9/S10 (`8K` / `32K` / `greenfield_visual`)
- `82e5aca` Auditoria AgentsView `SPEC-A9` & `SPEC-A10`
- `d5b3070` `SPEC-002` reconciliada, `SPEC-003` superada, 3 skills `llmh-*`
- `f867202` Skill `llmh-orchestrate` + `AGENTS.md` (Orquestrador vs Worker)
- `bd43d13`, `87350b0`, `cad27e8`, `61583f9`, `ad711ea` Greenfield multi-domínio V1 (`5/5 det=PASS`, `vlm_judge` + `text_judge`)
- `b56b2a7` `response_format: json_object | json_schema` no `serve` (`agentsview recall extract doctor` local OK: `470 prompt + 67 completion tok`)
- `d7fa2a3`, `347ce0f`, `4c3290c`, `22b661c`, `d8ef575`, `eb3caad` Refactor extensível **`R1–R6`** (0 warnings, **282/282** lib tests, **4/4** `arq3_arch_layers`)
- `d16760e`, `ce7b944`, `393a7ba` `scripts/serve.ts` (Bun) + `mise.toml` + `Makefile` wrappers + **`LLMH_BATCH_DECODE=1` default** + fix anti-órfão (`kill(-pid)` + `SIGKILL`)
- `9d9f485` `RX1` `RadixPrefixIndex` (`26/26` `server --lib`)
- `4c9c17c`, `4eabbd1`, `0d1f76c`, `0be6d6e`, `b48cfa0` Specs UI (`Bun+Hono+Vite+React 19`), split `choro` + pesquisa README OSS, e 3 specs SGLang
