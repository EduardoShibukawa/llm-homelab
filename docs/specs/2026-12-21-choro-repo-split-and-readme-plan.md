---
id: PLAN-CHORO-REPO-SPLIT
title: "Plan — Split of the `choro` Repo & Educational Open-Source README"
type: plan
status: draft
layer: "5. Technical Specifications (Specs)"
updated: 2026-12-21
---

# Plan — Extraction of the **`choro`** repo (formerly `llmh`)

> **Execution:** start only **after** finishing and visually verifying the Dashboard UI MVP (`docs/specs/2026-12-21-llmh-dashboard-ui-spec.md`).

## 1. Vision & Separation of Responsibilities
- **`llm-homelab` (kept):** personal lab (local packs, notebooks, comparative experiments, raw history).
- **`choro` (new public/open-source repo):** modular inference engine in Rust + Metal/OCP (`DeviceCaps`), `Axum` server, **`palco`** Dashboard UI (`Bun + Hono + Vite + React 19`), `mise` CLI + `scripts/serve.ts`, reproducible benchmarks and educational documentation.

## 2. Split Phases

### Phase 1 — Name & availability validation
- Confirm the final slug (`choro` vs `choro-engine` / `choro-rs` on `crates.io` — note: `Future-Picnic/choro` exists, a desktop workspace in GPUI, not an inference engine).
- Define the package/binary name (`choro` CLI: `choro serve`, `choro ui`, `choro bench`).

### Phase 2 — Clean extraction (no junk/GBs)
- Extract **only** the clean allowlist while preserving history (`git filter-repo` or a clean clone in `../choro`):
  - `engine/`
  - `ui/`
  - `scripts/serve.ts`, `scripts/bench_coding_agent.py`, `scripts/bench_greenfield_suite.py`, `scripts/greenfield_visual.py`, `scripts/quality_gate.py`, `scripts/ab_ttft.py`
  - `bench/greenfield/`
  - `mise.toml`, `Makefile`, `AGENTS.md`, `CONTRIBUTING.md`, `.claude/skills/`
  - `docs/ADRs/`, `docs/architecture/`, `docs/reference/`, `docs/specs/`, `docs/benchmarks/`
- Guarantee **zero** secrets, keys, heavy artifacts or hardcoded personal paths in the new repo.
- Add a normal `.gitignore` (no hacky `/*` allowlist).

### Phase 3 — Structure of the `README.md` (`~120–150` lines, landing page)
Based on live research into `vLLM` (111L), `llama.cpp` (103L), `SGLang` (122L), `mlx-lm`, `oMLX`, `candle`, `ripgrep`, `ratatui`, `yazi` (87L), `git-cliff` and `wezterm`:

1. **Centered hero:** light/dark logo (`<picture>`), 1-line tagline, **3–6 badges** (`flat-square`), horizontal navigation bar (`Quickstart · Benchmarks · Hardware · Docs · Architecture`).
2. **Motivation + Music — Why `choro`?**
   - Short, authentic blockquote (flute, mandolin, 7-string guitar, cavaquinho and pandeiro in virtuosic sync ↔ MoE + speculative decode + continuous batching + QSA sparse attention).
   - 1 highlight line: `💡 Deep dive: Why choro is fast (and what we rejected)` → `docs/architecture/llm-homelab-engine-guide.md`.
   - *(Optional and light)* ecosystem name map (`choro`, `palco`, `pandeiro`, `bandolim`).
3. **Quickstart (3 commands, < 60s):** `mise install` → `mise run serve:start` → `mise run ui`.
4. **Real benchmarks (`ripgrep` pattern, M3 Max 48 GB, AC Power):**
   - Header with hardware, OS/AC, model/quant and a 1-line reproduction command.
   - Explicitly separate **PP/TTFT** (cold vs `prefix_cache` hit), **TG/decode tok/s** and **concurrency/memory**, using **bold + multiplier (`1.00x`)**.
   - Honest sub-table of *"performance cliffs"* (e.g. cold TTFT at 32K, `batch=1` memory-bound, cache cliff solved at 6144 MB).
   - Honest note on engines on other hardware (`oMLX`, `Nibbler`, `Strata` = method reference, zero made-up numbers).
5. **Supported Hardware & Models (compact table, `SGLang` pattern):** `Apple M3 Max` (verified), `M4/M5` and `CUDA` (roadmap via `DeviceCaps`).
6. **How it works inside (`<details><summary>Architecture</summary>`, `oMLX` pattern):**
   - Collapsible Mermaid/ASCII diagram + short list of crates (`## Structure`, `candle` pattern).
7. **Contributing, Author & Support (`wezterm` / `git-cliff` pattern):**
   - 3–4 lines pointing to `CONTRIBUTING.md` (including the policy on AI-assisted PRs and regression gates).
   - Short **Author & Contact:** block: GitHub + **LinkedIn** (*Open to Work*).
   - **Buy me a beer / Sponsor:** `.github/FUNDING.yml` (`github`, `ko_fi` or `buy_me_a_coffee`) + optional Pix in the README.

### Phase 4 — Final gates in the new `choro` repo
- `cargo check --release --workspace --tests` → **0 warnings, 0 errors**.
- `cargo test --release --workspace --lib -- --skip ignored` → **100% PASS**.
- `arq3_arch_layers` → **4/4 PASS**.
- `cd ui && bun test && bun run build` → **PASS**.
- `mise run serve:status` + visual verification of the UI.
