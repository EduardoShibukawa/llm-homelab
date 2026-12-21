---
id: PLAN-CHORO-REPO-SPLIT
title: "Plano — Split do Repo `choro` & README Open-Source Educacional"
type: plan
status: draft
layer: "5. Technical Specifications (Specs)"
updated: 2026-12-21
---

# Plano — Extração do repo **`choro`** (ex-`llmh`)

> **Execução:** iniciar somente **após** finalizar e verificar visualmente o MVP da Dashboard UI (`docs/specs/2026-12-21-llmh-dashboard-ui-spec.md`).

## 1. Visão & Separação de Responsabilidades
- **`llm-homelab` (mantido):** laboratório pessoal (packs locais, notebooks, experimentos comparativos, histórico bruto).
- **`choro` (novo repo público/open-source):** inference engine modular em Rust + Metal/OCP (`DeviceCaps`), servidor `Axum`, Dashboard UI **`palco`** (`Bun + Hono + Vite + React 19`), CLI `mise` + `scripts/serve.ts`, benchmarks reprodutíveis e documentação educacional.

## 2. Fases do Split

### Fase 1 — Validação de nome & disponibilidade
- Confirmar slug final (`choro` vs `choro-engine` / `choro-rs` no `crates.io` — nota: existe `Future-Picnic/choro`, um workspace desktop em GPUI, não é inference engine).
- Definir nome de pacote/binário (`choro` CLI: `choro serve`, `choro ui`, `choro bench`).

### Fase 2 — Extração limpa (sem lixo/GBs)
- Extrair **apenas** o allowlist limpo preservando histórico (`git filter-repo` ou clone limpo em `../choro`):
  - `engine/`
  - `ui/`
  - `scripts/serve.ts`, `scripts/bench_coding_agent.py`, `scripts/bench_greenfield_suite.py`, `scripts/greenfield_visual.py`, `scripts/quality_gate.py`, `scripts/ab_ttft.py`
  - `bench/greenfield/`
  - `mise.toml`, `Makefile`, `AGENTS.md`, `CONTRIBUTING.md`, `.claude/skills/`
  - `docs/ADRs/`, `docs/architecture/`, `docs/reference/`, `docs/specs/`, `docs/benchmarks/`
- Garantir **zero** segredos, chaves, artefatos pesados ou caminhos pessoais hardcoded no repo novo.
- Adicionar `.gitignore` normal (sem `/*` allowlist de gambiarra).

### Fase 3 — Estrutura do `README.md` (`~120–150` linhas, landing page)
Baseada na pesquisa ao vivo em `vLLM` (111L), `llama.cpp` (103L), `SGLang` (122L), `mlx-lm`, `oMLX`, `candle`, `ripgrep`, `ratatui`, `yazi` (87L), `git-cliff` e `wezterm`:

1. **Hero centralizado:** logo light/dark (`<picture>`), tagline de 1 linha, **3–6 badges** (`flat-square`), barra horizontal de navegação (`Quickstart · Benchmarks · Hardware · Docs · Architecture`).
2. **Motivação + Música — Por que `choro`?**
   - Blockquote curto e autêntico (flauta, bandolim, violão 7 cordas, cavaquinho e pandeiro em sincronia virtuosa ↔ MoE + speculative decode + continuous batching + QSA sparse attention).
   - 1 linha de destaque: `💡 Deep dive: Why choro is fast (and what we rejected)` → `docs/architecture/llm-homelab-engine-guide.md`.
   - *(Opcional e leve)* mapa de nomes do ecossistema (`choro`, `palco`, `pandeiro`, `bandolim`).
3. **Quickstart (3 comandos, < 60s):** `mise install` → `mise run serve:start` → `mise run ui`.
4. **Benchmarks reais (padrão `ripgrep`, M3 Max 48 GB, AC Power):**
   - Cabeçalho com hardware, SO/AC, modelo/quant e comando de reprodução em 1 linha.
   - Separar explicitamente **PP/TTFT** (frio vs `prefix_cache` hit), **TG/decode tok/s** e **concorrência/memória**, usando **negrito + multiplicador (`1.00x`)**.
   - Sub-tabela honesta de *"performance cliffs"* (ex.: TTFT frio em 32K, `batch=1` memory-bound, cache cliff resolvido em 6144 MB).
   - Nota honesta sobre motores em outro hardware (`oMLX`, `Nibbler`, `Strata` = referência de método, zero números inventados).
5. **Hardware & Modelos Suportados (tabela compacta, padrão `SGLang`):** `Apple M3 Max` (verificado), `M4/M5` e `CUDA` (roadmap via `DeviceCaps`).
6. **Como funciona por dentro (`<details><summary>Architecture</summary>`, padrão `oMLX`):**
   - Diagrama Mermaid/ASCII colapsável + lista curta de crates (`## Structure`, padrão `candle`).
7. **Contribuição, Autor & Apoio (padrão `wezterm` / `git-cliff`):**
   - 3–4 linhas apontando para `CONTRIBUTING.md` (incluindo política de PRs assistidos por IA e gates de regressão).
   - Bloco curto **Author & Contact:** GitHub + **LinkedIn** (*Open to Work*).
   - **Buy me a beer / Sponsor:** `.github/FUNDING.yml` (`github`, `ko_fi` ou `buy_me_a_coffee`) + Pix opcional no README.

### Fase 4 — Gates finais no novo repo `choro`
- `cargo check --release --workspace --tests` → **0 warnings, 0 errors**.
- `cargo test --release --workspace --lib -- --skip ignored` → **100% PASS**.
- `arq3_arch_layers` → **4/4 PASS**.
- `cd ui && bun test && bun run build` → **PASS**.
- `mise run serve:status` + verificação visual da UI.
