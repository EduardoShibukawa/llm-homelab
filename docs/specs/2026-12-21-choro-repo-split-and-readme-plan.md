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

### Fase 3 — Estrutura do `README.md` (no padrão dos melhores engines OSS)
1. **Hero:** banner/arte temática brasileira (`choro`), tagline de 1 linha, badges (Rust, Metal/Apple Silicon, License, CI, Sponsor/Beer).
2. **Quickstart (3 comandos):** `mise install` → `mise run serve:start` → `mise run ui`.
3. **Música — Por que `choro`?**
   - Explicação curta e autêntica (flauta, bandolim, violão 7 cordas, cavaquinho e pandeiro em sincronia virtuosa ↔ MoE + speculative decode + continuous batching + QSA sparse attention).
   - *(Opcional e leve)* mapa de nomes do ecossistema (`choro`, `palco`, `pandeiro`, `bandolim`).
4. **Benchmarks reais (M3 Max 48 GB, AC Power):**
   - Tabela `choro` vs `MTPLX` no mesmo hardware + comando exato de reprodução.
   - Nota honesta sobre motores em outro hardware (`oMLX`, `Nibbler`, `Strata` = referência de método, zero números inventados).
5. **Como funciona por dentro (Diagramas Mermaid):**
   - Arquitetura em camadas (`Axum → PrefixCache → Runtime KV/GDN/PLE → Spec/MTP → DecodePlan → Kernels → DeviceCaps`).
   - Ciclo `draft → verify → commit/rollback`.
6. **Seção Educacional (*Learn from this engine*):**
   - Por que cada otimização funcionou (teoria + antes/depois).
   - O que testamos e **rejeitamos** (`S1`, `S3-q u8`, `S5`, `S6`).
   - Precisão numérica & tiers de paridade `T0 / T1 / T2`.
   - Como adicionar um novo backend (**M4 / M5 / CUDA**).
7. **Contribuição, Autor & Apoio:**
   - Link para `CONTRIBUTING.md` + `good first issue` checklist.
   - Seção **Author:** LinkedIn + nota *"Open to Work"*.
   - **Buy me a beer / Sponsor:** `.github/FUNDING.yml` (`github`, `ko_fi` ou `buy_me_a_coffee`) + Pix opcional no README.

### Fase 4 — Gates finais no novo repo `choro`
- `cargo check --release --workspace --tests` → **0 warnings, 0 errors**.
- `cargo test --release --workspace --lib -- --skip ignored` → **100% PASS**.
- `arq3_arch_layers` → **4/4 PASS**.
- `cd ui && bun test && bun run build` → **PASS**.
- `mise run serve:status` + verificação visual da UI.
