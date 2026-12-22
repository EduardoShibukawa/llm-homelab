# AGENTS — llm-homelab

Guia curto para qualquer agente (Claude, Codex, pi, OpenCode, Orca) que vai
trabalhar neste repositório. Os detalhes ficam nos documentos apontados aqui.

**Leia primeiro: [`docs/INTENT.md`](docs/INTENT.md)** — a direção do owner. Toda rotina e
tarefa lê esse arquivo antes de agir; quando o trabalho contradiz o intent, para e pergunta.

## O que é

Inference engine próprio em Rust + Metal/MSL para Qwen4-35B-A3B num MacBook Pro
M3 Max, mais um dashboard local e a base de conhecimento do laboratório.

| Caminho | O que é |
|---|---|
| `engine/` | Workspace Rust com 7 crates: `backend`, `loader`, `model` (oráculo CPU), `gpu`, `harness_io`, `tokenizer`, `server`. Mapa em [`engine/ARCHITECTURE.md`](engine/ARCHITECTURE.md). Roda em macOS (Apple Silicon); no Linux compila, os testes de CPU (`loader`, `model`, `tokenizer`, `harness-io`) rodam e os crates Metal compilam vazios. |
| `ui/` | Dashboard (Bun + Hono + Vite + React 19). Roda em qualquer SO. |
| `docs/` | Visão, ADRs, ASRs, PRDs, specs, tasks, benchmarks, reviews. Índice em [`docs/README.md`](docs/README.md). |
| `bench/`, `scripts/` | Benchmarks, A/B, quality gate e `serve.ts`. |
| `.claude/skills/` | Skills `llmh-*` (abaixo). |

O `.gitignore` é uma allowlist (`/*` e depois `!/engine/`, `!/docs/` ...). Um
arquivo novo na raiz só entra no git com uma linha `!/<nome>` no `.gitignore`.

## Leia antes de mexer

- Crates: [`engine/crates/gpu/AGENTS.md`](engine/crates/gpu/AGENTS.md) e [`engine/crates/server/AGENTS.md`](engine/crates/server/AGENTS.md).
- Checklist de PR: [`CONTRIBUTING.md`](CONTRIBUTING.md).
- Desenho e invariantes: [`docs/ADRs/006-engine-layered-runtime.md`](docs/ADRs/006-engine-layered-runtime.md), [`docs/reference/numeric-conventions.md`](docs/reference/numeric-conventions.md), [`docs/reference/kernel-conventions.md`](docs/reference/kernel-conventions.md).
- Skills: `llmh-orchestrate` (coordenar workers), `llmh-pr-verify` (verificar uma fatia), `llmh-kernel-parity` (mexer em kernel), `llmh-bench` (medir).

## Comandos

```bash
# engine (macOS), a partir da raiz
mise run verify                                  # fmt + check + testes de lib + UI (antes de comitar: cd engine && cargo fmt --all)
mise run check                                   # cargo check release do workspace, com testes
mise run test                                    # testes de lib sob o lock de GPU (sem os #[ignore])
make test                                        # suíte completa do workspace (serial, release)
make gate TEST=<alvo>                            # um gate de GPU/pack
make gates-pack                                  # todos os gates de pack
make ratchet                                     # métricas contra docs/benchmarks/ratchet.json

# ui (qualquer SO)
cd ui && bun install --frozen-lockfile && bun test server src && bunx tsc --noEmit
```

`justfile` e `Makefile` chamam o mesmo runner (`docs/tasks/_runner/arq0c.py`).
Fora do macOS: `cd engine && cargo test --release --workspace` (testes de CPU, como o job `engine-linux`) e os comandos da UI; os gates de GPU só no Mac.

## Regras

1. **GPU é exclusiva.** Todo gate, bench ou servidor que usa a GPU roda sob
   `lockf -k /tmp/llmh-pack.lock`, em release, com `--test-threads=1`, na
   tomada, e sem outro processo de GPU (inclusive um worker `pi` usando `:8011`).
2. **Sem `--ignored` o teste de pack é pulado em silêncio.** Um gate só conta
   quando rodou com `--ignored` e o pack (`LLMH_PACK`).
3. **Não mascarar.** Nada de `#[allow]`, `#[ignore]` ou `--skip` para fazer
   passar; corrija a causa. `cargo check --release --workspace --tests` fica
   com 0 avisos.
4. **Paridade não se negocia.** Tiers T0/T1/T2 em `engine/crates/gpu/src/harness.rs`;
   não afrouxe limites. O crate `model` é o oráculo e não é editado por fatias Metal.
5. **Ratchet é do owner.** Não edite `docs/benchmarks/ratchet.json` nem
   `docs/tasks/TASK-003-artifacts/compare_V12.json`. Métricas novas vão para
   `docs/tasks/TASK-003-artifacts/ratchet_pending/<FATIA>.json`.
6. **Não versione artefatos.** JSON de benchmark, dumps `.npy`, logs e pesos
   ficam fora do git (`CONTRIBUTING.md` §2.6).
7. **Workers não comitam nem fazem push.** O coordenador integra (skill
   `llmh-orchestrate`). Comite com a sua identidade real de git, não `Test`.
8. **Não rode `cargo clean`** (o build release do workspace é caro).
9. **Sem segredo nem infraestrutura do homelab no git ou nos logs** (regra do
   owner para qualquer repo, mesmo privado): nada de chave, token ou senha no código
   ou no histórico; nada de IP, hostname ou porta de máquina real do homelab nos
   arquivos nem nos logs dos jobs (`localhost`/`127.0.0.1` com porta pode). Segredo que vazar é revogado primeiro; veja `docs/INTENT.md`.

## Estado

O plano do engine está em [`docs/PLANO_ENGINE.md`](docs/PLANO_ENGINE.md); o
andamento das fatias, em `docs/specs/` e `docs/tasks/`. [`HANDOFF.md`](HANDOFF.md) é um retrato antigo
(2026-12-10 a 12-14): confira no código antes de confiar em caminhos ou números
de linha.
