# TASK-004 — Estruturação do engine (trilha T-ARQ)

Origem: ADR 006 (`docs/ADRs/006-engine-layered-runtime.md`), `docs/reference/rust-perf-conventions.md` e `docs/reference/architecture-vertical-slices.md`. Aprovado como próximo passo pelo owner em 2026-12-15.

**Regra de ouro:** estruturação do que já existe. Nenhuma mudança de algoritmo, kernel ou resultado numérico. A trilha T-IDX (métricas de tok/s) tem precedência: fatias T-ARQ que precisam de GPU ou de janela exclusiva só rodam quando não houver fatia T-IDX aberta.

Regras comuns das fatias: `docs/tasks/_worker_specs/ARQ-COMMON.md`.

## Como priorizar

Cada item recebe três notas de 1 a 5:
- **Valor (V):** protege as medições, destrava trabalho em paralelo ou evita bug.
- **Urgência (U):** quanto custa adiar; sobe se o problema já nos atingiu.
- **Esforço (E):** tamanho e risco de conflito.

**Prioridade = (V + U) / E.** Depois da nota, entram duas restrições:
1. **Dependências:** a ordem que uma fatia exige vem antes da nota.
2. **Recurso:** fatias de *só documentação* rodam em paralelo com a T-IDX. *Precisa de GPU quieta* e *janela exclusiva* (mexe em arquivos de todos) esperam a T-IDX fechar.

Reavalie as notas ao fechar cada fatia: o que foi aprendido muda o valor das outras.

## Backlog priorizado

| Ordem | Fatia | O que | V | U | E | Prioridade | Recurso | Depende de |
|---|---|---|---|---|---|---|---|---|
| 1 | ARQ0a | `rust-toolchain.toml` fixo; `#[ignore = "motivo"]` nos 33 ignores sem motivo | 4 | 4 | 1 | **8,0** | compila (CPU) | — |
| 2 | ARQ0b | Guardas de benchmark: abortar fora de AC ou sem o lock; gravar condições no JSON | 5 | 5 | 2 | **5,0** | GPU quieta (validar) | — |
| 3 | ARQ5 | A/B do perfil de release (LTO, `codegen-units = 1`) | 2 | 2 | 1 | **4,0** | GPU quieta | ARQ0a, ARQ0b |
| 4 | ARQ0c | `justfile` com comandos nomeados (gates, bench, A/B, juiz) | 4 | 3 | 2 | **3,5** | compila | ARQ0b |
| 5 | ARQ1 | `engine/ARCHITECTURE.md` (codemap, camadas, invariantes, tabela de env vars) | 4 | 3 | 2 | **3,5** | só doc | — |
| 6 | ARQ2 | Dividir `verify.rs` e `spec.rs` em módulos, com `//!` por módulo | 5 | 3 | 3 | **2,7** | janela exclusiva + GPU | ARQ1, ARQ0c |
| 7 | ARQ1b | Doc de convenções numéricas e de kernel; `AGENTS.md` por crate; templates de spec/relatório | 3 | 2 | 2 | **2,5** | só doc | ARQ1 |
| 8 | ARQ7 | Testes de propriedade (sampler, aceite especulativo) com seed fixa | 3 | 1 | 2 | **2,0** | compila | — |
| 9 | ARQ4 | `[workspace.lints]`, `SAFETY:` faltantes, `unwrap` → `expect`, `as` → `try_from` em tamanhos | 3 | 2 | 3 | **1,7** | janela exclusiva | ARQ2 |
| 10 | ARQ0d | Configuração única (struct lida uma vez) e ciclo de vida das 111 `LLMH_*` | 4 | 2 | 4 | **1,5** | janela exclusiva + GPU | ARQ1, ARQ2 |
| 11 | ARQ3 | Cortar ciclos (`k_*` → runtime/blocos; runtime ↔ estratégias) | 4 | 2 | 4 | **1,5** | janela exclusiva + GPU | ARQ2 |
| 12 | ARQ6 | `tracing` no lugar de `eprintln!` e flags de log avulsas | 3 | 1 | 3 | **1,3** | GPU (overhead) | ARQ0d |
| 13 | ARQ8 | (Opcional) separar `gpu` em crates | 2 | 1 | 5 | **0,6** | janela exclusiva + GPU | ARQ3 |

**Pode começar já, em paralelo com a T-IDX:** ARQ1 (só doc). ARQ0a compila; espere a fatia T-IDX aberta terminar as medições de tempo.

## Juízes

Toda fatia tem juiz de família diferente do worker (regra do projeto). Fatias de só documentação levam revisão do coordenador mais um juiz leve. Fatias de código levam juiz completo com os gates do `ARQ-COMMON.md`.

## Status

Atualizar `docs/tasks/_runner/status.txt` com linhas ancoradas `<data> <hora> ARQxx PASS`.
