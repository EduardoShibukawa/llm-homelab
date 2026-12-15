---
id: ADR-006
title: "ADR 006: Estruturação do engine como runtime de inferência em camadas"
type: adr
status: proposed
layer: "2. Architectural Decision Records (ADRs)"
updated: 2026-12-15
---

# ADR 006: Estruturação do engine como runtime de inferência em camadas

## Status

Proposto em 2026-12-15. Execução **depois** de fechar as métricas da trilha T-IDX. É estruturação do que já existe: nenhuma mudança de algoritmo, kernel ou número.

## Contexto

O engine (`engine/crates/`) já é, na prática, um runtime de inferência: kernels Metal, blocos que os compõem, planos capturados uma vez e reexecutados por passo, e um runtime com estado (KV, GDN, PLE). As camadas não estão escritas em lugar nenhum, e o código fura essa ordem em vários pontos. Levantamento por `use crate::` em 2026-12-15:

| Violação | Efeito |
|---|---|
| `k_index.rs` → `metal_engine`, `blk_qsa`; `k_attn.rs` → `blk_qsa` | Kernel depende de runtime e de bloco. |
| `blk_hc.rs` ↔ `blk_top.rs` | Ciclo entre blocos. |
| `metal_engine.rs` ↔ `verify`, `prefill`, `mtp`, `spec` | Ciclo runtime ↔ estratégias: quase toda fatia precisa tocar `metal_engine.rs`. |
| `plan.rs` → `metal_engine` | O plano consulta o runtime em vez de receber o que precisa. |

Arquivos grandes demais: `verify.rs` (3.740 linhas, das quais ~2.000 são fonte MSL) e `spec.rs` (3.146). Juntos, eles e os ciclos obrigaram a serializar fatias na T-IDX: IDXg×IDXh contaminaram medições, IDXi coordenou cada mudança em `spec.rs`, e IDXj/IDXk precisaram ser donas de quase todo o crate `gpu`.

Avaliado e descartado: Vertical Slice Architecture como arquitetura do engine, porque o núcleo é compartilhado e a paridade exige uma fonte de verdade por kernel (`docs/reference/architecture-vertical-slices.md`).

## Decisão

### Camadas (cada uma só depende das de baixo)

```
server        HTTP/SSE, thinking, toolcalls, detok          borda de entrada (depende só de LmEngine/SpecLmEngine)
runtime       metal_engine: estado KV/GDN/PLE, ciclo de vida, commit/rollback
strategies    decode · prefill · verify · spec (MTP, DepthController, FRSpec)  — um módulo por estratégia
plans         captura uma vez, reexecuta por passo
blocks        blk_gdn · blk_qsa · blk_moe · blk_hc · blk_ple · blk_top
kernels       k_* (uma fonte de verdade por kernel; fonte MSL em arquivo próprio)
backend       Metal: recorder, no-copy, arena                borda de hardware
loader/pack   pesos, mmap, sidecar PLE
model (CPU f64) = oráculo de referência, só para testes de paridade
```

### Invariantes arquiteturais (as que valem ser checadas)

1. Kernel não importa bloco, plano, estratégia nem runtime.
2. Estratégia não chama o runtime de volta: recebe um contexto (buffers, pipelines, estado emprestado) do runtime.
3. Plano é montado uma vez; o replay por passo não aloca, não lê variável de ambiente e não clona.
4. Um command buffer por verify (já existe `ensure!`).
5. Mudança de estrutura é bit-idêntica: hash de `idxj_verify_identity` e saída greedy iguais antes/depois.
6. `server` não conhece tipos de `gpu` além dos traits de engine.

### Padrões de design em Rust (usar onde o código já pede)

Rust usa padrões, mas expressos com tipos e traits, não com hierarquias de classe. Os que se aplicam aqui, ancorados no código atual:

| Padrão | Onde já existe / onde aplicar |
|---|---|
| **Strategy** (trait ou enum) | `TokenPolicy`, `DepthController`. Escolha de layout (`qmv_wide_rows_per_sg`) pode virar enum. Preferir `enum` + `match` quando o conjunto é fechado (sem `dyn`, sem custo). |
| **Command / Interpreter** | `Recorder` grava dispatches; `DecodePlan`/`VerifyPlan` são programas reexecutados. Manter explícito: "montar" e "executar" são tipos diferentes. |
| **Typestate** | `PendingVerify` → `commit`/`rollback`. Hoje o pulo do checkpoint do slot 0 é uma flag one-shot (`skip_slot0_checkpoint_once`) e `commit(0)` é recusado em runtime; com typestate (`Verified<SkipSlot0>`) o compilador recusaria. Aplicar onde houver protocolo de chamadas em ordem. |
| **Newtype** | Posições, índices de slot, ids de token, contagem de linhas (`rows`) como tipos distintos em vez de `usize`/`u32` soltos: evita trocar `pos` por `slot`. |
| **RAII guard** | Lock do pack, servidores de bench e buffers temporários liberados no `Drop`. |
| **Builder** | Configuração de plano e de engine (`FusionConfig`, opções de verify) em vez de vários `bool` posicionais. |
| **Enum no lugar de `bool`** (guia do Google) | `keep_slot0`, `copy_logits` e afins em assinaturas públicas. |

Não usar padrão por ornamento: trait só para programação genérica ou fronteira (guia do Google: "don't use traits merely to organize code").

### Legibilidade para humanos e agentes

1. **`engine/ARCHITECTURE.md`** no formato do matklad (rust-analyzer):
   - visão geral;
   - **codemap**: onde mora cada comportamento ("verify esparso: `verify/state.rs` + `k_index`");
   - **invariantes**, inclusive as de ausência ("kernel não importa runtime");
   - preocupações transversais (paridade, ratchet, lock da GPU).

   É o primeiro arquivo que um agente lê.
2. **Doc de módulo `//!`** no topo de cada arquivo:
   - o que é;
   - em que camada fica;
   - quem pode depender dele;
   - qual teste prova a paridade.
3. **Arquivos por abstração**, nomeados pelo item principal, com tamanho que caiba no contexto de um agente: ~800 linhas como alvo, fonte MSL fora do Rust.
4. **Testes como especificação:** cada estratégia aponta o seu gate (`v14_verify`, `v15_spec`, `idxg_long_mtp`) no `//!`.
5. **Lints que codificam as regras:**
   - `[workspace.lints]` com `undocumented_unsafe_blocks`, `clippy::perf` e `redundant_clone`;
   - opcional: um teste de arquitetura que falha se `k_*.rs` importar camada de cima (grep em `use crate::`).
6. **Specs de fatia com posse por módulo**, não por arquivo gigante.

## Plano de execução (próximos passos, após a T-IDX)

Backlog priorizado, specs e ordem: `docs/tasks/TASK-004-estruturacao.md` (fatias ARQ0a…ARQ8). Correspondência: S1→ARQ1, S2→ARQ2, S3→ARQ3, S4→ARQ4, S5→ARQ5, S6→ARQ8; a higiene (toolchain, guardas de bench, justfile, config única, tracing, proptest) entra como ARQ0a–d, ARQ6 e ARQ7.

Cada passo é uma fatia mecânica, numa janela sem outras fatias abertas, com dois gates:
- **saída**: `cargo test --workspace`, gates de pack e hash de `idxj_verify_identity` iguais;
- **velocidade**: A/B alternado de servidor 1K/8K dentro do ruído.

| # | Passo | Risco de desempenho |
|---|---|---|
| S1 | `engine/ARCHITECTURE.md` + `//!` por módulo (só documentação) | nenhum |
| S2 | Dividir `verify.rs` em `verify/{kernels, weights, state, result}` e `spec.rs` em `spec/{math, policy, depth, frspec, fast_mtp, engine}` | nenhum (mesmo crate, inline livre) |
| S3 | Cortar ciclos: tipos usados por `k_index`/`k_attn` descem para a camada de kernels; estratégias recebem contexto em vez de chamar `metal_engine` | desprezível (parâmetro a mais, na montagem do plano) |
| S4 | `[workspace.lints]`, `SAFETY:` faltantes, `unwrap` → `expect` em produção, enums no lugar de `bool` públicos | nenhum |
| S5 | Perfil de release (LTO, `codegen-units = 1`) em A/B; `panic = "abort"` só com decisão do owner | pode melhorar; medir |
| S6 | (Opcional, só se a disciplina de camadas não se sustentar) separar `gpu` em crates `gpu-kernels`/`gpu-runtime` | pequeno sem LTO (inline entre crates); mitigar com `#[inline]`/LTO |

Typestate e newtypes entram oportunisticamente, quando uma fatia tocar a API correspondente, não como refatoração em massa.

## Consequências

- Mais fatias em paralelo com posse por módulo; menos contaminação de medição.
- Agentes encontram o lugar certo pelo codemap em vez de ler 3.700 linhas.
- Custo: algumas janelas de trabalho sem ganho de tok/s e risco de conflito de merge, mitigado por janela exclusiva e passos pequenos.
- Desempenho: sem efeito esperado em S1–S4. S5 é medido. S6 fica adiado.

## Referências

- [ARCHITECTURE.md (matklad) — resumo e exemplos](https://skalt.github.io/notes/culture/architecture_md/); exemplo canônico: `docs/dev/architecture.md` do rust-analyzer
- [Rust Design Patterns (rust-unofficial)](https://rust-unofficial.github.io/patterns/toc.html): Newtype, RAII Guards, Builder, Strategy
- [Newtype e typestate (Microsoft Rust Training)](https://microsoft.github.io/RustTraining/rust-patterns-book/ch03-the-newtype-and-type-state-patterns.html)
- [Rust API Guidelines — checklist](https://rust-lang.github.io/api-guidelines/checklist.html)
- [Google Rust Style Guide](https://google.github.io/styleguide/rustguide.html)
- `docs/reference/rust-perf-conventions.md`, `docs/reference/architecture-vertical-slices.md`
