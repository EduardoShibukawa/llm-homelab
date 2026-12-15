# ARQ3 — Cortar ciclos entre camadas

Leia `ARQ-COMMON.md`. Recurso: **janela exclusiva + GPU**. Depende de ARQ2.

## Alvo (ADR 006, "Violações")
1. `k_index.rs`/`k_attn.rs` não importam mais `blk_qsa` nem `metal_engine`: os tipos compartilhados descem para a camada de kernels.
2. Ciclo `blk_hc` ↔ `blk_top` desfeito.
3. Estratégias (`verify`, `spec`, `prefill`, `mtp`) recebem um contexto do runtime em vez de importar `metal_engine`.
4. `plan.rs` não consulta o runtime.
5. Teste de arquitetura: falha se um arquivo de camada inferior tiver `use crate::<camada superior>` (grep em teste Rust ou script no `just test`).

Faça em passos pequenos, um ciclo por vez, com G-ident entre eles.

## Posse
Crate `gpu`.

## Gates
G-build, G-ident, G-pack, G-perf, mais o teste de arquitetura novo.
