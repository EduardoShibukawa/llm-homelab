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

## Adendo do coordenador (2026-12-18)
- Base: commit `de94593`. Janela exclusiva confirmada: nenhuma outra fatia aberta. Sem commit, reset, checkout, stash ou clean; o coordenador integra.
- Estrutura, não comportamento: só mover tipos, trocar caminhos de `use`, introduzir o contexto do runtime e ajustar visibilidade. Nenhuma mudança de kernel, MSL, limiar, ordem de dispatch ou numérica. Se um ciclo só sair mudando comportamento, pare e pergunte (`ask`).
- Faça um ciclo por vez (itens 1 a 4, nessa ordem) e rode `make gate TEST=idxj_verify_identity` e `make gate TEST=idxk_spec_identity` depois de cada um; registre no relatório a saída de cada passo. Se algum item ficar grande demais, entregue os que fecharam com gates verdes e descreva o restante em vez de forçar.
- Hashes que não podem mudar: padrão `f3fdf74321a79fb7` / `f33bb1fa13d4e76b`; legados `78efbe36f8e3ef38` / `b95de5c0ea1713b7`. O MSL combinado (`combined_kernel_source`) deve ter o mesmo sha256 antes e depois.
- Item 5: o teste de arquitetura deve rodar no `make test` (teste Rust em `engine/crates/gpu/tests/` que lê os fontes, ou script chamado pelo runner) e falhar se uma camada inferior importar uma superior conforme o ADR 006. Mostre que ele falha num import proibido temporário e desfaça.
- Use as receitas do `Makefile` (`just` não está instalado): `make test`, `make gates-pack`, `make ab` (o runner só aceita refs git; para o braço novo sem commit, use um wrapper como `/tmp/arq2/ab_worktree.py` da ARQ2, que chama `arq0c.recipe_ab` sem alteração e troca só a extração do braço novo por `git archive HEAD` + cópia de trabalho de `engine/`, com `diff -rq` conferido; A/A com `make ab REF_BASE=de94593 REF_NEW=de94593`), `make ab-v14d REF_BASE=de94593`, `make ratchet`.
- G-perf: `make ab` 1K/8K com nonce pareado (padrão), N ≥ 5 por braço, clock gravado; `make ab-v14d REF_BASE=de94593`. O A/B de servidor nesta máquina oscila (ARQ2 ficou inconclusivo por A/A 1,6–4,9%); se o A/A não fechar, relate como inconclusivo, com os valores, e apoie-se no `ab-v14d` e no V15 alternado. Prefira janela com clock ≥ 1,2 GHz.
- Não regrave `bench_V*.json` em janela < 1,2 GHz; se os gates os regravarem, restaure com `git show HEAD:<arquivo> > <arquivo>` (não use checkout).
- Relatório `docs/tasks/_worker_reports/ARQ3.md` (passos, arquivos, gates com saídas, desvios), brutos em `/tmp/arq3/`. Chame `worker_done` ao terminar.
