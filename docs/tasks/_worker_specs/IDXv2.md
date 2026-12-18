# Worker IDXv2 — aplica as decisões do owner sobre a IDXv (V9 open sem contexto; V14 (d) novo/base)

Leia `docs/tasks/_worker_specs/TIDX-COMMON.md`, `docs/tasks/_runner/DECISIONS.md` (seção "Decisões do owner sobre a IDXv") e `docs/tasks/_worker_reports/IDXv.md`. Base: commit `bab9b70`.

## Itens
1. **V9 — métrica bloqueante nova `V9.metal.open_excl_ctx_s`:** em `tests/v9_bench.rs`, cronometre `MetalEngine::open` excluindo `MetalContext::new` (reuse a decomposição de `tests/idxv_startup.rs`; se o `open` não aceitar contexto pronto, adicione um construtor que receba o contexto sem mudar o comportamento de `open`). Grave em `bench_V9.json` em `metrics` junto com `V9.metal.startup_s` (que continua lá, informativa) e `V9.metal.ctx_new_s`. Meça mediana N ≥ 7 em janela ≥ 1,2 GHz e regrave `bench_V9.json` só nessa janela. Proponha a linha nova do ratchet em `ratchet_pending/IDXv2.json` (direção min, eps pelo A/A de código idêntico N ≥ 7); não edite `ratchet.json`.
2. **V14 (d) — razão novo/base na mesma janela:** crie `bench/tools/ab_v14d.py` (ou script equivalente em `bench/tools/`) que, dado um commit base, constrói o binário de teste do base num diretório separado (`git worktree add /tmp/idxv2/base <rev>` ou `git archive`; `CARGO_TARGET_DIR` próprio) e roda base × novo alternado ABBA, N ≥ 5 por braço, com controle A/A, gravando a razão novo/base de `V14.verify3_over_decode1_paired`, o clock e o pmset. Critério bloqueante: novo/base ≤ 1,01 com A/A ≤ 1%. No `v14_verify.rs`, o teto 1,35 vira informativo (registrado no JSON, sem reprovar o teste). Documente o uso no `TIDX-COMMON.md` (só a regra 4/medição do V14, edição pontual).
3. Demonstre o script com base = `08b9ffe` (antes da IDXv) e novo = HEAD (deve dar ≈ 1,00).

## Paridade e posse
Hashes `f3fdf74321a79fb7` / `56e71f8c2d52a7a1` / `f33bb1fa13d4e76b` intactos. Seus: `tests/v9_bench.rs`, `tests/v14_verify.rs`, `tests/idxv_startup.rs`, o construtor novo em `metal_engine.rs` (se necessário), `bench/tools/ab_v14d.py`, `bench_V9.json`/`bench_V14.json`/`compare_V14.json` (só janela ≥ 1,2 GHz). Não toque em kernels, `ratchet.json`, `docs/reference/`, `AGENTS.md`.

## Gate
Gates do TIDX-COMMON sob `lockf`, em AC; `python3 docs/tasks/_runner/ratchet.py check`. Relatório `docs/tasks/_worker_reports/IDXv2.md`, brutos em `/tmp/idxv2/`. Sem commit, push ou deploy.
