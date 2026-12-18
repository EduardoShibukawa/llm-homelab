# Worker IDXr2 — ligar por padrão as três alavancas da IDXr (decisão do owner 2026-12-18)

Leia `docs/tasks/_worker_specs/TIDX-COMMON.md`, `docs/tasks/_worker_reports/IDXr.md` e `docs/tasks/_judge_reports/IDXr.md`. Base: commit `8e15625`.

## Decisão do owner
Ligar por padrão `LLMH_IDXR_MOE_BF16`, `LLMH_IDXR_GDN_SCAN` (l16) e `LLMH_IDXR_CHUNK` (2048). Cada uma continua desligável com `=0` (padrão do PIPE: `!matches!(..., Ok("0"))`). `LLMH_PREFILL_CHUNK` mantém precedência.

## Itens
1. `engine/crates/gpu/src/prefill.rs`: inverter os padrões como acima; atualizar os comentários/docstrings (e `engine/ARCHITECTURE.md` se citar o chunk 1024 ou o PIPE desligado).
2. Hashes de identidade: os padrões `f3fdf74321a79fb7` (idxk) e `f33bb1fa13d4e76b` (idxj) não podem mudar. Os legados mudam pela troca de chunk: idxk legado `56e71f8c2d52a7a1` → `78efbe36f8e3ef38`, idxj legado `f04a2a63e7bba900` → `b95de5c0ea1713b7`. Atualize as constantes nos testes com comentário "IDXr2: chunk 2048 por padrão (decisão do owner 2026-12-18)". Se algum outro hash mudar, pare e `ask`.
3. Atualize `TIDX-COMMON.md` (hashes legados) e referências de chunk/flags na documentação de specs ativas (edição pontual).
4. Bateria completa do TIDX-COMMON com os novos padrões, sob `lockf`, em AC: 27/27. Rode também a identidade com as três flags `=0` para provar que a volta reproduz os hashes antigos.
5. Regrave `bench_V15.json` só em janela ≥ 1,2 GHz para o `tokens_per_step_thinking` (esperado ~2,2768); se a janela não deixar, deixe o JSON e relate.

## Posse e gate
Seus: `prefill.rs`, testes com as constantes de hash, `TIDX-COMMON.md`, `engine/ARCHITECTURE.md` (pontual), `bench_V15.json`. Não toque em `ratchet.json` (o coordenador aplica o re-baseline 2,1610 → 2,2768 já decidido). Relatório `docs/tasks/_worker_reports/IDXr2.md`, brutos em `/tmp/idxr2/`. Sem commit, push ou deploy.
