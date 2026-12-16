# Worker IDXm2 — o prefill novo deixou o decode mais lento? (A/B no mesmo binário)

Leia `docs/tasks/_worker_specs/TIDX-COMMON.md`, `docs/tasks/_worker_reports/IDXm.md` (§7.3, §9) e `docs/benchmarks/2026-12-16-idxl-gpu-variance.md` (protocolo de medição). Base: HEAD atual (código = tag `judge-IDXm`). Um juiz da IDXm está rodando só em CPU (leitura de código); a GPU é sua. Porta 8118.

## Problema
No A/B do juiz (binários diferentes, `judge-IDXl` × `judge-IDXm`), o decode no servidor caiu: 1K 91,3 → 83,2 tok/s (ms/passo 19,4 → 20,2, drafted/steps 1,13 → 1,08), 8K 91,7 → 84,7 (ms/passo 18,3 → 22,4, mas drafted/steps 1,08 → 1,45), 32K n=1. O worker da IDXm tinha medido só +3% de ms/passo em 8K/32K com efeito misto. O clock da GPU variou 1,01–1,24 GHz entre rodadas. Não está demonstrado se é regressão.

## O que fazer
1. **A/B no mesmo binário** (HEAD), alternado, ≥ 3 rodadas por lado, 1K e 8K, warmup 1 + N=4, `LLMH_SPEC_LOG=1`, clock gravado (`python3 /tmp/idxl/gpufreq.py <csv> 250`), `pmset` gravado:
   - A = padrão (prefill novo + semeadura MTP em lote);
   - B = `LLMH_IDXM_LEGACY_QSA=1 LLMH_IDXM_MTP_SEED_PLAN=1` (estado anterior);
   - se houver diferença, isole com C = só `LLMH_IDXM_MTP_SEED_PLAN=1` e D = só `LLMH_IDXM_LEGACY_QSA=1`.
   Compare ms/passo **dentro da mesma profundidade efetiva** (drafted/steps) e por posição; também com `LLMH_MTP_DEPTH=1` fixo (tira o controlador da equação) para 1K e 8K.
2. **In-process, sem servidor:** decode M=1 e verify por passo depois de prefill novo × legado (ex.: `idxl_gpu_series` com prefill em lote; se não houver o modo, adicione um teste `tests/idxm2_*` sem mudar a matemática).
3. Se a regressão for real: ache a causa (ex.: workspace do indexer reduzido a 4 linhas, layout/residência de buffers, cache MTP semeado diferente mudando aceitação, PLE history) e proponha/aplique a correção mínima atrás de flag, com gates do comum e identidades (`idxk_spec_identity` padrão `f3fdf74321a79fb7` e legado `56e71f8c2d52a7a1`; `idxj_verify_identity` padrão `f33bb1fa13d4e76b`, legado `f04a2a63e7bba900`).
4. Se não for real: documente com os números e o protocolo.

## Posse
`metal_engine.rs` (estado pós-prefill), `spec.rs` (semeadura MTP), `prefill.rs` (workspace), `blk_qsa.rs`, testes novos `tests/idxm2_*`, scripts em `/tmp/idxm2/`. Não toque em `docs/reference/`, `AGENTS.md` nem `engine/ARCHITECTURE.md`.

## Entrega
Relatório `docs/tasks/_worker_reports/IDXm2.md` (tabelas A/B/C/D por profundidade, clock, conclusão), `worker_done` com resumo de 5–10 linhas.
