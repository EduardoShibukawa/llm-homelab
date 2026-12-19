# Handoff — llmh extensibilidade/prefill (2026-12-18)

## Estado
- Branch `main`, dirty commits locais já feitos (sem push).
- Serve local (`llmh`) funcional em 127.0.0.1:8011 (metal, QSA 32k). MTPLX repo: `/Users/shibuka/Projetos/MTPLX`.
- Bench justo (mesmo modelo Qwen4-35B-A3B-MTPLX-Bare-Speed):
  - 1k warm median: llmh 110.65 tok/s TTFT 0.97s; MTPLX 61.85 tok/s TTFT 0.92s.
  - 8k warm median: llmh 97.38 tok/s TTFT 7.55s; MTPLX 66.97 tok/s TTFT 7.24s. (gap TTFT 0.3s)
  - 32k: llmh 88.29 tok/s TTFT 34.81s; MTPLX OOM.
  - Tasks temp=0 (2 samples, 40): llmh 40/40 88.41 tok/s avg_out 379; MTPLX 40/40 87.58 tok/s avg_out 494.
- Bottleneck 8k: `prefill_ms ~7.38s` (GPU-bound).

## O que já foi feito (extensibilidade)
- `docs/reference/prefill-vertical-slice.md` (slice + Strategy).
- `engine/crates/gpu/src/prefill.rs`: `GdnScanStrategy`, `PrefillChunkStrategy`, `PrefillPipeStrategy`, `MoeLaneStrategy`, `PrefillConfig::from_env()`; testes `prefill::strategy_tests` (2 passed).
- `engine/crates/gpu/src/metal_engine.rs`: usa `PrefillConfig` para pipe/chunk.
- Provas: `cargo check -p gpu --release` ok; `idxj_verify_identity` PASS após refactors.
- Fixes engine: clamp max_tokens por contexto disponível; warmup startup; instrumentação `ttft_prof prefill_ms`.

## Próximos passos (concretos)
1. Injetar `PrefillConfig` completo no engine (armazenar em struct, sem `from_env()` no hot path) e passar para prefill.
2. Aplicar Strategy para lane MOE/GDN no caminho real (não só enum).
3. Adicionar toggle A/B real (ex.: estratégia de prefill alternativa) + `idxj_verify_identity` + bench 8k antes/depois.
4. Otimização de prefill GPU para fechar TTFT 8k <=7.2s (overlap/reuse arena/fusão), com G-ident/G-pack.
5. Manter compat MTPLX e suportar modelos Qwen4 não-MTPLX via `model_profile`/hf2pack.

## Arquivos chave
- `docs/reference/llmh-vs-mtplx-findings.md`
- `docs/reference/learnings-qwen4-engine.md`
- `docs/reference/prefill-vertical-slice.md`
- `engine/crates/gpu/src/prefill.rs`
- `engine/crates/gpu/src/metal_engine.rs`
- `engine/crates/server/src/engine_thread.rs`
- `bench/decode_bench/run_decode.py`
- `bench/run_llmh.py`

## Guardrails
- Sem push/deploy.
- GPU sob `lockf -k /tmp/llmh-pack.lock`, AC, `--test-threads=1` quando aplicável.
- Cada mudança com toggle/antes-depois + G-ident quando mexer em engine/kernel.
