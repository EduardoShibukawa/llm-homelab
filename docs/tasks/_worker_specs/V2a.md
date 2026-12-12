# Worker V2a — V1 do engine (Fase 4 Metal / Fase 5 MTP)

Leia primeiro `docs/tasks/_worker_specs/COMMON.md` (regras gerais: lock, release, git só leitura, honestidade, relatório) e depois:
1. **Plano autoritativo da V1:** `docs/reviews/2026-12-12-plano-v1-fatias.md` — a §2 "Convenções comuns a todas as fatias V" (pack realinhado `LLMH_PACK=$HOME/.cache/llm-homelab/pack-aligned`, tiers de paridade T0/T1/T2, ratchet via `docs/tasks/TASK-003-artifacts/ratchet_pending/V2a.json` — NÃO edite `docs/benchmarks/ratchet.json`), a sua seção "### V2a" (escopo, arquivos editáveis, gate, critérios, o que NÃO fazer) e a linha da sua fatia na §4 (detalhes críticos arquivo:linha).
2. O veredito do juiz do plano: `docs/reviews/2026-12-12-juiz-plano-v1.md` (correções aplicáveis à sua fatia prevalecem).
3. Relatórios/vereditos das fatias de que você depende (`docs/tasks/_worker_reports/`, `docs/tasks/_judge_reports/`) — reuse as APIs criadas, não reimplemente.
4. Receita de precisão do MLX: `docs/reference/mlx-0.32.2-quantized-dispatch.md` + `docs/reference/mlx-emu-scripts/`; oráculo CPU aprovado: `engine/crates/model` (Bf16Emu/F32, `mlx_emu.rs`).

Artefatos: `docs/tasks/TASK-003-artifacts/compare_V2a.json` / `bench_V2a.json`; relatório `docs/tasks/_worker_reports/V2a.md` (inclua 'Modelo worker: <modelo>').
Gate: exatamente o da sua seção (template da §2) + `cargo test --workspace` verde + `python3 docs/tasks/_runner/ratchet.py check` OK.
