# Worker V5b — V1 do engine (Fase 4 Metal / Fase 5 MTP)

Leia primeiro `docs/tasks/_worker_specs/COMMON.md` (regras gerais: lock, release, git só leitura, honestidade, relatório) e depois:
1. **Plano autoritativo da V1:** `docs/reviews/2026-12-12-plano-v1-fatias.md` — a §2 "Convenções comuns a todas as fatias V" (pack realinhado `LLMH_PACK=$HOME/.cache/llm-homelab/pack-aligned`, tiers de paridade T0/T1/T2, ratchet via `docs/tasks/TASK-003-artifacts/ratchet_pending/V5b.json` — NÃO edite `docs/benchmarks/ratchet.json`), a sua seção "### V5b" (escopo, arquivos editáveis, gate, critérios, o que NÃO fazer) e a linha da sua fatia na §4 (detalhes críticos arquivo:linha).
2. O veredito do juiz do plano: `docs/reviews/2026-12-12-juiz-plano-v1.md` (correções aplicáveis à sua fatia prevalecem).
3. Relatórios/vereditos das fatias de que você depende (`docs/tasks/_worker_reports/`, `docs/tasks/_judge_reports/`) — reuse as APIs criadas, não reimplemente.
4. Receita de precisão do MLX: `docs/reference/mlx-0.32.2-quantized-dispatch.md` + `docs/reference/mlx-emu-scripts/`; oráculo CPU aprovado: `engine/crates/model` (Bf16Emu/F32, `mlx_emu.rs`).

Artefatos: `docs/tasks/TASK-003-artifacts/compare_V5b.json` / `bench_V5b.json`; relatório `docs/tasks/_worker_reports/V5b.md` (inclua 'Modelo worker: <modelo>').
Gate: exatamente o da sua seção (template da §2) + `cargo test --workspace` verde + `python3 docs/tasks/_runner/ratchet.py check` OK.

## Rodada de correção 1 (veredito judge#1 Step-5, 12-12 21:56 — `docs/tasks/_judge_reports/V5b.md`)
Numericamente a fatia passa em todos os critérios; o FAIL é de gate/processo. Correção pontual:
- **P1:** `cargo test --workspace` falha em `blk_gdn::tests::source_contains_every_stage_and_keeps_state_f32` porque `!REC_KERNEL_SOURCE.contains("atomic")` casa com a palavra "atomics" do comentário em `k_gdn_rec.metal:8`. Troque a asserção por `atomic_` (cobre `atomic_fetch_*`/`atomic_store` etc.) **e** reescreva o comentário sem a substring.
- **P3:** elimine o trabalho duplicado em `blk_gdn.rs:198-199` (`split_l2norm` + `l2norm_precise`): um kernel só (rsqrt precise + cópia de `v`), sem piorar o critério 3 (hoje 1,4554e-3, camada 29).
- **P4:** remova as 4 saídas de depuração `alt_*` de `k_gdn_compute_g_precise` (`k_gdn_rec.metal:120-137`) e do wrapper (`blk_gdn.rs:360-405`).
- **P5:** re-meça `V5b.gdn_decode_layer_us` (N=3, mediana, AC) e regrave `ratchet_pending/V5b.json`.
- **P2:** rode o gate completo e **escreva** `docs/tasks/_worker_reports/V5b.md` com seção "Rodada de correção". Faça isso cedo (rascunho) e atualize no fim — o endpoint NVIDIA tem dado 503.
