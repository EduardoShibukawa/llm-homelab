# Worker V4b — V1 do engine (Fase 4 Metal / Fase 5 MTP)

Leia primeiro `docs/tasks/_worker_specs/COMMON.md` (regras gerais: lock, release, git só leitura, honestidade, relatório) e depois:
1. **Plano autoritativo da V1:** `docs/reviews/2026-12-12-plano-v1-fatias.md` — a §2 "Convenções comuns a todas as fatias V" (pack realinhado `LLMH_PACK=$HOME/.cache/llm-homelab/pack-aligned`, tiers de paridade T0/T1/T2, ratchet via `docs/tasks/TASK-003-artifacts/ratchet_pending/V4b.json` — NÃO edite `docs/benchmarks/ratchet.json`), a sua seção "### V4b" (escopo, arquivos editáveis, gate, critérios, o que NÃO fazer) e a linha da sua fatia na §4 (detalhes críticos arquivo:linha).
2. O veredito do juiz do plano: `docs/reviews/2026-12-12-juiz-plano-v1.md` (correções aplicáveis à sua fatia prevalecem).
3. Relatórios/vereditos das fatias de que você depende (`docs/tasks/_worker_reports/`, `docs/tasks/_judge_reports/`) — reuse as APIs criadas, não reimplemente.
4. Receita de precisão do MLX: `docs/reference/mlx-0.32.2-quantized-dispatch.md` + `docs/reference/mlx-emu-scripts/`; oráculo CPU aprovado: `engine/crates/model` (Bf16Emu/F32, `mlx_emu.rs`).

Artefatos: `docs/tasks/TASK-003-artifacts/compare_V4b.json` / `bench_V4b.json`; relatório `docs/tasks/_worker_reports/V4b.md` (inclua 'Modelo worker: <modelo>').
Gate: exatamente o da sua seção (template da §2) + `cargo test --workspace` verde + `python3 docs/tasks/_runner/ratchet.py check` OK.

## Rodada de correção 1 (veredito judge#1, 12-12 21:05 — leia `docs/tasks/_judge_reports/V4b.attempt1.prev.md` ou `V4b.md`)
- **P1 (bloqueante):** a cadeia `top_mixer(layer_39_out) → lm_head` deve passar em **T1 integral** (`max_ulp_bf16 ≤ 1`, `mismatch_frac ≤ 1e-3`, `rel_l2 ≤ 3e-3`) contra `lm_head(top_mixer_cpu(layer_39_out))`. Hoje mede ULP 214 porque o mixer em lote tem ULP 4. Remova a exceção local ("ULP fora de cancelamento ≤ 4"). Caminho: tornar o `top_mixer` GPU bit-exato ao oráculo CPU (mesma ordem de redução/acumulação e mesmos arredondamentos BF16 de `model::top_head`; ver `docs/reference/mlx-0.32.2-quantized-dispatch.md`). Se T1 for comprovadamente inatingível, **meça** o piso (ex.: MLX × CPU no mesmo caminho) e pare, reportando no relatório para o coordenador decidir emenda — não emita nem simule emenda.
- **P2 (bloqueante):** o HC teacher-forced precisa usar as entradas **arquiteturais** de todas as camadas: `hc_attn_in` (stream depois da PLE) e `hc_mlp_in` (stream depois do write da atenção, `decoder.rs:257-266`), e o write com as saídas reais de atenção/MoE como `block_out`. Derive-as com o oráculo CPU teacher-forced a partir de `layer_in` (ou dos dumps, se existirem) — não reutilize `layer_in` para os dois.
- **P3:** argmax com NaN deve seguir `greedy_token` (NaN em `logits[0]` mantém índice 0; todos NaN → 0). Adicione esses dois casos sintéticos.
- **P4:** resolvido pelo coordenador — os dois `.metal` (`blk_hc.metal`, `blk_top.metal`) agora estão na lista editável do plano. Corrija o relatório.
- **P6:** linhas julgadas só por `rel_l2` de bloco não podem levar o rótulo `tier: T1`; use um rótulo explícito (ex.: `block_rel_l2`).
- Relatório com seção "Rodada de correção" e números reais.
