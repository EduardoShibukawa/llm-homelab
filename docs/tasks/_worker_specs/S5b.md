# Worker S5b — Decode incremental, cache e greedy

Leia primeiro `docs/tasks/_worker_specs/COMMON.md` (e siga) e depois implemente a fatia **S5b** do plano do juiz (`docs/reviews/2026-12-10-juiz-j1-plano-fatias-mvp.md`, seção "### S5b") por inteiro, mais a linha da fatia na tabela da seção 3 (detalhes arquiteturais, com caminhos em `/tmp/mtplx-clean-v2/mtplx`).

Fatias anteriores já aprovadas por juiz: leia os relatórios em `docs/tasks/_worker_reports/` e `docs/tasks/_judge_reports/` das fatias de que você depende, e REUSE as APIs que elas criaram (não reimplemente blocos; não edite arquivos de outras fatias exceto os listados na sua seção). Depende de S5a. Implemente também LmEngine para o modelo real (engine_api).

Gate: exatamente o da seção da fatia, mais `cd engine && cargo test --workspace` verde. Grave `docs/tasks/TASK-002-artifacts/dumps/v2/compare_S5b.json` quando a fatia for de paridade.

## Emenda E1 (12-11) — LEIA
Ver `docs/reviews/2026-12-11-emenda-e1-gate-p3-s5a.md`. O greedy free-running é caótico (MoE BF16 + transcendentais do Metal). Gate do S5b = (a) consistência interna exata do cache (prefill(n)+decode ≡ prefill(n+1), logits ≤1e-5 em F32, top-1 idêntico; vale também para estados GDN/PLE/QSA) e (b) greedy 32 tokens vs MTPLX com primeira divergência não anterior à da variante B do MLX (adapte `docs/tasks/TASK-002-artifacts/s5a_bf16emu_probes/floor.py` para greedy, sob lockf) ou divergência só em posição com margem ref < 2 ULP bf16. Reuse `mlx_emu.rs` e a receita `docs/reference/mlx-0.32.2-quantized-dispatch.md`.

## Herança da S5a (12-11)
- `model40.rs` ainda recria `DecoderLayer` por forward (camadas emprestam o `Pack`). Para decode incremental, estruture o modelo com `Arc<Pack>` (ou dono único + índices) e **cache as 40 camadas e seus estados** (GDN conv/rec, PLE conv/ngram_hist, QSA KV) no objeto do modelo — sem mudar números (gate S5a e ratchet devem seguir OK).
- Escopo ratificado: `model40.rs`, `kvcache.rs`, `decoder.rs` (só o necessário para estado/cache), `tests/parity_s5b_decode.rs`, `src/bin/generate_cli.rs`, e implementação de `LmEngine` para o modelo real (`engine_api.rs` só para adicionar o impl, se preciso).
- Use `mlx_emu.rs`/`Precision` existentes; decode (T=1) no MLX = qmv/gather_qmv/sdpa_vector (receita `docs/reference/mlx-0.32.2-quantized-dispatch.md`).
