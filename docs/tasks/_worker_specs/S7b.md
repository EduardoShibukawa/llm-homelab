# Worker S7b — tool_calls na API + e2e smoke

Leia primeiro `docs/tasks/_worker_specs/COMMON.md` (e siga) e depois implemente a fatia **S7b** do plano do juiz (`docs/reviews/2026-12-10-juiz-j1-plano-fatias-mvp.md`, seção "### S7b") por inteiro, mais a linha da fatia na tabela da seção 3 (detalhes arquiteturais, com caminhos em `/tmp/mtplx-clean-v2/mtplx`).

Fatias anteriores já aprovadas por juiz: leia os relatórios em `docs/tasks/_worker_reports/` e `docs/tasks/_judge_reports/` das fatias de que você depende, e REUSE as APIs que elas criaram (não reimplemente blocos; não edite arquivos de outras fatias exceto os listados na sua seção). Depende de S7a, S6d. Se precisar rodar a referência MTPLX, use lockf e /tmp/mtplx-clean-v2.

Gate: exatamente o da seção da fatia, mais `cd engine && cargo test --workspace` verde. Grave `docs/tasks/TASK-002-artifacts/dumps/v2/compare_S7b.json` quando a fatia for de paridade.
