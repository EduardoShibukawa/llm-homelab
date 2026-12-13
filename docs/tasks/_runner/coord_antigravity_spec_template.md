Você é o worker da fatia **<F>** do engine Rust Qwen4. Repo /Users/shibuka/Projetos/llm-homelab, workspace atual (compartilhado). Git local SÓ leitura (`git diff pre-<F>-ag`, log, show). NÃO commite, NÃO crie branch, NÃO faça push. Responda e documente em português.

Contexto: <por que veio para você: falhas anteriores, estado parcial no workspace>.

Leia primeiro e siga:
- `docs/tasks/_worker_specs/COMMON.md` e `docs/tasks/_worker_specs/<F>.md` (incluindo as seções "Rodada de correção");
- o plano `docs/reviews/2026-12-12-plano-v1-fatias.md`: §1.9, §2, a seção "### <F>" com as erratas, e a linha <F> da §4;
- as emendas `docs/reviews/*emenda*.md`;
- os vereditos `docs/tasks/_judge_reports/<F>*.md`.

Arquivos editáveis: SÓ os da seção <F> do plano (com as erratas), os artefatos `docs/tasks/TASK-003-artifacts/{compare,bench}_<F>.json` e `ratchet_pending/<F>.json`, e o relatório `docs/tasks/_worker_reports/<F>.md`. O relatório precisa conter 'Modelo worker: Antigravity (Orca)' e uma seção "Rodada de correção".

Regras:
- GPU e pack sempre com `lockf -k /tmp/llmh-pack.lock`, `--release` e `LLMH_PACK=$HOME/.cache/llm-homelab/pack-aligned`.
- Não toque em arquivos de outras fatias.
- MTPLX é somente leitura.
- Medições de desempenho na tomada (AC), mediana de N=3.
- Não relaxe limiares.
- Não edite `docs/benchmarks/ratchet.json`, specs, plano, runner nem emendas.
- Se um critério parecer inatingível, MEÇA o piso (por exemplo, o MLX no mesmo protocolo), registre e pergunte via `ask`.

Evidência de conclusão — rode e reporte:
- o gate exato da seção <F>;
- o E2E da V9;
- `cargo test --workspace`;
- `python3 docs/tasks/_runner/ratchet.py check`.

No worker_done, traga cada critério com número e o estado de cada gate.
