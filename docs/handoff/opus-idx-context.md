# Handoff: IDXf otimização — contexto para Claude Opus

## Objetivo (onde queremos chegar)

Engine Qwen4 em Rust+Metal. Trilha T-IDX. Métricas-alvo (juiz IDXf):
- dispatches/token < 500 (hoje 946 validado; tentativa 486 quebrou paridade rel_l2 6,081e-2)
- decode 1K >= 100 tok/s (hoje 95,94 com indexer + MTP depth 2)
- decode 8K >= 95/100 tok/s (hoje 47,52, fallback AR)
- MTP ativo em 8K/32K (hoje desliga por cache denso 2048)
- ratchet.py check PASS (hoje FAIL em RSS 0,282 vs 0,265 GB e startup 0,080 vs 0,051 s)
- idxb_sparse rel_l2 <= 3,633e-3 (PASS)
- idxc_plan bit-exato unfused + fused < 2e-2 (PASS)
- cargo test --workspace 0 falhas (PASS, 79 suítes)

Contexto longo: 8K validado, 32K validado. Footprint MoE 1,84 GiB (pesos mmap, top-8 experts no decode). Decode 32K 49,94 tok/s.

## Estado atual

- Último commit: dd5c278 (checkpoint pré-IDXf). Mudanças não commitadas: 6 arquivos de código + benchmark + relatório + HANDOFF + DECISIONS + artefatos V9.
- idxc_plan: 946 dispatches, unfused bit-exato, fused rel_l2 2,865e-7.
- MTP depth 2 ativo só em 1K. Fallback AR em 8K/32K.
- k_index otimizado: score BF16 bit-exato, sparse 2-pass rel_l2 ~1,2e-6, topk REG_CAP 8→32 (8192 blocos). GQA sem ganho.
- Ratchet FAIL é PRÉ-IDXf: dd5c278 já reprova (RSS 0,280 / startup 0,067). Causa raiz = footprint DecodePlan da V11b (896 dispatches, decode 51→65,7 tok/s), mascarado por bench_V9.json obsoleto desde ea78da7.

## Achados-chave

1. Fusões profundas (486 dispatches) quebram paridade (rel_l2 6,081e-2). Piso validado com paridade: 946.
2. MTP em contexto longo requer portar indexer para cabeça MTP (pesos mtp.layers.0.self_attn.indexer.* já no pack) e verify esparso. Hoje cache denso 2048 estoura.
3. GQA no decode não acelerou (rows=1/3: 366/408 µs vs 326/348 µs baseline).
4. Atenção 2-pass otimizada ficou abaixo de 25% do baseline 1-pass.
5. Ratchet: RSS dominado por pesos mmap'd (~178 MB) + loop de camadas (~70 MB). Remover ~4000 linhas de kernels não-usados baixou só ~1,2 MB. DecodePlan infra (scratch_arena 160 MiB reserva, 48 pipelines, FusionScratch, rope_cache) é o custo.

## Restrições

- Não fazer push/deploy.
- Não editar docs/benchmarks/ratchet.json sem decisão do owner.
- GPU sob lockf -k /tmp/llmh-pack.lock, em AC, sem outro processo de GPU.
- Prefill serial: --test-threads=1.
- Juiz sempre de família diferente do worker.
- Sinais no status.txt ancorados: grep -qE "^[0-9-]+ [0-9:]+ <F> PASS$".
- Pack: ~/.cache/llm-homelab/pack-aligned, LLMH_PACK=$HOME/.cache/llm-homelab/pack-aligned.
- Servidor: LLMH_BACKEND=metal LLMH_QSA_INDEXER=1 LLMH_KV_CAP=8192 (8K) ou 32768 (32K).

## Arquivos-chave

- engine/crates/gpu/src/plan.rs: DecodePlan, fusions, contagem dispatches
- engine/crates/gpu/src/k_fused.rs: fusões de kernels
- engine/crates/gpu/src/k_index.rs: IndexerCache, IndexerWorkspace, topk
- engine/crates/gpu/src/k_attn.rs: atenção esparsa, MAX_KV_CAP
- engine/crates/gpu/src/blk_qsa.rs: attach_indexer, forward_rows
- engine/crates/gpu/src/spec.rs: guards MTP, effective_depth
- engine/crates/gpu/src/metal_engine.rs: LONG_CONTEXT
- engine/crates/gpu/kernels/k_index.metal: REG_CAP, kernels
- engine/crates/server/src/engine_thread.rs: KERNEL_CONTEXT_LIMIT
- docs/tasks/_worker_reports/IDXf.md, IDXf-ratchet.md
- docs/tasks/_judge_reports/IDXf.md
- docs/benchmarks/2026-12-14-idxf-mtp-indexer-perf.md

## Orquestração (Orca)

O projeto usa Orca para despachar workers em worktrees separados.

Comandos principais:
- Iniciar worker: `orca orchestration worker-start --environment local --spec-file <arquivo> --worktree current --agent <agente> --model <modelo> --json`
- Enviar mensagem: `orca orchestration send --to dispatch:<id> --subject "..." --body "..."`
- Ler output: `orca orchestration worker-read --dispatch <id>`
- Verificar: `orca orchestration check --run <run_id> --terminal <terminal>`
- Worker chama `worker_done` ao terminar.

Agentes disponíveis: opencode, codex, claude, antigravity, etc.
Modelos OpenCode Go: deepseek-v4-pro, qwen4-max, gpt-6-luna, kimi-k3.1-pro, glm-5.4, mimo-v2.6-pro, step-5, grok-4.7.

Juiz deve ser de família diferente do worker.

## Liberdade

Você tem liberdade para criar specs, tasks, fatias menores, e despachar workers via Orca conforme achar necessário. Foco nas métricas-alvo. Não prescreva o "como" — descubra. Reporte evidências (comandos rodados, números medidos).

Quando uma task for muito complexa, use subagents (Orca workers) para paralelizar ou isolar. Se fizer sentido usar Opus 5.5 para resolver uma parte difícil, despache um worker com agente Claude e modelo Opus.

Comece por onde achar mais impacto. Sugestão do worker anterior: re-baseline (opção 1) se trade-off aceito, senão fatia dedicada de otimização (opção 2). Mas você decide.

## Próximos passos depois da T-IDX (aprovados pelo owner em 2026-12-15)

Estruturação do que já existe, sem mudar algoritmo nem número: **ADR 006** (`docs/ADRs/006-engine-layered-runtime.md`, status proposto).
- S1: `engine/ARCHITECTURE.md` (codemap + invariantes) e `//!` por módulo.
- S2: dividir `verify.rs` e `spec.rs` em módulos.
- S3: cortar os ciclos `k_*` → runtime/blocos e runtime ↔ estratégias.
- S4: `[workspace.lints]`, `SAFETY:`, `unwrap` → `expect`, enums no lugar de `bool` públicos.
- S5: A/B do perfil de release.
- S6: separar crates (opcional).

Backlog priorizado com specs (fatias ARQ0a…ARQ8, prioridade = (Valor+Urgência)/Esforço): `docs/tasks/TASK-004-estruturacao.md`. Cada passo é uma fatia mecânica em janela exclusiva, com hash de identidade igual e A/B de servidor dentro do ruído. Referências: `docs/reference/rust-perf-conventions.md`, `docs/reference/architecture-vertical-slices.md`.
