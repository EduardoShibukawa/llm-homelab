# Handoff — MVP-α do engine Rust Qwen4 CONCLUÍDO

Data: 2026-12-12 (09:05)
Repo: `/Users/shibuka/Projetos/llm-homelab` — **git local** (allowlist `engine/`, `docs/`; commits por fatia aprovada).
Substitui como estado atual: `docs/handoffs/2026-12-10-mvp-engine-qwen4.md`.

## Resumo
As 20 fatias do MVP-α (S0, S1, S2, S3a–d, S4a–c, S5a–b, S6a–d, S7a–b, S8, S9) foram aprovadas, cada uma por um juiz de família diferente da do worker. O engine Rust em CPU:
- tem o forward completo do Qwen4-35B-A3B (40 camadas GDN/QSA/MoE/HC/PLE) e decode incremental com cache;
- serve uma API OpenAI com SSE, thinking e tool-calling reais.

`cd engine && cargo test --workspace` está verde, com 0 falhas (12-12 09:00). O `ratchet.py check` dá OK.

## Números (detalhes em `docs/benchmarks/ratchet.json`)
| Área | Resultado |
|---|---|
| P1 (1 token) vs MTPLX | logits **bit-exatos** (KL 0) |
| P2, 40 camadas teacher-forced | pior `rel_l2` **1,26e-3** (limite 1e-2); roteador MoE bit-exato |
| P3 (156 tokens, livre) vs MTPLX | KL elegível **0,178**, top-1 **89,9%**. O piso do próprio MLX com um único `exp` CR é 0,213 / 89,3% (Emenda E1) |
| Greedy de 32 tokens (S5b) | **idêntico** ao MTPLX; cache ≡ prefill em 80/80 estados |
| API real (S6d) | 16/16 tokens iguais ao greedy em stream e non-stream; startup 0,05 s |
| Tool-calling real (S7b) | `get_weather({"city":"Paris"})`, `finish_reason=tool_calls` |
| Oráculo f64 (S9), P3 | KL(oráculo‖·): **engine F32 0,101 < MLX 0,142** < Bf16Emu 0,155. O engine F32 é mais exato que o MLX no P3, mas perde em P1/P2 (ver relatório S9) |
| Desempenho CPU (S8) | decode 1,58 (Bf16Emu) / 2,06 (F32) tok/s; prefill P3 4,1 / 2,3 tok/s; RSS ~13,7 GB; lm_head 17 GB/s |
| Tokenizer / encoder / tool parser | 55/55 · 12/12 · 100% goldens |

## Decisões e emendas
- **E1** (`docs/reviews/2026-12-11-emenda-e1-gate-p3-s5a.md`): o gate de P3/greedy é calibrado no piso irredutível do MLX. A causa é que o MoE roteia em BF16 e as transcendentais do Metal não são CR, o que torna o resultado caótico. **E1.1** registra o escopo de arquivos e **E1.2** a base de KL elegível.
- **E2** (`docs/reviews/2026-12-11-emenda-e2-ratchet-metricas.md`): ratchet de métricas, com a regra de nunca piorar. O MLX é só o ponto de partida.
- **ADR-003** (`docs/ADRs/003-rota-gpu-mvp.md`): rota GPU = Metal direto em Rust. Modo de produção da CPU = Bf16Emu.
- Receita de precisão do MLX 0.32.2, validada bit-a-bit: `docs/reference/mlx-0.32.2-quantized-dispatch.md`.
- PRD-005 (speculative KV coding) e PRD-006 (hardening com Kani/Miri/fuzz, sem Lean) ficam no backlog.

## Pendências conhecidas (não bloqueiam o MVP-α)
- Contexto limitado a 2.048 tokens: o indexer QSA fica para a trilha T-IDX da V1.
- F32 vs MLX contra o oráculo: perde em P1/P2 e ganha em P3. Melhorar isso é um alvo do ratchet.
- Velocidade: CPU ~2 tok/s, contra MTPLX 101 tok/s. A meta V1 é ≥ 96 tok/s via GPU + MTP.

## Em andamento: V1 (Fase 4 Metal + Fase 5 MTP)
- Plano: `docs/reviews/2026-12-12-plano-v1-fatias.md`, aprovado pelo juiz JV1 (Step-5) com as correções P1–P4 aplicadas.
- Driver: `docs/tasks/_runner/driver_v1.sh`.
- Estado em 12-12 09:00:
  - **V0a PASS**: pack realinhado em `~/.cache/llm-homelab/pack-aligned`.
  - **V0b PASS**, marco **V-M0 atingido**: encode 0,18 µs/dispatch e GEMV na GPU a 318 GB/s.
  - V13a (oráculo CPU da cabeça MTP) no worker#2.
  - Depois: V1/V3/V4a → V2a/V5a/V7/V8a → … → V9 (decode e2e na GPU, marco V-M1 ≥ 20 tok/s).

## Como operar
- Status, logs e vereditos: `docs/tasks/_runner/status.txt`, `docs/tasks/_logs/` (heartbeat `.hb`), `docs/tasks/_judge_reports/`.
- Runner:
  - `worker.sh` usa Kimi com health-check e cai para Step-5 se o Kimi falhar;
  - `judge.sh` usa um juiz NVIDIA de família diferente da do worker;
  - `runpi.sh` tem um watchdog que considera atividade tanto os eventos quanto as ferramentas em execução.
- Ratchet: `python3 docs/tasks/_runner/ratchet.py {check|update|merge}`.
- Infraestrutura de modelos: as cotas do OpenCode Go e do opencode free se esgotaram em 12-11, então os juízes rodam via pi NVIDIA (Step-5, MiniMax M3.1, Nemotron 3 Ultra). O endpoint do Kimi no NVIDIA oscila.
