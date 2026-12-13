# Handoff de COORDENAÇÃO — V1 do engine Qwen4 (sessão llm-homelab-a0 → nova sessão)

Data: 2026-12-12 19:00. Leia junto com `docs/handoffs/2026-12-12-mvp-alpha-concluido.md` (estado técnico do MVP-α).

## 1. Objetivo e diretrizes do owner (obrigatórias)
- **Meta:** V1 = decode ≥ **96 tok/s** (thinking off) e ≥ **80,7 tok/s** (thinking high), ou seja, 0,95× o MTPLX medido nesta máquina (`docs/benchmarks/ratchet.json` → `targets`). O caminho é GPU Metal em Rust + MTP. O owner pediu para seguir até a V1 de forma autônoma.
- **Execução:** as tarefas rodam no **pi com NVIDIA**; opencode free/go também valem, mas **as cotas acabaram**. Cada tarefa é julgada por um **juiz de família diferente** da do worker.
- **Qualidade (memória `engine-quality-philosophy`):** o MLX é só a baseline inicial. Ser melhor que o MLX é desejável. As métricas seguem ratchet: nunca piorar, sempre melhorar.
- **Ratchet por máquina (E2.2):** toda métrica bloqueia só contra o best **desta máquina** (id `05f31e0b530b`). O best global é informativo. Bests de desempenho só sobem medindo na tomada (AC).
- **Fatia presa / 2 falhas com pi** (owner, 12-12 19:15): destravar com worker **Antigravity no Orca** (skill `orchestration`), não com subagente Claude — economiza quota do Claude. Subagente Claude só como último recurso. Juiz sempre de família diferente do worker.
- Mudanças de critério só com **emenda** em `docs/reviews/*emenda*.md` (E1, E1.1, E1.2, E2, E2.1, E2.2, E3, E4/R1), sempre com evidência medida. Nunca relaxar limiar em silêncio.
- **Git local:** commit por PASS e checkpoint `pre-<fatia>`. Workers e juízes só leem o git.

## 2. Estado em 12-12 19:00
- **MVP-α:** S0–S9 todas PASS.
- **V1, PASS:** V0a, V0b (marco V-M0: encode 0,18 µs, GEMV 318 GB/s), V1, V2a, V3, V4a, V5a, V8a (via subagente + E3), V13a.
- **Em andamento:**
  - **Lote D**, no `driver_v1` desde 18:29: V2b, V4b, V5b, V6, com workers Kimi/Step-5.
  - **V7**, com a sessão llm-homelab-3c: subagente Claude + E4/R1. Depois do PASS: `judge.sh V7` → `ratchet.py merge/update` → linha "V7 PASS" no status → commit.
- **Pendência de coordenação:** se o lote D terminar antes de "V7 PASS", o `driver_v1` registra `skip (dep V7 not passed)` para a V9 e as etapas seguintes. Nesse caso, **reinicie o driver** depois de "V7 PASS": `nohup docs/tasks/_runner/driver_v1.sh > docs/tasks/_logs/driver_v1.out 2>&1 &`. Ele pula as fatias PASS. Antes, mate o antigo com `pkill -f driver_v1`.
- **Próximos passos:** V9 (MetalEngine decode e2e, marco V-M1 ≥ 20 tok/s) → V10, V11a, V11b (inclui metas transferidas pela E3 e pela E4/R1) ‖ V8b → V12 ‖ V13b → V14 → V15 → V16a (gate V1). A trilha T-IDX (indexer > 2048) é opcional.

## 3. Ferramentas (docs/tasks/_runner/)
- `driver_v1.sh`: o DAG da V1. `run_slice` faz worker → `judge_once` → ratchet merge/update → PASS + commit, com até 3 tentativas e BLOCKED depois disso. `deps` pula fatias dependentes.
- `worker.sh SLICE [MODEL]`:
  - Se o modelo for Mistral ou Step-5, troca para Kimi.
  - Com ≥ 2 sessões Kimi ativas, usa Step-5.
  - Faz health-check do Kimi (pong em 60 s) e cai para Step-5 se falhar.
  - Roda via `runpi.sh`.
- `judge.sh SLICE`:
  - Juiz NVIDIA de família diferente do worker, que ele lê do cabeçalho do último log da fatia. Candidatos: Step-5, MiniMax M3.1, Nemotron 3 Ultra.
  - Arquiva o veredito anterior.
  - Se o modelo não produzir veredito, tenta o próximo.
- `runpi.sh LOG TAG MODEL PROMPT`:
  - `pi -p --mode json < /dev/null`. Sem o `/dev/null`, o pi trava em background.
  - Log filtrado sem os deltas, com heartbeat `LOG.hb`.
  - Watchdog: mata a sessão após 20 min sem eventos **e** sem ferramenta em execução (descendente não-bun do processo pi).
- `ratchet.py {check|update|merge FILE}`. Os workers gravam métricas em `docs/tasks/TASK-003-artifacts/ratchet_pending/<FATIA>.json`, e só o coordenador faz o merge.
- `slice.sh` / `lib.sh`: fatia avulsa no formato do driver do MVP. `driver.sh`: o driver do MVP, já encerrado.
- Specs: `docs/tasks/_worker_specs/{COMMON.md,V*.md}`. Juiz: `docs/tasks/_judge_specs/COMMON.md`, que inclui a regra de atribuição de falhas a fatias paralelas.
- Plano: `docs/reviews/2026-12-12-plano-v1-fatias.md`, onde a §1.9 guarda as correções do juiz JV1 e as emendas E3/E4.
- Receita de precisão do MLX: `docs/reference/mlx-0.32.2-quantized-dispatch.md` + `docs/reference/mlx-emu-scripts/`.

## 4. Rotina de coordenação (o que eu fazia)
1. **Checagem horária** via cron de sessão (`CronCreate`, minuto 13; recrie na sua sessão, porque o meu job morre com esta sessão). Em cada checagem:
   - ler `status.txt` e os logs/heartbeat;
   - ver se o driver está vivo (`pgrep -f driver_v1`);
   - tratar travas, BLOCKED e endpoint fora do ar (teste "pong" no pi);
   - quando uma fatia der FAIL, ler o veredito e, se for útil, acrescentar à spec uma seção "Rodada de correção" com pistas concretas (o próximo worker lê o veredito e a spec);
   - 2 falhas com pi viram worker Antigravity no Orca (antes: subagente Claude): tire a fatia do driver matando só o subshell dela (`pgrep -P <pid do driver>`), crie checkpoint e tag `pre-<FATIA>`, e depois rode o juiz manualmente.
2. **Monitor** sobre o `status.txt` (laço de poll, 30 min, relançar) para eventos PASS/FAIL/BLOCKED.
3. **Depois de um PASS manual:** `ratchet.py merge <pending>` → `ratchet.py update` → `echo "<data> <FATIA> PASS" >> status.txt` → commit.

## 5. Lições
- **Infraestrutura de modelos:**
  - As cotas do OpenCode Go e do opencode free acabaram.
  - O Kimi no NVIDIA oscila: timeouts, "stream ended", e 503/429 com 4 sessões paralelas. Por isso o limite de 2 sessões Kimi.
  - O Mistral travava.
- **Watchdog:** a versão antiga matava ferramentas longas (`lockf`/captura). Isso foi corrigido.
- **Precisão:** a maioria das falhas veio de imitar o MLX bit a bit. As causas foram:
  - `qmm` que desquantiza para bf16;
  - `softmax(precise)` que devolve bf16;
  - empate do `argpartition` resolvido para o índice maior;
  - `gather_qmv` × `gather_qmm_rhs` conforme R/E;
  - `fast::exp`/`cos` do Metal não CR, o que deixa o P3 caótico (E1).
- **Métrica de referência do MLX:** meça no **mesmo protocolo** (matrizes distintas, cadeia), não com uma matriz só em cache (lição da E3).
- **Edição de scripts:** não edite `driver*.sh` nem `runpi.sh` enquanto estão rodando, porque o bash/zsh lê o script de forma incremental. Pare antes de editar e relance depois.

## 6. Pendências técnicas abertas (coordenadora, 12-13)
- **Bugs latentes em kernels compartilhados**, achados pelo worker da V13b (relatório `docs/tasks/_worker_reports/V13b.md`) e corrigidos só nos kernels dedicados de `mtp.rs`:
  - `k_sdpa_vector`: corrida WAR em `sg_red`, e a redução do normalizador não é sequencial;
  - `k_qmv_fast_{q4,q8}`: contração FMA (falta `#pragma METAL fp contract(off)`);
  - `k_attn::qsa_output_gate`: `exp`/divisão aproximadas.

  Os gates da V7 e da V1 passam com determinismo bit a bit, então o efeito hoje é latente. Mesmo assim, a corrida WAR é um bug real. **Ação:** corrigir nos kernels compartilhados, mantendo V1, V7, V9, V11b e o ratchet verdes, de preferência antes ou dentro da V14, que usa verify com r ≤ 4.
- **Infra de modelos:** Kimi e Step-5 foram removidos da NVIDIA (404) em 12-13. Sobram MiniMax M3.1 e Nemotron 3 Ultra. Os runners já foram ajustados. Antigravity (Gemini) via Orca tem cota (~2 h de reset).
- **Emenda E5:** `eps` de ruído no lm_head da V8a. Pendente de revisão do owner.

## 7. Coordenação automática (12-13 12:50)
A rotina mecânica passou para uma coordenadora automática: `docs/tasks/_runner/coord.sh` (pi + `numes/amazon/ergo-1.0:free`, uma rodada a cada ~30 min, sessão nova por rodada, prompt em `coord_prompt.md`). Ela NÃO decide critério/ratchet/emenda/escopo: escala em `docs/tasks/_runner/DECISIONS.md`. Sinais no status: `V1 COMPLETE` (fim), `COORD BLOCKED` (tudo parado por decisão), `COORD STOP` (para o laço). A supervisora (Claude) só valida no fim ou quando bloqueado.
