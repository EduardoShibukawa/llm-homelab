# Handoff — método de orquestração do engine (Claude → Freebuff), 2026-12-14

Como a V1 foi orquestrada até o gate V16a (PASS em 12-14 00:36). Use isto para continuar (V17+/T-IDX) gastando o mínimo de Claude e Antigravity.

## Papéis
- **Supervisora/coordenadora (você, Freebuff):** decide, nunca implementa código do engine. Ações: despachar fatias, ler vereditos, escrever "Rodada de correção" nas specs, escrever emendas (só com evidência medida), registrar PASS e cuidar do ratchet.
- **Workers:** implementam uma fatia a partir de `docs/tasks/_worker_specs/<F>.md`. Hoje rodam via pi (`docs/tasks/_runner/worker.sh`); a ideia é acrescentar OpenCode/DeepSeek ali. Para fatias difíceis, usar **Antigravity no Orca** (`orca orchestration worker-start --environment local --spec-file <spec> --worktree current --agent antigravity`). A cota é limitada e reseta em ~2 h.
- **Juiz:** sempre de **família diferente** da do worker (`docs/tasks/_runner/judge.sh`, que escolhe de um pool e exclui o fornecedor do worker). Os juízes acharam bugs reais (FRSpec com lista errada, `q` estocástico lido de buffer não escrito). Nunca pule o juiz.

## Fluxo por fatia
1. Checkpoint: `git add -A && git commit` e `git tag -f pre-<F>`.
2. Worker → relatório `docs/tasks/_worker_reports/<F>.md` + artefatos `compare_/bench_<F>.json` + `ratchet_pending/<F>.json`.
3. Juiz → `docs/tasks/_judge_reports/<F>.md`, cuja última linha é `VERDICT: PASS|FAIL`.
4. Para registrar o PASS, as duas condições precisam valer: veredito PASS **e** `python3 docs/tasks/_runner/ratchet.py check` com exit 0. Então rode `ratchet.py merge ratchet_pending/<F>.json` → `ratchet.py update` → escreva no status a linha `<MM-DD HH:MM> <F> PASS` → commit.
5. FAIL → leia o veredito, anexe "Rodada de correção N" à spec com as correções exigidas e rode de novo. **2 FAIL com worker pi → Antigravity.**

## Automação determinística (o que funcionou)
- `docs/tasks/_runner/autopilot.sh ITEM...` roda sem LLM nenhum. Cada ITEM é `F` (worker+juiz), `F:judge` (só juiz) ou `F:verdict` (lê um veredito já pronto). Ele **para** com `AUTOPILOT HALT <motivo>` quando há 2 FAIL, PASS com ratchet vermelho ou worker sem relatório, e escreve `AUTOPILOT DONE` / `V1 COMPLETE` no fim.
- `chain_v1.sh F1 F2...`: cadeia simples, com 3 tentativas.
- Supervisão: uma checagem por hora com um comando curto (`tail` do status, `pgrep` dos processos, mtime do último log). Só aja em HALT, em log parado há mais de 40 min ou quando o autopilot morrer.
- **Não funcionou:** um coordenador LLM barato (Ergo) em laço. As rodadas estouravam o tempo só lendo arquivos e ele não escalou o ratchet vermelho. Mantenha a coordenação em script e deixe o LLM só para decisões.

## Armadilhas (custaram horas)
- **Sinais no `status.txt` precisam ser ancorados:** `grep -qE "^[0-9-]+ [0-9:]+ <F> PASS$"`. Texto livre ("...depois do V14 PASS") casou duas vezes e pulou fatias.
- **Ruído do ratchet:** antes de qualquer emenda de desempenho, rode um **A/B alternado de código idêntico** (OLD→NEW→OLD→NEW, sob `lockf`, mesma sessão), usando `docs/tasks/_runner/ab_identical_code.sh` como modelo. Ele separa deriva térmica (~1–1,8%) de custo real. As emendas E5 e E8 saíram daí.
- **Contenção de GPU:** não rode juiz e worker pesados ao mesmo tempo quando o ratchet é medido. Isso gerou falsas regressões.
- **Endpoints:** a NVIDIA removeu Kimi e Step-5 em 12-13 (404); sobram MiniMax e Nemotron. O Kimi também sofre 429/503 sob carga, e um worker em laço de retry parece vivo, mas é uma trava. Confira o número de edições e o `stopReason` no log.
- **Não edite** `driver*.sh`, `runpi.sh` ou `worker.sh` enquanto estão rodando (o zsh/bash lê o script incrementalmente). Troque o arquivo com `mv` atômico ou pare antes.
- `git add -A` nos checkpoints leva junto o trabalho em andamento de fatias paralelas. É esperado, mas avise o juiz.
- Métricas caóticas (empates MoE BF16) vão como `informational: true` no `ratchet.json` (E7.3) e não bloqueiam.

## Onde está tudo
- Estado: `docs/tasks/_runner/status.txt`, `HANDOFF.md` (seção V1 e trilha IDX), `docs/handoffs/2026-12-12-coordenacao-v1-handoff.md` (§3 ferramentas, §5 lições, §6–7).
- Decisões e emendas: `docs/tasks/_runner/DECISIONS.md`, `docs/reviews/*emenda*.md` (E1…E9, todas revisadas pelo owner em 12-14).
- Plano e specs: `docs/reviews/2026-12-12-plano-v1-fatias.md`, `docs/tasks/_worker_specs/`, `docs/tasks/_judge_specs/COMMON.md`.
- Regras de GPU: sempre `lockf -k /tmp/llmh-pack.lock`, `--release`, `LLMH_PACK=$HOME/.cache/llm-homelab/pack-aligned`, na tomada (AC), mediana de N=3.
- Filosofia do owner: o MLX é baseline, não teto; o ratchet nunca piora; ser melhor que o MLX é bem-vindo; nunca relaxe um limiar em silêncio. Toda emenda precisa de evidência medida.
