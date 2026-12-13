#!/bin/bash
# Piloto automático determinístico da V1 (sem LLM na coordenação).
# usage: autopilot.sh ITEM [ITEM...]   ITEM = SLICE (worker+juiz) | SLICE:judge (só juiz) | SLICE:verdict (lê veredito de juiz já em curso)
# Para, gravando "<data> AUTOPILOT HALT <motivo>" no status, quando algo exige decisão:
#   2 FAIL de juiz na mesma fatia, PASS do juiz com ratchet vermelho, ou worker sem relatório.
# Fim normal: "<data> AUTOPILOT DONE". A V16a com PASS grava também "<data> V1 COMPLETE".
ROOT=/Users/shibuka/Projetos/llm-homelab; T=$ROOT/docs/tasks; R=$T/_runner; ST=$R/status.txt
log(){ echo "$(date '+%m-%d %H:%M') $*" >> $ST; }
halt(){ log "AUTOPILOT HALT $*"; exit 1; }
gitc(){ (cd $ROOT && git add -A && git commit -q -m "$1

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" >/dev/null 2>&1; true); }
passed(){ grep -qE "^[0-9-]+ [0-9:]+ $1 PASS$" $ST; }
verdict(){ tail -3 $T/_judge_reports/$1.md 2>/dev/null | grep -q 'VERDICT: PASS'; }
judge(){ local S=$1 n=$2
  [ -f $T/_judge_reports/$S.md ] && mv $T/_judge_reports/$S.md $T/_judge_reports/$S.ap$n.prev.md
  log "$S judge (autopilot #$n)"; $R/judge.sh $S >/dev/null 2>&1; }
accept(){ local S=$1
  P=$T/TASK-003-artifacts/ratchet_pending/$S.json
  [ -f $P ] && python3 $R/ratchet.py merge $P >> $T/_logs/ratchet.log 2>&1
  if python3 $R/ratchet.py update >> $T/_logs/ratchet.log 2>&1; then
    log "$S PASS"; gitc "$S PASS (autopilot; juiz de outra família; ratchet ok)"; return 0
  fi
  halt "$S: juiz PASS mas ratchet vermelho (ver _logs/ratchet.log)"; }
K=nvidia/moonshotai/kimi-k3.1-pro
log "AUTOPILOT start: $*"
for ITEM in "$@"; do
  S=${ITEM%%:*}; MODE=${ITEM#*:}; [ "$MODE" = "$ITEM" ] && MODE=full
  passed $S && continue
  if [ "$MODE" = verdict ]; then  # só lê o veredito já produzido (espera juiz em curso terminar)
    while pgrep -f "judge.sh $S" >/dev/null; do sleep 60; done
    if verdict $S; then accept $S; else log "$S judge FAIL (veredito lido pelo autopilot)"; MODE=full; fi
    passed $S && { [ $S = V16a ] && log "V1 COMPLETE"; continue; }
    halt "$S: veredito FAIL -> decisão da supervisora"
  fi
  fails=0
  for a in 1 2; do
    if [ "$MODE" = full ] || [ $a -gt 1 ]; then
      gitc "checkpoint antes de $S worker (autopilot #$a)"; (cd $ROOT && git tag -f pre-$S >/dev/null 2>&1)
      log "$S worker (autopilot #$a)"; $R/worker.sh $S $K >/dev/null 2>&1
      [ -f $T/_worker_reports/$S.md ] || halt "$S: worker terminou sem relatório (endpoint?)"
    fi
    judge $S $a
    if verdict $S; then accept $S; break; fi
    fails=$((fails+1)); log "$S judge FAIL (autopilot #$a)"
  done
  passed $S || halt "$S: 2 FAIL de juiz -> Antigravity/decisão da supervisora"
  [ $S = V16a ] && log "V1 COMPLETE"
done
log "AUTOPILOT DONE"
