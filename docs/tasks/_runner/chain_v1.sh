#!/bin/bash
# Runs a sequential chain of V1 slices outside driver_v1 (same run_slice semantics as driver_v1.sh).
# usage: chain_v1.sh SLICE [SLICE...]   e.g. chain_v1.sh V11a V11b
ROOT=/Users/shibuka/Projetos/llm-homelab; T=$ROOT/docs/tasks; R=$T/_runner
ST=$R/status.txt; touch $ST
log(){ echo "$(date '+%m-%d %H:%M') $*" >> $ST; }
gitc(){ (cd $ROOT && git add -A && git commit -q -m "$1

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" >/dev/null 2>&1; true); }
passed(){ grep -qE "^[0-9-]+ [0-9:]+ $1 PASS$" $ST; }
verdict(){ tail -3 $T/_judge_reports/$1.md 2>/dev/null | grep -q 'VERDICT: PASS'; }
judge_once(){ [ -f $T/_judge_reports/$1.md ] && mv $T/_judge_reports/$1.md $T/_judge_reports/$1.attempt$3.prev.md; $R/judge.sh $1 >/dev/null 2>&1; }
run_slice(){ local S=$1 W=$2
  passed $S && return 0
  for a in 1 2 3; do
    gitc "checkpoint antes de $S worker#$a"; (cd $ROOT && git tag -f pre-$S >/dev/null 2>&1)
    log "$S worker#$a $W"; $R/worker.sh $S $W >/dev/null 2>&1
    log "$S judge#$a"; judge_once $S x $a
    if verdict $S; then
      P=$T/TASK-003-artifacts/ratchet_pending/$S.json
      [ -f $P ] && python3 $R/ratchet.py merge $P >> $T/_logs/ratchet.log 2>&1
      if python3 $R/ratchet.py update >> $T/_logs/ratchet.log 2>&1; then log "$S PASS"; gitc "$S PASS (juiz de outra família; ratchet ok)"; return 0; fi
      log "$S judge#$a PASS but RATCHET regression"; continue
    fi
    log "$S judge#$a FAIL"
  done
  log "$S BLOCKED"; return 1
}
K=nvidia/moonshotai/kimi-k3.1-pro
log "chain_v1 start: $*"
for S in "$@"; do run_slice $S $K || { log "chain_v1 stop at $S"; exit 1; }; done
log "chain_v1 end: $*"
