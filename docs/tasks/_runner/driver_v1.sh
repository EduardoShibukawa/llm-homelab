#!/bin/bash
# V1 DAG driver (Fase 4 Metal + Fase 5 MTP), plano docs/reviews/2026-12-12-plano-v1-fatias.md
ROOT=/Users/shibuka/Projetos/llm-homelab; T=$ROOT/docs/tasks; R=$T/_runner
ST=$R/status.txt; touch $ST
log(){ echo "$(date '+%m-%d %H:%M') $*" >> $ST; }
gitc(){ (cd $ROOT && git add -A && git commit -q -m "$1

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" >/dev/null 2>&1; true); }
passed(){ grep -qE " $1 PASS$" $ST; }
verdict(){ tail -3 $T/_judge_reports/$1.md 2>/dev/null | grep -q 'VERDICT: PASS'; }
judge_once(){ [ -f $T/_judge_reports/$1.md ] && mv $T/_judge_reports/$1.md $T/_judge_reports/$1.attempt$3.prev.md; $R/judge.sh $1 >/dev/null 2>&1; }
run_slice(){ # SLICE WMODEL
  local S=$1 W=$2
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
deps(){ for d in "$@"; do passed $d || { log "skip (dep $d not passed)"; return 1; }; done; }
K=nvidia/moonshotai/kimi-k3.1-pro
log "driver_v1 start"
# A
run_slice V0a $K & run_slice V0b $K & run_slice V13a $K & wait
deps V0a V0b || { log "driver_v1 stop: V0 blocked"; exit 1; }
# B
run_slice V1 $K & run_slice V3 $K & run_slice V4a $K & wait
# C
( deps V1 && run_slice V2a $K ) & ( deps V1 V3 && run_slice V5a $K ) & ( deps V1 V3 && run_slice V7 $K ) & ( deps V1 && run_slice V8a $K ) & wait
# D
( deps V2a && run_slice V2b $K ) & ( deps V4a && run_slice V4b $K ) & ( deps V5a && run_slice V5b $K ) & ( deps V1 V3 V4a && run_slice V6 $K ) & wait
# E: decode e2e on GPU (V-M1)
deps V2b V4b V5b V6 V7 && run_slice V9 $K
# F: server/sync/fusions || prefill || MTP head
( deps V9 && run_slice V10 $K && run_slice V11a $K && run_slice V11b $K ) &
( deps V8a && run_slice V8b $K && deps V9 && run_slice V12 $K ) &
( deps V13a V9 && run_slice V13b $K ) &
wait
# G: speculative
deps V8a V5b V6 V7 V11b && run_slice V14 $K
deps V13b V14 V11b && run_slice V15 $K
deps V15 && run_slice V16a $K
log "driver_v1 end"
