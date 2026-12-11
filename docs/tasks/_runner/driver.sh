#!/bin/bash
# Overnight DAG driver: worker -> judge (other family) -> retry (max 3) -> next wave
ROOT=/Users/shibuka/Projetos/llm-homelab; T=$ROOT/docs/tasks; R=$T/_runner
ST=$R/status.txt; touch $ST
log(){ echo "$(date '+%m-%d %H:%M') $*" >> $ST; }
gitc(){ (cd $ROOT && git add -A && git commit -q -m "$1

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" >/dev/null 2>&1; true); }
passed(){ grep -qE " $1 PASS$" $ST; }
verdict(){ tail -3 $T/_judge_reports/$1.md 2>/dev/null | grep -q 'VERDICT: PASS'; }
judge_once(){ # SLICE JMODEL attempt
  [ -f $T/_judge_reports/$1.md ] && mv $T/_judge_reports/$1.md $T/_judge_reports/$1.attempt$3.prev.md
  $R/judge.sh $1 $2 >/dev/null 2>&1
}
run_slice(){ # SLICE WMODEL JMODEL [skipfirstworker]
  local S=$1 W=$2 J=$3 skip=$4
  passed $S && return 0
  for a in 1 2 3; do
    if [ "$a" = 1 ] && [ -n "$skip" ]; then :; else gitc "checkpoint antes de $S worker#$a"; (cd $ROOT && git tag -f pre-$S >/dev/null 2>&1); log "$S worker#$a $W"; $R/worker.sh $S $W >/dev/null 2>&1; fi
    log "$S judge#$a $J"; judge_once $S $J $a
    if verdict $S; then
      if python3 $R/ratchet.py update >> $T/_logs/ratchet.log 2>&1; then log "$S PASS"; gitc "$S PASS (juiz de outra família; ratchet ok)"; return 0; fi
      log "$S judge#$a PASS but RATCHET regression (see _logs/ratchet.log)"; continue
    fi
    log "$S judge#$a FAIL"
  done
  log "$S BLOCKED"; return 1
}
waitlog(){ while ! grep -q 'exit=' $T/_logs/$1-worker-000120.log 2>/dev/null; do sleep 60; done; }
deps(){ for d in "$@"; do passed $d || { log "skip (dep $d not passed)"; return 1; }; done; }

K=nvidia/moonshotai/kimi-k3.1-pro; M=nvidia/mistralai/mistral-large-4-1t-a52b; SP=nvidia/stepfun-ai/step-5-preview
DS=opencode-go/deepseek-v4-pro; GE=opencode-go/gemini-4-argon
log "driver start"
# Wave A (workers already running) + S2 (judge already ran separately)
( waitlog S0;  run_slice S0  $K $DS skip ) &
( waitlog S6a; run_slice S6a $M $DS skip ) &
( waitlog S7a; run_slice S7a $K $GE skip ) &
( while ! [ -f $T/_judge_reports/S2.md ]; do sleep 60; done; sleep 30
  if verdict S2; then log "S2 PASS"; else log "S2 judge#1 FAIL"; run_slice S2 $K $GE; fi ) &
wait
deps S0 S2 || { log "driver stop: wave A blocked"; exit 1; }
# Wave B
run_slice S1  $M  $DS &
run_slice S3a $M  $DS &
run_slice S3b $SP $DS &
run_slice S3c $K  $GE &
run_slice S4a $K  $DS &
run_slice S4b $K  $GE &
run_slice S6b $K  $DS &
wait
# Wave C: model chain || server thinking
( deps S3a S3b S3c && run_slice S3d $K $DS && deps S4a S4b && run_slice S4c $K $GE && run_slice S5a $K $DS && run_slice S5b $K $GE ) &
( deps S6b && run_slice S6c $M $DS ) &
wait
# Wave D
deps S5b S6b S6c && run_slice S6d $K $DS
deps S6d S7a && run_slice S7b $K $GE
deps S5b && run_slice S8 $K $DS
deps S5a && run_slice S9 $K $DS
log "driver end"
