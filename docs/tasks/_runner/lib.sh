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
