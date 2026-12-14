#!/bin/zsh
# usage: judge.sh SLICE [MODEL(ignored)]
# Pool: MiniMax + Nemotron (nvidia) + DeepSeek (opencode-go).
# Judge must be of a different family than the worker: drop any candidate whose vendor matches the worker's.
SLICE=$1
ROOT=/Users/shibuka/Projetos/llm-homelab
cd $ROOT
REP=$ROOT/docs/tasks/_judge_reports/$SLICE.md
WM=$(head -1 $(ls -t $ROOT/docs/tasks/_logs/$SLICE-worker-*.log 2>/dev/null | head -1) 2>/dev/null | sed -n 's/.*model=\([^ ]*\).*/\1/p')
ALL=(nvidia/minimaxai/minimax-m3.1-flash nvidia/nvidia/nemotron-3-ultra-550b-a55b opencode-go/deepseek-v4-pro)
WV=$(echo $WM | cut -d/ -f2)
CANDS=()
for C in $ALL; do [[ -n $WV && $(echo $C | cut -d/ -f2) == $WV ]] || CANDS+=($C); done
echo "# worker model for $SLICE: $WM -> judges: $CANDS" >&2
for M in $CANDS; do
  LOG=$ROOT/docs/tasks/_logs/$SLICE-judge-$(date +%H%M%S).log
  echo "# judge $SLICE model=$M start $(date)" > $LOG
  [ -f $REP ] && mv $REP $REP.prev-$(date +%H%M%S).md
  if [[ $M == opencode-go/* ]]; then
    RUNNER=$ROOT/docs/tasks/_runner/runoc.sh
  else
    RUNNER=$ROOT/docs/tasks/_runner/runpi.sh
  fi
  $RUNNER $LOG "JUIZ da fatia $SLICE." "$M" \
    "Você é o JUIZ da fatia $SLICE. Raiz: $ROOT. Leia e siga docs/tasks/_judge_specs/COMMON.md (substitua <FATIA> por $SLICE). Escreva docs/tasks/_judge_reports/$SLICE.md (inclua 'Modelo juiz: $M'); última linha VERDICT: PASS ou VERDICT: FAIL."
  RC=$?
  echo "# judge $SLICE exit=$RC end $(date)" >> $LOG
  tail -3 $REP 2>/dev/null | grep -q 'VERDICT:' && break
  echo "# judge infra failure (no verdict), trying next model" >> $LOG
done
tail -3 $REP 2>/dev/null
