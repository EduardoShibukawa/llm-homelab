#!/bin/zsh
# usage: judge.sh SLICE [MODEL(ignored)]
# 12-11 08:10: OpenCode Go AND opencode free quotas exhausted -> judges via pi/NVIDIA.
# Workers are all Kimi (Moonshot) -> judges from StepFun / MiniMax / NVIDIA families.
SLICE=$1
ROOT=/Users/shibuka/Projetos/llm-homelab
cd $ROOT
REP=$ROOT/docs/tasks/_judge_reports/$SLICE.md
WM=$(head -1 $(ls -t $ROOT/docs/tasks/_logs/$SLICE-worker-*.log 2>/dev/null | head -1) 2>/dev/null | sed -n 's/.*model=\([^ ]*\).*/\1/p')
CANDS=(nvidia/stepfun-ai/step-5-preview nvidia/minimaxai/minimax-m3.1-flash nvidia/nvidia/nemotron-3-ultra-550b-a55b)
[[ $WM == *stepfun* ]] && CANDS=(nvidia/minimaxai/minimax-m3.1-flash nvidia/nvidia/nemotron-3-ultra-550b-a55b)
echo "# worker model for $SLICE: $WM -> judges: $CANDS" >&2
for M in $CANDS; do
  LOG=$ROOT/docs/tasks/_logs/$SLICE-judge-$(date +%H%M%S).log
  echo "# judge $SLICE model=$M start $(date)" > $LOG
  timeout 5400 pi -p --no-session --model "$M" --thinking high --mode json \
    "Você é o JUIZ da fatia $SLICE. Raiz: $ROOT. Leia e siga docs/tasks/_judge_specs/COMMON.md (substitua <FATIA> por $SLICE). Escreva docs/tasks/_judge_reports/$SLICE.md (inclua 'Modelo juiz: $M'); última linha VERDICT: PASS ou VERDICT: FAIL." 2>&1 \
    | grep --line-buffered -vE '"type":"(message_update|message_start)"' | cut -c1-2000 >> $LOG
  echo "# judge $SLICE exit=${pipestatus[1]} end $(date)" >> $LOG
  tail -3 $REP 2>/dev/null | grep -q 'VERDICT:' && break
  echo "# judge infra failure (no verdict), trying next model" >> $LOG
done
tail -3 $REP 2>/dev/null
