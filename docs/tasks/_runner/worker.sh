#!/bin/zsh
# usage: worker.sh SLICE [MODEL]
SLICE=$1; MODEL=${2:-nvidia/moonshotai/kimi-k3.1-pro}
case $MODEL in *mistral*|*step-5*) MODEL=nvidia/moonshotai/kimi-k3.1-pro;; esac  # mistral stalled overnight 12-11
# 12-11 15:10: Kimi endpoint down -> health-check, fallback to Step-5
if [[ $MODEL == *kimi* ]]; then
  if ! timeout 60 pi -p --no-session --model $MODEL "Reply with just pong" 2>/dev/null | grep -qi pong; then
    MODEL=nvidia/stepfun-ai/step-5-preview
  fi
fi
ROOT=/Users/shibuka/Projetos/llm-homelab
cd $ROOT
LOG=$ROOT/docs/tasks/_logs/$SLICE-worker-$(date +%H%M%S).log
echo "# worker $SLICE model=$MODEL start $(date)" > $LOG
timeout 10800 pi -p --no-session --model "$MODEL" --thinking high --mode json \
  "Você é o worker da fatia $SLICE. Raiz: $ROOT. Leia e siga docs/tasks/_worker_specs/COMMON.md e docs/tasks/_worker_specs/$SLICE.md. Execute a fatia até o gate passar e escreva docs/tasks/_worker_reports/$SLICE.md (inclua 'Modelo worker: $MODEL')." 2>&1 | grep --line-buffered -vE '"type":"(message_update|message_start)"' | cut -c1-2000 >> $LOG
echo "# worker $SLICE exit=${pipestatus[1]} end $(date)" >> $LOG
tail -5 $LOG
