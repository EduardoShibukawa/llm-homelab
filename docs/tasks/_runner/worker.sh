#!/bin/zsh
# usage: worker.sh SLICE [MODEL]
SLICE=$1; MODEL=${2:-nvidia/moonshotai/kimi-k3.1-pro}
case $MODEL in *mistral*|*step-5*) MODEL=nvidia/moonshotai/kimi-k3.1-pro;; esac  # mistral stalled overnight 12-11
# 12-12 14:05: NVIDIA 503/429 with 4 parallel Kimi sessions -> spread load: max 2 concurrent Kimi workers
if [[ $MODEL == *kimi* ]]; then
  nk=$(pgrep -lf 'pi -p --no-session --model nvidia/moonshotai/kimi' 2>/dev/null | grep -c bun)
  (( nk >= 2 )) && MODEL=nvidia/stepfun-ai/step-5-preview
fi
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
/Users/shibuka/Projetos/llm-homelab/docs/tasks/_runner/runpi.sh $LOG "worker da fatia $SLICE." "$MODEL" \
  "Você é o worker da fatia $SLICE. Raiz: $ROOT. Leia e siga docs/tasks/_worker_specs/COMMON.md e docs/tasks/_worker_specs/$SLICE.md. Execute a fatia até o gate passar e escreva docs/tasks/_worker_reports/$SLICE.md (inclua 'Modelo worker: $MODEL')."
RC=$?
echo "# worker $SLICE exit=$RC end $(date)" >> $LOG
tail -5 $LOG
