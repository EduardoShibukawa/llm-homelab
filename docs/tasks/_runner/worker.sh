#!/bin/zsh
# usage: worker.sh SLICE [MODEL]
SLICE=$1; MODEL=${2:-opencode-go/deepseek-v4-pro}; ENGINE=${ENGINE:-opencode}
case $MODEL in *mistral*|*step-5*|*kimi*) MODEL=nvidia/minimaxai/minimax-m3.1-flash;; esac  # NVIDIA removed Kimi/Step-5 (404)
# 12-13 05:05: NVIDIA removed Kimi and Step-5 functions (404). Health-check Kimi; fallback MiniMax;
# max 2 concurrent MiniMax workers, then Nemotron. (judge.sh picks a different family automatically.)
if [[ $MODEL == *kimi* ]]; then
  nk=$(pgrep -lf 'pi -p --no-session --model nvidia/moonshotai/kimi' 2>/dev/null | grep -c bun)
  if (( nk >= 2 )) || ! timeout 60 pi -p --no-session --model $MODEL "Reply with just pong" < /dev/null 2>/dev/null | grep -qi pong; then
    MODEL=nvidia/minimaxai/minimax-m3.1-flash
  fi
fi
if [[ $MODEL == *minimax* ]]; then
  nm=$(pgrep -lf 'pi -p --no-session --model nvidia/minimaxai' 2>/dev/null | grep -c bun)
  (( nm >= 2 )) && MODEL=nvidia/nvidia/nemotron-3-ultra-550b-a55b
fi
ROOT=/Users/shibuka/Projetos/llm-homelab
cd $ROOT
LOG=$ROOT/docs/tasks/_logs/$SLICE-worker-$(date +%H%M%S).log
echo "# worker $SLICE model=$MODEL start $(date)" > $LOG
if [[ $ENGINE == "opencode" ]]; then
  /Users/shibuka/Projetos/llm-homelab/docs/tasks/_runner/runoc.sh $LOG "worker da fatia $SLICE." "$MODEL" \
    "Você é o worker da fatia $SLICE. Raiz: $ROOT. Leia e siga docs/tasks/_worker_specs/COMMON.md e docs/tasks/_worker_specs/$SLICE.md. Execute a fatia até o gate passar e escreva docs/tasks/_worker_reports/$SLICE.md (inclua 'Modelo worker: $MODEL')."
else
  /Users/shibuka/Projetos/llm-homelab/docs/tasks/_runner/runpi.sh $LOG "worker da fatia $SLICE." "$MODEL" \
    "Você é o worker da fatia $SLICE. Raiz: $ROOT. Leia e siga docs/tasks/_worker_specs/COMMON.md e docs/tasks/_worker_specs/$SLICE.md. Execute a fatia até o gate passar e escreva docs/tasks/_worker_reports/$SLICE.md (inclua 'Modelo worker: $MODEL')."
fi
RC=$?
echo "# worker $SLICE exit=$RC end $(date)" >> $LOG
tail -5 $LOG
