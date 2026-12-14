#!/bin/zsh
# usage: runoc.sh LOG TAG MODEL PROMPT   -> runs opencode in json mode with heartbeat watchdog
# Logs to LOG; touches LOG.hb on every event; kills session after IDLE s without events.
LOG=$1; TAG=$2; MODEL=${3:-opencode-go/deepseek-v4-pro}; PROMPT=$4; IDLE=${IDLE:-1200}; HB=$LOG.hb
touch $HB
( timeout 10800 opencode run --format json --model "$MODEL" --auto --thinking "$PROMPT" < /dev/null 2>&1 \
  | awk -v hb="$HB" '{ if (NR % 20 == 0) system("touch " hb); if ($0 ~ /"type":"(message_update|message_start)"/) next; print substr($0,1,2000); fflush() }' >> $LOG ) &
P=$!
while kill -0 $P 2>/dev/null; do
  sleep 60
  busy=0; q=($(pgrep -lf "$TAG" 2>/dev/null | awk '$2 ~ /opencode$/ {print $1}'))
  while (( ${#q} > 0 )); do
    p=${q[1]}; q=(${q[2,-1]})
    while read -r cp cn; do
      [[ -z $cp ]] && continue
      [[ $cn != (opencode|node|timeout) ]] && busy=1
      q+=($cp)
    done < <(pgrep -lP $p 2>/dev/null)
  done
  (( busy )) && touch $HB
  idle=$(( $(date +%s) - $(stat -f %m $HB) ))
  if (( idle > IDLE )); then
    echo "# WATCHDOG: no events for ${idle}s -> killing ($TAG)" >> $LOG
    pkill -f "$TAG" ; sleep 5; kill $P 2>/dev/null
  fi
done
wait $P; rc=$?
rm -f $HB
exit $rc
EOF
chmod +x docs/tasks/_runner/runoc.sh