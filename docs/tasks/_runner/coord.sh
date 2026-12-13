#!/bin/zsh
# Coordenadora automática da V1 (pi + Ergo free via numes). Uma rodada a cada ~30 min, sessão nova por rodada.
# Para parar: echo "$(date '+%m-%d %H:%M') COORD STOP" >> docs/tasks/_runner/status.txt
ROOT=/Users/shibuka/Projetos/llm-homelab; R=$ROOT/docs/tasks/_runner; ST=$R/status.txt
M=${COORD_MODEL:-numes/amazon/ergo-1.0:free}
cd $ROOT
while true; do
  grep -qE "^[0-9-]+ [0-9:]+ (V1 COMPLETE|COORD STOP)$" $ST && { echo "$(date '+%m-%d %H:%M') [coord] loop end" >> $ST; exit 0; }
  LOG=$ROOT/docs/tasks/_logs/coord-$(date +%m%d-%H%M).log
  echo "# coord model=$M start $(date)" > $LOG
  timeout 1500 pi -p --no-session --model $M --mode json "$(cat $R/coord_prompt.md)" < /dev/null >> $LOG 2>&1
  echo "# coord exit=$? end $(date)" >> $LOG
  grep -qE "^[0-9-]+ [0-9:]+ (V1 COMPLETE|COORD STOP)$" $ST && continue
  sleep 1800
done
