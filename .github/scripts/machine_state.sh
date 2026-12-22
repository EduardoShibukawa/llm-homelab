#!/usr/bin/env bash
# Machine state gate for the self-hosted GPU runner (llmh-gpu).
#
#   machine_state.sh pre   wait until the GPU is free and memory is healthy,
#                          fail after LLMH_CI_WAIT_MIN minutes (default 20)
#   machine_state.sh post  record the state after the job and fail if a serve
#                          or GPU-lock holder started from the job's workspace
#                          is still alive
#
# "Free" means: AC power, no `serve` process, nothing listening on the LLM
# ports (8000, 8011), nobody holding /tmp/llmh-pack.lock, memory pressure not
# critical and swap below LLMH_CI_MAX_SWAP_PCT (default 90) percent. With
# LLMH_CI_WAIT_LIGHT=1 (the bench sets it) "free" also means that no light
# runner (folder ~/actions-runner-light*, label mac-light) is running a job:
# a compile next to a bench skews its numbers.
# Each call appends a table to $GITHUB_STEP_SUMMARY when it is set, and one JSON
# line of categorical fields (no pids, no names) to $LLMH_CI_STATE_OUT when it is
# set; scripts/bench_report.py shows those lines in the Bench A-B PR artifact.
set -euo pipefail

MODE="${1:?usage: machine_state.sh pre|post}"
LOCK="${LLMH_PACK_LOCK:-/tmp/llmh-pack.lock}"
PORTS="${LLMH_CI_PORTS:-8000 8011}"
WAIT_MIN="${LLMH_CI_WAIT_MIN:-20}"
MAX_SWAP_PCT="${LLMH_CI_MAX_SWAP_PCT:-90}"
SUMMARY="${GITHUB_STEP_SUMMARY:-/dev/null}"
WAIT_LIGHT="${LLMH_CI_WAIT_LIGHT:-0}"
LIGHT_WORKER="${LLMH_CI_LIGHT_WORKER:-actions-runner-light[^/ ]*/bin/Runner.Worker}"

power() { pmset -g batt | head -1 | sed -E "s/.*'(.*)'.*/\1/"; }
pressure_level() {
  # kern.memorystatus_vm_pressure_level: 1 normal, 2 warn, 4 critical
  case "$(sysctl -n kern.memorystatus_vm_pressure_level 2>/dev/null)" in
    1) echo normal ;; 2) echo warn ;; 4) echo critical ;; *) echo unknown ;;
  esac
}
free_pct() { memory_pressure -Q 2>/dev/null | awk -F': ' '/free percentage/ {print $2}'; }
swap_used_pct() {
  sysctl -n vm.swapusage | awk '{t=$3; u=$6; sub("M","",t); sub("M","",u);
    if (t+0 == 0) print 0; else printf "%d", (u*100)/t}'
}
swap_text() { sysctl -n vm.swapusage | awk '{print $6 " / " $3}'; }
serve_pids() { pgrep -x serve 2>/dev/null | tr '\n' ' ' || true; }
listeners() {
  local p out=""
  for p in $PORTS; do
    if lsof -nP -iTCP:"$p" -sTCP:LISTEN -t >/dev/null 2>&1; then out+="$p "; fi
  done
  echo "$out"
}
lock_holders() { lsof -t "$LOCK" 2>/dev/null | tr '\n' ' ' || true; }
# A runner starts one Runner.Worker per job and stops it when the job ends.
light_jobs() {
  [ "$WAIT_LIGHT" = 1 ] || { echo "not checked"; return; }
  pgrep -f "$LIGHT_WORKER" 2>/dev/null | tr '\n' ' ' || true
}

snapshot() {
  POWER=$(power); PRESSURE=$(pressure_level); FREE=$(free_pct)
  SWAP_PCT=$(swap_used_pct); SWAP=$(swap_text)
  SERVE=$(serve_pids); LISTEN=$(listeners); HOLDERS=$(lock_holders)
  LIGHT=$(light_jobs)
}

report() {
  local title="$1" verdict="$2"
  {
    echo "### Machine state: $title"
    echo
    echo "| check | value |"
    echo "|---|---|"
    echo "| power | $POWER |"
    echo "| memory pressure | $PRESSURE (free ${FREE:-?}) |"
    echo "| swap used | $SWAP (${SWAP_PCT}%) |"
    echo "| serve processes | ${SERVE:-none} |"
    echo "| listening LLM ports | ${LISTEN:-none} |"
    echo "| GPU lock holders | ${HOLDERS:-none} |"
    echo "| light runner jobs | ${LIGHT:-none} |"
    echo "| verdict | $verdict |"
    echo
  } | tee -a "$SUMMARY"
  [ -z "${LLMH_CI_STATE_OUT:-}" ] || state_json "$title" "$verdict" >> "$LLMH_CI_STATE_OUT"
}

# The public PR artifact gets categories only: no pid, process or host name.
state_json() {
  local lock=free light=none kind
  [ -z "$HOLDERS" ] || lock=held
  case "$LIGHT" in "not checked") light="not checked" ;; "") ;; *) light=running ;; esac
  case "$2" in free*) kind=free ;; clean) kind=clean ;; BUSY*) kind=busy ;; LEFTOVER*) kind=leftover ;; *) kind=other ;; esac
  printf '{"when":"%s","power":"%s","pressure":"%s","swap_pct":%d,"gpu_lock":"%s","light_jobs":"%s","verdict":"%s"}\n' \
    "$1" "$POWER" "$PRESSURE" "${SWAP_PCT:-0}" "$lock" "$light" "$kind"
}

# Echoes the reason the GPU is not free, or nothing.
busy_reason() {
  [ "$POWER" = "AC Power" ] || { echo "not on AC power"; return; }
  [ -z "$SERVE" ] || { echo "serve already running (pid $SERVE)"; return; }
  [ -z "$LISTEN" ] || { echo "something listens on LLM port(s) $LISTEN"; return; }
  [ -z "$HOLDERS" ] || { echo "GPU lock held by pid $HOLDERS"; return; }
  [ "$WAIT_LIGHT" != 1 ] || [ -z "$LIGHT" ] || { echo "light runner job running (pid $LIGHT)"; return; }
  [ "$PRESSURE" != critical ] || { echo "memory pressure critical"; return; }
  [ "$SWAP_PCT" -lt "$MAX_SWAP_PCT" ] || { echo "swap ${SWAP_PCT}% >= ${MAX_SWAP_PCT}%"; return; }
}

case "$MODE" in
  pre)
    deadline=$(( $(date +%s) + WAIT_MIN * 60 ))
    while :; do
      snapshot
      reason=$(busy_reason)
      if [ -z "$reason" ]; then report "before" "free, starting"; exit 0; fi
      if [ "$(date +%s)" -ge "$deadline" ]; then
        report "before" "BUSY after ${WAIT_MIN} min: $reason"
        echo "::error::GPU not free after ${WAIT_MIN} min: $reason"
        exit 1
      fi
      echo "waiting: $reason"
      sleep 30
    done
    ;;
  post)
    snapshot
    # Only processes running from this runner's work dir are the job's own; a
    # serve the owner starts meanwhile is reported, not blamed on the job.
    work="${GITHUB_WORKSPACE:-$PWD}"; leftover=""
    for pid in $SERVE $HOLDERS; do
      cwd=$(lsof -a -p "$pid" -d cwd -Fn 2>/dev/null | sed -n 's/^n//p')
      case "$cwd" in "$work"*) leftover+="$pid " ;; esac
    done
    if [ -n "$leftover" ]; then
      report "after" "LEFTOVER job process: pid $leftover"
      echo "::error::the job left an engine process behind"
      exit 1
    fi
    report "after" "clean"
    ;;
  *) echo "usage: machine_state.sh pre|post" >&2; exit 2 ;;
esac
