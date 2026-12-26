#!/usr/bin/env bash
# LH-I003-S03: Stop the local Qwen4 proposer proxy and `serve` process started
# by proposer_start.sh, and verify both loopback ports refuse connections and
# /tmp/llmh-pack.lock is free before gates or bench start (E1 / AH-I011 Q2).
set -euo pipefail

PORT="${LLMH_PROPOSER_PORT:-18099}"
if ! [[ "${PORT}" =~ ^[0-9]+$ ]] || [ "${PORT}" -lt 1 ] || [ "${PORT}" -gt 65534 ]; then
  echo "PROPOSER_STOP_FAIL invalid port: ${PORT}" >&2
  exit 2
fi
UPSTREAM_PORT=$((PORT + 1))

OUT_DIR="${AR_OUT_DIR:-/tmp}"
PID_FILE="${OUT_DIR}/proposer.pid"
PROXY_PID_FILE="${OUT_DIR}/proposer_proxy.pid"
LOCK_PATH="/tmp/llmh-pack.lock"

stop_pid_file() {
  local pf="$1"
  if [ -f "${pf}" ]; then
    local pid
    pid="$(cat "${pf}" 2>/dev/null || true)"
    if [[ "${pid}" =~ ^[0-9]+$ ]] && kill -0 "${pid}" 2>/dev/null; then
      pkill -TERM -P "${pid}" 2>/dev/null || true
      kill -TERM "${pid}" 2>/dev/null || true
      for _ in $(seq 1 50); do
        if ! kill -0 "${pid}" 2>/dev/null; then
          break
        fi
        sleep 0.2
      done
      if kill -0 "${pid}" 2>/dev/null; then
        pkill -KILL -P "${pid}" 2>/dev/null || true
        kill -KILL "${pid}" 2>/dev/null || true
        sleep 0.5
      fi
    fi
    rm -f "${pf}"
  fi
}

stop_pid_file "${PROXY_PID_FILE}"
stop_pid_file "${PID_FILE}"

# Confirm both loopback endpoints no longer answer.
for p in "${PORT}" "${UPSTREAM_PORT}"; do
  for _ in $(seq 1 25); do
    if ! curl -q -s --noproxy '*' --max-time 1 "http://127.0.0.1:${p}/v1/models" >/dev/null 2>&1; then
      break
    fi
    sleep 0.2
  done
  if curl -q -s --noproxy '*' --max-time 1 "http://127.0.0.1:${p}/v1/models" >/dev/null 2>&1; then
    echo "PROPOSER_STOP_FAIL endpoint 127.0.0.1:${p} still answering" >&2
    exit 1
  fi
done

# Confirm the exclusive GPU lock is released before gates/bench run.
lockf -t 10 "${LOCK_PATH}" true
echo "PROPOSER_STOPPED port=${PORT} upstream=${UPSTREAM_PORT} lock=free"
