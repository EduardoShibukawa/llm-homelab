#!/usr/bin/env bash
# LH-I003-S03: Stop the local Qwen4 proposer `serve` process started by
# proposer_start.sh and verify both that loopback refuses connections and that
# /tmp/llmh-pack.lock is free before gates or bench start (E1 / AH-I011 Q2).
set -euo pipefail

PORT="${LLMH_PROPOSER_PORT:-18099}"
if ! [[ "${PORT}" =~ ^[0-9]+$ ]] || [ "${PORT}" -lt 1 ] || [ "${PORT}" -gt 65535 ]; then
  echo "PROPOSER_STOP_FAIL invalid port: ${PORT}" >&2
  exit 2
fi

OUT_DIR="${AR_OUT_DIR:-/tmp}"
PID_FILE="${OUT_DIR}/proposer.pid"
LOCK_PATH="/tmp/llmh-pack.lock"

if [ -f "${PID_FILE}" ]; then
  PID="$(cat "${PID_FILE}" 2>/dev/null || true)"
  if [[ "${PID}" =~ ^[0-9]+$ ]] && kill -0 "${PID}" 2>/dev/null; then
    pkill -TERM -P "${PID}" 2>/dev/null || true
    kill -TERM "${PID}" 2>/dev/null || true
    for _ in $(seq 1 50); do
      if ! kill -0 "${PID}" 2>/dev/null; then
        break
      fi
      sleep 0.2
    done
    if kill -0 "${PID}" 2>/dev/null; then
      pkill -KILL -P "${PID}" 2>/dev/null || true
      kill -KILL "${PID}" 2>/dev/null || true
      sleep 0.5
    fi
  fi
  rm -f "${PID_FILE}"
fi

# Confirm the loopback endpoint no longer answers.
for _ in $(seq 1 25); do
  if ! curl -q -s --noproxy '*' --max-time 1 "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
    break
  fi
  sleep 0.2
done
if curl -q -s --noproxy '*' --max-time 1 "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
  echo "PROPOSER_STOP_FAIL endpoint 127.0.0.1:${PORT} still answering" >&2
  exit 1
fi

# Confirm the exclusive GPU lock is released before gates/bench run.
lockf -t 10 "${LOCK_PATH}" true
echo "PROPOSER_STOPPED port=${PORT} lock=free"
