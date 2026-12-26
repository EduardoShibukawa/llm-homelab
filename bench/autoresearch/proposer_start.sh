#!/usr/bin/env bash
# LH-I003-S03: Start the local Qwen4 `serve` binary + loopback thinking-budget
# proxy for hkit autoresearch's openai_compatible proposer hook (E1 / AH-I011 Q2).
#
# Binds strictly to 127.0.0.1:<port> (proxy) -> 127.0.0.1:<port+1> (serve)
# under the exclusive GPU lock /tmp/llmh-pack.lock and leaves both running for
# hkit's /v1/models poll.
set -euo pipefail

PORT="${LLMH_PROPOSER_PORT:-18099}"
if ! [[ "${PORT}" =~ ^[0-9]+$ ]] || [ "${PORT}" -lt 1 ] || [ "${PORT}" -gt 65534 ]; then
  echo "PROPOSER_START_FAIL invalid port: ${PORT}" >&2
  exit 2
fi
UPSTREAM_PORT=$((PORT + 1))
THINKING_BUDGET="${LLMH_PROPOSER_THINKING_BUDGET:-0}"
if ! [[ "${THINKING_BUDGET}" =~ ^[0-9]+$ ]]; then
  echo "PROPOSER_START_FAIL invalid thinking budget: ${THINKING_BUDGET}" >&2
  exit 2
fi
TEMPERATURE="${LLMH_PROPOSER_TEMPERATURE:-0.7}"
if ! [[ "${TEMPERATURE}" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
  echo "PROPOSER_START_FAIL invalid temperature: ${TEMPERATURE}" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ -n "${AR_PROPOSER_BIN:-}" ]; then
  SERVE_BIN="${AR_PROPOSER_BIN}"
elif [ -n "${CARGO_TARGET_DIR:-}" ]; then
  SERVE_BIN="${CARGO_TARGET_DIR%/}/tree/release/serve"
else
  REPO_ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
  SERVE_BIN="${REPO_ROOT}/engine/target/release/serve"
fi

PACK_DIR="${LLMH_PACK:-$HOME/.cache/llm-homelab/pack-aligned}"
LOCK_PATH="/tmp/llmh-pack.lock"
OUT_DIR="${AR_OUT_DIR:-/tmp}"
PID_FILE="${OUT_DIR}/proposer.pid"
PROXY_PID_FILE="${OUT_DIR}/proposer_proxy.pid"
LOG_FILE="${OUT_DIR}/proposer.log"
PROXY_LOG_FILE="${OUT_DIR}/proposer_proxy.log"

mkdir -p "${OUT_DIR}"

if [ ! -x "${SERVE_BIN}" ]; then
  echo "PROPOSER_START_FAIL serve binary not executable: ${SERVE_BIN}" >&2
  exit 1
fi
if [ ! -d "${PACK_DIR}" ]; then
  echo "PROPOSER_START_FAIL missing model pack directory" >&2
  exit 1
fi
if [ ! -f "${SCRIPT_DIR}/proposer_proxy.py" ]; then
  echo "PROPOSER_START_FAIL missing proposer_proxy.py" >&2
  exit 1
fi

export PATH="$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:${PATH:-}"

nohup lockf -k "${LOCK_PATH}" env \
  LLMH_BACKEND=metal \
  LLMH_BATCH_DECODE=0 \
  LLMH_BATCH_CAP=32768 \
  LLMH_QSA_INDEXER=1 \
  LLMH_KV_CAP=32768 \
  LLMH_PACK="${PACK_DIR}" \
  LLMH_BIND="127.0.0.1:${UPSTREAM_PORT}" \
  "${SERVE_BIN}" >"${LOG_FILE}" 2>&1 </dev/null &
PID=$!
echo "${PID}" >"${PID_FILE}"

nohup python3 "${SCRIPT_DIR}/proposer_proxy.py" \
  "${PORT}" "${UPSTREAM_PORT}" "${THINKING_BUDGET}" "${TEMPERATURE}" \
  >"${PROXY_LOG_FILE}" 2>&1 </dev/null &
PROXY_PID=$!
echo "${PROXY_PID}" >"${PROXY_PID_FILE}"

sleep 1
if ! kill -0 "${PID}" 2>/dev/null; then
  kill -TERM "${PROXY_PID}" 2>/dev/null || true
  rm -f "${PID_FILE}" "${PROXY_PID_FILE}"
  echo "PROPOSER_START_FAIL serve exited immediately" >&2
  tail -n 20 "${LOG_FILE}" >&2 || true
  exit 1
fi
if ! kill -0 "${PROXY_PID}" 2>/dev/null; then
  pkill -TERM -P "${PID}" 2>/dev/null || true
  kill -TERM "${PID}" 2>/dev/null || true
  rm -f "${PID_FILE}" "${PROXY_PID_FILE}"
  echo "PROPOSER_START_FAIL proxy exited immediately" >&2
  tail -n 20 "${PROXY_LOG_FILE}" >&2 || true
  exit 1
fi

echo "PROPOSER_STARTED pid=${PID} proxy_pid=${PROXY_PID} bind=127.0.0.1:${PORT} upstream=127.0.0.1:${UPSTREAM_PORT} thinking_budget=${THINKING_BUDGET} temperature=${TEMPERATURE}"
