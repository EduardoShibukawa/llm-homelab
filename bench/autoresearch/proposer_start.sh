#!/usr/bin/env bash
# LH-I003-S03: Start the local Qwen4 `serve` binary on loopback for
# hkit autoresearch's openai_compatible proposer hook (E1 / AH-I011 Q2).
#
# Binds strictly to 127.0.0.1:<port> under the exclusive GPU lock
# /tmp/llmh-pack.lock and leaves the server running for hkit's /v1/models poll.
set -euo pipefail

PORT="${LLMH_PROPOSER_PORT:-18099}"
if ! [[ "${PORT}" =~ ^[0-9]+$ ]] || [ "${PORT}" -lt 1 ] || [ "${PORT}" -gt 65535 ]; then
  echo "PROPOSER_START_FAIL invalid port: ${PORT}" >&2
  exit 2
fi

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
LOG_FILE="${OUT_DIR}/proposer.log"

mkdir -p "${OUT_DIR}"

if [ ! -x "${SERVE_BIN}" ]; then
  echo "PROPOSER_START_FAIL serve binary not executable: ${SERVE_BIN}" >&2
  exit 1
fi
if [ ! -d "${PACK_DIR}" ]; then
  echo "PROPOSER_START_FAIL missing model pack directory" >&2
  exit 1
fi

export PATH="$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:${PATH:-}"

nohup lockf -k "${LOCK_PATH}" env \
  LLMH_BACKEND=metal \
  LLMH_QSA_INDEXER=1 \
  LLMH_KV_CAP=32768 \
  LLMH_PACK="${PACK_DIR}" \
  LLMH_BIND="127.0.0.1:${PORT}" \
  "${SERVE_BIN}" >"${LOG_FILE}" 2>&1 </dev/null &
PID=$!
echo "${PID}" >"${PID_FILE}"

sleep 1
if ! kill -0 "${PID}" 2>/dev/null; then
  rm -f "${PID_FILE}"
  echo "PROPOSER_START_FAIL serve exited immediately" >&2
  tail -n 20 "${LOG_FILE}" >&2 || true
  exit 1
fi

echo "PROPOSER_STARTED pid=${PID} bind=127.0.0.1:${PORT}"
