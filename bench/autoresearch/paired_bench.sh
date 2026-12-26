#!/usr/bin/env bash
# LH-I003-S02: Single-arm decode bench command for hkit autoresearch's two-tree
# ABBA protocol (best vs candidate).
#
# Builds/reuses the release `serve` binary for the current worktree (isolated
# under ${CARGO_TARGET_DIR}/${ARM} when CARGO_TARGET_DIR is set), starts `serve`
# on an ephemeral loopback port under the exclusive GPU lock, runs one paired
# decode sample via `bench/decode_bench/run_decode.py` (which samples GPU active
# clock through `bench/tools/gpufreq.py`), enforces LLMH_MIN_GPU_MHZ, cleans up
# the server process, and emits a single JSON object on the last stdout line.
set -euo pipefail

ARM="$(basename "$PWD")"
if [ -n "${CARGO_TARGET_DIR:-}" ]; then
  export CARGO_TARGET_DIR="${CARGO_TARGET_DIR%/}/${ARM}"
  SERVE_BIN="${CARGO_TARGET_DIR}/release/serve"
else
  SERVE_BIN="${PWD}/engine/target/release/serve"
fi

export PATH="$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:${PATH:-}"

CTX="${LLMH_AR_CTX:-1k}"
NONCE_SEED="${LLMH_AB_NONCE_SEED:-autoresearch}"
MIN_GPU_MHZ="${LLMH_MIN_GPU_MHZ:-800}"
PACK_DIR="${LLMH_PACK:-$HOME/.cache/llm-homelab/pack-aligned}"
LOCK_PATH="/tmp/llmh-pack.lock"

if [ ! -d "$PACK_DIR" ]; then
  echo "BENCH_FAIL missing model pack directory"
  exit 1
fi
if [ ! -f "bench/tools/gpufreq.py" ]; then
  echo "BENCH_FAIL missing bench/tools/gpufreq.py"
  exit 1
fi

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/llmh-ar-bench-${ARM}.XXXXXX")"
BUILD_LOG="${TMP_DIR}/build.log"
SRV_LOG="${TMP_DIR}/serve.log"
OUT_JSON="${TMP_DIR}/decode.json"
SRV_PID=""

stop_server() {
  if [ -n "${SRV_PID}" ] && kill -0 "${SRV_PID}" 2>/dev/null; then
    pkill -TERM -P "${SRV_PID}" 2>/dev/null || true
    kill -TERM "${SRV_PID}" 2>/dev/null || true
    for _ in $(seq 1 30); do
      if ! kill -0 "${SRV_PID}" 2>/dev/null; then
        break
      fi
      sleep 0.2
    done
    if kill -0 "${SRV_PID}" 2>/dev/null; then
      pkill -KILL -P "${SRV_PID}" 2>/dev/null || true
      kill -KILL "${SRV_PID}" 2>/dev/null || true
    fi
    wait "${SRV_PID}" 2>/dev/null || true
  fi
  SRV_PID=""
}

cleanup() {
  stop_server
  rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

if ! cargo build --manifest-path engine/Cargo.toml --release -p server --bin serve >"${BUILD_LOG}" 2>&1; then
  REASON="$(tail -n 10 "${BUILD_LOG}" | tr '\r\n' '  ' | cut -c1-100)"
  echo "BENCH_FAIL build: ${REASON}"
  exit 1
fi

if [ ! -x "${SERVE_BIN}" ]; then
  echo "BENCH_FAIL serve binary not found after build"
  exit 1
fi

pick_port() {
  python3 - <<'PY'
import socket
with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
    s.bind(("127.0.0.1", 0))
    print(s.getsockname()[1])
PY
}

run_once() {
  local port
  port="$(pick_port)"
  stop_server
  rm -f "${OUT_JSON}"

  lockf -k "${LOCK_PATH}" env \
    LLMH_BACKEND=metal \
    LLMH_QSA_INDEXER=1 \
    LLMH_KV_CAP=32768 \
    LLMH_PACK="${PACK_DIR}" \
    LLMH_BIND="127.0.0.1:${port}" \
    "${SERVE_BIN}" >"${SRV_LOG}" 2>&1 &
  SRV_PID=$!

  local healthy=0
  for _ in $(seq 1 900); do
    if ! kill -0 "${SRV_PID}" 2>/dev/null; then
      local reason
      reason="$(tail -n 10 "${SRV_LOG}" | tr '\r\n' '  ' | cut -c1-100)"
      echo "BENCH_FAIL serve exited early: ${reason}"
      return 1
    fi
    if python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${port}/health', timeout=1).read()" >/dev/null 2>&1; then
      healthy=1
      break
    fi
    sleep 0.2
  done
  if [ "${healthy}" -ne 1 ]; then
    echo "BENCH_FAIL serve health timeout"
    return 1
  fi

  if ! python3 bench/decode_bench/run_decode.py \
      --port "${port}" \
      --ctx "${CTX}" \
      --runs 1 \
      --warmup 0 \
      --nonce-seed "${NONCE_SEED}" \
      --out "${OUT_JSON}" >"${TMP_DIR}/client.log" 2>&1; then
    local reason
    reason="$(tail -n 10 "${TMP_DIR}/client.log" | tr '\r\n' '  ' | cut -c1-100)"
    echo "BENCH_FAIL run_decode: ${reason}"
    return 1
  fi

  stop_server
}

# Run once; if gpufreq.py reports active clock below LLMH_MIN_GPU_MHZ, cool 10s and retry once.
run_once
CHECK="$(python3 - "${OUT_JSON}" "${CTX}" "${MIN_GPU_MHZ}" "${ARM}" <<'PY'
import json, sys
doc = json.load(open(sys.argv[1]))
ctx = sys.argv[2]
min_mhz = float(sys.argv[3])
arm = sys.argv[4]
entry = doc["ctx"][ctx]
if not entry.get("all_ok"):
    print("FAIL:decode_not_ok")
    sys.exit(0)
if doc.get("power") != "AC Power" or doc.get("valid") is not True:
    print("FAIL:not_ac_power")
    sys.exit(0)
mhz = doc.get("gpu_mhz_active_mean")
if mhz is not None and float(mhz) < min_mhz:
    print(f"RETRY:{mhz:.1f}")
    sys.exit(0)
out = {
    "decode_tok_s": entry["median_decode_tok_s"],
    "ttft_s": entry["median_ttft_s"],
    "gpu_mhz": round(float(mhz), 1) if mhz is not None else None,
    "ctx": ctx,
    "arm": arm,
}
print("OK:" + json.dumps(out, separators=(",", ":")))
PY
)"

if [[ "${CHECK}" == RETRY:* ]]; then
  sleep 10
  run_once
  CHECK="$(python3 - "${OUT_JSON}" "${CTX}" "${MIN_GPU_MHZ}" "${ARM}" <<'PY'
import json, sys
doc = json.load(open(sys.argv[1]))
ctx = sys.argv[2]
arm = sys.argv[4]
entry = doc["ctx"][ctx]
if not entry.get("all_ok"):
    print("FAIL:decode_not_ok")
    sys.exit(0)
if doc.get("power") != "AC Power" or doc.get("valid") is not True:
    print("FAIL:not_ac_power")
    sys.exit(0)
mhz = doc.get("gpu_mhz_active_mean")
out = {
    "decode_tok_s": entry["median_decode_tok_s"],
    "ttft_s": entry["median_ttft_s"],
    "gpu_mhz": round(float(mhz), 1) if mhz is not None else None,
    "ctx": ctx,
    "arm": arm,
}
print("OK:" + json.dumps(out, separators=(",", ":")))
PY
)"
fi

if [[ "${CHECK}" != OK:* ]]; then
  echo "BENCH_FAIL ${CHECK}"
  exit 1
fi

echo "${CHECK#OK:}"
