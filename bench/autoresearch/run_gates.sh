#!/usr/bin/env bash
# LH-I003-S02: Run one PACK_GATES parity gate inside an hkit autoresearch worktree.
#
# Sets LLMH_GATE_PARITY_ONLY=1 so only absolute throughput floors in v11b_fused
# and v15_spec are skipped; every parity, determinism, chi-square, thinking
# budget, and acceptance check remains hard-blocking.
#
# Restores tracked artifact JSONs written by pack gates (never compare_V12.json)
# before exit so hkit's post-gate scope check sees only target_file modified.
set -euo pipefail

GATE="${1:?usage: run_gates.sh <gate_name>}"
case "$GATE" in
  idxb_sparse|idxc_plan|v9_e2e|v11b_fused|v13b_mtp|v14_verify|v15_spec|idxg_long_mtp) ;;
  *)
    echo "GATE_FAIL invalid gate name: $GATE"
    exit 2
    ;;
esac

ARM="$(basename "$PWD")"
if [ -n "${CARGO_TARGET_DIR:-}" ]; then
  export CARGO_TARGET_DIR="${CARGO_TARGET_DIR%/}/${ARM}"
fi
export LLMH_GATE_PARITY_ONLY=1
export PATH="$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:${PATH:-}"

restore_artifacts() {
  # Explicitly list gate-generated artifacts; never touch frozen compare_V12.json.
  git checkout -- \
    docs/tasks/TASK-003-artifacts/compare_V9.json \
    docs/tasks/TASK-003-artifacts/compare_V11b.json \
    docs/tasks/TASK-003-artifacts/bench_V11b.json \
    docs/tasks/TASK-003-artifacts/compare_V13b.json \
    docs/tasks/TASK-003-artifacts/bench_V13b.json \
    docs/tasks/TASK-003-artifacts/compare_V14.json \
    docs/tasks/TASK-003-artifacts/bench_V14.json \
    docs/tasks/TASK-003-artifacts/compare_V15.json \
    docs/tasks/TASK-003-artifacts/bench_V15.json \
    docs/tasks/TASK-003-artifacts/ratchet_pending/V11b.json \
    docs/tasks/TASK-003-artifacts/ratchet_pending/V13b.json \
    docs/tasks/TASK-003-artifacts/ratchet_pending/V14.json \
    docs/tasks/TASK-003-artifacts/ratchet_pending/V15.json \
    2>/dev/null || true
}
trap restore_artifacts EXIT

LOG="$(mktemp "${TMPDIR:-/tmp}/llmh-ar-gate-${GATE}.XXXXXX")"
cleanup_all() {
  restore_artifacts
  rm -f "$LOG"
}
trap cleanup_all EXIT

set +e
make gate TEST="$GATE" >"$LOG" 2>&1
RC=$?
set -e

if [ "$RC" -ne 0 ]; then
  REASON="$(tail -n 40 "$LOG" | tr '\r\n' '  ' | cut -c1-110)"
  echo "GATE_FAIL ${GATE} rc=${RC}: ${REASON}"
  exit "$RC"
fi

echo "GATE_PASS ${GATE}"
