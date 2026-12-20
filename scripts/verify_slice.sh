#!/usr/bin/env bash
set -euo pipefail
# Per-slice verification (CPU by default). GPU smoke only with RUN_GPU=1.
# Usage: scripts/verify_slice.sh
#        RUN_GPU=1 scripts/verify_slice.sh
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "== git status =="
git status --short

echo "== cargo check =="
(cd engine && cargo check -p gpu -p server)

echo "== gpu prefill tests =="
(cd engine && cargo test -p gpu prefill --lib)

echo "== spec tests =="
(cd engine && cargo test -p gpu spec:: --lib)

if [[ "${RUN_GPU:-0}" == "1" ]]; then
  echo "== gpu smoke (lockf) =="
  (cd engine && lockf -k /tmp/llmh-pack.lock cargo test -p gpu --release --lib gpu_paged_kv_matches_contiguous_kv -- --ignored --nocapture)
fi

echo "OK"
