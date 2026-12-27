#!/usr/bin/env bash
# Thin mise shim -> `bun run .github/scripts/machine_state.ts`.
set -euo pipefail
export PATH="/opt/homebrew/bin:$HOME/.local/share/mise/shims:$HOME/.local/bin:$HOME/.cargo/bin:${PATH:-}"
export MISE_DISABLE_VERSION_CHECK=1 MISE_NOT_FOUND_AUTO_INSTALL=0
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
export AR_CWD="$PWD"
exec mise --cd "${REPO_ROOT}" run -q ci:machine-state -- "$@"
