#!/usr/bin/env bash
# LH-I003-S03: Thin mise shim -> `bun run bench/autoresearch/ar.ts proposer-start`
# (binds 127.0.0.1 loopback only under /tmp/llmh-pack.lock).
set -euo pipefail
export PATH="/opt/homebrew/bin:$HOME/.local/share/mise/shims:$HOME/.local/bin:$HOME/.cargo/bin:${PATH:-}"
export MISE_DISABLE_VERSION_CHECK=1 MISE_NOT_FOUND_AUTO_INSTALL=0
REPO_ROOT="${AR_REPO_ROOT:-$(git rev-parse --show-toplevel 2>/dev/null || pwd)}"
export AR_CWD="$PWD"
exec mise --cd "${REPO_ROOT}" run -q autoresearch:proposer-start -- "$@"
