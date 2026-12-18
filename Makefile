# ARQ0c fallback for hosts without `just`.
#
# The justfile and this Makefile call the same runner, so their observable
# results are identical.  GPU recipes fail closed outside AC power, use
# `lockf -k /tmp/llmh-pack.lock`, release builds, and serial pack tests.

PYTHON ?= python3
RUNNER ?= docs/tasks/_runner/arq0c.py
NONCE_SEED ?= arq0c

.PHONY: default test gate gates-pack bench-server ab ab-v14d ratchet judge-copy

default:
	@$(PYTHON) $(RUNNER) --help

test:
	@$(PYTHON) $(RUNNER) test

gate:
	@test -n "$(TEST)" || { echo "usage: make gate TEST=<rust-test-target>" >&2; exit 2; }
	@$(PYTHON) $(RUNNER) gate --test "$(TEST)"

gates-pack:
	@$(PYTHON) $(RUNNER) gates-pack

bench-server:
	@test -n "$(PORT)" || { echo "usage: make bench-server PORT=<port> CTX='1k 8k'" >&2; exit 2; }
	@test -n "$(CTX)" || { echo "usage: make bench-server PORT=<port> CTX='1k 8k'" >&2; exit 2; }
	@$(PYTHON) $(RUNNER) bench-server --port "$(PORT)" --ctx $(CTX) --nonce-seed "$(NONCE_SEED)"

ab:
	@test -n "$(REF_BASE)" || { echo "usage: make ab REF_BASE=<ref> REF_NEW=<ref> CTX='1k 8k'" >&2; exit 2; }
	@test -n "$(REF_NEW)" || { echo "usage: make ab REF_BASE=<ref> REF_NEW=<ref> CTX='1k 8k'" >&2; exit 2; }
	@test -n "$(CTX)" || { echo "usage: make ab REF_BASE=<ref> REF_NEW=<ref> CTX='1k 8k'" >&2; exit 2; }
	@$(PYTHON) $(RUNNER) ab --base "$(REF_BASE)" --new "$(REF_NEW)" --ctx $(CTX) --nonce-seed "$(NONCE_SEED)"

ab-v14d:
	@test -n "$(REF_BASE)" || { echo "usage: make ab-v14d REF_BASE=<ref>" >&2; exit 2; }
	@$(PYTHON) $(RUNNER) ab-v14d --base "$(REF_BASE)"

ratchet:
	@$(PYTHON) $(RUNNER) ratchet

judge-copy:
	@test -n "$(TAG)" || { echo "usage: make judge-copy TAG=<tag-or-commit>" >&2; exit 2; }
	@$(PYTHON) $(RUNNER) judge-copy --tag "$(TAG)"
