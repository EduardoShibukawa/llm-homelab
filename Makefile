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

PREFIX ?= $(HOME)/.local
BINDIR ?= $(PREFIX)/bin
CONFIG_DIR ?= $(HOME)/.config/llm-homelab

.PHONY: build-serve install uninstall

build-serve:
	cd engine && cargo build --release -p server

install: build-serve
	@mkdir -p "$(BINDIR)" "$(CONFIG_DIR)"
	@install -m 0755 engine/target/release/serve "$(BINDIR)/llm-homelab-serve"
	@ln -sf "$(BINDIR)/llm-homelab-serve" "$(BINDIR)/llmh"
	@test -f "$(CONFIG_DIR)/config.env" || printf '# llm-homelab config\n# PORT=8080\n# HOST=127.0.0.1\n' > "$(CONFIG_DIR)/config.env"
	@echo "installed: $(BINDIR)/llm-homelab-serve (alias: llmh)"
	@echo "config:    $(CONFIG_DIR)/config.env"

uninstall:
	@rm -f "$(BINDIR)/llm-homelab-serve" "$(BINDIR)/llmh"
	@echo "removed binaries (config kept at $(CONFIG_DIR))"

# Tuned Qwen4-35B-A3B HF server presets (PLE ON, MTP3 + adaptive, SamLookup, PrefixCache).
MODEL ?= $(HOME)/.cache/llm-homelab/qwen4-hf-q4pack
HOST ?= 127.0.0.1
PORT ?= 8000
LLMH_MTP_DEPTH ?= 3
LLMH_MTP_ADAPTIVE ?= 1
LLMH_LOOKUP_DRAFT ?= 1
LLMH_PREFIX_CACHE ?= exact
LLMH_PREFIX_CACHE_SLOTS ?= 16
LLMH_PREFIX_CACHE_MAX_MB ?= 6144
LLMH_MAX_QUEUE ?= 32
LLMH_BATCH_DECODE ?= 1
LLMH_BATCH_CAP ?= 65536
LLMH_MAX_BATCH_SLOTS ?= 4
LLMH_BATCH_PREFILL_CHUNK ?= 256
LLMH_PREFILL_ADAPTIVE_CHUNK ?= 1
LLMH_KV_ONDEMAND ?= 1
LLMH_TRUNK_KV_FOLLOWS_BATCH ?= 1
LLMH_PREFIX_PAGES ?= 1
LLMH_QSA_INDEXER ?= 1
LLMH_PREFILL_PATH ?= batched
LLMH_VERIFY_GDN_FUSE ?= 1
PACK_LOCK ?= /tmp/llmh-pack.lock

SERVE_ENV = \
	LLMH_BACKEND=metal \
	LLMH_BIND=$(HOST):$(PORT) \
	LLMH_QSA_INDEXER=$(LLMH_QSA_INDEXER) \
	LLMH_MTP_DEPTH=$(LLMH_MTP_DEPTH) \
	LLMH_MTP_ADAPTIVE=$(LLMH_MTP_ADAPTIVE) \
	LLMH_LOOKUP_DRAFT=$(LLMH_LOOKUP_DRAFT) \
	LLMH_PREFIX_CACHE=$(LLMH_PREFIX_CACHE) \
	LLMH_PREFIX_CACHE_SLOTS=$(LLMH_PREFIX_CACHE_SLOTS) \
	LLMH_PREFIX_CACHE_MAX_MB=$(LLMH_PREFIX_CACHE_MAX_MB) \
	LLMH_MAX_QUEUE=$(LLMH_MAX_QUEUE) \
	LLMH_BATCH_DECODE=$(LLMH_BATCH_DECODE) \
	LLMH_BATCH_CAP=$(LLMH_BATCH_CAP) \
	LLMH_MAX_BATCH_SLOTS=$(LLMH_MAX_BATCH_SLOTS) \
	LLMH_BATCH_PREFILL_CHUNK=$(LLMH_BATCH_PREFILL_CHUNK) \
	LLMH_PREFILL_ADAPTIVE_CHUNK=$(LLMH_PREFILL_ADAPTIVE_CHUNK) \
	LLMH_KV_ONDEMAND=$(LLMH_KV_ONDEMAND) \
	LLMH_TRUNK_KV_FOLLOWS_BATCH=$(LLMH_TRUNK_KV_FOLLOWS_BATCH) \
	LLMH_PREFIX_PAGES=$(LLMH_PREFIX_PAGES) \
	LLMH_PREFILL_PATH=$(LLMH_PREFILL_PATH) \
	LLMH_VERIFY_GDN_FUSE=$(LLMH_VERIFY_GDN_FUSE)

.PHONY: serve serve-fast serve-batch serve-mtplx serve-bg serve-stop serve-status serve-restart serve-logs

serve:
	@test -x engine/target/release/serve || $(MAKE) build-serve
	@cd engine && $(SERVE_ENV) lockf -k "$(PACK_LOCK)" ./target/release/serve --model "$(MODEL)"

serve-fast:
	@test -x engine/target/release/serve || $(MAKE) build-serve
	@cd engine && $(SERVE_ENV) LLMH_NO_WARMUP=1 lockf -k "$(PACK_LOCK)" ./target/release/serve --model "$(MODEL)"

serve-batch:
	@$(MAKE) serve-fast LLMH_BATCH_DECODE=1

serve-mtplx:
	@$(MAKE) serve MODEL="$(HOME)/.cache/llm-homelab/pack-aligned"

SERVE_LOG ?= /tmp/llmh_serve.log
SERVE_PID ?= /tmp/llmh_serve.pid

serve-bg:
	@HOST="$(HOST)" PORT="$(PORT)" MODEL="$(MODEL)" PACK_LOCK="$(PACK_LOCK)" SERVE_LOG="$(SERVE_LOG)" SERVE_PID="$(SERVE_PID)" $(SERVE_ENV) mise x -- bun run scripts/serve.ts start

serve-stop:
	@SERVE_LOG="$(SERVE_LOG)" SERVE_PID="$(SERVE_PID)" mise x -- bun run scripts/serve.ts stop

serve-status:
	@HOST="$(HOST)" PORT="$(PORT)" SERVE_LOG="$(SERVE_LOG)" mise x -- bun run scripts/serve.ts status

serve-restart:
	@HOST="$(HOST)" PORT="$(PORT)" MODEL="$(MODEL)" PACK_LOCK="$(PACK_LOCK)" SERVE_LOG="$(SERVE_LOG)" SERVE_PID="$(SERVE_PID)" $(SERVE_ENV) mise x -- bun run scripts/serve.ts restart

serve-logs:
	@SERVE_LOG="$(SERVE_LOG)" mise x -- bun run scripts/serve.ts logs
