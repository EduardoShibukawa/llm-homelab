# ARQ0c named commands.
#
# GPU recipes fail closed outside AC power, hold /tmp/llmh-pack.lock via
# lockf, use release builds, and run pack tests serially.  The Makefile at the
# repository root exposes the same recipes when `just` is not installed.

runner := "docs/tasks/_runner/arq0c.py"
nonce_seed := env_var_or_default("NONCE_SEED", "arq0c")

# Show the available named commands.
default:
    @python3 {{ runner }} --help

# Run the complete engine workspace test suite.
test:
    @python3 {{ runner }} test

# Run one GPU gate by Rust integration-test target.
gate test:
    @python3 {{ runner }} gate --test "{{ test }}"

# Run every GPU/pack gate listed by ARQ-COMMON/TIDX-COMMON.
gates-pack:
    @python3 {{ runner }} gates-pack

# Start a release server, measure the requested contexts, then always stop it.
# Override BENCH_RUNS/BENCH_WARMUP for reduced demonstrations and NONCE_SEED
# for deterministic request nonces.
bench-server port *ctx:
    @python3 {{ runner }} bench-server --port "{{ port }}" --ctx {{ ctx }} --nonce-seed "{{ nonce_seed }}"

# Alternate fresh release servers for base and new refs. Override AB_RUNS for
# the number of measured samples per arm and NONCE_SEED to change paired prompts.
ab ref-base ref-new *ctx:
    @python3 {{ runner }} ab --base "{{ ref-base }}" --new "{{ ref-new }}" --ctx {{ ctx }} --nonce-seed "{{ nonce_seed }}"

# Run the blocking V14 criterion-(d) A/B helper.
ab-v14d ref-base:
    @python3 {{ runner }} ab-v14d --base "{{ ref-base }}"

# Check tracked performance/correctness metrics against their best values.
ratchet:
    @python3 {{ runner }} ratchet

# Materialize a judge copy from a git ref, with current bench/ratchet/tooling.
judge-copy tag:
    @python3 {{ runner }} judge-copy --tag "{{ tag }}"
