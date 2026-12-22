# AGENTS — llm-homelab

Short guide for any agent (Claude, Codex, pi, OpenCode, Orca) working in this repository.
The details live in the documents linked here.

**Read first: [`docs/INTENT.md`](docs/INTENT.md)**, the owner's direction. Every routine and
task reads it before acting; when the work contradicts the intent, stop and ask.

## What it is

Our own inference engine in Rust + Metal/MSL for Qwen4-35B-A3B on a MacBook Pro M3 Max,
plus a local dashboard and the lab's knowledge base.

| Path | What it is |
|---|---|
| `engine/` | Rust workspace with 8 crates: `backend`, `loader`, `model` (CPU oracle), `gpu`, `cuda` (CUDA backend, built with the `cuda` feature), `harness_io`, `tokenizer`, `server`. Map in [`engine/ARCHITECTURE.md`](engine/ARCHITECTURE.md). Runs on macOS (Apple Silicon); on Linux it builds, the CPU tests (`loader`, `model`, `tokenizer`, `harness-io`) run and the Metal crates build empty. |
| `ui/` | Dashboard (Bun + Hono + Vite + React 19). Runs on any OS. |
| `docs/` | Vision, ADRs, ASRs, PRDs, specs, tasks, benchmarks, reviews. Index in [`docs/README.md`](docs/README.md). |
| `bench/`, `scripts/` | Benchmarks, A/B, quality gate and `serve.ts`. |
| `.claude/skills/` | `llmh-*` skills (below). |
| `intents/` | Work queue: INTENT, SPEC and DRAFT; only a SPEC the owner approved runs. Format in [`intents/README.md`](intents/README.md). |

`.gitignore` is an allowlist (`/*` then `!/engine/`, `!/docs/` ...). A new file at the
root only enters git with a `!/<name>` line in `.gitignore`.

## Read before touching

- Crates: [`engine/crates/gpu/AGENTS.md`](engine/crates/gpu/AGENTS.md) and [`engine/crates/server/AGENTS.md`](engine/crates/server/AGENTS.md).
- PR checklist: [`CONTRIBUTING.md`](CONTRIBUTING.md); PR body: [`.github/pull_request_template.md`](.github/pull_request_template.md); review: [`docs/review/RUBRIC.md`](docs/review/RUBRIC.md).
- Design and invariants: [`docs/ADRs/006-engine-layered-runtime.md`](docs/ADRs/006-engine-layered-runtime.md), [`docs/reference/numeric-conventions.md`](docs/reference/numeric-conventions.md), [`docs/reference/kernel-conventions.md`](docs/reference/kernel-conventions.md).
- Skills: `llmh-orchestrate` (coordinate workers), `llmh-pr-verify` (verify a slice), `llmh-kernel-parity` (touch a kernel), `llmh-bench` (measure).

## Commands

```bash
# engine (macOS), from the root
mise run verify                                  # fmt + check + lib tests + UI; stops at the first error (before committing: cd engine && cargo fmt --all)
mise run check                                   # release cargo check of the workspace, with tests
mise run test                                    # lib tests under the GPU lock (without the #[ignore] ones)
make test                                        # full workspace suite (serial, release)
make gate TEST=<target>                          # one GPU/pack gate
make gates-pack                                  # all pack gates
make ratchet                                     # metrics against docs/benchmarks/ratchet.json

# ui (any OS)
cd ui && bun install --frozen-lockfile && bun test server src && bunx tsc --noEmit
```

`justfile` and `Makefile` call the same runner (`docs/tasks/_runner/arq0c.py`).
Outside macOS: `cd engine && cargo test --release --workspace` (CPU tests, like the `engine-linux` job) and the UI commands; GPU gates only on the Mac.

## Rules

1. **The GPU is exclusive.** Every gate, bench or server that uses the GPU runs under
   `lockf -k /tmp/llmh-pack.lock`, in release, with `--test-threads=1`, on AC power, and
   with no other GPU process (including a `pi` worker using `:8011`).
2. **Without `--ignored` the pack test is skipped silently.** A gate only counts when it
   ran with `--ignored` and the pack (`LLMH_PACK`).
3. **Do not mask.** No `#[allow]`, `#[ignore]` or `--skip` to make it pass; fix the cause.
   `cargo check --release --workspace --tests` stays at 0 warnings.
4. **Parity is not negotiable.** Tiers T0/T1/T2 in `engine/crates/gpu/src/harness.rs`;
   do not loosen limits. The `model` crate is the oracle and is not edited by Metal slices.
5. **The ratchet belongs to the owner.** Do not edit `docs/benchmarks/ratchet.json` or
   `docs/tasks/TASK-003-artifacts/compare_V12.json`. New metrics go to
   `docs/tasks/TASK-003-artifacts/ratchet_pending/<SLICE>.json`.
6. **Do not version artifacts.** Benchmark JSON, `.npy` dumps, logs and weights stay out of
   git (`CONTRIBUTING.md` §2.6).
7. **Workers do not commit or push.** The coordinator integrates (skill
   `llmh-orchestrate`). Commit with your real git identity, not `Test`.
8. **Do not run `cargo clean`** (the release workspace build is expensive).
9. **No secrets or homelab infrastructure in git, CI logs or PR artifacts** (the owner's
   rule for every repo, private ones too): no keys, tokens or passwords in code or history;
   no IPs, hostnames or ports of real homelab machines in files or job logs
   (`localhost`/`127.0.0.1` with a port is fine). A leaked secret is revoked first; see `docs/INTENT.md`.
10. **English in the repo.** Code, docs, commits, PR titles and bodies, reviews and PR
    artifacts are English, whatever language the conversation with the owner uses.
11. **Evidence goes to PR artifacts** (`Intent`, `Verification`, `Bench A-B`, `Review`,
    `Fixes and decisions`), pinned to the SHA they describe; merge gates stay check runs.
    Rules in [SPEC-H80 §4](https://github.com/EduardoShibukawa/agent-harness/blob/main/docs/apps/hkit/specs/SPEC-H80-pr-intent-result-and-artifacts.md).

## Status

The engine plan is in [`docs/PLANO_ENGINE.md`](docs/PLANO_ENGINE.md); slice progress in
`docs/specs/` and `docs/tasks/`. [`HANDOFF.md`](HANDOFF.md) is an old snapshot
(2026-12-10 to 12-14): check the code before trusting paths or line numbers.
