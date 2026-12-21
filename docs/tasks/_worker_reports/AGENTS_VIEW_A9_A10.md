# AgentsView — SPEC-A9 (Recall) & SPEC-A10 (Insights) Report

**Date:** 2026-12-21  
**Daemon:** `agentsview v0.52.0` (`http://127.0.0.1:8080`, restarted cleanly)

## 1. SPEC-A9 — Recall Extraction & Review

### Configuration & Doctor
- Backed up `~/.agentsview/config.toml` → `~/.agentsview/config.toml.bak`.
- Tested local `llmh` endpoint (`http://127.0.0.1:8011/v1`, model `qwen4_moe`):
  - `agentsview recall extract doctor` **failed** with:
    `jsontext: invalid character '`' at start of value` (`does the server enforce json_schema?`).
  - **Root cause:** `engine/crates/server/src/` has no `response_format` / `json_schema` enforcement (`grep -rn "response_format\|json_schema" engine/crates/server/src/` → none).
  - **Follow-up:** Add optional `response_format: { type: "json_object" | "json_schema" }` handling in `serve` so `agentsview recall extract` can run fully locally at `$0` API.
- Restored `server = "nvidia"`, `model = "nvidia/nemotron-3.5-lightning-30b-a3b"` in `~/.agentsview/config.toml` (with `[recall.extract.servers.llmh]` retained for once `json_schema` lands):
  - `agentsview recall extract doctor` → **`probe: ok (1 entries, 293 prompt + 1193 completion tokens)`**.
- Note on CLI behavior: `agentsview recall extract status` fails with `archive data needs resync` on the read-only path while the daemon is active; `recall stats`, `recall list`, `session list`, and `insight list` work through the running daemon.
- Tested single-session extraction on `pi:01a2995f-19f4-75ec-b93c-6cacb512e4de` (after `daemon stop`, restarted after): skipped by AgentsView's safety guard (`8 recorded secret findings`).

### Current Accepted Entries & Manual Sample Review (20/34)
- `agentsview recall stats --json`: **34 accepted entries** (`fact: 17`, `procedure: 7`, `decision: 7`, `preference: 2`, `warning: 1`), all from project `ws`, agent `pi`, session `pi:01a255ec-d38f-76d5-8eaf-88f7c6029b0a`.
- Manual review of entries 1–20:
  - Concise, grounded, and provenance-clean (`provenance_ok: 34`, `with_evidence: 34`).
  - **Duplicate/narrow-scope friction:** 14/20 (**70%**) distinct & useful (below the `>= 80%` target), because entries #7/#10, #8/#17, and #16/#20 duplicate facts from a single `webhook_server.py` smoke test.

### Recipe (Re-run)
```bash
# Verify configuration
agentsview recall extract doctor

# Preview chunks without calling the model
agentsview recall extract preview --session <id>

# Run controlled batch (requires daemon stopped while extracting)
agentsview daemon stop
agentsview recall extract run --limit 3 --json
agentsview daemon start

# Inspect accepted stats
agentsview recall stats --json
```

## 2. SPEC-A10 — Active Projects & Insights

### Active Projects (Real Data)
Queried via `agentsview session list --since <window> --limit 200 --json`:

| Window | Total sessions | Sampled | Grades | Top projects |
|---|---:|---:|---|---|
| **7d** | 77 | 77 | A:41, B:17, C:9, D:8, F:2 | `agent_harness` (40), `llm_homelab` (35), `shibuka` (1), `tucupi` (1) |
| **30d** | 398 | 200 | A:105, B:41, C:28, D:19, F:7 | `agent_harness` (106), `llm_homelab` (82), `tucupi` (10), `shibuka` (1), `MTPLX` (1) |

### Key Findings
1. **Project name mismatch:** Old empty insight #4 used `--project llm-homelab` (hyphen), which matched 0 sessions; the actual AgentsView project key is **`llm_homelab`** (underscore).
2. **Insight generation limit:** `agentsview insight generate --type daily_activity --project llm_homelab --date-from 2026-12-14 --date-to 2026-12-21` defaults to `--agent claude`, which returned `429 usage_limit_reached` (`You've hit your weekly limit · resets 2am (America/Sao_Paulo)`). No empty insight was published.

### Recipe (Active Projects Only)
```bash
# Always use the exact AgentsView project key (underscore: llm_homelab, agent_harness)
agentsview insight generate \
  --type daily_activity \
  --project llm_homelab \
  --date-from $(date -v-7d +%F) \
  --date-to $(date +%F) \
  --json
```
