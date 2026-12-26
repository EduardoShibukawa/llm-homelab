#!/usr/bin/env python3
"""Alternated A/B runs of ``bench_coding_agent.py`` for one scenario.

Used by the ``llmh-bench`` workflow on the self-hosted Mac runner, and runnable
by hand on the Mac. Every run starts its own ``serve`` (through
``bench_coding_agent.py``, under ``lockf -k /tmp/llmh-pack.lock``) and stops
only that process group, so nothing the owner started is touched.

Order alternates per repetition (A,B then B,A ...) so slow drift (clock,
thermals, swap) does not favour one side. The summary keeps the median of each
side per metric and the B-vs-A delta.

Example:
  python3 scripts/bench_ab.py --scenario batch8x8k --label kv-ondemand --reps 3 \\
      --env-b "LLMH_KV_ONDEMAND=1" --out-dir /tmp/llmh-bench

Outputs (in --out-dir): one bench JSON and one serve log per run, with $HOME
replaced by "~", plus ``summary.json`` and ``summary.md``. The summary is also
printed as one ``LLMH_BENCH_SUMMARY {json}`` line so it can be read from the
job log.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH = REPO_ROOT / "scripts" / "bench_coding_agent.py"

# Production preset: the same defaults as scripts/serve.ts, plus the M2b batch
# settings from the 2026-12-22 handoff (interleaved prefill, chunk 256).
BASE_ENV = {
    "LLMH_BACKEND": "metal",
    "LLMH_QSA_INDEXER": "1",
    "LLMH_MTP_DEPTH": "3",
    "LLMH_MTP_ADAPTIVE": "1",
    "LLMH_LOOKUP_DRAFT": "1",
    "LLMH_PREFIX_CACHE": "exact",
    "LLMH_PREFIX_CACHE_SLOTS": "16",
    "LLMH_PREFIX_CACHE_MAX_MB": "6144",
    "LLMH_MAX_QUEUE": "32",
    "LLMH_BATCH_DECODE": "1",
    "LLMH_BATCH_CAP": "65536",
    "LLMH_MAX_BATCH_SLOTS": "4",
    "LLMH_PREFILL_PATH": "batched",
    "LLMH_VERIFY_GDN_FUSE": "1",
    "LLMH_BATCH_PREFILL_CHUNK": "256",
    "LLMH_PREFILL_ADAPTIVE_CHUNK": "1",
    "LLMH_KV_ONDEMAND": "1",
    "LLMH_TRUNK_KV_FOLLOWS_BATCH": "1",
    "LLMH_PREFIX_PAGES": "1",
}

# name -> (bench_coding_agent args, scenario env on top of BASE_ENV)
SCENARIOS: dict[str, tuple[list[str], dict[str, str]]] = {
    "session8k": (
        ["--mode", "session", "--mixed", "--base-tokens", "8192"],
        {"LLMH_BATCH_CAP": "16384"},
    ),
    "session32k": (
        ["--mode", "session", "--mixed", "--base-tokens", "32768"],
        {"LLMH_BATCH_CAP": "65536"},
    ),
    "quality": (["--mode", "quality"], {"LLMH_BATCH_CAP": "16384"}),
    "batch4x8k": (
        ["--mode", "batch", "--concurrency", "4", "--base-tokens", "8192",
         "--batch-max-tokens", "32"],
        {"LLMH_BATCH_CAP": "16384", "LLMH_MAX_BATCH_SLOTS": "4"},
    ),
    "batch8x8k": (
        ["--mode", "batch", "--concurrency", "8", "--base-tokens", "8192",
         "--batch-max-tokens", "32"],
        {"LLMH_BATCH_CAP": "16384", "LLMH_MAX_BATCH_SLOTS": "8"},
    ),
    "batch8x2k": (
        ["--mode", "batch", "--concurrency", "8", "--base-tokens", "1536",
         "--batch-max-tokens", "32"],
        {"LLMH_BATCH_CAP": "4096", "LLMH_MAX_BATCH_SLOTS": "8"},
    ),
    "long44k": (
        ["--mode", "batch", "--concurrency", "1", "--base-tokens", "44000",
         "--batch-max-tokens", "64"],
        {"LLMH_BATCH_CAP": "65536", "LLMH_MAX_BATCH_SLOTS": "2"},
    ),
    # pi-real (S01 report): sessions that grow from 8K to about 64K, 800 tokens a turn.
    **{
        f"pi-real{n}": (
            ["--mode", "sessions", "--sessions", str(n), "--mixed", "--base-tokens", "8192",
             "--turns", "69", "--delta-tokens", "800"],
            {"LLMH_BATCH_CAP": "65536", "LLMH_MAX_BATCH_SLOTS": str(n)},
        )
        for n in (3, 8)
    },
    "long44kx2": (
        ["--mode", "batch", "--concurrency", "2", "--base-tokens", "44000",
         "--batch-max-tokens", "64"],
        {"LLMH_BATCH_CAP": "65536", "LLMH_MAX_BATCH_SLOTS": "2"},
    ),
}

# (json path inside the bench result, lower_is_better)
SESSION_METRICS = [
    ("session.summary.cold_t1_ttft_s", True),
    ("session.summary.warm_ttft_s_median", True),
    ("session.summary.warm_ttft_s_p95", True),
    ("session.summary.decode_tok_s_median", False),
    ("session.summary.cache_hit_ratio_mean", False),
    ("session.summary.turn_errors", True),
]
SESSIONS_METRICS = [
    ("sessions.summary.stream_errors", True),
    ("sessions.summary.http_400_under_cap", True),
    ("sessions.summary.warm_ttft_s_median", True),
    ("sessions.summary.warm_ttft_s_p95", True),
    ("sessions.summary.cache_hit_ratio_mean", False),
    ("sessions.summary.decode_tok_s_median", False),
    ("sessions.summary.agg_tok_s", False),
]
BATCH_METRICS = [
    ("batch.batch_wall_s", True),
    ("batch.ttft_admit_p95_ms", True),
    ("batch.tpot_p95_ms", True),
    ("batch.prefill_tok_s", False),
    ("batch.agg_tok_s", False),
    ("batch.successes", False),
    ("batch.errors", True),
]
QUALITY_METRICS = [("quality.passed", False)]
COMMON_METRICS = [
    ("duration_s", True),
    ("swap_delta_mb", True),
    ("metrics.peak.swap_used_mb", True),
    ("metrics.peak.rss_mb", True),
    ("metrics.peak.phys_footprint_mb", True),
    ("metrics.peak.ledger.total_mb", True),
    ("metrics.peak.ledger.trunk_kv_mb", True),
    ("metrics.peak.ledger.batch_pool_contiguous_mb", True),
    ("metrics.peak.ledger.batch_pool_pages_used_mb", True),
    ("metrics.peak.ledger.prefix_cache_mb", True),
    ("metrics.peak.mem_compressed_mb", True),
    ("metrics.peak.memory_pressure_level", True),
    ("metrics.peak.runtime.cache.prefix_pages", False),
    ("metrics.peak.runtime.cache.hits_shared_pages", False),
    ("metrics.peak.runtime.cache.hits_host_copy", False),
    ("metrics.peak.runtime.cache.evictions_by_slots", True),
    ("metrics.final_admission.preempted_total", True),
    ("metrics.final_admission.reject_swap", True),
    ("metrics.final_admission.queued_total", False),
]

ENV_TOKEN = re.compile(r"^(LLMH_[A-Z0-9_]+)=([A-Za-z0-9_.,:/+-]*)$")
RESERVED_ENV = {"LLMH_BIND"}


def parse_env(text: str) -> dict[str, str]:
    """Parse ``"LLMH_A=1 LLMH_B=x"``. Only ``LLMH_*`` keys with plain values."""
    env: dict[str, str] = {}
    for token in text.split():
        match = ENV_TOKEN.match(token)
        if not match:
            raise SystemExit(f"bad env token {token!r}: expected LLMH_NAME=value "
                             "(value: letters, digits and _ . , : / + -)")
        key, value = match.groups()
        if key in RESERVED_ENV:
            raise SystemExit(f"{key} is set by the bench and cannot be overridden")
        env[key] = value
    return env


def dig(obj, path: str):
    for part in path.split("."):
        if not isinstance(obj, dict):
            return None
        obj = obj.get(part)
    return obj if isinstance(obj, (int, float)) and not isinstance(obj, bool) else None


def metrics_for(result: dict) -> list[tuple[str, bool]]:
    out = []
    if "session" in result:
        out += SESSION_METRICS
    if "sessions" in result:
        out += SESSIONS_METRICS
    if "batch" in result:
        out += BATCH_METRICS
    if "quality" in result:
        out += QUALITY_METRICS
    return out + COMMON_METRICS


def port_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) != 0


def wait_port_free(host: str, port: int, timeout_s: float) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if port_free(host, port):
            return
        time.sleep(1)
    raise SystemExit(f"port {port} still busy after {timeout_s:.0f}s; refusing to start "
                     "another serve")


def scrub(text: str) -> str:
    home = str(Path.home())
    return text.replace(home, "~") if home and home != "/" else text


def copy_scrubbed(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    dst.write_text(scrub(src.read_text(encoding="utf-8", errors="replace")), encoding="utf-8")
    return True


# Serve log lines worth seeing in the job log: init (pool size, cap, budget),
# waves, admissions, warnings and errors. The artifact keeps the whole log,
# but a cloud session can only read the job log.
SERVE_LOG_KEEP = re.compile(
    r"^(batch_rt:|batch_slot_pool:|warmup:|aviso:|warn|info:|serve:)|error|panic|OutOfMemory",
    re.IGNORECASE,
)


def serve_log_excerpt(text: str, max_lines: int = 120) -> list[str]:
    """Return the kept serve-log lines, first and last ``max_lines // 2`` if longer."""
    kept = [line for line in text.splitlines() if SERVE_LOG_KEEP.search(line)]
    if len(kept) <= max_lines:
        return kept
    half = max_lines // 2
    return kept[:half] + [f"... {len(kept) - 2 * half} lines omitted ..."] + kept[-half:]


def run_one(args, side: str, rep: int, env: dict[str, str], bench_args: list[str]) -> dict:
    label = f"{args.label}-{args.scenario}-{side}-r{rep}"
    cmd = [sys.executable, str(BENCH), "--label", label, "--port", str(args.port),
           "--metrics-poll-s", str(args.metrics_poll_s), *bench_args]
    if args.model_path:
        cmd += ["--model-path", args.model_path]
    if args.no_start:
        cmd.append("--no-start")
    for key, value in sorted(env.items()):
        cmd += ["--env", f"{key}={value}"]
    if not args.no_start:
        wait_port_free("127.0.0.1", args.port, 120)
    print(f"=== run {label}: {' '.join(f'{k}={v}' for k, v in sorted(env.items()))}", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=REPO_ROOT, check=False)
    wall = time.perf_counter() - t0
    json_src = Path(f"/tmp/bench_coding_agent_{label}.json")
    log_src = Path(f"/tmp/bench_coding_agent_{label}.log")
    out_dir = Path(args.out_dir)
    copy_scrubbed(json_src, out_dir / f"{label}.json")
    if copy_scrubbed(log_src, out_dir / f"{label}.serve.log"):
        text = (out_dir / f"{label}.serve.log").read_text(encoding="utf-8", errors="replace")
        print(f"--- serve log excerpt {label}", flush=True)
        for line in serve_log_excerpt(text):
            print(f"  {line[:400]}", flush=True)
    try:
        result = json.loads(json_src.read_text(encoding="utf-8"))
    except Exception as exc:
        result = {"status": "error", "error": f"no result JSON: {exc}"}
    session = result.get("session")
    if isinstance(session, dict):
        turns = session.get("turns") or []
        summary = session.setdefault("summary", {}) or {}
        summary["turn_errors"] = sum(1 for t in turns if t.get("error"))
        session["summary"] = summary
    return {"label": label, "side": side, "rep": rep, "rc": proc.returncode,
            "wall_s": round(wall, 2), "status": result.get("status"),
            "error": result.get("error"), "result": result}


def median(values):
    vals = [v for v in values if v is not None]
    return round(statistics.median(vals), 4) if vals else None


def summarize(args, runs: list[dict], env_a: dict, env_b: dict | None) -> dict:
    sides = ["A"] + (["B"] if env_b is not None else [])
    paths: list[tuple[str, bool]] = []
    for run in runs:
        for item in metrics_for(run["result"]):
            if item not in paths:
                paths.append(item)
    table = []
    for path, lower_better in paths:
        row = {"metric": path, "lower_is_better": lower_better}
        for side in sides:
            vals = [dig(r["result"], path) for r in runs if r["side"] == side]
            row[side] = median(vals)
            row[f"{side}_reps"] = vals
        if "B" in row and row.get("A") not in (None, 0) and row.get("B") is not None:
            row["delta_pct"] = round((row["B"] - row["A"]) / abs(row["A"]) * 100.0, 2)
        table.append(row)
    return {
        "scenario": args.scenario,
        "label": args.label,
        "reps": args.reps,
        # The checked-out commit is the one measured. GITHUB_SHA is the commit the
        # dispatch ran from (main), not the branch in the `ref` input.
        "git_sha": git_sha(),
        "env_a": env_a,
        "env_b": env_b,
        "runs": [{k: r[k] for k in ("label", "side", "rep", "rc", "wall_s", "status", "error")}
                 for r in runs],
        "metrics": table,
    }


def git_sha() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                              text=True, check=False).stdout.strip() or None
    except Exception:
        return None


def to_markdown(summary: dict) -> str:
    sides = ["A"] + (["B"] if summary["env_b"] is not None else [])
    lines = [f"### Bench A/B: {summary['scenario']} ({summary['label']}, {summary['reps']} reps)", ""]
    lines.append(f"- A: `{' '.join(f'{k}={v}' for k, v in sorted(summary['env_a'].items())) or '(base)'}`")
    if summary["env_b"] is not None:
        lines.append(f"- B: `{' '.join(f'{k}={v}' for k, v in sorted(summary['env_b'].items())) or '(base)'}`")
    bad = [r["label"] for r in summary["runs"] if r["status"] != "ok"]
    lines.append(f"- runs: {len(summary['runs'])}, not ok: {', '.join(bad) if bad else 'none'}")
    lines.append("")
    header = "| metric | " + " | ".join(f"{s} (median)" for s in sides)
    header += " | B vs A |" if "B" in sides else " |"
    lines.append(header)
    lines.append("|---" * (len(sides) + 1 + (1 if "B" in sides else 0)) + "|")
    for row in summary["metrics"]:
        cells = [row["metric"] + (" (lower better)" if row["lower_is_better"] else "")]
        cells += ["" if row.get(s) is None else str(row[s]) for s in sides]
        if "B" in sides:
            cells.append("" if row.get("delta_pct") is None else f"{row['delta_pct']:+.1f}%")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scenario", required=True, choices=sorted(SCENARIOS))
    ap.add_argument("--label", required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--env-a", default="", help="extra LLMH_* env for side A")
    ap.add_argument("--env-b", default=None,
                    help="extra LLMH_* env for side B; omit to run only A")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--port", type=int, default=8011)
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--metrics-poll-s", type=float, default=1.0)
    ap.add_argument("--cooldown-s", type=float, default=20.0,
                    help="pause between runs (thermals, page cache)")
    ap.add_argument("--no-start", action="store_true",
                    help="use a serve already listening on --port (env A/B then only "
                         "label the runs; for testing the harness)")
    ap.add_argument("--list", action="store_true", help="print the scenarios and exit")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    if argv is None and "--list" in sys.argv[1:]:
        for name, (bench_args, env) in sorted(SCENARIOS.items()):
            print(f"{name}: {' '.join(bench_args)} | {env}")
        return 0
    args = parse_args(argv)
    if args.reps < 1:
        raise SystemExit("--reps must be >= 1")
    bench_args, scenario_env = SCENARIOS[args.scenario]
    env_a = parse_env(args.env_a)
    env_b = parse_env(args.env_b) if args.env_b is not None else None
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    runs: list[dict] = []
    order_ab = ["A", "B"] if env_b is not None else ["A"]
    for rep in range(1, args.reps + 1):
        order = order_ab if rep % 2 == 1 else list(reversed(order_ab))
        for side in order:
            extra = env_a if side == "A" else env_b
            env = {**BASE_ENV, **scenario_env, **(extra or {})}
            if runs and args.cooldown_s > 0:
                time.sleep(args.cooldown_s)
            runs.append(run_one(args, side, rep, env, bench_args))

    summary = summarize(args, runs, env_a, env_b)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    markdown = to_markdown(summary)
    (out_dir / "summary.md").write_text(markdown, encoding="utf-8")
    step_summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if step_summary:
        with open(step_summary, "a", encoding="utf-8") as fh:
            fh.write(markdown)
    print(markdown, flush=True)
    print("LLMH_BENCH_SUMMARY " + json.dumps(summary, separators=(",", ":")), flush=True)
    failed = [r for r in runs if r["status"] != "ok"]
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
