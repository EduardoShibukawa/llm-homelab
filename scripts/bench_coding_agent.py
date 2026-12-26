#!/usr/bin/env python3
"""Realistic coding-agent benchmark harness for local llm-homelab serve.

Unlike scripts/ab_ttft.py (cold random-word prompts), this mirrors the real
agentsview ``pi`` coding workload:

  * session: cold turn 1 built from real Rust sources in
    engine/crates/gpu/src/ + OpenAI tool schemas (~8K prompt), followed by
    warm turns that append ~800 tokens of realistic Rust diff / test output
    while leaving the cached prefix byte-for-byte unchanged.
  * batch: concurrent streaming coding requests against realistic 8K code
    prompts (max_tokens=128) for multi-agent throughput/latency.
  * quality: 5 short coding/tool-call prompts whose streamed content must be
    a single strictly valid JSON object with the required keys.

Every request streams with ``stream_options.include_usage=true`` so cached
token telemetry (``usage.prompt_tokens_details.cached_tokens``) can be
recorded when the server emits it. Full JSON results are written to
``/tmp/bench_coding_agent_<label>.json``.

Example:
  python3 scripts/bench_coding_agent.py --label baseline --mode session
  python3 scripts/bench_coding_agent.py --label baseline --mode all --concurrency 4
"""
from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import json
import math
import os
import re
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

CHARS_PER_TOKEN = 4
REPO_ROOT = Path(__file__).resolve().parent.parent
GPU_SRC_DIR = REPO_ROOT / "engine" / "crates" / "gpu" / "src"

# Realistic OpenAI function-calling schemas embedded in the agent system
# prompt. They are passed as prompt text (rather than request.tools) so the
# requested max_tokens ceiling is honored exactly by the server.
OPENAI_TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a UTF-8 text file from the repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Repository-relative path."},
                    "start_line": {"type": "integer", "minimum": 1},
                    "end_line": {"type": "integer", "minimum": 1},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Apply a unified diff patch to a file in the repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Repository-relative path."},
                    "patch": {"type": "string", "description": "Unified diff hunk(s)."},
                    "summary": {"type": "string", "description": "One-line change summary."},
                },
                "required": ["path", "patch", "summary"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep_search",
            "description": "Search repository files with a regular expression.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string", "default": "."},
                    "max_results": {"type": "integer", "default": 50},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run a cargo test command inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "cwd": {"type": "string", "default": "."},
                    "timeout_s": {"type": "integer", "default": 600},
                },
                "required": ["command"],
            },
        },
    },
]

FALLBACK_RUST_SOURCE = """\
//! Fallback source used when the engine sources are not available.
pub struct PlanStep {
    pub label: String,
    pub tokens: usize,
}

pub fn schedule_prefix_cache(steps: &[PlanStep], budget: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut used = 0usize;
    for step in steps {
        if used + step.tokens > budget && !out.is_empty() {
            break;
        }
        used += step.tokens;
        out.push(step.label.clone());
    }
    out
}
"""

QUALITY_CASES = [
    {
        "name": "read_file_tool_call",
        "prompt": (
            "You are a coding agent working in a Rust repository. A build failure points at "
            "engine/crates/gpu/src/plan.rs. Plan a tool call to inspect that file. "
            "Respond with ONLY a single valid JSON object (no markdown, no prose) containing "
            'the required keys "tool", "path", "action", and "summary".'
        ),
        "required_keys": ["tool", "path", "action", "summary"],
    },
    {
        "name": "edit_file_tool_call",
        "prompt": (
            "You are a coding agent working in a Rust repository. The file "
            "engine/crates/gpu/src/config.rs has an off-by-one bug in a loop bound. "
            "Respond with ONLY a single valid JSON object (no markdown, no prose) containing "
            'the required keys "path", "action", "diff_summary", and "summary".'
        ),
        "required_keys": ["path", "action", "diff_summary", "summary"],
    },
    {
        "name": "run_tests_tool_call",
        "prompt": (
            "You are a coding agent working in a Rust repository and just edited a GPU kernel. "
            "Plan a targeted test command. Respond with ONLY a single valid JSON object "
            '(no markdown, no prose) containing the required keys "command", "cwd", and "summary".'
        ),
        "required_keys": ["command", "cwd", "summary"],
    },
    {
        "name": "grep_search_tool_call",
        "prompt": (
            "You are a coding agent working in a Rust repository. You need to find every user "
            "of LLMH_PREFIX_CACHE. Respond with ONLY a single valid JSON object (no markdown, "
            'no prose) containing the required keys "pattern", "path", and "summary".'
        ),
        "required_keys": ["pattern", "path", "summary"],
    },
    {
        "name": "final_change_report",
        "prompt": (
            "You are a coding agent working in a Rust repository. Summarize a completed change "
            "that touched two files and passed two tests. Respond with ONLY a single valid JSON "
            'object (no markdown, no prose) containing the required keys "files", "tests", and '
            '"summary".'
        ),
        "required_keys": ["files", "tests", "summary"],
    },
]


def percentile(values, q: float):
    """Linear-interpolated percentile; returns None for an empty sequence."""
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return None
    if len(vals) == 1:
        return float(vals[0])
    pos = (len(vals) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(vals[lo])
    return float(vals[lo] + (vals[hi] - vals[lo]) * (pos - lo))


def build_system_prompt() -> str:
    schemas = json.dumps(OPENAI_TOOL_SCHEMAS, indent=2)
    return (
        "You are pi, a careful coding agent working inside the llm-homelab Rust repository.\n"
        "Prefer small, correct patches; preserve numeric parity; explain changes briefly.\n"
        "When calling tools, use the OpenAI function-calling schemas below.\n\n"
        "Available tools (OpenAI tool schemas):\n"
        f"{schemas}\n"
    )


def load_rust_sources(max_file_chars: int = 14000):
    """Load real .rs files from engine/crates/gpu/src/ deterministically."""
    sources = []
    if GPU_SRC_DIR.is_dir():
        for path in sorted(GPU_SRC_DIR.rglob("*.rs")):
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if len(text) > max_file_chars:
                text = text[:max_file_chars] + "\n// ... truncated for benchmark prompt ...\n"
            rel = path.relative_to(REPO_ROOT).as_posix()
            sources.append((rel, text))
    if not sources:
        sources = [("engine/crates/gpu/src/lib.rs", FALLBACK_RUST_SOURCE)]
    return sources


def build_code_context(sources, target_tokens: int, start_offset: int = 0,
                       task_header: str = "") -> str:
    """Fill a prompt with real Rust files up to ~target_tokens."""
    target_chars = max(256, int(target_tokens * CHARS_PER_TOKEN))
    parts = []
    used = 0
    if task_header:
        parts.append(task_header)
        used += len(task_header) + 2
    idx = 0
    while used < target_chars:
        rel, text = sources[(start_offset + idx) % len(sources)]
        block = f"// ===== {rel} =====\n{text}"
        remaining = target_chars - used
        if len(block) > remaining:
            parts.append(block[:remaining].rstrip())
            used = target_chars
        else:
            parts.append(block)
            used += len(block) + 2
        idx += 1
        # Guard against an unexpectedly tiny source list looping forever.
        if idx > max(64, len(sources) * 8):
            break
    return "\n\n".join(parts)


def build_t1_user_prompt(sources, base_tokens: int) -> str:
    header = (
        "Task: refactor the GPU engine to keep prefix-cache reuse high while fixing "
        "a scheduling bug in the paged KV path. Inspect the repository files below, "
        "then propose and apply focused Rust edits with tests.\n"
    )
    return build_code_context(sources, base_tokens, start_offset=0, task_header=header)


def build_incremental_text(sources, turn: int, target_chars: int) -> str:
    """Generate realistic Rust unified-diff + cargo test output of ~target_chars."""
    if target_chars <= 0:
        return ""
    out = []
    total = 0
    hunk = 0
    while total < target_chars:
        rel, text = sources[(turn - 2 + hunk) % len(sources)]
        lines = text.splitlines() or ["// empty file"]
        window = 22
        max_start = max(0, len(lines) - window)
        start = (turn * 97 + hunk * 61) % (max_start + 1) if max_start else 0
        picked = lines[start:start + window]
        block = [
            f"diff --git a/{rel} b/{rel}",
            f"--- a/{rel}",
            f"+++ b/{rel}",
            f"@@ -{start + 1},{max(1, len(picked) - 2)} +{start + 1},{len(picked)} @@",
        ]
        for j, line in enumerate(picked):
            if j % 6 == 0:
                block.append("+" + line if not line.startswith("+") else "+" + line)
            elif j % 11 == 0:
                block.append("-" + line if not line.startswith("-") else "-" + line)
            else:
                block.append(" " + line)
        if (turn + hunk) % 3 == 0:
            block.extend([
                "",
                "$ cargo test -p gpu --lib prefix_cache -- --nocapture",
                "running 14 tests",
                "test plan::tests::prefix_cache_exact_reuse ... ok",
                "test plan::tests::prefix_cache_slot_eviction ... ok",
                "test batch::tests::mixed_prompt_cache ... ok",
                "test result: ok. 14 passed; 0 failed; 0 ignored; finished in 0.43s",
            ])
        block_text = "\n".join(block)
        remaining = target_chars - total
        if len(block_text) + 2 > remaining:
            if remaining > 80 or not out:
                out.append(block_text[:remaining])
            break
        out.append(block_text)
        total += len(block_text) + 2
        hunk += 1
        if hunk > 128:
            break
    text = "\n\n".join(out)
    if len(text) > target_chars:
        cut = text[:target_chars]
        nl = cut.rfind("\n")
        text = cut[:nl] if nl > target_chars // 2 else cut
    return text


def build_turn_append(sources, turn: int, delta_tokens: int):
    """Build the deterministic assistant tool call + tool-result diff for a warm turn."""
    target_chars = max(64, int(delta_tokens * CHARS_PER_TOKEN))
    rel = sources[(turn - 2) % len(sources)][0]
    assistant = json.dumps({
        "tool": "edit_file",
        "arguments": {
            "path": rel,
            "action": "apply_patch",
            "summary": f"turn {turn}: inspect failing test and patch prefix cache path",
        },
    }, separators=(",", ":"))
    result_chars = max(32, target_chars - len(assistant))
    tool_output = build_incremental_text(sources, turn, result_chars)
    return assistant, tool_output


def extract_swap_mb(text: str, key: str):
    match = re.search(rf"\b{key}\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*([KMGT]?)", text)
    if not match:
        return None
    value = float(match.group(1))
    unit = match.group(2)
    # sysctl vm.swapusage reports values in M on macOS; convert defensively.
    factor = {"": 1.0 / (1024.0 * 1024.0), "K": 1.0 / 1024.0, "M": 1.0,
              "G": 1024.0, "T": 1024.0 * 1024.0}[unit]
    return round(value * factor, 2)


def swap_snapshot() -> dict:
    try:
        proc = subprocess.run(
            ["sysctl", "vm.swapusage"],
            capture_output=True, text=True, timeout=5, check=False,
        )
        raw = (proc.stdout or proc.stderr or "").strip()
    except Exception as exc:  # pragma: no cover - platform fallback
        return {"raw": f"unavailable: {exc}", "total_mb": None, "used_mb": None, "free_mb": None}
    return {
        "raw": raw,
        "total_mb": extract_swap_mb(raw, "total"),
        "used_mb": extract_swap_mb(raw, "used"),
        "free_mb": extract_swap_mb(raw, "free"),
    }


def wait_ready(base: str, proc, timeout_s: float = 300) -> None:
    deadline = time.time() + timeout_s
    url = base.rstrip("/") + "/models"
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            raise SystemExit(f"server exited early rc={proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(1)
    raise SystemExit("server not ready within timeout")


def start_server(args):
    env = os.environ.copy()
    # Defaults aligned with the Makefile serve preset and ab_ttft.py.
    env.update({
        "LLMH_BACKEND": "metal",
        "LLMH_BIND": f"{args.host}:{args.port}",
        "LLMH_QSA_INDEXER": "1",
        "LLMH_MTP_DEPTH": "3",
        "LLMH_MTP_ADAPTIVE": "1",
        "LLMH_LOOKUP_DRAFT": "1",
        "LLMH_PREFIX_CACHE": "exact",
        "LLMH_PREFIX_CACHE_SLOTS": "16",
        "LLMH_PREFIX_CACHE_MAX_MB": "2048",
        "LLMH_MAX_QUEUE": "32",
        "LLMH_BATCH_DECODE": "0",
        "LLMH_PREFILL_PATH": "batched",
    })
    for kv in args.env:
        key, sep, value = kv.partition("=")
        if not sep or not key:
            raise SystemExit(f"bad --env {kv!r} (expected KEY=VALUE)")
        env[key] = value
    cmd = [
        "lockf", "-k", args.lock,
        "./engine/target/release/serve", "--model", args.model_path,
    ]
    log_path = f"/tmp/bench_coding_agent_{args.label}.log"
    log = open(log_path, "w")
    try:
        proc = subprocess.Popen(
            cmd, cwd=os.getcwd(), env=env, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    finally:
        log.close()
    print(f"started {args.label} pid={proc.pid} port={args.port} log={log_path}", flush=True)
    base = f"http://{args.host}:{args.port}/v1"
    wait_ready(base, proc)
    print(f"ready {args.label}", flush=True)
    return proc


def stop_server(proc, label: str) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except Exception:
            proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except Exception:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                proc.kill()
            try:
                proc.wait(timeout=5)
            except Exception:
                pass
        time.sleep(1)
    print(f"stopped {label}", flush=True)


# Fields of the server /metrics snapshot whose run peak is recorded.
METRICS_PEAK_FIELDS = (
    "rss_mb", "phys_footprint_mb", "swap_used_mb", "mem_wired_mb", "mem_compressed_mb",
    "memory_pressure_level", "gpu_busy_pct",
)
METRICS_RUNTIME_PEAK_FIELDS = ("active_slots", "queue_depth")


class MetricsPoller:
    """Poll ``/metrics`` in a background thread and keep per-field peaks.

    Memory and swap are the signals that decide the multi-session A/B (swap
    runaway, preempts), and the bench's own ``sysctl`` before/after snapshot
    misses the peak in the middle of a wave.
    """

    def __init__(self, host: str, port: int, interval_s: float):
        self.url = f"http://{host}:{port}/metrics"
        self.interval_s = interval_s
        self.samples = 0
        self.errors = 0
        self.peak: dict = {}
        self.last = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="metrics-poller", daemon=True)

    def start(self) -> "MetricsPoller":
        self._thread.start()
        return self

    def _sample(self) -> None:
        try:
            with urllib.request.urlopen(self.url, timeout=2) as resp:
                snap = json.loads(resp.read().decode("utf-8", "replace"))
        except Exception:
            self.errors += 1
            return
        self.samples += 1
        self.last = snap
        runtime = snap.get("runtime") or {}
        values = {k: snap.get(k) for k in METRICS_PEAK_FIELDS}
        values.update({f"runtime.{k}": runtime.get(k) for k in METRICS_RUNTIME_PEAK_FIELDS})
        cache = runtime.get("cache") or {}
        values["runtime.cache.cache_mb"] = cache.get("cache_mb")
        for ckey in ("prefix_pages", "hits_shared_pages", "hits_host_copy", "evictions_by_slots"):
            values[f"runtime.cache.{ckey}"] = cache.get(ckey)
        for key, val in values.items():
            if isinstance(val, (int, float)):
                prev = self.peak.get(key)
                self.peak[key] = val if prev is None else max(prev, val)
        ledger = runtime.get("memory_ledger")
        if isinstance(ledger, dict):
            peak_ledger = self.peak.setdefault("ledger", {})
            for key, val in ledger.items():
                if isinstance(val, (int, float)):
                    prev = peak_ledger.get(key)
                    peak_ledger[key] = val if prev is None else max(prev, val)

    def _run(self) -> None:
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self.interval_s)

    def stop(self) -> dict:
        self._stop.set()
        self._thread.join(timeout=5)
        self._sample()
        last = self.last or {}
        runtime = last.get("runtime") or {}
        peak_out = {}
        for k, v in sorted(self.peak.items()):
            if isinstance(v, dict):
                peak_out[k] = {lk: round(lv, 2) for lk, lv in sorted(v.items())}
            else:
                peak_out[k] = round(v, 2)
        return {
            "interval_s": self.interval_s,
            "samples": self.samples,
            "errors": self.errors,
            "peak": peak_out,
            "final_admission": runtime.get("admission"),
            "final_waves": runtime.get("waves"),
            "final_cache": runtime.get("cache"),
            "final_cap": runtime.get("cap"),
        }


def stream_chat(base: str, model: str, messages, max_tokens: int,
                timeout: float = 900.0) -> dict:
    """Stream one /v1/chat/completions request and return timing/usage metrics."""
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        base.rstrip("/") + "/chat/completions",
        json.dumps(body).encode("utf-8"),
        {"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first = None
    text_parts = []
    delta_count = 0
    usage = None
    error = None
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        # Structured 4xx/5xx before the stream starts (over-cap, backpressure).
        error = server_error_from_body(exc.read(), exc.code)
        resp = None
    # No body to stream when the request failed before streaming.
    with (resp if resp is not None else contextlib.nullcontext(())) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except Exception:
                continue
            if obj.get("error") is not None and error is None:
                # Mid-stream structured error (e.g. context_budget_too_small,
                # preempt_memory_pressure). Without this the turn looked like
                # an empty completion.
                error = server_error_from_obj(obj["error"], None)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            content = delta.get("content")
            reasoning = delta.get("reasoning_content")
            txt = content if isinstance(content, str) and content else (
                reasoning if isinstance(reasoning, str) else "")
            if txt:
                if first is None:
                    first = time.perf_counter()
                delta_count += 1
                if isinstance(content, str) and content:
                    text_parts.append(content)
    t1 = time.perf_counter()
    wall = t1 - t0
    ttft = (first - t0) if first is not None else wall

    usage = usage if isinstance(usage, dict) else {}
    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    if not isinstance(completion_tokens, int):
        completion_tokens = delta_count
    if not isinstance(prompt_tokens, int):
        prompt_tokens = None
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict) and "cached_tokens" in details:
        cached_tokens = details.get("cached_tokens")
    else:
        cached_tokens = None
    decode_window = wall - ttft
    decode_tok_s = (
        completion_tokens / decode_window
        if completion_tokens and decode_window > 0
        else 0.0
    )
    return {
        "ttft_s": round(ttft, 4),
        "decode_tok_s": round(decode_tok_s, 2),
        "completion_tokens": completion_tokens,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "wall_s": round(wall, 4),
        "text": "".join(text_parts),
        "delta_chunks": delta_count,
        "error": error,
    }


def server_error_from_obj(err, status):
    if isinstance(err, dict):
        return {
            "status": status,
            "code": err.get("code"),
            "type": err.get("type"),
            "message": str(err.get("message", ""))[:500],
        }
    return {"status": status, "code": None, "type": None, "message": str(err)[:500]}


def server_error_from_body(body: bytes, status: int):
    try:
        obj = json.loads(body.decode("utf-8", "replace"))
    except Exception:
        return {"status": status, "code": None, "type": None,
                "message": body.decode("utf-8", "replace")[:500]}
    return server_error_from_obj(obj.get("error", obj) if isinstance(obj, dict) else obj, status)


def public_metrics(raw: dict) -> dict:
    return {
        "ttft_s": raw["ttft_s"],
        "decode_tok_s": raw["decode_tok_s"],
        "completion_tokens": raw["completion_tokens"],
        "prompt_tokens": raw["prompt_tokens"],
        "cached_tokens": raw["cached_tokens"],
        "wall_s": raw["wall_s"],
        "error": raw.get("error"),
    }


def cache_ratio(raw: dict):
    cached = raw.get("cached_tokens")
    prompt = raw.get("prompt_tokens")
    if isinstance(cached, (int, float)) and isinstance(prompt, int) and prompt > 0:
        return round(cached / prompt, 4)
    return None


MIXED_OUTPUT_SCHEDULE = (256, 256, 512, 256, 1024, 256, 512, 1024)


def run_session(base: str, args, sources) -> dict:
    print(f"session: turns={args.turns} base_tokens={args.base_tokens} "
          f"delta_tokens={args.delta_tokens} max_tokens={args.max_tokens} "
          f"mixed={args.mixed}", flush=True)
    messages = [
        {"role": "system", "content": build_system_prompt()},
        {"role": "user", "content": build_t1_user_prompt(sources, args.base_tokens)},
    ]
    turns = []
    for turn in range(1, args.turns + 1):
        appended_assistant = None
        appended_user = None
        if turn > 1:
            appended_assistant, appended_user = build_turn_append(
                sources, turn, args.delta_tokens)
            messages.append({"role": "assistant", "content": appended_assistant})
            messages.append({"role": "user", "content": appended_user})
        turn_max_tokens = (
            MIXED_OUTPUT_SCHEDULE[(turn - 1) % len(MIXED_OUTPUT_SCHEDULE)]
            if args.mixed else args.max_tokens
        )
        raw = stream_chat(base, args.model, messages, turn_max_tokens)
        rec = {
            "turn": turn,
            "warm": turn > 1,
            "max_tokens": turn_max_tokens,
            **public_metrics(raw),
            "cache_hit_ratio": cache_ratio(raw),
            "output_chars": len(raw["text"]),
            "messages_in_prompt": len(messages),
            "append_chars": (len(appended_assistant or "") + len(appended_user or "")),
        }
        turns.append(rec)
        print(
            f"session turn{turn} warm={rec['warm']} ttft={rec['ttft_s']:.3f}s "
            f"decode={rec['decode_tok_s']:.1f}tok/s out={rec['completion_tokens']} "
            f"prompt={rec['prompt_tokens']} cached={rec['cached_tokens']} "
            f"hit={rec['cache_hit_ratio']}"
            + (f" ERROR={rec['error']}" if rec.get("error") else ""),
            flush=True,
        )
    return {"mode": "session", "turns": turns, "summary": None}


def summarize_session(turns, swap_delta_mb):
    if not turns:
        return {
            "cold_t1_ttft_s": None,
            "warm_ttft_s_median": None,
            "warm_ttft_s_p95": None,
            "decode_tok_s_median": None,
            "cache_hit_ratio_mean": None,
            "swap_delta_mb": swap_delta_mb,
        }
    cold = turns[0]
    warm = [t for t in turns if t.get("warm")]
    stats_turns = warm if warm else turns
    ratios = [t["cache_hit_ratio"] for t in warm if t.get("cache_hit_ratio") is not None]
    if not ratios:
        ratios = [t["cache_hit_ratio"] for t in turns if t.get("cache_hit_ratio") is not None]
    warm_ttfts = [t["ttft_s"] for t in warm]
    return {
        "cold_t1_ttft_s": cold["ttft_s"],
        "warm_ttft_s_median": round(statistics.median(warm_ttfts), 4) if warm_ttfts else None,
        "warm_ttft_s_p95": round(percentile(warm_ttfts, 0.95), 4) if warm_ttfts else None,
        "decode_tok_s_median": round(
            statistics.median(t["decode_tok_s"] for t in stats_turns), 2),
        "cache_hit_ratio_mean": round(statistics.mean(ratios), 4) if ratios else None,
        "swap_delta_mb": swap_delta_mb,
    }


def context_cap(args) -> int | None:
    """The batch context cap the server was started with, when the bench knows it."""
    for kv in reversed(args.env):
        key, _, value = kv.partition("=")
        if key == "LLMH_BATCH_CAP" and value.isdigit():
            return int(value)
    return None


def parse_reported_prompt_tokens(raw: dict) -> int | None:
    """Return server-reported prompt token count from usage or HTTP 400 error text."""
    pt = raw.get("prompt_tokens")
    if isinstance(pt, int) and not isinstance(pt, bool):
        return pt
    msg = str((raw.get("error") or {}).get("message") or "")
    match = re.search(r"prompt tokens \((\d+)\)", msg)
    return int(match.group(1)) if match else None


def estimate_tokens(messages) -> int:
    return sum(len(m["content"]) for m in messages) // CHARS_PER_TOKEN


def run_one_session(base: str, args, sources, idx: int, cap: int | None) -> list[dict]:
    """One agent session: its own cold prompt, then warm turns that grow its prefix."""
    shift = (idx * 3) % len(sources)
    own = sources[shift:] + sources[:shift]
    header = f"Session #{idx + 1}, worktree agent-{idx + 1}.\n"
    messages = [
        {"role": "system", "content": build_system_prompt()},
        {"role": "user", "content": header + build_t1_user_prompt(own, args.base_tokens)},
    ]
    turns = []
    prompt_seen = None  # the server's own count of the previous prompt
    for turn in range(1, args.turns + 1):
        append_tokens = None
        if turn > 1:
            assistant, output = build_turn_append(own, turn, args.delta_tokens)
            messages.append({"role": "assistant", "content": assistant})
            messages.append({"role": "user", "content": output})
            append_tokens = (len(assistant) + len(output)) // CHARS_PER_TOKEN
        max_tokens = (
            MIXED_OUTPUT_SCHEDULE[(turn - 1) % len(MIXED_OUTPUT_SCHEDULE)]
            if args.mixed else args.max_tokens
        )
        estimate = (prompt_seen + append_tokens
                    if prompt_seen is not None and append_tokens is not None
                    else estimate_tokens(messages))
        t0 = time.perf_counter()
        try:
            raw = stream_chat(base, args.model, messages, max_tokens)
        except Exception as exc:
            turns.append({"session": idx, "turn": turn, "warm": turn > 1,
                          "completion_tokens": 0, "wall_s": round(time.perf_counter() - t0, 4),
                          "error": {"status": None, "message": f"{type(exc).__name__}: {exc}"},
                          "under_cap": True})
            prompt_seen = None
            continue
        reported = parse_reported_prompt_tokens(raw)
        effective_prompt = reported if reported is not None else estimate
        turns.append({"session": idx, "turn": turn, "warm": turn > 1, **public_metrics(raw),
                      "cache_hit_ratio": cache_ratio(raw),
                      "under_cap": cap is None or effective_prompt + max_tokens <= cap})
        if reported is not None:
            prompt_seen = reported
        print(f"session{idx + 1} turn{turn} ttft={raw['ttft_s']:.3f}s "
              f"prompt={raw['prompt_tokens']} cached={raw['cached_tokens']}"
              + (f" ERROR={raw['error']}" if raw.get("error") else ""), flush=True)
    return turns


def summarize_sessions(turns: list[dict], wall_s: float) -> dict:
    def status(turn):
        return (turn.get("error") or {}).get("status")

    ok = [t for t in turns if not t.get("error")]
    warm = [t for t in ok if t["warm"]]
    ttfts = [t["ttft_s"] for t in warm]
    ratios = [t["cache_hit_ratio"] for t in warm if t.get("cache_hit_ratio") is not None]
    total = sum(t.get("completion_tokens") or 0 for t in ok)
    return {
        # A 400 for a request over the cap is the expected answer; it is neither count.
        "stream_errors": sum(1 for t in turns if t.get("error") and status(t) != 400),
        "http_400_under_cap": sum(1 for t in turns if status(t) == 400 and t["under_cap"]),
        "warm_ttft_s_median": round(statistics.median(ttfts), 4) if ttfts else None,
        "warm_ttft_s_p95": round(percentile(ttfts, 0.95), 4) if ttfts else None,
        "cache_hit_ratio_mean": round(statistics.mean(ratios), 4) if ratios else None,
        "decode_tok_s_median": (
            round(statistics.median(t["decode_tok_s"] for t in warm or ok), 2) if ok else None
        ),
        "agg_tok_s": round(total / wall_s, 2) if wall_s > 0 else 0.0,
    }


def run_sessions(base: str, args, sources) -> dict:
    """``--sessions`` clients at once, each running a whole session (the pi-real scenario)."""
    count = max(1, args.sessions)
    cap = context_cap(args)
    print(f"sessions: n={count} turns={args.turns} base_tokens={args.base_tokens} "
          f"delta_tokens={args.delta_tokens} cap={cap}", flush=True)
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=count) as pool:
        futures = [pool.submit(run_one_session, base, args, sources, i, cap) for i in range(count)]
        turns = [t for f in futures for t in f.result()]
    summary = summarize_sessions(turns, time.perf_counter() - t0)
    print(f"sessions summary {json.dumps(summary)}", flush=True)
    return {"mode": "sessions", "sessions": count, "turns": turns, "summary": summary}


def run_batch(base: str, args, sources) -> dict:
    concurrency = max(1, args.concurrency)
    max_tokens = max(1, args.batch_max_tokens)
    print(f"batch: concurrency={concurrency} base_tokens={args.base_tokens} "
          f"max_tokens={max_tokens}", flush=True)
    system_prompt = build_system_prompt()
    prompts = []
    for idx in range(concurrency):
        header = (
            f"Task #{idx + 1}: in worktree agent-{idx + 1}, inspect the Rust engine "
            "files below and prepare a focused fix with tests.\n"
        )
        code = build_code_context(
            sources, args.base_tokens,
            start_offset=idx * 3, task_header=header,
        )
        prompts.append([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": code},
        ])

    barrier = threading.Barrier(concurrency)

    def worker(idx: int) -> dict:
        try:
            barrier.wait(timeout=30)
        except Exception:
            pass
        t0 = time.perf_counter()
        try:
            raw = stream_chat(base, args.model, prompts[idx], max_tokens)
            if raw.get("error"):
                return {"request": idx, "error": f"server: {raw['error']}",
                        "server_error": raw["error"], "wall_s": raw["wall_s"]}
            rec = {"request": idx, **public_metrics(raw),
                   "cache_hit_ratio": cache_ratio(raw),
                   "output_chars": len(raw["text"])}
            return rec
        except Exception as exc:
            return {"request": idx, "error": f"{type(exc).__name__}: {exc}",
                    "wall_s": round(time.perf_counter() - t0, 4)}

    batch_t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(worker, i) for i in range(concurrency)]
        per_request = [f.result() for f in futures]
    batch_wall = time.perf_counter() - batch_t0
    per_request.sort(key=lambda r: r["request"])
    ok = [r for r in per_request if not r.get("error")]
    total_tokens = sum(r.get("completion_tokens", 0) or 0 for r in ok)
    agg_tok_s = round(total_tokens / batch_wall, 2) if batch_wall > 0 else 0.0
    lat_p95 = percentile([r.get("wall_s") for r in ok], 0.95)
    # IP2 admission telemetry (client-side proxies for the server-side
    # `batch_rt: admit ttft_admit_ms=... tpot_p95_ms=...` log line): per-request
    # TPOT from decode throughput, and TTFT p95 as the admission-inclusive
    # latency a late agent observes while peers are already decoding.
    tpot_ms = [
        1000.0 / r["decode_tok_s"] for r in ok if r.get("decode_tok_s")
    ]
    ttft_admit_ms = [r["ttft_s"] * 1000.0 for r in ok if r.get("ttft_s") is not None]
    tpot_p95 = percentile(tpot_ms, 0.95)
    ttft_admit_p95 = percentile(ttft_admit_ms, 0.95)
    uncached_tokens = sum(
        max(0, (r.get("prompt_tokens") or 0) - (r.get("cached_tokens") or 0))
        for r in ok
    )
    max_ttft_s = max((r["ttft_s"] for r in ok if r.get("ttft_s")), default=0.0)
    prefill_tok_s = (
        round(uncached_tokens / max_ttft_s, 1)
        if uncached_tokens > 0 and max_ttft_s > 0.0
        else None
    )
    for rec in per_request:
        if rec.get("error"):
            print(f"batch request{rec['request']} ERROR {rec['error']}", flush=True)
        else:
            print(
                f"batch request{rec['request']} ttft={rec['ttft_s']:.3f}s "
                f"decode={rec['decode_tok_s']:.1f}tok/s out={rec['completion_tokens']} "
                f"wall={rec['wall_s']:.3f}s cached={rec['cached_tokens']}",
                flush=True,
            )
    print(f"batch agg_tok_s={agg_tok_s} wall={batch_wall:.3f}s "
          f"latency_p95={lat_p95} tpot_p95_ms={tpot_p95} "
          f"ttft_admit_p95_ms={ttft_admit_p95}", flush=True)
    return {
        "mode": "batch",
        "concurrency": concurrency,
        "prompt_tokens_target": args.base_tokens,
        "max_tokens": max_tokens,
        "batch_wall_s": round(batch_wall, 4),
        "agg_tok_s": agg_tok_s,
        "turn_latency_p95_s": round(lat_p95, 4) if lat_p95 is not None else None,
        "tpot_p95_ms": round(tpot_p95, 3) if tpot_p95 is not None else None,
        "ttft_admit_p95_ms": (
            round(ttft_admit_p95, 3) if ttft_admit_p95 is not None else None
        ),
        "prefill_tok_s": prefill_tok_s,
        "total_completion_tokens": total_tokens,
        "successes": len(ok),
        "errors": concurrency - len(ok),
        "per_request": per_request,
    }


def _is_non_empty(value) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, dict)):
        return len(value) > 0
    return True


def validate_quality_json(text: str, required_keys):
    """Strictly parse the assistant content as one JSON object."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("empty response content")
    parsed = json.loads(text.strip())  # strict: no fence/prose stripping
    if not isinstance(parsed, dict):
        raise ValueError(f"expected JSON object, got {type(parsed).__name__}")
    missing = [key for key in required_keys if key not in parsed]
    empty = [key for key in required_keys
             if key in parsed and not _is_non_empty(parsed[key])]
    return parsed, missing, empty


def run_quality(base: str, args) -> dict:
    print("quality: 5 strict JSON tool-call prompts", flush=True)
    results = []
    passed_count = 0
    for case in QUALITY_CASES:
        messages = [{"role": "user", "content": case["prompt"]}]
        rec = {
            "name": case["name"],
            "required_keys": case["required_keys"],
            "passed": False,
        }
        try:
            quality_max_tokens = max(args.max_tokens, 2048)
            raw = stream_chat(base, args.model, messages, quality_max_tokens)
            text = raw["text"]
            rec.update(public_metrics(raw))
            rec["response_text"] = text
            try:
                parsed, missing, empty = validate_quality_json(text, case["required_keys"])
                rec["parsed"] = parsed
                rec["missing_keys"] = missing
                rec["empty_keys"] = empty
                rec["passed"] = not missing and not empty
                if missing:
                    rec["error"] = f"missing keys: {missing}"
                elif empty:
                    rec["error"] = f"empty keys: {empty}"
            except Exception as exc:
                rec["passed"] = False
                rec["error"] = f"{type(exc).__name__}: {exc}"
        except Exception as exc:
            rec["passed"] = False
            rec["error"] = f"{type(exc).__name__}: {exc}"
        if rec["passed"]:
            passed_count += 1
        results.append(rec)
        print(
            f"quality {case['name']} passed={rec['passed']} "
            f"error={rec.get('error')}",
            flush=True,
        )
    total = len(QUALITY_CASES)
    print(f"quality passed={passed_count}/{total}", flush=True)
    return {
        "mode": "quality",
        "passed": passed_count,
        "total": total,
        "score": f"{passed_count}/{total}",
        "results": results,
    }


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="Realistic coding-agent benchmark for llm-homelab serve.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--label", required=True, help="run label used in output paths")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8011)
    ap.add_argument("--model", default="qwen4_moe")
    ap.add_argument(
        "--model-path",
        default=os.path.expanduser("~/.cache/llm-homelab/qwen4-hf-q4pack"),
    )
    ap.add_argument("--lock", default="/tmp/llmh-pack.lock")
    ap.add_argument("--env", action="append", default=[], metavar="KEY=VALUE",
                    help="extra server env var (repeatable)")
    ap.add_argument("--no-start", action="store_true",
                    help="assume server is already running on host:port")
    ap.add_argument("--mode", choices=["session", "sessions", "batch", "quality", "all"],
                    default="session")
    ap.add_argument("--base-tokens", type=int, default=8192,
                    help="cold turn-1 prompt budget and batch prompt budget")
    ap.add_argument("--turns", type=int, default=8,
                    help="total session turns (turn 1 cold, rest warm)")
    ap.add_argument("--delta-tokens", type=int, default=800,
                    help="approximate tokens appended per warm turn")
    ap.add_argument("--max-tokens", type=int, default=256,
                    help="completion budget per session turn (ignored when --mixed is set)")
    ap.add_argument("--mixed", action="store_true",
                    help="use realistic per-turn output budget schedule matching agentsview pi usage")
    ap.add_argument("--sessions", type=int, default=3,
                    help="concurrent session clients for sessions mode")
    ap.add_argument("--concurrency", type=int, default=4,
                    help="parallel requests for batch mode")
    ap.add_argument("--batch-max-tokens", type=int, default=128,
                    help="completion budget per request in batch mode")
    ap.add_argument("--metrics-poll-s", type=float, default=0.0,
                    help="poll the server /metrics every N seconds during the run and "
                         "record peaks (0 = off)")
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    base = f"http://{args.host}:{args.port}/v1"
    output_path = f"/tmp/bench_coding_agent_{args.label}.json"
    result = {
        "label": args.label,
        "config": vars(args).copy(),
        "status": "running",
        "swap_before": swap_snapshot(),
    }
    started = time.perf_counter()
    proc = None
    poller = None
    try:
        if not args.no_start:
            proc = start_server(args)
            result["server_started"] = True
        else:
            result["server_started"] = False
            print(f"using existing server at {base}", flush=True)
        if args.metrics_poll_s > 0:
            poller = MetricsPoller(args.host, args.port, args.metrics_poll_s).start()
        sources = load_rust_sources()
        result["source_files_loaded"] = len(sources)
        modes = ["session", "batch", "quality"] if args.mode == "all" else [args.mode]
        for mode in modes:
            if mode == "session":
                result["session"] = run_session(base, args, sources)
            elif mode == "sessions":
                result["sessions"] = run_sessions(base, args, sources)
            elif mode == "batch":
                result["batch"] = run_batch(base, args, sources)
            elif mode == "quality":
                result["quality"] = run_quality(base, args)
        result["status"] = "ok"
    except Exception as exc:
        result["status"] = "error"
        result["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        after = swap_snapshot()
        result["swap_after"] = after
        used_before = result.get("swap_before", {}).get("used_mb")
        used_after = after.get("used_mb")
        swap_delta_mb = (
            round(used_after - used_before, 2)
            if used_before is not None and used_after is not None else None
        )
        result["swap_delta_mb"] = swap_delta_mb
        result["duration_s"] = round(time.perf_counter() - started, 3)
        if poller is not None:
            result["metrics"] = poller.stop()
            fw = (result["metrics"] or {}).get("final_waves") or {}
            if "batch" in result and fw.get("last_wave_prefill_tok_s") is not None:
                result["batch"]["prefill_tok_s"] = round(fw["last_wave_prefill_tok_s"], 1)
        if "session" in result:
            result["session"]["summary"] = summarize_session(
                result["session"].get("turns", []), swap_delta_mb)
        if proc is not None:
            stop_server(proc, args.label)
        result["server_stopped"] = proc is not None
        with open(output_path, "w", encoding="utf-8") as out:
            json.dump(result, out, indent=2)
        print(f"WROTE {output_path}", flush=True)


if __name__ == "__main__":
    main()
