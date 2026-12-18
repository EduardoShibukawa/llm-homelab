#!/usr/bin/env python3
"""Decode bench client (T-IDX protocol) for the llm-homelab Rust server.

Start the server separately (under lockf, AC power), e.g.:

  lockf -k /tmp/llmh-pack.lock env LLMH_BACKEND=metal LLMH_QSA_INDEXER=1 \
    LLMH_KV_CAP=32768 LLMH_PACK=$HOME/.cache/llm-homelab/pack-aligned \
    LLMH_BIND=127.0.0.1:8099 ./engine/target/release/serve

Then:

  python3 bench/decode_bench/run_decode.py --port 8099 --ctx 1k 8k 32k \
    --runs 3 --warmup 1 --out /path/result.json

Metric: decode_tok_s = (completion_tokens - 1) / (t_last_token - t_first_token),
SSE stream, temperature 0, thinking off, max_tokens 64. A short random nonce is
prepended to every request so the prefix cache never serves a repeated prompt.
With --nonce-seed, the nonce is deterministic and can be paired across A/B arms.
"""
import argparse
import csv
import json
import os
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))
PACK_LOCK = "/tmp/llmh-pack.lock"
PROMPTS = {
    "1k": "decode_1k.txt",
    "8k": "prefill_8k.txt",
    "32k": "prefill_32k.txt",
}


class PowerGuardError(RuntimeError):
    """Raised before measurement when the benchmark host is not on AC."""


def detect_power(pmset_output):
    """Classify `pmset -g batt` output; kept pure for injected-input tests."""
    if "AC Power" in pmset_output:
        return "AC Power"
    if "Battery Power" in pmset_output:
        return "Battery Power"
    return "Unknown"


def require_ac_power(pmset_output=None):
    """Return the current power source or abort with an actionable error."""
    if pmset_output is None:
        try:
            completed = subprocess.run(
                ["pmset", "-g", "batt"],
                check=True,
                capture_output=True,
                text=True,
            )
        except (OSError, subprocess.CalledProcessError) as exc:
            raise PowerGuardError(
                "ERROR: benchmark requires AC power; could not read pmset -g batt"
            ) from exc
        pmset_output = completed.stdout

    power = detect_power(pmset_output)
    if power != "AC Power":
        raise PowerGuardError(
            "ERROR: benchmark requires AC power "
            f"(pmset -g batt reported {power!r}); reconnect AC power and retry"
        )
    return power


def git_head():
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        return None, f"could not read git rev-parse HEAD: {exc}"
    return completed.stdout.strip(), None


def pack_lock_state():
    """Report whether this process owns the pack lock and list holder PIDs."""
    try:
        completed = subprocess.run(
            ["lsof", "-t", PACK_LOCK],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError as exc:
        return {
            "path": PACK_LOCK,
            "held": False,
            "held_by_process": False,
            "holder_pids": [],
        }, f"could not inspect {PACK_LOCK}: {exc}"

    pids = sorted({int(line) for line in completed.stdout.splitlines() if line.strip().isdigit()})
    return {
        "path": PACK_LOCK,
        "held": bool(pids),
        "held_by_process": os.getpid() in pids,
        "holder_pids": pids,
    }, None


class GpuFreqSampler:
    """Run the no-root IOReport sampler and summarize active GPU clock."""

    def __init__(self, script):
        self.script = script
        self.process = None
        self.csv_path = None
        self.warning = None

    def start(self):
        if not os.path.isfile(self.script):
            self.warning = f"GPU frequency sampler unavailable: {self.script} not found"
            return
        fd, self.csv_path = tempfile.mkstemp(prefix="llmh-gpufreq-", suffix=".csv")
        os.close(fd)
        try:
            self.process = subprocess.Popen(
                [sys.executable, self.script, self.csv_path, "250"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            )
        except OSError as exc:
            self.warning = f"GPU frequency sampler could not start: {exc}"
            self.process = None

    def stop(self, measured_windows):
        if self.process is None:
            return None, None, self.warning
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
        stderr = self.process.stderr.read().strip() if self.process.stderr else ""
        if self.process.returncode not in (0, -15) and stderr:
            self.warning = f"GPU frequency sampler exited {self.process.returncode}: {stderr}"

        mhz_mean, active_frac = summarize_gpu_frequency(self.csv_path, measured_windows)
        if mhz_mean is None and self.warning is None:
            self.warning = "GPU frequency sampler produced no active samples"
        try:
            if self.csv_path:
                os.remove(self.csv_path)
        except OSError:
            pass
        return mhz_mean, active_frac, self.warning


def summarize_gpu_frequency(csv_path, measured_windows):
    """Return (MHz mean weighted by active fraction, mean active fraction)."""
    if not csv_path or not os.path.isfile(csv_path):
        return None, None
    samples = []
    try:
        with open(csv_path, newline="") as handle:
            for row in csv.reader(handle):
                if len(row) < 3 or not row[0].isdigit():
                    continue
                timestamp_ms = float(row[0])
                if measured_windows and not any(
                    start_ms <= timestamp_ms <= end_ms for start_ms, end_ms in measured_windows
                ):
                    continue
                active_pct = float(row[1])
                mhz = float(row[2])
                if active_pct >= 0.0 and mhz >= 0.0:
                    samples.append((active_pct, mhz))
    except (OSError, ValueError):
        return None, None
    if not samples:
        return None, None

    active_weight = sum(active_pct for active_pct, _ in samples)
    if active_weight <= 0.0:
        return None, 0.0
    mhz_mean = sum(mhz * active_pct for active_pct, mhz in samples) / active_weight
    active_frac = active_weight / (len(samples) * 100.0)
    return mhz_mean, active_frac


def request_nonce(seed, ctx, index):
    """Return a random nonce or a deterministic context/request nonce."""
    if seed is None:
        return f"[{uuid.uuid4().hex[:8]}]"
    return f"[{seed}{ctx}{index}]"


def one_request(url, prompt, max_tokens, timeout):
    body = {
        "model": "qwen4",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "enable_thinking": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    t0 = time.perf_counter()
    started_unix = time.time()
    t_first = t_last = None
    n_chunks = 0
    usage = None
    finish = None
    error = None
    text = []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            if ev.get("error"):
                error = ev["error"]
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                delta = (ch.get("delta") or {}).get("content")
                if delta:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    t_last = now
                    n_chunks += 1
                    text.append(delta)
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
    ct = (usage or {}).get("completion_tokens", n_chunks)
    pt = (usage or {}).get("prompt_tokens")
    dec = None
    if t_first is not None and t_last is not None and t_last > t_first and ct > 1:
        dec = (ct - 1) / (t_last - t_first)
    return {
        "started_at_unix": started_unix,
        "ended_at_unix": time.time(),
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "ttft_s": (t_first - t0) if t_first else None,
        "decode_tok_s": dec,
        "finish_reason": finish,
        "error": error,
        "text_head": "".join(text)[:160],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--ctx", nargs="+", default=["1k"], choices=list(PROMPTS))
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument(
        "--nonce-seed",
        help=(
            "use deterministic request nonces ([<seed><ctx><index>]); "
            "omit for the existing random nonce behavior"
        ),
    )
    ap.add_argument("--out")
    a = ap.parse_args()

    power = require_ac_power()
    started_at = datetime.now(timezone.utc).isoformat()
    head, head_warning = git_head()
    lock, lock_warning = pack_lock_state()
    warnings = [warning for warning in (head_warning, lock_warning) if warning]

    sampler = GpuFreqSampler(os.path.join(REPO_ROOT, "bench", "tools", "gpufreq.py"))
    sampler.start()
    url = f"http://{a.host}:{a.port}/v1/chat/completions"
    result = {
        "protocol": "T-IDX run_decode.py v1",
        "max_tokens": a.max_tokens,
        "nonce_seed": a.nonce_seed,
        "power": power,
        "valid": True,
        "started_at": started_at,
        "ended_at": None,
        "git_rev_parse_head": head,
        "hostname": socket.gethostname(),
        "pack_lock_held": lock["held"],
        "pack_lock_held_by_process": lock["held_by_process"],
        "pack_lock": lock,
        "gpu_mhz_active_mean": None,
        "gpu_active_frac": None,
        "warnings": warnings,
        "ctx": {},
    }

    measured_windows = []
    try:
        for ctx in a.ctx:
            with open(os.path.join(HERE, "prompts", PROMPTS[ctx])) as f:
                base = f.read()
            runs = []
            for i in range(a.warmup + a.runs):
                nonce = request_nonce(a.nonce_seed, ctx, i)
                prompt = f"{nonce} " + base
                r = one_request(url, prompt, a.max_tokens, a.timeout)
                r["nonce"] = nonce
                r["warmup"] = i < a.warmup
                runs.append(r)
                print(json.dumps({"ctx": ctx, **r}, ensure_ascii=False), flush=True)
            meas = [r for r in runs if not r["warmup"]]
            measured_windows.extend(
                (r["started_at_unix"] * 1000.0, r["ended_at_unix"] * 1000.0)
                for r in meas
            )
            dec = [r["decode_tok_s"] for r in meas if r["decode_tok_s"]]
            ttft = [r["ttft_s"] for r in meas if r["ttft_s"]]
            result["ctx"][ctx] = {
                "runs": runs,
                "median_decode_tok_s": statistics.median(dec) if dec else None,
                "median_ttft_s": statistics.median(ttft) if ttft else None,
                "all_ok": all(r["error"] is None and r["finish_reason"] == "length" for r in meas),
            }
            print(f"# {ctx}: median decode {result['ctx'][ctx]['median_decode_tok_s']} tok/s, "
                  f"median ttft {result['ctx'][ctx]['median_ttft_s']} s", flush=True)
    finally:
        mhz_mean, active_frac, sampler_warning = sampler.stop(measured_windows)
        result["gpu_mhz_active_mean"] = mhz_mean
        result["gpu_active_frac"] = active_frac
        if sampler_warning:
            result["warnings"].append(sampler_warning)
        result["ended_at"] = datetime.now(timezone.utc).isoformat()

    if a.out:
        with open(a.out, "w") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    try:
        main()
    except PowerGuardError as exc:
        print(exc, file=sys.stderr)
        sys.exit(2)
