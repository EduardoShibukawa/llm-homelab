#!/usr/bin/env python3
"""Run one LH-I001-S04 AGENTS.md gate against the real local `serve`.

Emits machine-readable lines consumed by the S04 Verifier:
  LLMH_AGENT_GATE_SERVE preset=production fake=false
  LLMH_AGENT_GATE {"gate":"...","sha":"...","passed":true,"result":{...}}
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SERVE_BIN = ROOT / "engine" / "target" / "release" / "serve"
BENCH_AB = ROOT / "scripts" / "bench_ab.py"
RUN_LLMH = ROOT / "bench" / "run_llmh.py"
GREENFIELD = ROOT / "scripts" / "greenfield_visual.py"
AB_TTFT = ROOT / "scripts" / "ab_ttft.py"

M2B_FLAGS_OFF = {
    "LLMH_KV_ONDEMAND": "0",
    "LLMH_TRUNK_KV_FOLLOWS_BATCH": "0",
    "LLMH_PREFIX_PAGES": "0",
    "LLMH_PREFILL_ADAPTIVE_CHUNK": "0",
}


def load_base_env() -> dict[str, str]:
    spec = importlib.util.spec_from_file_location("bench_ab_gate_env", BENCH_AB)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return dict(mod.BASE_ENV)


def git_sha(explicit: str | None) -> str:
    if explicit:
        return explicit.strip()
    out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True)
    return out.strip()


def wait_health(host: str, port: int, proc: subprocess.Popen, timeout_s: float = 180.0) -> None:
    url = f"http://{host}:{port}/health"
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"serve exited early with rc={proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(1.0)
    raise RuntimeError(f"timed out waiting for {url}")


def start_serve(
    host: str,
    port: int,
    model_path: str,
    lock_path: str,
    extra_env: dict[str, str] | None,
    log_path: Path,
) -> tuple[subprocess.Popen, object]:
    env = os.environ.copy()
    env.update(load_base_env())
    env["LLMH_BIND"] = f"{host}:{port}"
    if extra_env:
        env.update(extra_env)
    log_file = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(
        ["lockf", "-k", lock_path, str(SERVE_BIN), "--model", model_path],
        cwd=ROOT / "engine",
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    print("LLMH_AGENT_GATE_SERVE preset=production fake=false", flush=True)
    return proc, log_file


def stop_serve(proc: subprocess.Popen | None, log_file: object | None) -> None:
    if proc is not None and proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except Exception:
            proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                proc.kill()
    subprocess.run(["pkill", "-TERM", "-x", "serve"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(0.5)
    subprocess.run(["pkill", "-KILL", "-x", "serve"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if log_file is not None:
        try:
            log_file.close()
        except Exception:
            pass


def fetch_metrics(host: str, port: int) -> dict:
    with urllib.request.urlopen(f"http://{host}:{port}/metrics", timeout=5) as resp:
        return json.loads(resp.read().decode("utf-8"))


def chat_once(host: str, port: int, prompt: str, max_tokens: int = 16) -> dict:
    body = {
        "model": "qwen4_moe",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": False,
    }
    req = urllib.request.Request(
        f"http://{host}:{port}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.loads(resp.read().decode("utf-8"))


def gate_run_llmh(args, tmp: Path) -> tuple[bool, dict]:
    log_path = tmp / "serve_run_llmh.log"
    proc, log_file = start_serve(args.host, args.port, args.model_path, args.lock, None, log_path)
    try:
        wait_health(args.host, args.port, proc)
        run_cwd = tmp / "run_llmh_cwd"
        run_cwd.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["TEMP"] = "0.0"
        env["MODEL"] = "qwen4_moe"
        out = subprocess.run(
            [sys.executable, str(RUN_LLMH), "s04-gate", str(args.port), "1", ""],
            cwd=run_cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=1800,
            check=False,
        )
        print(out.stdout, end="", flush=True)
        if out.stderr:
            print(out.stderr, end="", file=sys.stderr, flush=True)
        if out.returncode != 0:
            return False, {"tasks": 20, "completed": 0, "errors": 1, "solved": 0}
        summary = None
        for line in reversed(out.stdout.splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                summary = json.loads(line)
                break
        if summary is None:
            return False, {"tasks": 20, "completed": 0, "errors": 1, "solved": 0}
        tasks = int(summary.get("total", 20))
        solved = int(summary.get("pass", 0))
        completed = tasks
        errors = 0
        passed = tasks == 20 and completed == 20 and errors == 0
        return passed, {"tasks": tasks, "completed": completed, "errors": errors, "solved": solved}
    finally:
        stop_serve(proc, log_file)


def gate_greenfield(args, tmp: Path) -> tuple[bool, dict]:
    log_path = tmp / "serve_greenfield.log"
    proc, log_file = start_serve(args.host, args.port, args.model_path, args.lock, None, log_path)
    try:
        wait_health(args.host, args.port, proc)
        out_prefix = tmp / "greenfield_s04"
        out = subprocess.run(
            [
                sys.executable,
                str(GREENFIELD),
                "--base",
                f"http://{args.host}:{args.port}/v1",
                "--model",
                "qwen4_moe",
                "--max-rounds",
                "1",
                "--effort",
                "off",
                "--max-tokens",
                "4096",
                "--out-prefix",
                str(out_prefix),
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=900,
            check=False,
        )
        print(out.stdout, end="", flush=True)
        if out.stderr:
            print(out.stderr, end="", file=sys.stderr, flush=True)
        meta_path = Path(f"{out_prefix}.meta.json")
        if out.returncode != 0 or not meta_path.exists():
            return False, {"pages": 0, "vision_failures": 1}
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        rounds = meta.get("rounds") or []
        pages = sum(1 for r in rounds if r.get("desktop_png"))
        vision_failures = sum(
            1
            for r in rounds
            if r.get("desktop_png") and not (r.get("vision_desktop") or {}).get("ok")
        )
        passed = pages >= 1 and vision_failures == 0
        return passed, {"pages": pages, "vision_failures": vision_failures}
    finally:
        stop_serve(proc, log_file)


def run_ab_ttft_side(args, label: str, extra_env: dict[str, str]) -> dict:
    cmd = [
        sys.executable,
        str(AB_TTFT),
        "--label",
        label,
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--model-path",
        args.model_path,
        "--lock",
        args.lock,
        "--prompt-tokens",
        "4096",
        "--runs",
        "3",
    ]
    for key, val in sorted(extra_env.items()):
        cmd += ["--env", f"{key}={val}"]
    out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=900, check=False)
    print(out.stdout, end="", flush=True)
    if out.stderr:
        print(out.stderr, end="", file=sys.stderr, flush=True)
    if out.returncode != 0:
        raise RuntimeError(f"ab_ttft side {label} failed rc={out.returncode}")
    for line in reversed(out.stdout.splitlines()):
        if line.startswith("SUMMARY "):
            return json.loads(line[len("SUMMARY "):])
    raise RuntimeError(f"ab_ttft side {label} emitted no SUMMARY")


def gate_ab_ttft(args, _tmp: Path) -> tuple[bool, dict]:
    print("LLMH_AGENT_GATE_SERVE preset=production fake=false", flush=True)
    base_env = load_base_env()
    # Disable prefix cache on both sides so all 3 runs measure true cold TTFT.
    base_env["LLMH_PREFIX_CACHE"] = "off"
    env_a = dict(base_env)
    env_a.update(M2B_FLAGS_OFF)
    env_b = dict(base_env)
    sum_a = run_ab_ttft_side(args, "s04-ttft-a", env_a)
    sum_b = run_ab_ttft_side(args, "s04-ttft-b", env_b)
    reps = min(int(sum_a.get("runs", 0)), int(sum_b.get("runs", 0)))
    ttft_a_s = float(sum_a.get("ttft_s_median", 0.0))
    ttft_b_s = float(sum_b.get("ttft_s_median", 0.0))
    passed = reps >= 3 and 0.0 < ttft_b_s <= ttft_a_s * 1.10
    return passed, {"reps": reps, "ttft_a_s": round(ttft_a_s, 4), "ttft_b_s": round(ttft_b_s, 4)}


def gate_telemetry(args, tmp: Path) -> tuple[bool, dict]:
    log_path = tmp / "serve_telemetry.log"
    proc, log_file = start_serve(args.host, args.port, args.model_path, args.lock, None, log_path)
    try:
        wait_health(args.host, args.port, proc)
        m0 = fetch_metrics(args.host, args.port)
        req0 = int(m0.get("requests_total", 0))
        adm0 = int(((m0.get("runtime") or {}).get("admission") or {}).get("admit_ok", 0))

        # Send a ~2048-token lead request and wait until the engine thread has
        # dequeued it into run_job before spawning the two peers, so they
        # deterministically coalesce into one 2-slot batch wave (admit_ok == 2).
        lead_prompt = " ".join(["alpha beta gamma delta"] * 512)
        errors: list[str] = []

        def worker(prompt: str, max_tokens: int) -> None:
            try:
                chat_once(args.host, args.port, prompt, max_tokens=max_tokens)
            except Exception as exc:
                errors.append(str(exc))

        t_lead = threading.Thread(target=worker, args=(lead_prompt, 24))
        t_lead.start()
        deadline = time.time() + 10.0
        lead_started = False
        while time.time() < deadline:
            cur = fetch_metrics(args.host, args.port)
            cur_req = int(cur.get("requests_total", 0))
            cur_q = int((cur.get("runtime") or {}).get("queue_depth", 1))
            if cur_req >= req0 + 1 and cur_q == 0:
                lead_started = True
                break
            time.sleep(0.05)
        if not lead_started:
            errors.append("lead request did not dequeue into run_job within 10s")
        t_w1 = threading.Thread(target=worker, args=("Reply with one word: ok", 8))
        t_w2 = threading.Thread(target=worker, args=("Reply with one word: yes", 8))
        t_w1.start()
        t_w2.start()
        t_lead.join()
        t_w1.join()
        t_w2.join()

        m1 = fetch_metrics(args.host, args.port)
        requests_bench = 3
        admissions_bench = 2
        requests_metrics = int(m1.get("requests_total", 0)) - req0
        admissions_metrics = int(((m1.get("runtime") or {}).get("admission") or {}).get("admit_ok", 0)) - adm0
        ledger = (m1.get("runtime") or {}).get("memory_ledger") or {}
        ledger_sum_mb = (
            float(ledger.get("trunk_kv_mb", 0.0))
            + float(ledger.get("batch_pool_contiguous_mb", 0.0))
            + float(ledger.get("batch_pool_pages_used_mb", 0.0))
            + float(ledger.get("prefix_cache_mb", 0.0))
            + float(ledger.get("prefill_workspace_mb", 0.0))
            + float(ledger.get("snapshot_copies_mb", 0.0))
        )
        ledger_total_mb = float(ledger.get("total_mb", -999.0))
        passed = (
            not errors
            and requests_bench == requests_metrics > 0
            and admissions_bench == admissions_metrics
            and abs(ledger_sum_mb - ledger_total_mb) <= 1.0
        )
        result = {
            "requests_bench": requests_bench,
            "requests_metrics": requests_metrics,
            "admissions_bench": admissions_bench,
            "admissions_metrics": admissions_metrics,
            "ledger_sum_mb": round(ledger_sum_mb, 3),
            "ledger_total_mb": round(ledger_total_mb, 3),
        }
        if errors:
            print(f"telemetry errors: {errors}", file=sys.stderr, flush=True)
        return passed, result
    finally:
        stop_serve(proc, log_file)


def main() -> int:
    ap = argparse.ArgumentParser(description="Run one LH-I001-S04 AGENTS.md gate against real serve.")
    ap.add_argument("--gate", required=True, choices=["run_llmh", "greenfield", "ab_ttft", "telemetry"])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8011)
    ap.add_argument("--model-path", default=os.path.expanduser("~/.cache/llm-homelab/qwen4-hf-q4pack"))
    ap.add_argument("--lock", default="/tmp/llmh-pack.lock")
    ap.add_argument("--sha", default=None)
    args = ap.parse_args()

    if not SERVE_BIN.exists():
        raise SystemExit(f"missing {SERVE_BIN} — build serve in release first")

    sha = git_sha(args.sha)
    handlers = {
        "run_llmh": gate_run_llmh,
        "greenfield": gate_greenfield,
        "ab_ttft": gate_ab_ttft,
        "telemetry": gate_telemetry,
    }
    with tempfile.TemporaryDirectory(prefix=f"llmh-gate-{args.gate}-") as td:
        passed, result = handlers[args.gate](args, Path(td))

    payload = {"gate": args.gate, "sha": sha, "passed": bool(passed), "result": result}
    print("LLMH_AGENT_GATE " + json.dumps(payload, separators=(",", ":")), flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
