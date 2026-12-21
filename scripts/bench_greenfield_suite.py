#!/usr/bin/env python3
"""Multi-domain greenfield benchmark suite (5 domains) for local llm-homelab serve.

Domains: web, design2code (reference image), svg, game, spec_code (real unit tests).
Visual domains (web/design2code/svg/game) are scored by an Analyze-then-Judge VLM
pass that uses the server's ``response_format: {"type": "json_object"}`` support.

Harnesses:
  direct    - HTTP streaming chat/completions against the local server.
  pi        - headless ``pi`` agent in a dedicated temp workspace.
  opencode  - adapter stub for ``opencode run`` (clear error dict if unavailable).

Examples:
  python3 scripts/bench_greenfield_suite.py --harness direct --effort low
  python3 scripts/bench_greenfield_suite.py --suite web,svg --effort high
  python3 scripts/bench_greenfield_suite.py --harness pi --pi-model llmh/qwen4-mtplx
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import subprocess
import tempfile
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
VISUAL_DOMAINS = {"web", "design2code", "svg", "game"}
EFFORT_MAX_TOKENS = {"off": 8192, "low": 8192, "high": 16384, "xhigh": 24576}
PI_OUTPUT_FILE = {
    "web": "index.html",
    "design2code": "index.html",
    "game": "index.html",
    "svg": "art.svg",
    "spec_code": "lru_cache.py",
}


# --------------------------------------------------------------------------
# HTTP helpers
# --------------------------------------------------------------------------

def _post_json(base: str, body: dict, timeout: int = 600) -> dict:
    req = urllib.request.Request(
        f"{base.rstrip('/')}/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def stream_text(base: str, model: str, messages: list, max_tokens: int,
                temperature: float, effort: str) -> dict:
    """Streaming chat/completions request; returns text + token telemetry."""
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if effort == "off":
        body["enable_thinking"] = False
    else:
        body["reasoning_effort"] = effort
    req = urllib.request.Request(
        f"{base.rstrip('/')}/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first = None
    chunks: list[str] = []
    usage = None
    comp_events = 0
    with urllib.request.urlopen(req, timeout=900) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except Exception:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            delta = (obj.get("choices") or [{}])[0].get("delta") or {}
            txt = delta.get("content") or ""
            rtxt = delta.get("reasoning_content") or ""
            if txt or rtxt:
                if first is None:
                    first = time.perf_counter()
                comp_events += 1
            if txt:
                chunks.append(txt)
    t1 = time.perf_counter()
    ttft = (first - t0) if first else (t1 - t0)
    dec_s = (t1 - first) if first else 0.0
    out_toks = (usage or {}).get("completion_tokens") or comp_events
    reasoning_tokens = ((usage or {}).get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0
    content_tokens = max(0, out_toks - reasoning_tokens)
    text = "".join(chunks)
    return {
        "text": text,
        "wall_s": round(t1 - t0, 3),
        "ttft_s": round(ttft, 3),
        "tokens": out_toks,
        "reasoning_tokens": reasoning_tokens,
        "content_tokens": content_tokens,
        "tok_s": round(out_toks / dec_s, 1) if dec_s > 0 else 0.0,
        "truncated_empty": bool(out_toks >= max_tokens and not text.strip()),
        "usage": usage,
    }


def _data_uri(path: Path) -> str:
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def run_direct(base: str, model: str, task: dict, max_tokens: int,
               temperature: float, effort: str) -> dict:
    prompt = task["prompt"]
    ref = task.get("reference_image")
    if ref:
        ref_path = (REPO_ROOT / ref).resolve()
        if ref_path.exists():
            content = [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": _data_uri(ref_path)}},
            ]
        else:
            content = prompt
    else:
        content = prompt
    messages = [{"role": "user", "content": content}]
    try:
        return stream_text(base, model, messages, max_tokens, temperature, effort)
    except Exception as e:  # noqa: BLE001 - report, never crash the suite
        return {"text": "", "error": f"{type(e).__name__}: {e}", "wall_s": 0.0,
                "ttft_s": 0.0, "tokens": 0, "reasoning_tokens": 0,
                "content_tokens": 0, "tok_s": 0.0, "truncated_empty": True}


# --------------------------------------------------------------------------
# pi / opencode harnesses
# --------------------------------------------------------------------------

def _extract_pi_usage(stdout: str) -> dict:
    """Best-effort scan of pi JSONL stdout for usage telemetry; never crash."""
    usage = None
    comp = 0
    reasoning = 0
    candidates: list = []
    for line in stdout.splitlines():
        s = line.strip()
        if s.startswith("{") or s.startswith("["):
            try:
                candidates.append(json.loads(s))
            except Exception:
                pass
    try:
        candidates.append(json.loads(stdout))
    except Exception:
        pass

    def walk(o):
        nonlocal usage, comp, reasoning
        if isinstance(o, dict):
            u = o.get("usage")
            if isinstance(u, dict):
                usage = usage or u
            for key in ("completion_tokens", "output_tokens", "output"):
                v = o.get(key)
                if isinstance(v, (int, float)):
                    comp = max(comp, int(v))
            v = o.get("totalTokens")
            if isinstance(v, (int, float)):
                comp = max(comp, int(v))
            v = o.get("reasoning_tokens") or o.get("reasoning")
            if isinstance(v, (int, float)):
                reasoning = max(reasoning, int(v))
            d = o.get("completion_tokens_details")
            if isinstance(d, dict):
                v = d.get("reasoning_tokens")
                if isinstance(v, (int, float)):
                    reasoning = max(reasoning, int(v))
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    for c in candidates:
        walk(c)
    return {"usage": usage, "tokens": comp, "reasoning_tokens": reasoning}


def run_pi(pi_model: str, effort: str, task: dict, workspace: Path) -> dict:
    workspace.mkdir(parents=True, exist_ok=True)
    cmd = [
        "pi", "--print", "--no-session", "--no-extensions", "--no-mcp",
        "--no-skills", "--no-prompt-templates", "--no-context-files",
        "--mode", "json",
        "--model", pi_model,
        "--thinking", effort,
        "--tools", "read,write,edit,bash",
        task["prompt"],
    ]
    t0 = time.perf_counter()
    try:
        res = subprocess.run(cmd, cwd=str(workspace), capture_output=True,
                            text=True, timeout=900)
        rc, stdout, stderr = res.returncode, res.stdout, res.stderr
    except FileNotFoundError:
        return {"text": "", "error": "pi binary not found in PATH", "wall_s": 0.0,
                "ttft_s": None, "tokens": 0, "reasoning_tokens": 0,
                "content_tokens": 0, "tok_s": 0.0, "truncated_empty": True}
    except subprocess.TimeoutExpired as e:
        rc = 124
        stdout = e.stdout if isinstance(e.stdout, str) else (e.stdout or b"").decode("utf-8", "replace")
        stderr = e.stderr if isinstance(e.stderr, str) else (e.stderr or b"").decode("utf-8", "replace")
    wall = time.perf_counter() - t0

    out_name = PI_OUTPUT_FILE.get(task["domain"], "index.html")
    out_path = workspace / out_name
    text = out_path.read_text(encoding="utf-8") if out_path.exists() else ""
    telem = _extract_pi_usage(stdout)
    tokens = telem["tokens"]
    reasoning = telem["reasoning_tokens"]
    return {
        "text": text,
        "wall_s": round(wall, 3),
        "ttft_s": None,
        "tokens": tokens,
        "reasoning_tokens": reasoning,
        "content_tokens": max(0, tokens - reasoning),
        "tok_s": 0.0,
        "truncated_empty": bool(not text.strip()),
        "usage": telem["usage"],
        "returncode": rc,
        "stderr_tail": (stderr or "")[-400:],
        "output_file": out_name,
    }


def run_opencode(prompt: str, workspace: Path) -> dict:
    """Adapter stub: invoke `opencode run` if the binary is available."""
    try:
        probe = subprocess.run(["opencode", "--version"], capture_output=True,
                               text=True, timeout=30)
        if probe.returncode != 0:
            return {"text": "", "error": f"opencode --version failed rc={probe.returncode}: {probe.stderr[-200:]}",
                    "wall_s": 0.0, "ttft_s": None, "tokens": 0, "reasoning_tokens": 0,
                    "content_tokens": 0, "tok_s": 0.0, "truncated_empty": True}
    except FileNotFoundError:
        return {"text": "", "error": "opencode binary not found in PATH", "wall_s": 0.0,
                "ttft_s": None, "tokens": 0, "reasoning_tokens": 0,
                "content_tokens": 0, "tok_s": 0.0, "truncated_empty": True}
    except subprocess.TimeoutExpired:
        return {"text": "", "error": "opencode --version timed out", "wall_s": 0.0,
                "ttft_s": None, "tokens": 0, "reasoning_tokens": 0,
                "content_tokens": 0, "tok_s": 0.0, "truncated_empty": True}

    workspace.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    try:
        res = subprocess.run(["opencode", "run", prompt], cwd=str(workspace),
                             capture_output=True, text=True, timeout=900)
        rc, stdout, stderr = res.returncode, res.stdout, res.stderr
    except subprocess.TimeoutExpired:
        rc, stdout, stderr = 124, "", "timeout"
    wall = time.perf_counter() - t0
    if rc != 0:
        return {"text": "", "error": f"opencode run failed rc={rc}: {stderr[-300:]}",
                "wall_s": round(wall, 3), "ttft_s": None, "tokens": 0,
                "reasoning_tokens": 0, "content_tokens": 0, "tok_s": 0.0,
                "truncated_empty": True, "returncode": rc}
    # Best-effort: read the conventional output file if opencode wrote one.
    text = ""
    for name in ("index.html", "art.svg", "lru_cache.py"):
        p = workspace / name
        if p.exists():
            text = p.read_text(encoding="utf-8")
            break
    return {"text": text, "wall_s": round(wall, 3), "ttft_s": None,
            "tokens": 0, "reasoning_tokens": 0, "content_tokens": 0, "tok_s": 0.0,
            "truncated_empty": bool(not text.strip()), "returncode": rc,
            "stdout_tail": stdout[-400:]}


# --------------------------------------------------------------------------
# Deterministic verifiers
# --------------------------------------------------------------------------

def screenshot(html_path: Path, out_png: Path, width: int, height: int) -> bool:
    if not Path(CHROME).exists():
        print(f"WARN: Chrome not found at {CHROME}", flush=True)
        return False
    cmd = [
        CHROME, "--headless=new", "--disable-gpu", "--no-sandbox",
        "--hide-scrollbars",
        f"--window-size={width},{height}",
        f"--screenshot={out_png}",
        f"file://{html_path}",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        return False
    ok = res.returncode == 0 and out_png.exists() and out_png.stat().st_size > 1000
    if not ok:
        print(f"WARN: screenshot failed rc={res.returncode} err={res.stderr[:200]}", flush=True)
    return ok


def verify_html(text: str, markers: list) -> dict:
    bounds = bool(re.search(r"<!doctype\s+html", text, re.IGNORECASE)) and "</html>" in text
    missing = [m for m in markers if m not in text]
    return {"bounds_ok": bounds, "markers_missing": missing, "markers_ok": not missing}


def verify_svg(text: str, markers: list) -> dict:
    m = re.search(r"<svg\b.*</svg>", text, re.DOTALL | re.IGNORECASE)
    svg = m.group(0).strip() if m else ""
    xml_ok = False
    if svg:
        try:
            ET.fromstring(svg)
            xml_ok = True
        except ET.ParseError:
            xml_ok = False
    missing = [mk for mk in markers if mk not in text]
    return {"svg_found": bool(svg), "xml_ok": xml_ok,
            "markers_missing": missing, "markers_ok": not missing, "svg": svg}


def verify_spec_code(text: str, markers: list, test_code: str) -> dict:
    # Strip markdown fences and any leading prose; keep the Python module body.
    t = re.sub(r"```[a-zA-Z]*\n?", "", text)
    lines = [ln for ln in t.splitlines() if ln.strip()]
    start = 0
    for i, ln in enumerate(lines):
        if re.match(r"^\s*(import|from|class|def|#|@)", ln):
            start = i
            break
    code = "\n".join(lines[start:]).strip()
    missing = [mk for mk in markers if mk not in code]
    result = {"code_found": bool(code), "markers_missing": missing,
              "markers_ok": not missing, "pass": False, "stderr_tail": ""}
    if not code or not test_code:
        return result
    with tempfile.TemporaryDirectory(prefix="gf_spec_") as td:
        td_path = Path(td)
        (td_path / "lru_cache.py").write_text(code, encoding="utf-8")
        (td_path / "test_runner.py").write_text(test_code, encoding="utf-8")
        try:
            res = subprocess.run(["python3", "test_runner.py"], cwd=str(td_path),
                                 capture_output=True, text=True, timeout=30)
            result["pass"] = res.returncode == 0
            result["stderr_tail"] = (res.stderr or "")[-400:]
            result["stdout_tail"] = (res.stdout or "")[-200:]
        except subprocess.TimeoutExpired:
            result["stderr_tail"] = "test_runner.py timed out (30s)"
    return result


# --------------------------------------------------------------------------
# Analyze-then-Judge VLM scorer (visual domains only)
# --------------------------------------------------------------------------

def vlm_judge(base: str, model: str, candidate_png: Path, task: dict) -> dict:
    rubric = task.get("rubric") or []
    criteria_lines = "\n".join(
        f"- {c['name']}: fail if {c['fail_if']}" for c in rubric
    ) or "- visual_quality: fail if layout, contrast or completeness is poor"
    ref_path = None
    ref_rel = task.get("reference_image")
    if ref_rel:
        p = (REPO_ROOT / ref_rel).resolve()
        if p.exists():
            ref_path = p

    if ref_path:
        image_note = (
            "Image 1 is the REFERENCE design. Image 2 is the CANDIDATE render. "
            "Compare the candidate against the reference for layout, color palette "
            "and visual hierarchy fidelity."
        )
    else:
        image_note = "Image 1 is the CANDIDATE render to evaluate."

    prompt = (
        "You are a strict UI/visual QA judge. Analyze first, then judge.\n"
        f"{image_note}\n"
        f"Task: {task['prompt'][:300]}\n"
        f"Rubric criteria:\n{criteria_lines}\n\n"
        "Respond with ONLY valid JSON (no markdown) in this exact shape:\n"
        '{"analysis": "<2-4 sentences describing what you see>", '
        '"criteria": [{"name": "...", "pass": true/false, "note": "..."}], '
        '"pass": true/false, "score": <1-10>, "issues": ["..."]}\n'
        "Set pass=true only if score >= 7 and no rubric criterion fails."
    )

    content: list = [{"type": "text", "text": prompt}]
    if ref_path:
        content.append({"type": "image_url", "image_url": {"url": _data_uri(ref_path)}})
    content.append({"type": "image_url", "image_url": {"url": _data_uri(candidate_png)}})

    body = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 1536,
        "temperature": 0.0,
        "enable_thinking": False,
        "stream": False,
        "response_format": {"type": "json_object"},
    }
    t0 = time.perf_counter()
    try:
        obj = _post_json(base, body, timeout=300)
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"{type(e).__name__}: {e}", "wall_s": round(time.perf_counter() - t0, 2)}
    raw = (obj.get("choices") or [{}])[0].get("message", {}).get("content") or ""
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    parsed = None
    if m:
        try:
            parsed = json.loads(m.group(0))
        except Exception:
            parsed = None
    ok = isinstance(parsed, dict) and isinstance(parsed.get("pass"), bool)
    return {
        "ok": ok,
        "wall_s": round(time.perf_counter() - t0, 2),
        "raw": raw[:400],
        "parsed": parsed,
        "reference_attached": ref_path is not None,
    }


# --------------------------------------------------------------------------
# Suite runner
# --------------------------------------------------------------------------

def select_tasks(tasks: list, suite: str) -> list:
    if suite.strip().lower() == "all":
        return tasks
    wanted = {s.strip() for s in suite.split(",") if s.strip()}
    return [t for t in tasks if t["id"] in wanted or t["domain"] in wanted]


def run_task(task: dict, args, max_tokens: int, tmp_root: Path) -> dict:
    domain = task["domain"]
    tid = task["id"]
    result: dict = {"id": tid, "domain": domain}

    # 1. Generate via harness.
    ws = tmp_root / tid
    if args.harness == "direct":
        gen = run_direct(args.base, args.model, task, max_tokens, args.temperature, args.effort)
    elif args.harness == "pi":
        gen = run_pi(args.pi_model, args.effort, task, ws)
    else:
        gen = run_opencode(task["prompt"], ws)
    result["generation"] = {k: v for k, v in gen.items() if k != "usage"}
    result["generation"]["usage"] = gen.get("usage")
    text = gen.get("text", "")
    result["text_len"] = len(text)

    # 2. Deterministic verification.
    if domain in ("web", "design2code", "game"):
        ver = verify_html(text, task.get("required_markers", []))
        ws.mkdir(parents=True, exist_ok=True)
        html_path = ws / "index.html"
        html_path.write_text(text, encoding="utf-8")
        png = ws / "screenshot.png"
        ver["screenshot_ok"] = screenshot(html_path, png, 1280, 800) if ver["bounds_ok"] else False
        result["verification"] = ver
        result["screenshot"] = str(png) if ver.get("screenshot_ok") else None
    elif domain == "svg":
        ver = verify_svg(text, task.get("required_markers", []))
        ws.mkdir(parents=True, exist_ok=True)
        if ver["svg_found"]:
            html_path = ws / "index.html"
            html_path.write_text(
                "<!DOCTYPE html><html><head><meta charset='utf-8'></head>"
                "<body style='margin:0;background:#fff'>" + ver["svg"] + "</body></html>",
                encoding="utf-8")
            png = ws / "screenshot.png"
            ver["screenshot_ok"] = screenshot(html_path, png, 800, 600)
        else:
            ver["screenshot_ok"] = False
        result["verification"] = ver
        result["screenshot"] = str(ws / "screenshot.png") if ver.get("screenshot_ok") else None
    elif domain == "spec_code":
        ver = verify_spec_code(text, task.get("required_markers", []), task.get("test_code") or "")
        result["verification"] = ver
    else:
        result["verification"] = {"error": f"unknown domain {domain}"}

    # 3. Analyze-then-Judge scorer (VLM for visual domains, text judge for spec_code).
    if domain in VISUAL_DOMAINS and result.get("verification", {}).get("screenshot_ok"):
        result["judge"] = vlm_judge(args.base, args.model, Path(result["screenshot"]), task)
    elif domain in VISUAL_DOMAINS:
        result["judge"] = {"ok": False, "skipped": "no screenshot"}
    elif domain == "spec_code":
        result["judge"] = text_judge(args.base, args.model, text, task, result.get("verification", {}))

    # 4. Aggregate pass.
    ver = result.get("verification", {})
    det_pass = bool(ver.get("markers_ok") and (
        ver.get("bounds_ok", True) and ver.get("xml_ok", True) and ver.get("pass", True)))
    judge = result.get("judge") or {}
    result["pass"] = {
        "deterministic": det_pass,
        "judge": bool(judge.get("parsed", {}).get("pass")) if judge.get("ok") else None,
    }
    return result


def text_judge(base: str, model: str, code_text: str, task: dict, det_ver: dict) -> dict:
    """Analyze-then-Judge code quality scorer for spec_code tasks."""
    rubric = task.get("rubric") or []
    rubric_lines = "\n".join(
        f"- {c['name']}: FAIL if {c['fail_if']}" for c in rubric
    ) or "- code_quality: FAIL if buggy, non-idiomatic, or violates the spec."
    prompt = (
        "You are a senior software engineer acting as a strict code judge.\n"
        "Follow Analyze-then-Judge:\n"
        "1. First write a concise `analysis` covering algorithmic complexity, edge cases, and readability.\n"
        "2. Then score each rubric criterion strictly using the provided evidence.\n"
        "Respond ONLY with valid JSON:\n"
        '{"analysis": "...", "criteria": [{"name": "...", "pass": true/false, "reason": "..."}], '
        '"pass": true/false, "score": 1-10, "issues": ["..."]}\n'
        "Criteria for pass=true: all rubric criteria pass AND score >= 7.\n\n"
        f"Deterministic test result: pass={det_ver.get('pass')}, "
        f"stdout={str(det_ver.get('stdout_tail', '')).strip()!r}, "
        f"stderr={str(det_ver.get('stderr_tail', '')).strip()!r}\n\n"
        f"Rubric:\n{rubric_lines}\n\n"
        f"Task spec:\n{task.get('prompt', '')}\n\n"
        f"Candidate code:\n{code_text}"
    )
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 1024,
        "temperature": 0.0,
        "enable_thinking": False,
        "stream": False,
        "response_format": {"type": "json_object"},
    }
    t0 = time.perf_counter()
    try:
        obj = _post_json(base, body, timeout=180)
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "wall_s": round(time.perf_counter() - t0, 2), "error": str(e)}
    dt = time.perf_counter() - t0
    raw = (((obj.get("choices") or [{}])[0].get("message") or {}).get("content")) or ""
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    parsed = None
    if m:
        try:
            parsed = json.loads(m.group(0))
        except Exception:
            parsed = None
    ok = isinstance(parsed, dict) and isinstance(parsed.get("pass"), bool)
    return {
        "ok": ok,
        "wall_s": round(dt, 2),
        "raw": raw[:400],
        "parsed": parsed,
    }


def print_summary(results: list) -> None:
    hdr = f"{'id':<16} {'domain':<12} {'det':<5} {'judge':<6} {'score':<6} {'tok':<7} {'wall_s':<7}"
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        gen = r.get("generation", {})
        judge = r.get("judge") or {}
        parsed = judge.get("parsed") or {}
        score = parsed.get("score", "-")
        jp = r["pass"].get("judge")
        jp_s = "-" if jp is None else ("PASS" if jp else "FAIL")
        det_s = "PASS" if r["pass"].get("deterministic") else "FAIL"
        print(f"{r['id']:<16} {r['domain']:<12} {det_s:<5} {jp_s:<6} {str(score):<6} "
              f"{str(gen.get('tokens', 0)):<7} {str(gen.get('wall_s', 0)):<7}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-domain greenfield benchmark suite")
    ap.add_argument("--base", default="http://127.0.0.1:8011/v1")
    ap.add_argument("--model", default="qwen4_moe")
    ap.add_argument("--harness", choices=["direct", "pi", "opencode"], default="direct")
    ap.add_argument("--effort", choices=["off", "low", "high", "xhigh"], default="low")
    ap.add_argument("--suite", default="all", help="comma-separated task IDs or domains, or 'all'")
    ap.add_argument("--max-tokens", type=int, default=0,
                    help="0 = auto by effort (off/low 8192, high 16384, xhigh 24576)")
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--pi-model", default="llmh/qwen4-mtplx")
    ap.add_argument("--tasks-file", default="bench/greenfield/tasks.json")
    ap.add_argument("--out", default="", help="default /tmp/greenfield_suite_{harness}_{effort}.json")
    args = ap.parse_args()

    max_tokens = args.max_tokens if args.max_tokens > 0 else EFFORT_MAX_TOKENS[args.effort]
    tasks_path = (REPO_ROOT / args.tasks_file) if not Path(args.tasks_file).is_absolute() else Path(args.tasks_file)
    tasks = json.loads(tasks_path.read_text(encoding="utf-8"))
    selected = select_tasks(tasks, args.suite)
    if not selected:
        raise SystemExit(f"no tasks matched --suite {args.suite!r}")

    out_path = Path(args.out) if args.out else Path(f"/tmp/greenfield_suite_{args.harness}_{args.effort}.json")

    print(f"greenfield suite: {len(selected)} task(s) | harness={args.harness} effort={args.effort} "
          f"max_tokens={max_tokens} temperature={args.temperature}", flush=True)

    results = []
    artifacts_root = Path(f"/tmp/greenfield_suite_{args.harness}_{args.effort}_artifacts")
    artifacts_root.mkdir(parents=True, exist_ok=True)
    for task in selected:
        t0 = time.perf_counter()
        print(f"[run] {task['id']} ({task['domain']}) ...", flush=True)
        try:
            r = run_task(task, args, max_tokens, artifacts_root)
        except Exception as e:  # noqa: BLE001 - one bad task must not kill the suite
            r = {"id": task["id"], "domain": task["domain"], "error": f"{type(e).__name__}: {e}",
                 "pass": {"deterministic": False, "judge": None}}
        r["task_wall_s"] = round(time.perf_counter() - t0, 2)
        results.append(r)
        print(f"[done] {task['id']}: det={r['pass'].get('deterministic')} "
              f"judge={r['pass'].get('judge')}", flush=True)

    print_summary(results)
    payload = {
        "meta": {
            "harness": args.harness, "effort": args.effort, "model": args.model,
            "base": args.base, "max_tokens": max_tokens, "temperature": args.temperature,
            "suite": args.suite, "pi_model": args.pi_model,
            "tasks_file": str(tasks_path),
        },
        "results": results,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nfull JSON written to {out_path}", flush=True)


if __name__ == "__main__":
    main()
