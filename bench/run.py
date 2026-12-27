#!/usr/bin/env python3
"""Benchmark Ollama models on coding tasks: pass rate + speed. Usage: run.py model [model...]"""
import json, re, subprocess, sys, tempfile, time, urllib.request, os
sys.path.insert(0, os.path.dirname(__file__))
from tasks import TASKS

HOST = os.environ.get("OLLAMA_HOST_URL", "http://localhost:11434")
SYS = "Reply with ONLY one Python code block containing the complete solution, no explanation, no tests."

TEMP = float(os.environ.get("TEMP", "0.2")); THINK = os.environ.get("THINK", "0") == "1"
NCTX = int(os.environ.get("NCTX", "0")); SAMPLES = int(os.environ.get("SAMPLES", "3")); TAG = os.environ.get("TAG", "")

def chat(model, prompt):
    opts = {"temperature": TEMP, "num_predict": 8192 if THINK else 2048}
    if NCTX: opts["num_ctx"] = NCTX
    body = {"model": model, "stream": False, "think": THINK, "keep_alive": "10m",
            "options": opts,
            "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": prompt}]}
    req = urllib.request.Request(HOST + "/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=900))

def extract(text):
    m = re.findall(r"```(?:python|py)?\n(.*?)```", text, re.S)
    return max(m, key=len) if m else text

def check(code, test):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code + "\n\n" + test + "\n")
    try:
        r = subprocess.run([sys.executable, "-I", f.name], capture_output=True, timeout=20)
        return r.returncode == 0
    except subprocess.TimeoutExpired:
        return False
    finally:
        os.unlink(f.name)

def bench(model):
    chat(model, "Say hi")  # warm-up / load
    passed, toks, ev_ns, pe_toks, pe_ns, details = 0, 0, 0, 0, 0, {}
    for name, prompt, test in [t for t in TASKS for _ in range(SAMPLES)]:
        r = chat(model, prompt)
        ok = check(extract(r["message"]["content"]), test)
        passed += ok; details[name] = details.get(name, 0) + ok
        toks += r.get("eval_count", 0); ev_ns += r.get("eval_duration", 0)
        pe_toks += r.get("prompt_eval_count", 0); pe_ns += r.get("prompt_eval_duration", 0)
    return {"model": model + TAG, "cfg": {"temp": TEMP, "think": THINK, "num_ctx": NCTX, "samples": SAMPLES}, "pass": passed, "total": len(TASKS) * SAMPLES,
            "gen_tok_s": round(toks / (ev_ns / 1e9), 1) if ev_ns else 0,
            "prompt_tok_s": round(pe_toks / (pe_ns / 1e9), 1) if pe_ns else 0,
            "avg_out_tokens": round(toks / (len(TASKS) * SAMPLES)), "details": details}

if __name__ == "__main__":
    out = []
    for m in sys.argv[1:]:
        print("benchmarking", m, flush=True)
        try:
            res = bench(m)
        except Exception as e:
            res = {"model": m, "error": str(e)}
        print(json.dumps(res), flush=True)
        out.append(res)
        subprocess.run(["ollama", "stop", m], capture_output=True)
    with open(os.path.join(os.path.dirname(__file__), "results.jsonl"), "a") as f:
        for r in out: f.write(json.dumps(r) + "\n")
