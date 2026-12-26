#!/usr/bin/env python3
"""Run the 20-task code bench against our llmh serve (OpenAI-compatible).
Usage: run_llmh.py label [port] [samples] [tag]
"""
import json, os, sys, time, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tasks import TASKS
from run import SYS, extract, check

label = sys.argv[1] if len(sys.argv) > 1 else "llmh"
port = sys.argv[2] if len(sys.argv) > 2 else "8011"
S = int(sys.argv[3]) if len(sys.argv) > 3 else 1
TAG = sys.argv[4] if len(sys.argv) > 4 else ""
TEMP = float(os.environ.get("TEMP", "0.2"))
MODEL = os.environ.get("MODEL", "qwen4-mtplx")


def chat(p):
    body = {"model": MODEL, "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": p}], "temperature": TEMP, "max_tokens": 2048, "stream": False}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time(); r = json.load(urllib.request.urlopen(req, timeout=1800)); dt = time.time() - t0
    r["_dt"] = dt
    return r


chat("hi")  # warmup
passed = toks = 0; fails = []; gen_s = 0.0
for name, p, test in [t for t in TASKS for _ in range(S)]:
    r = chat(p); u = r.get("usage", {}); msg = r["choices"][0]["message"]
    code = extract(msg.get("content") or "")
    ok = check(code, test); passed += ok
    if not ok:
        fails.append(name)
        os.makedirs("llama_fails", exist_ok=True)
        open(f"llama_fails/{label}_{name}.txt", "w").write(f"finish={r['choices'][0].get('finish_reason')}\n\n{msg.get('content')}\n\n--- reasoning ---\n{msg.get('reasoning_content')}")
    ct = u.get("completion_tokens", 0); toks += ct; gen_s += r.get("_dt", 0)
    print(f"  {name}: {'ok' if ok else 'FAIL'} ({ct} tok, {r.get('_dt',0):.1f}s)", flush=True)

res = {"model": label + TAG, "pass": passed, "total": len(TASKS) * S, "gen_tok_s": round(toks / gen_s, 2) if gen_s else 0, "avg_out_tokens": round(toks / (len(TASKS) * S)) if S else 0, "failed": fails}
print(json.dumps(res)); open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_llama.jsonl"), "a").write(json.dumps(res) + "\n")
