#!/usr/bin/env python3
"""A/B TTFT+decode harness for local llm-homelab serve.

Starts ./engine/target/release/serve under lockf with caller-provided env,
warms up, runs N streamed chat requests, prints per-run metrics and summary.
Designed for per-change validation (GPU serialized via lockf).

Example:
  python3 scripts/ab_ttft.py --label off --port 8011 --runs 3 --prompt-tokens 8192
  python3 scripts/ab_ttft.py --label on  --port 8011 --runs 3 --prompt-tokens 8192 \
      --env LLMH_PREFILL_CHUNK_ADAPTIVE=1
"""
from __future__ import annotations
import argparse, json, os, signal, statistics, subprocess, sys, time, urllib.request

WORDS = ("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron "
         "pi rho sigma tau upsilon phi chi psi omega system model token context memory speed "
         "server batch stream cache layers attention experts router latency throughput quality ").split()

def build_prompt(n_tokens: int) -> str:
    out, i = [], 0
    while len(" ".join(out)) < n_tokens * 4:
        out.append(WORDS[i % len(WORDS)]); i += 1
    return " ".join(out)

def wait_ready(base: str, proc: subprocess.Popen, timeout_s: float = 300) -> None:
    deadline = time.time() + timeout_s
    url = base.rstrip('/') + '/models'
    while time.time() < deadline:
        if proc.poll() is not None:
            raise SystemExit(f"server exited early rc={proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(1)
    raise SystemExit("server not ready within timeout")

def one_run(base: str, model: str, prompt: str, max_tokens: int) -> dict:
    body = {"model": model, "messages":[{"role":"user","content":prompt}],
            "max_tokens": max_tokens, "temperature": 0.0, "stream": True}
    req = urllib.request.Request(base.rstrip('/') + '/chat/completions',
                                 json.dumps(body).encode(), {"Content-Type":"application/json"})
    t0 = time.perf_counter(); first=None; count=0; usage=None
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode('utf-8','replace').strip()
            if not line.startswith('data:'): continue
            d = line[5:].strip()
            if d == '[DONE]': break
            try: o = json.loads(d)
            except Exception: continue
            if o.get('usage'): usage = o['usage']
            delta = (o.get('choices',[{}])[0].get('delta') or {})
            txt = delta.get('content') or delta.get('reasoning_content') or ''
            if txt:
                if first is None: first = time.perf_counter()
                count += 1
    t1 = time.perf_counter()
    ttft = (first - t0) if first else (t1 - t0)
    dec = (t1 - first) if first else 0.0
    return {"ttft_s": ttft, "decode_tok_s": (count/dec if dec else 0.0),
            "tokens": count, "prompt_tokens": (usage or {}).get('prompt_tokens')}

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--label', required=True)
    ap.add_argument('--port', type=int, default=8011)
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--model-path', default=os.path.expanduser('~/.cache/llm-homelab/qwen4-hf-q4pack'))
    ap.add_argument('--model', default='qwen4_moe')
    ap.add_argument('--prompt-tokens', type=int, default=1024)
    ap.add_argument('--max-tokens', type=int, default=32)
    ap.add_argument('--runs', type=int, default=3)
    ap.add_argument('--warmup-tokens', type=int, default=16)
    ap.add_argument('--env', action='append', default=[], help='KEY=VALUE (repeatable)')
    ap.add_argument('--no-start', action='store_true', help='assume server already running')
    ap.add_argument('--lock', default='/tmp/llmh-pack.lock')
    args = ap.parse_args()

    base = f"http://{args.host}:{args.port}/v1"
    proc = None
    if not args.no_start:
        env = os.environ.copy()
        # defaults aligned with Makefile serve preset
        env.update({
            'LLMH_BACKEND':'metal', 'LLMH_BIND': f"{args.host}:{args.port}",
            'LLMH_QSA_INDEXER':'1', 'LLMH_MTP_DEPTH':'3', 'LLMH_MTP_ADAPTIVE':'1',
            'LLMH_LOOKUP_DRAFT':'1', 'LLMH_PREFIX_CACHE':'exact', 'LLMH_PREFIX_CACHE_SLOTS':'16',
            'LLMH_PREFIX_CACHE_MAX_MB':'2048', 'LLMH_MAX_QUEUE':'32', 'LLMH_BATCH_DECODE':'0',
            'LLMH_PREFILL_PATH':'batched',
        })
        for kv in args.env:
            k, _, v = kv.partition('=')
            if not _: raise SystemExit(f"bad --env {kv!r}")
            env[k] = v
        cmd = ['lockf','-k',args.lock,'./engine/target/release/serve','--model',args.model_path]
        log = open(f'/tmp/ab_ttft_{args.label}.log','w')
        proc = subprocess.Popen(cmd, cwd=os.getcwd(), env=env, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
        print(f"started {args.label} pid={proc.pid} port={args.port}", flush=True)
        wait_ready(base, proc)
        print(f"ready {args.label}", flush=True)
    try:
        prompt = build_prompt(args.prompt_tokens)
        # warmup (short)
        one_run(base, args.model, "warmup hello", args.warmup_tokens)
        results = []
        for i in range(args.runs):
            r = one_run(base, args.model, prompt, args.max_tokens)
            r['run'] = i; r['label'] = args.label
            print(f"{args.label} run{i} ttft={r['ttft_s']:.3f}s decode={r['decode_tok_s']:.1f}tok/s tokens={r['tokens']} pt={r['prompt_tokens']}", flush=True)
            results.append(r)
        summary = {
            'label': args.label,
            'prompt_tokens_target': args.prompt_tokens,
            'runs': args.runs,
            'ttft_s_mean': round(statistics.mean(r['ttft_s'] for r in results), 4),
            'ttft_s_median': round(statistics.median(r['ttft_s'] for r in results), 4),
            'decode_tok_s_mean': round(statistics.mean(r['decode_tok_s'] for r in results), 2),
            'per_run': results,
        }
        print('SUMMARY ' + json.dumps(summary), flush=True)
        with open(f'/tmp/ab_ttft_{args.label}.summary.json','w') as sf:
            json.dump(summary, sf, indent=2)
    finally:
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except Exception:
                proc.send_signal(signal.SIGTERM)
            try: proc.wait(timeout=10)
            except Exception:
                try: os.killpg(proc.pid, signal.SIGKILL)
                except Exception: proc.kill()
            # ensure port is free
            time.sleep(1)
            print(f"stopped {args.label}", flush=True)

if __name__ == '__main__':
    main()
