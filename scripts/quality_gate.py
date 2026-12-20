#!/usr/bin/env python3
"""Quality gate (Nibbler-style, practical): greedy top1/text agreement + bootstrap.

Modes:
  capture --out ref.jsonl --port 8011 --prompts prompts.txt
  compare --ref ref.jsonl --cand cand.jsonl [--min-top1 0.99]

If --port/--model are given to compare, it captures candidate on the fly.
Prompts file: one prompt per line (blank/# ignored).
"""
from __future__ import annotations
import argparse, json, os, random, statistics, time, urllib.request


def load_prompts(path: str) -> list[str]:
    out = []
    for line in open(path):
        line = line.rstrip('\n')
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        out.append(line)
    return out


def generate(base: str, model: str, prompt: str, max_tokens: int) -> dict:
    body = {"model": model, "messages":[{"role":"user","content":prompt}],
            "max_tokens": max_tokens, "temperature": 0.0, "stream": False}
    req = urllib.request.Request(base.rstrip('/') + '/chat/completions',
                                 json.dumps(body).encode(), {"Content-Type":"application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        o = json.loads(resp.read().decode('utf-8'))
    dt = time.perf_counter() - t0
    choice = (o.get('choices') or [{}])[0]
    msg = choice.get('message') or {}
    text = msg.get('content') or msg.get('reasoning_content') or ''
    usage = o.get('usage') or {}
    return {"prompt": prompt, "text": text, "finish_reason": choice.get('finish_reason'),
            "completion_tokens": usage.get('completion_tokens'), "dt_s": dt}


def capture(prompts, base, model, max_tokens):
    rows = []
    for i, p in enumerate(prompts):
        r = generate(base, model, p, max_tokens)
        r['i'] = i
        print(f"[{i+1}/{len(prompts)}] tokens={r['completion_tokens']} dt={r['dt_s']:.2f}s", flush=True)
        rows.append(r)
    return rows


def save_jsonl(rows, path):
    with open(path, 'w') as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + '\n')


def load_jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def top1_agreement(a: str, b: str) -> float:
    # char-level proxy when token ids unavailable; 1.0 for exact match.
    if a == b: return 1.0
    if not a and not b: return 1.0
    n = max(len(a), len(b))
    same = sum(1 for i in range(min(len(a), len(b))) if a[i] == b[i])
    return same / n


def bootstrap_mean(vals, iters=2000, seed=0):
    rnd = random.Random(seed)
    n = len(vals)
    if n == 0: return (0.0, 0.0, 0.0)
    means = []
    for _ in range(iters):
        s = sum(vals[rnd.randrange(n)] for _ in range(n)) / n
        means.append(s)
    means.sort()
    lo = means[int(0.025 * iters)]
    hi = means[int(0.975 * iters)]
    return (sum(vals)/n, lo, hi)


def compare(ref, cand, min_top1: float):
    by_prompt = {r['prompt']: r for r in ref}
    pairs = []
    missing = 0
    for c in cand:
        r = by_prompt.get(c['prompt'])
        if r is None: missing += 1; continue
        pairs.append((r, c))
    if not pairs:
        raise SystemExit('no matching prompts')
    exact = [1.0 if r['text'] == c['text'] else 0.0 for r,c in pairs]
    approx = [top1_agreement(r['text'], c['text']) for r,c in pairs]
    ex_mean, ex_lo, ex_hi = bootstrap_mean(exact)
    ap_mean, ap_lo, ap_hi = bootstrap_mean(approx)
    report = {
        'pairs': len(pairs), 'missing': missing,
        'exact_match_mean': round(ex_mean,6), 'exact_match_ci95': [round(ex_lo,6), round(ex_hi,6)],
        'text_agreement_mean': round(ap_mean,6), 'text_agreement_ci95': [round(ap_lo,6), round(ap_hi,6)],
        'min_top1': min_top1,
        'pass': ap_mean >= min_top1,
    }
    return report


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    cap = sub.add_parser('capture')
    cap.add_argument('--out', required=True)
    cap.add_argument('--prompts', required=True)
    cap.add_argument('--port', type=int, default=8011)
    cap.add_argument('--host', default='127.0.0.1')
    cap.add_argument('--model', default='qwen4_moe')
    cap.add_argument('--max-tokens', type=int, default=64)

    cmp = sub.add_parser('compare')
    cmp.add_argument('--ref', required=True)
    cmp.add_argument('--cand')
    cmp.add_argument('--prompts')
    cmp.add_argument('--port', type=int, default=8011)
    cmp.add_argument('--host', default='127.0.0.1')
    cmp.add_argument('--model', default='qwen4_moe')
    cmp.add_argument('--max-tokens', type=int, default=64)
    cmp.add_argument('--min-top1', type=float, default=0.99)
    cmp.add_argument('--out')

    args = ap.parse_args()
    base = f"http://{args.host}:{args.port}/v1"
    if args.cmd == 'capture':
        prompts = load_prompts(args.prompts)
        rows = capture(prompts, base, args.model, args.max_tokens)
        save_jsonl(rows, args.out)
        print(f"saved {len(rows)} -> {args.out}")
    else:
        ref = load_jsonl(args.ref)
        if args.cand:
            cand = load_jsonl(args.cand)
        else:
            if not args.prompts: raise SystemExit('compare needs --cand or --prompts')
            prompts = load_prompts(args.prompts)
            cand = capture(prompts, base, args.model, args.max_tokens)
            if args.out: save_jsonl(cand, args.out)
        report = compare(ref, cand, args.min_top1)
        print('REPORT ' + json.dumps(report, indent=2))
        if not report['pass']:
            sys.exit(1)

if __name__ == '__main__':
    main()
