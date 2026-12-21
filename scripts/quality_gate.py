#!/usr/bin/env python3
"""Quality gate (Nibbler-style, practical): greedy top1/text agreement + bootstrap.

Modes:
  capture --out ref.jsonl --port 8011 --prompts prompts.txt
  compare --ref ref.jsonl --cand cand.jsonl [--min-top1 0.99]

If --port/--model are given to compare, it captures candidate on the fly.
Prompts file: one prompt per line (blank/# ignored).
"""
from __future__ import annotations
import argparse, json, math, os, random, statistics, sys, time, urllib.request


def load_prompts(path: str) -> list[str]:
    out = []
    for line in open(path):
        line = line.rstrip('\n')
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        out.append(line)
    return out


def generate(base: str, model: str, prompt: str, max_tokens: int,
             logprobs: bool = False, top_logprobs: int = 0) -> dict:
    body = {"model": model, "messages":[{"role":"user","content":prompt}],
            "max_tokens": max_tokens, "temperature": 0.0, "stream": False}
    if logprobs:
        body["logprobs"] = True
        if top_logprobs > 0:
            body["top_logprobs"] = top_logprobs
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
    out = {"prompt": prompt, "text": text, "finish_reason": choice.get('finish_reason'),
           "completion_tokens": usage.get('completion_tokens'), "dt_s": dt}
    lp = (choice.get('logprobs') or {}).get('content')
    if lp is not None:
        out["logprobs"] = lp
    return out


def capture(prompts, base, model, max_tokens, logprobs: bool = False, top_logprobs: int = 0):
    rows = []
    for i, p in enumerate(prompts):
        r = generate(base, model, p, max_tokens, logprobs=logprobs, top_logprobs=top_logprobs)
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


def _percentile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(q * (len(s) - 1))))
    return s[idx]


def _kl_from_top_logprobs(ref_top: list[dict], cand_top: list[dict], floor_lp: float = -27.63) -> float:
    # KL(ref || cand) over normalized top-k distributions (floor for missing tokens).
    def to_map(items):
        m = {}
        for x in items:
            key = x.get('id', x.get('token'))
            if key is not None and isinstance(x.get('logprob'), (int, float)):
                m[key] = float(x['logprob'])
        return m
    rm = to_map(ref_top)
    cm = to_map(cand_top)
    if not rm or not cm:
        return 0.0
    raw_r = {k: math.exp(v) for k, v in rm.items()}
    zr = sum(raw_r.values())
    raw_c = {k: math.exp(v) for k, v in cm.items()}
    zc = sum(raw_c.values())
    if zr <= 0.0 or zc <= 0.0:
        return 0.0
    log_zr = math.log(zr)
    log_zc = math.log(zc)
    kl = 0.0
    for k, rp in raw_r.items():
        p = rp / zr
        rlp = rm[k] - log_zr
        clp = (cm[k] - log_zc) if k in cm else floor_lp
        kl += p * (rlp - clp)
    return max(0.0, kl)


def compare(ref, cand, min_top1: float, max_kl: float | None = None):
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
    passed = ap_mean >= min_top1
    report = {
        'pairs': len(pairs), 'missing': missing,
        'exact_match_mean': round(ex_mean,6), 'exact_match_ci95': [round(ex_lo,6), round(ex_hi,6)],
        'text_agreement_mean': round(ap_mean,6), 'text_agreement_ci95': [round(ap_lo,6), round(ap_hi,6)],
        'min_top1': min_top1,
    }
    ref_nll, cand_nll, kls = [], [], []
    for r, c in pairs:
        rlp = r.get('logprobs') or []
        clp = c.get('logprobs') or []
        for x in rlp:
            if isinstance(x.get('logprob'), (int, float)):
                ref_nll.append(-float(x['logprob']))
        for x in clp:
            if isinstance(x.get('logprob'), (int, float)):
                cand_nll.append(-float(x['logprob']))
        for rt, ct in zip(rlp, clp):
            rtop = rt.get('top_logprobs') or []
            ctop = ct.get('top_logprobs') or []
            if rtop and ctop:
                kls.append(_kl_from_top_logprobs(rtop, ctop))
    if ref_nll:
        report['ref_nll_mean'] = round(statistics.mean(ref_nll), 6)
    if cand_nll:
        report['cand_nll_mean'] = round(statistics.mean(cand_nll), 6)
    if kls:
        kl_mean = statistics.mean(kls)
        report['kl_positions'] = len(kls)
        report['kl_mean'] = round(kl_mean, 6)
        report['kl_p99'] = round(_percentile(kls, 0.99), 6)
        if max_kl is not None:
            report['max_kl'] = max_kl
            passed = passed and (kl_mean <= max_kl)
    report['pass'] = passed
    return report


def compare_teacher_forced(ref: list[dict], cand: list[dict],
                           min_top1: float, max_kl: float | None = None) -> dict:
    """Compare aligned positions where the conditioning prefix is identical.

    At position 0 the prompt is identical by construction. Position t > 0 is
    included only while all preceding emitted token ids match (exact teacher
    forcing with zero trajectory drift).
    """
    by_prompt = {r['prompt']: r for r in ref}
    pairs = []
    for c in cand:
        r = by_prompt.get(c['prompt'])
        if r is not None:
            pairs.append((r, c))
    if not pairs:
        raise SystemExit('no matching prompts')

    tf_positions = 0
    top1_matches = 0
    ref_nll, cand_nll, kls = [], [], []
    for r, c in pairs:
        rlp = r.get('logprobs') or []
        clp = c.get('logprobs') or []
        for rt, ct in zip(rlp, clp):
            rid = rt.get('id')
            cid = ct.get('id')
            tf_positions += 1
            if rid == cid:
                top1_matches += 1
            if isinstance(rt.get('logprob'), (int, float)):
                ref_nll.append(-float(rt['logprob']))
            if isinstance(ct.get('logprob'), (int, float)):
                cand_nll.append(-float(ct['logprob']))
            rtop = rt.get('top_logprobs') or []
            ctop = ct.get('top_logprobs') or []
            if rtop and ctop:
                kls.append(_kl_from_top_logprobs(rtop, ctop))
            # Stop advancing this prompt once the greedy token diverges so
            # subsequent positions are never contaminated by trajectory drift.
            if rid != cid:
                break

    top1_rate = (top1_matches / tf_positions) if tf_positions else 0.0
    kl_mean = statistics.mean(kls) if kls else 0.0
    passed = top1_rate >= min_top1
    if max_kl is not None:
        passed = passed and (kl_mean <= max_kl)
    report = {
        'mode': 'teacher_forced',
        'prompts': len(pairs),
        'tf_positions': tf_positions,
        'top1_matches': top1_matches,
        'top1_exact': round(top1_rate, 6),
        'min_top1': min_top1,
        'ref_nll_mean': round(statistics.mean(ref_nll), 6) if ref_nll else None,
        'cand_nll_mean': round(statistics.mean(cand_nll), 6) if cand_nll else None,
        'nll_delta': round(statistics.mean(cand_nll) - statistics.mean(ref_nll), 6) if (ref_nll and cand_nll) else None,
        'kl_mean': round(kl_mean, 6),
        'kl_median': round(statistics.median(kls), 6) if kls else 0.0,
        'kl_p95': round(_percentile(kls, 0.95), 6) if kls else 0.0,
        'kl_p99': round(_percentile(kls, 0.99), 6) if kls else 0.0,
        'kl_max': round(max(kls), 6) if kls else 0.0,
        'pass': passed,
    }
    if max_kl is not None:
        report['max_kl'] = max_kl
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
    cap.add_argument('--logprobs', action='store_true')
    cap.add_argument('--top-logprobs', type=int, default=0)

    cmp = sub.add_parser('compare')
    cmp.add_argument('--ref', required=True)
    cmp.add_argument('--cand')
    cmp.add_argument('--prompts')
    cmp.add_argument('--port', type=int, default=8011)
    cmp.add_argument('--host', default='127.0.0.1')
    cmp.add_argument('--model', default='qwen4_moe')
    cmp.add_argument('--max-tokens', type=int, default=64)
    cmp.add_argument('--min-top1', type=float, default=0.99)
    cmp.add_argument('--max-kl', type=float, default=None)
    cmp.add_argument('--logprobs', action='store_true')
    cmp.add_argument('--top-logprobs', type=int, default=0)
    cmp.add_argument('--out')

    tf = sub.add_parser('teacher-force')
    tf.add_argument('--ref', required=True)
    tf.add_argument('--cand', required=True)
    tf.add_argument('--min-top1', type=float, default=0.95)
    tf.add_argument('--max-kl', type=float, default=0.01)

    args = ap.parse_args()
    if args.cmd == 'teacher-force':
        ref = load_jsonl(args.ref)
        cand = load_jsonl(args.cand)
        report = compare_teacher_forced(ref, cand, args.min_top1, max_kl=args.max_kl)
        print('REPORT ' + json.dumps(report, indent=2))
        if not report['pass']:
            sys.exit(1)
        return
    base = f"http://{args.host}:{args.port}/v1"
    if args.cmd == 'capture':
        prompts = load_prompts(args.prompts)
        rows = capture(prompts, base, args.model, args.max_tokens,
                       logprobs=args.logprobs, top_logprobs=args.top_logprobs)
        save_jsonl(rows, args.out)
        print(f"saved {len(rows)} -> {args.out}")
    else:
        ref = load_jsonl(args.ref)
        if args.cand:
            cand = load_jsonl(args.cand)
        else:
            if not args.prompts: raise SystemExit('compare needs --cand or --prompts')
            prompts = load_prompts(args.prompts)
            cand = capture(prompts, base, args.model, args.max_tokens,
                           logprobs=args.logprobs, top_logprobs=args.top_logprobs)
            if args.out: save_jsonl(cand, args.out)
        report = compare(ref, cand, args.min_top1, max_kl=args.max_kl)
        print('REPORT ' + json.dumps(report, indent=2))
        if not report['pass']:
            sys.exit(1)

if __name__ == '__main__':
    main()
