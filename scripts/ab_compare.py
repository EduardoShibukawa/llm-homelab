#!/usr/bin/env python3
"""Compare two ab_ttft.py SUMMARY JSON lines/files."""
import json, sys

def load(path_or_json: str):
    s = open(path_or_json).read().strip() if not path_or_json.lstrip().startswith('{') else path_or_json
    for line in s.splitlines():
        line=line.strip()
        if line.startswith('SUMMARY '): line=line[len('SUMMARY '):]
        if line.startswith('{'):
            return json.loads(line)
    raise SystemExit(f"no SUMMARY json found in {path_or_json}")

def main():
    if len(sys.argv) != 3:
        print("usage: ab_compare.py <summary_a.json|log> <summary_b.json|log>", file=sys.stderr)
        sys.exit(2)
    a,b = load(sys.argv[1]), load(sys.argv[2])
    def pct(x,y): return ((y-x)/x*100.0) if x else 0.0
    print(f"A={a['label']} B={b['label']}")
    for k in ('ttft_s_mean','ttft_s_median','decode_tok_s_mean'):
        va,vb = a.get(k), b.get(k)
        if va is None or vb is None: continue
        d = pct(va,vb)
        print(f"  {k}: A={va} B={vb} delta={d:+.2f}%")
    # per-run detail
    for r in b.get('per_run',[]):
        pass

if __name__=='__main__': main()
