#!/usr/bin/env python3
"""Metric ratchet: best-so-far is the new limit; never regress, always improve.
usage: ratchet.py check   -> exit 1 if any tracked metric is worse than its best (beyond eps)
       ratchet.py update  -> check, then raise the bar for improved metrics (appends history)
       ratchet.py show
Registry: docs/benchmarks/ratchet.json. Metric sources are our own compare_*.json files.
"""
import json, sys, datetime, pathlib
ROOT = pathlib.Path('/Users/shibuka/Projetos/llm-homelab')
REG = ROOT / 'docs/benchmarks/ratchet.json'
DUMPS = ROOT / 'docs/tasks/TASK-002-artifacts/dumps/v2'

def walk_rel_l2(o, acc):
    if isinstance(o, dict):
        if isinstance(o.get('rel_l2'), (int, float)): acc.append(float(o['rel_l2']))
        for v in o.values(): walk_rel_l2(v, acc)
    elif isinstance(o, list):
        for v in o: walk_rel_l2(v, acc)
    return acc

def load_json_any(path):
    txt = path.read_text()
    try: return json.loads(txt)
    except json.JSONDecodeError:  # JSON-lines
        return [json.loads(l) for l in txt.splitlines() if l.strip().startswith('{')]

def extract(m):
    path = ROOT / m['file']
    if not path.exists(): return None
    d = load_json_any(path)
    if m['kind'] == 'max_rel_l2':
        v = walk_rel_l2(d, []); return max(v) if v else None
    if m['kind'] == 'max_rel_l2_sub':
        for k in m['path']: d = d[k]
        v = walk_rel_l2(d, []); return max(v) if v else None
    cur = d
    for k in m['path']:
        if isinstance(cur, dict) and k in cur: cur = cur[k]
        elif isinstance(cur, list) and isinstance(k, int) and k < len(cur): cur = cur[k]
        else: return None
    return float(cur)

def worse(m, v):
    b = m['best']; eps = m.get('eps', 0.0)
    return v > b + eps if m['direction'] == 'min' else v < b - eps

def better(m, v):
    b = m['best']
    return v < b if m['direction'] == 'min' else v > b

def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'check'
    reg = json.loads(REG.read_text())
    if cmd == 'merge':  # merge pending metrics file (list or {"metrics":[...]}) without touching existing bests
        pend = json.loads(pathlib.Path(sys.argv[2]).read_text())
        items = pend['metrics'] if isinstance(pend, dict) else pend
        names = {m['name'] for m in reg['metrics']}
        added = [m for m in items if m['name'] not in names]
        reg['metrics'].extend(added)
        REG.write_text(json.dumps(reg, indent=2) + '\n')
        print('merged', [m['name'] for m in added]); return
    bad = []
    for m in reg['metrics']:
        v = extract(m)
        status = 'missing' if v is None else ('REGRESSION' if worse(m, v) else ('improved' if better(m, v) else 'ok'))
        print(f"{m['name']:40s} best={m['best']:<14.6g} now={'-' if v is None else f'{v:.6g}':<14s} {status}")
        if status == 'REGRESSION': bad.append(m['name'])
        if cmd == 'update' and status == 'improved':
            m.setdefault('history', []).append({'date': datetime.datetime.now().isoformat(timespec='minutes'), 'from': m['best'], 'to': v})
            m['best'] = v
    if bad:
        print('RATCHET FAIL:', ', '.join(bad)); sys.exit(1)
    if cmd == 'update': REG.write_text(json.dumps(reg, indent=2) + '\n')
    print('RATCHET OK')

if __name__ == '__main__': main()
