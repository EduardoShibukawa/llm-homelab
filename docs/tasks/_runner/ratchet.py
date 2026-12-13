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

import subprocess, hashlib, re
PERF_PAT = re.compile(r'(tok_s|gbps|GB_s|_us$|encode_us|startup|rss|seconds|latency|ttft|throughput|bandwidth)', re.I)

def _sh(cmd):
    try: return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception: return ''

def machine_profile():
    gpu = re.search(r'"gpu-core-count" = (\d+)', _sh('ioreg -rc AGXAccelerator'))
    prof = {
        'model': _sh('sysctl -n hw.model'), 'chip': _sh('sysctl -n machdep.cpu.brand_string'),
        'mem_gb': round(int(_sh('sysctl -n hw.memsize') or 0) / 2**30),
        'p_cores': _sh('sysctl -n hw.perflevel0.physicalcpu'), 'e_cores': _sh('sysctl -n hw.perflevel1.physicalcpu'),
        'gpu_cores': gpu.group(1) if gpu else '', 'os': _sh('sysctl -n kern.osproductversion').split('.')[0],
    }
    key = '|'.join(str(prof[k]) for k in ('model','chip','mem_gb','p_cores','e_cores','gpu_cores','os'))
    return hashlib.sha1(key.encode()).hexdigest()[:12], prof

def on_ac():
    return 'AC Power' in _sh('pmset -g batt')

def is_perf(m):
    # E2.2: EVERY metric blocks only against this machine's best; global best is informational
    return True

def kind_of(m):
    return 'perf' if (m.get('kind_class') == 'perf' or PERF_PAT.search(m['name'])) else 'correctness'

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
    mid, prof = machine_profile()
    reg.setdefault('machines', {})[mid] = prof
    ac = on_ac()
    print(f"machine {mid} {prof['chip']} {prof['mem_gb']}GB P{prof['p_cores']}/E{prof['e_cores']} GPU{prof['gpu_cores']} macOS{prof['os']} power={'AC' if ac else 'BATTERY'}")
    bad = []
    for m in reg['metrics']:
        if is_perf(m):
            m['scope'] = 'machine'
            bym = m.setdefault('by_machine', {})
            m['kind_class'] = kind_of(m)
            if 'best' in m and not bym:  # migrate legacy global best to the machine it was measured on (this one)
                bym[mid] = {'best': m['best'], 'history': m.pop('history', [])}
            m.pop('best', None)
            v = extract(m)
            if mid not in bym:
                print(f"{m['name']:40s} [machine {mid}] no baseline yet -> {'seed' if v is not None else 'missing'}")
                if cmd == 'update' and v is not None and (ac or kind_of(m)=='correctness'): bym[mid] = {'best': v, 'history': []}
                continue
            mm = dict(m); mm['best'] = bym[mid]['best']
            status = 'missing' if v is None else ('REGRESSION' if worse(mm, v) else ('improved' if better(mm, v) else 'ok'))
            print(f"{m['name']:40s} best[{mid}]={mm['best']:<12.6g} now={'-' if v is None else f'{v:.6g}':<14s} {status}")
            if status == 'REGRESSION' and m.get('informational'): status = 'worse (informational, E7)'
            if status == 'REGRESSION': bad.append(m['name'])
            if cmd == 'update' and status == 'improved':
                if not ac and m['kind_class']=='perf': print('  (not updating perf best: on battery)'); continue
                bym[mid].setdefault('history', []).append({'date': datetime.datetime.now().isoformat(timespec='minutes'), 'from': mm['best'], 'to': v})
                bym[mid]['best'] = v
            vals = [b['best'] for b in bym.values() if 'best' in b]
            if vals: m['best_global_informational'] = (min(vals) if m['direction']=='min' else max(vals))
            continue
        v = extract(m)
        status = 'missing' if v is None else ('REGRESSION' if worse(m, v) else ('improved' if better(m, v) else 'ok'))
        print(f"{m['name']:40s} best={m['best']:<14.6g} now={'-' if v is None else f'{v:.6g}':<14s} {status}")
        if status == 'REGRESSION' and m.get('informational'): status = 'worse (informational, E7)'
        if status == 'REGRESSION': bad.append(m['name'])
        if cmd == 'update' and status == 'improved':
            m.setdefault('history', []).append({'date': datetime.datetime.now().isoformat(timespec='minutes'), 'from': m['best'], 'to': v})
            m['best'] = v
    if bad:
        print('RATCHET FAIL:', ', '.join(bad)); sys.exit(1)
    if cmd == 'update': REG.write_text(json.dumps(reg, indent=2) + '\n')
    print('RATCHET OK')

if __name__ == '__main__': main()
