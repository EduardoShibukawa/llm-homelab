#!/usr/bin/env python3
"""Compare two logits dumps (npy/json) for first parity gate.

Usage:
  python3 compare_logits.py --ref ref_logits.npy --cand cand_logits.json
"""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import numpy as np


def load(path: Path):
    if path.suffix == '.npy':
        return np.load(path).astype(np.float32).reshape(-1)
    obj = json.loads(path.read_text())
    if isinstance(obj, dict) and 'logits' in obj:
        obj = obj['logits']
    return np.asarray(obj, dtype=np.float32).reshape(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref', required=True)
    ap.add_argument('--cand', required=True)
    ap.add_argument('--topk', type=int, default=10)
    args = ap.parse_args()
    ref = load(Path(args.ref))
    cand = load(Path(args.cand))
    if ref.shape != cand.shape:
        raise SystemExit(f'shape mismatch ref={ref.shape} cand={cand.shape}')
    diff = ref - cand
    mae = float(np.mean(np.abs(diff)))
    max_abs = float(np.max(np.abs(diff)))
    # KL(ref||cand) over softmax
    def softmax(x):
        x = x - np.max(x)
        e = np.exp(x)
        return e / np.sum(e)
    p = softmax(ref)
    q = softmax(cand)
    kl = float(np.sum(p * (np.log(p + 1e-12) - np.log(q + 1e-12))))
    ref_top1 = int(np.argmax(ref))
    cand_top1 = int(np.argmax(cand))
    ref_topk = [int(i) for i in np.argsort(ref)[-args.topk:][::-1]]
    cand_topk = [int(i) for i in np.argsort(cand)[-args.topk:][::-1]]
    overlap = len(set(ref_topk) & set(cand_topk))
    out = {
        'shape': list(ref.shape),
        'mae': mae,
        'max_abs': max_abs,
        'kl_ref_cand': kl,
        'ref_top1': ref_top1,
        'cand_top1': cand_top1,
        'top1_match': ref_top1 == cand_top1,
        'topk': args.topk,
        'topk_overlap': overlap,
        'ref_topk': ref_topk,
        'cand_topk': cand_topk,
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
