#!/usr/bin/env python3
"""Capture teacher-forced reference dumps from MTPLX (clean 3e6782b2).

USO (offline, 1 processo de modelo por vez, GPU série):
  PYTHONPATH=/tmp/mtplx-clean /Users/shibuka/Projetos/mtplx/.venv/bin/python \
    docs/tasks/TASK-002-artifacts/capture_reference.py \
    --pack ~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed \
    --prompt "Hello" --out docs/tasks/TASK-002-artifacts/dumps

NÃO carrega automaticamente em import. Requer --pack e --out.
Registra commit/env/pack sha/prompt/config no sidecar JSON.
"""
from __future__ import annotations
import argparse, json, os, platform, subprocess, sys, hashlib
from pathlib import Path

def git(cmd, cwd):
    r=subprocess.run(cmd,cwd=str(cwd),capture_output=True,text=True)
    return r.stdout.strip() if r.returncode==0 else ''

def sha256_file(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--pack', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--prompt', default='Hello')
    ap.add_argument('--mtplx-repo', default='/Users/shibuka/Projetos/mtplx')
    ap.add_argument('--max-tokens', type=int, default=0, help='0 = prefill/logits only')
    args=ap.parse_args()
    pack=Path(args.pack).expanduser().resolve()
    out=Path(args.out); out.mkdir(parents=True, exist_ok=True)

    meta = {
        'pack': str(pack),
        'prompt': args.prompt,
        'max_tokens': args.max_tokens,
        'python': sys.version,
        'platform': platform.platform(),
        'mtplx_repo': args.mtplx_repo,
        'mtplx_head': git(['git','rev-parse','HEAD'], Path(args.mtplx_repo)),
        'mtplx_repo_diff_stat': git(['git','diff','--stat'], Path(args.mtplx_repo)),
        'env_mtplx': {k:v for k,v in sorted(os.environ.items()) if k.startswith('MTPLX_')},
    }
    try:
        import mtplx
        meta['mtplx_file']=str(getattr(mtplx,'__file__',None))
        meta['mtplx_clean_extract']=not (Path(mtplx.__file__).resolve().parent.parent/'.git').exists()
    except Exception:
        pass

    # Load tokenizer via MTPLX resilient path (same as goldens)
    from mtplx.runtime import _load_tokenizer_resilient  # type: ignore
    config = json.loads((pack/'config.json').read_text())
    tok = _load_tokenizer_resilient(pack, config)
    inner = getattr(tok,'_tokenizer',tok)
    if type(inner).__name__ != 'Qwen4Tokenizer':
        raise SystemExit(f'FATAL: expected Qwen4Tokenizer, got {type(inner).__name__}')
    meta['tokenizer_class']=type(inner).__name__
    meta['tokenizer_wrapper']=type(tok).__name__

    prompt_ids = tok.encode(args.prompt)
    meta['prompt_ids']=prompt_ids
    meta['prompt_len']=len(prompt_ids)

    # Save pre-capture manifest
    (out/'CAPTURE_MANIFEST.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2)+'\n')

    # Model load + forward (heavy) - only runs when script is executed explicitly.
    try:
        import mlx.core as mx
        import numpy as np
    except Exception as e:
        print('MLX/numpy unavailable:', e)
        print('Saved manifest only.')
        return 0

    # Try loading model through mtplx generation/runtime API.
    # This is intentionally defensive; adjust to actual API when running.
    from mtplx.generation import GenerationEngine  # type: ignore
    engine = GenerationEngine(str(pack))
    # minimal forward to get logits
    ids = mx.array([prompt_ids], dtype=mx.int32)
    logits = engine.model(ids)  # may vary by API; capture script is a starting point
    mx.eval(logits)
    np.save(out/'logits_last.npy', np.array(logits[0, -1, :].astype(mx.float32)))
    meta['logits_shape']=list(logits.shape)
    meta['logits_dtype']=str(logits.dtype)
    (out/'CAPTURE_MANIFEST.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2)+'\n')
    print('Captured logits to', out/'logits_last.npy')
    return 0

if __name__=='__main__':
    raise SystemExit(main())
