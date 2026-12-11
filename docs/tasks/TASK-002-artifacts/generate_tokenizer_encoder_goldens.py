#!/usr/bin/env python3
"""Generate tokenizer/encoder goldens from MTPLX clean 3e6782b2.

Usage:
  PYTHONPATH=/tmp/mtplx-clean /path/to/mtplx/.venv/bin/python generate_tokenizer_encoder_goldens.py \
    --pack ~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed \
    --out docs/tasks/TASK-002-artifacts/goldens

Safety:
- Asserts tokenizer is Qwen4Tokenizer (no silent fallback to tokenizer.json/jinja).
- Records commit/env/versions/hash in MANIFEST.json.
- Does NOT load model weights.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def git(cmd: list[str], cwd: Path) -> str:
    r = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)
    if r.returncode != 0:
        return ''
    return r.stdout.strip()


def load_mtplx_tokenizer(pack: Path):
    # Preferred path: mtplx.runtime._load_tokenizer_resilient (applies repairs).
    config = json.loads((pack / "config.json").read_text())
    try:
        from mtplx.runtime import _load_tokenizer_resilient  # type: ignore
        tok = _load_tokenizer_resilient(pack, config)
        return tok, 'mtplx.runtime._load_tokenizer_resilient'
    except Exception as e:
        # Fallback: direct AutoTokenizer (still must be Qwen4Tokenizer) — NOT preferred.
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(pack), trust_remote_code=True, local_files_only=True)
        return tok, f'AutoTokenizer.from_pretrained (load_tokenizer failed: {e!r})'


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--pack', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--mtplx-repo', default='/Users/shibuka/Projetos/mtplx')
    args = ap.parse_args()

    pack = Path(args.pack).expanduser().resolve()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    mtplx_repo = Path(args.mtplx_repo)

    tok, loader_path = load_mtplx_tokenizer(pack)
    inner = getattr(tok, '_tokenizer', tok)
    inner_name = type(inner).__name__
    outer_name = type(tok).__name__
    if inner_name != 'Qwen4Tokenizer':
        raise SystemExit(
            f'FATAL: expected Qwen4Tokenizer, got outer={outer_name} inner={inner_name} via {loader_path}. '
            'Refusing to generate goldens from fallback tokenizer.'
        )

    # Corpus: expanded with edge cases per review (whitespace, unicode combining, CJK long, emojis,
    # literal <|...|> strings, JSON/tool-call text as plain text).
    corpus = [
        '',
        'Hello world',
        'Olá, mundo! ção ✅',
        '日本語のテスト',
        'हिन्दी परीक्षा',
        'ไทย ทดสอบ',
        'العربية اختبار',
        'emoji 👩‍💻👨🏽‍🔬🏳️‍🌈',
        'long   spaces\tand\nnewlines',
        '01234567890123456789',
        '\u001bsystem<|im_sep|>hello \u25ce',
        '```python\nprint("hi")\n```',
        # borders / review-inspired
        ' ' , '  ', '   ', '\n', '\n\n', '\r\n', ' \n \n ',
        'a\n\n\nb',
        'Hello, 世界! 123',
        'def foo(x):\n    return x + 1\n',
        '{"key": "value", "n": 1, "arr": [1,2,3]}',
        '\u001b{"name":"get_weather","arguments":{"city":"Paris"}}\u0018',
        'prefix \u001buser\nhi \u25ce suffix',
        'special literal: <|endoftext|>  \u25ce <|vision_start|>',
        'numbers 000111222333444555666777888999',
        'MixedCapsAndCAPS and lower',
        'url: https://example.com/path?q=1&x=two',
        'code: `inline` and ```block```',
        "can't won't I'm I'll they've",
        'e\u0301 combining acute',
        '🇧🇷🇯🇵🇺🇸',
        'a' * 200,
        ' ' * 50 + 'x',
        # NEW: extended edge cases
        # whitespace variations
        '\t\t\t',
        '\r\r\r',
        ' \t \n \r ',
        '\u3000\u3000',  # ideographic space
        '\u00a0\u00a0',  # NBSP
        # unicode combining / normalization
        'cafe\u0301',  # e + combining acute
        '\u0308\u0308\u0308',  # multiple combining marks
        '한글\u1161\u1162',  # Korean jamo combining
        # long CJK
        '这是一个很长的中文测试句子' * 10,
        '日本語のテスト文です。' * 10,
        # emojis (various types)
        '😀😁😂🤣😃😄😅😆😉😊',
        '👍👎👌✊✋🤚🖐🖖',
        '🏳️‍🌈🏳️‍⚧️',  # flag sequences
        '👨‍👩‍👧‍👦',  # family emoji ZWJ sequence
        # literal <|...|> strings as plain text
        'This is a literal \u001b token in text',
        'User said: \u25ce and then <|endoftext|>',
        '<|reserved_token_123|> not a real special',
        # JSON / tool call as plain text
        '{"tool": "get_weather", "args": {"city": "Tokyo"}}',
        '[{"role": "tool", "content": "{\"temp\": 20"}]}',
        'function getData() { return fetch("/api"); }',
    ]

    tok_rows = []
    for text in corpus:
        ids = tok.encode(text)
        decoded = tok.decode(ids)
        tok_rows.append({'text': text, 'ids': ids, 'decoded': decoded})

    # Encoder matrix (chat template) - only via apply_chat_template contract.
    messages_base = [
        {'role': 'system', 'content': 'You are a helpful assistant.'},
        {'role': 'user', 'content': 'What is 2+2?'},
    ]
    messages_tools = [
        {'role': 'system', 'content': 'You are a helpful assistant.'},
        {'role': 'user', 'content': 'Weather in Paris?'},
    ]
    tools = [{
        'type': 'function',
        'function': {
            'name': 'get_weather',
            'description': 'Get weather',
            'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}}, 'required': ['city']},
        },
    }]

    enc_rows = []
    for reasoning in ['xhigh', 'high', 'low', 'off']:
        for with_tools in [False, True]:
            msgs = messages_tools if with_tools else messages_base
            kwargs = dict(reasoning_effort=reasoning, add_generation_prompt=True, tokenize=True)
            # mlx_lm TokenizerWrapper injects enable_thinking=True when absent; for off pass explicitly.
            if reasoning == 'off':
                kwargs['enable_thinking'] = False
            if with_tools:
                kwargs['tools'] = tools
            try:
                ids = tok.apply_chat_template(msgs, **kwargs)
                enc_rows.append({
                    'case': f'reasoning={reasoning}|tools={with_tools}|add_generation_prompt=True',
                    'messages': msgs,
                    'kwargs': {k: (v if k != 'tools' else 'TOOLS') for k, v in kwargs.items() if k != 'tokenize'},
                    'ids': ids,
                })
            except Exception as e:
                enc_rows.append({
                    'case': f'reasoning={reasoning}|tools={with_tools}|add_generation_prompt=True',
                    'error': repr(e),
                })

    # Explicit enable_thinking matrix (review finding)
    for et in [True, False]:
        try:
            ids = tok.apply_chat_template(messages_base, enable_thinking=et, add_generation_prompt=True, tokenize=True)
            enc_rows.append({'case': f'enable_thinking={et}|tools=False|add_generation_prompt=True', 'messages': messages_base, 'kwargs': {'enable_thinking': et, 'add_generation_prompt': True}, 'ids': ids})
        except Exception as e:
            enc_rows.append({'case': f'enable_thinking={et}|tools=False|add_generation_prompt=True', 'error': repr(e)})

    # Multi-turn with assistant thinking/history
    multi = [
        {'role': 'user', 'content': 'Hi'},
        {'role': 'assistant', 'content': 'Hello!', 'reasoning_content': 'User greeted me.'},
        {'role': 'user', 'content': 'Give me JSON.'},
    ]
    try:
        ids = tok.apply_chat_template(multi, reasoning_effort='high', add_generation_prompt=True, preserve_thinking=True, tokenize=True)
        enc_rows.append({'case': 'multi_turn|preserve_thinking=True', 'messages': multi, 'kwargs': {'reasoning_effort': 'high', 'add_generation_prompt': True, 'preserve_thinking': True}, 'ids': ids})
    except Exception as e:
        enc_rows.append({'case': 'multi_turn|preserve_thinking=True', 'error': repr(e)})

    # NEW: special tokens in user content (should be treated as text)
    messages_special_in_content = [
        {'role': 'system', 'content': 'You are a helpful assistant.'},
        {'role': 'user', 'content': 'The token \u001b is special'},
    ]
    try:
        ids = tok.apply_chat_template(messages_special_in_content, reasoning_effort='high', add_generation_prompt=True, tokenize=True)
        enc_rows.append({'case': 'special_in_user_content|reasoning=high', 'messages': messages_special_in_content, 'kwargs': {'reasoning_effort': 'high', 'add_generation_prompt': True}, 'ids': ids})
    except Exception as e:
        enc_rows.append({'case': 'special_in_user_content|reasoning=high', 'error': repr(e)})

    (out / 'tokenizer_goldens.json').write_text(json.dumps(tok_rows, ensure_ascii=False, indent=2) + '\n')
    (out / 'encoder_goldens.json').write_text(json.dumps(enc_rows, ensure_ascii=False, indent=2) + '\n')

    # Tokenizer manifest for Rust (no hardcoded pat_str/specials in Rust).
    inner = getattr(tok, '_tokenizer', tok)
    special_tokens = getattr(inner, 'special_tokens', None) or {}
    # get added/special token ids where possible
    vocab = None
    try:
        vocab = inner.get_vocab()
    except Exception:
        pass
    tokenizer_manifest = {
        'pat_str': getattr(inner, 'pat_str', None),
        'vocab_size': getattr(inner, 'vocab_size', None),
        'eos_token_id': getattr(inner, 'eos_token_id', None),
        'special_tokens': special_tokens,
        'special_tokens_count': len(special_tokens),
        'tiktoken_model_sha256': sha256_file(pack / 'tiktoken.model'),
    }
    # include added_tokens_encoder if available (maps token string -> id)
    ate = getattr(inner, 'added_tokens_encoder', None)
    if isinstance(ate, dict):
        tokenizer_manifest['added_tokens_encoder'] = ate
        tokenizer_manifest['added_tokens_encoder_count'] = len(ate)
    if isinstance(vocab, dict):
        tokenizer_manifest['vocab_size_from_get_vocab'] = len(vocab)
    (out / 'tokenizer_manifest.json').write_text(json.dumps(tokenizer_manifest, ensure_ascii=False, indent=2) + '\n')

    # resolve mtplx module location (may be clean extract)
    mtplx_file = None
    mtplx_module_root = None
    try:
        import mtplx
        mtplx_file = str(getattr(mtplx, '__file__', None))
        mtplx_module_root = Path(mtplx.__file__).resolve().parent.parent
    except Exception:
        pass

    manifest = {
        'pack': str(pack),
        'pack_tiktoken_sha256': sha256_file(pack / 'tiktoken.model'),
        'pack_tokenization_qwen4_py_sha256': sha256_file(pack / 'tokenization_qwen4.py'),
        'pack_encoding_qwen4_py_sha256': sha256_file(pack / 'encoding_qwen4.py'),
        'pack_tokenizer_config_sha256': sha256_file(pack / 'tokenizer_config.json'),
        'tokenizer_outer_class': outer_name,
        'tokenizer_inner_class': inner_name,
        'loader_path': loader_path,
        'python': sys.version,
        'platform': platform.platform(),
        'mtplx_repo': str(mtplx_repo),
        'mtplx_head': git(['git', 'rev-parse', 'HEAD'], mtplx_repo),
        'mtplx_repo_diff_stat': git(['git', 'diff', '--stat'], mtplx_repo),
        'mtplx_mtplx_file': mtplx_file,
        'mtplx_module_root': str(mtplx_module_root) if mtplx_module_root else None,
        'mtplx_clean_extract': bool(mtplx_module_root and not (mtplx_module_root / '.git').exists()),
        'env_mtplx': {k: v for k, v in sorted(os.environ.items()) if k.startswith('MTPLX_')},
        'versions': {},
    }
    try:
        import tiktoken
        manifest['versions']['tiktoken'] = getattr(tiktoken, '__version__', 'unknown')
    except Exception as e:
        manifest['versions']['tiktoken_error'] = repr(e)
    try:
        import transformers
        manifest['versions']['transformers'] = getattr(transformers, '__version__', 'unknown')
    except Exception as e:
        manifest['versions']['transformers_error'] = repr(e)
    try:
        import xgrammar
        manifest['versions']['xgrammar'] = getattr(xgrammar, '__version__', 'unknown')
    except Exception:
        pass

    (out / 'MANIFEST.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    print(f'Wrote {out / "tokenizer_goldens.json"} ({len(tok_rows)} cases)')
    print(f'Wrote {out / "encoder_goldens.json"} ({len(enc_rows)} cases)')
    print(f'Tokenizer: {outer_name}/{inner_name} via {loader_path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
