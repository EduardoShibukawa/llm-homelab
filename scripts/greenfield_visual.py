#!/usr/bin/env python3
"""Greenfield web app benchmark with self-verifying local vision loop.

1. Generates a self-contained Pomodoro HTML app via local llm-homelab serve.
2. Checks required DOM IDs and HTML boundaries.
3. Captures desktop (1280x800) and mobile (390x844) PNGs using headless Chrome.
4. Sends the screenshots back to llm-homelab's vision endpoint for structured
   visual critique (pass/score/issues/fixes).
5. Loops up to --max-rounds until both DOM checks and visual critique pass.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import subprocess
import time
import urllib.request
from pathlib import Path

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
REQUIRED_IDS = (
    "time-display",
    "btn-start",
    "btn-reset",
    "btn-skip",
    "btn-settings",
    "cycle-count",
    "mode-label",
    "settings-panel",
    "status-msg",
)

SPEC = """Você é um engenheiro frontend sênior. Crie do zero uma aplicação web utilitária COMPLETA e funcional: um **Pomodoro / Focus Timer**.

REGRAS OBRIGATÓRIAS:
- Entregue EXATAMENTE UM único arquivo HTML self-contained (HTML + CSS + JS inline).
- ZERO dependências externas: sem CDN, sem frameworks, sem fetch, sem bibliotecas. Deve funcionar abrindo via file://.
- Toda a UI e os textos em português do Brasil.
- Comece a resposta com a linha `<!DOCTYPE html>` e termine com `</html>`. Não escreva nada antes nem depois (sem markdown, sem explicações, sem ```).

REQUISITOS FUNCIONAIS:
1. Três modos: Foco (25 min), Pausa curta (5 min), Pausa longa (15 min). Durações ajustáveis (1–120 min) nas configurações.
2. Botões: Iniciar/Pausar (toggle), Reiniciar, Pular.
3. Display grande de tempo restante no formato MM:SS.
4. Contador de ciclos de foco concluídos; a cada 4 ciclos, próxima pausa é longa.
5. Ao concluir: beep via Web Audio API, avança para o próximo modo sem iniciar automaticamente, e mostra aviso visual em #status-msg.
6. Persistir durações e ciclos em localStorage.
7. Atualizar document.title com tempo e modo.
8. Atalhos: Espaço = iniciar/pausar, R = reiniciar, S = pular.
9. UI escura, moderna, legível e responsiva (desktop 1280px e mobile 390px).
10. Painel #settings-panel aberto por #btn-settings com botão salvar.

IDs obrigatórios: #time-display, #btn-start, #btn-reset, #btn-skip, #btn-settings, #cycle-count, #mode-label, #settings-panel, #status-msg.
Gere o arquivo completo agora."""


def strip_fences(text: str) -> str:
    t = text.strip()
    m = re.search(r"(<!DOCTYPE html.*</html>)", t, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return t


def stream_text(base: str, model: str, messages: list[dict], max_tokens: int, temperature: float) -> dict:
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"{base.rstrip('/')}/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first = None
    chunks: list[str] = []
    usage = None
    comp_events = 0
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except Exception:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            delta = (obj.get("choices") or [{}])[0].get("delta") or {}
            txt = delta.get("content") or ""
            rtxt = delta.get("reasoning_content") or ""
            if txt or rtxt:
                if first is None:
                    first = time.perf_counter()
                comp_events += 1
            if txt:
                chunks.append(txt)
    t1 = time.perf_counter()
    ttft = (first - t0) if first else (t1 - t0)
    dec_s = (t1 - first) if first else 0.0
    out_toks = (usage or {}).get("completion_tokens") or comp_events
    return {
        "text": "".join(chunks),
        "ttft_s": round(ttft, 3),
        "decode_s": round(dec_s, 3),
        "wall_s": round(t1 - t0, 3),
        "tokens": out_toks,
        "tok_s": round(out_toks / dec_s, 1) if dec_s > 0 else 0.0,
        "usage": usage,
    }


def screenshot(html_path: str, out_png: str, width: int, height: int) -> bool:
    if not Path(CHROME).exists():
        print(f"WARN: Chrome not found at {CHROME}", flush=True)
        return False
    cmd = [
        CHROME,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--hide-scrollbars",
        f"--window-size={width},{height}",
        f"--screenshot={out_png}",
        f"file://{html_path}",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    ok = res.returncode == 0 and Path(out_png).exists() and Path(out_png).stat().st_size > 1000
    if not ok:
        print(f"WARN: screenshot failed rc={res.returncode} err={res.stderr[:200]}", flush=True)
    return ok


def vision_review(base: str, model: str, png_path: str, viewport: str) -> dict:
    b64 = base64.b64encode(Path(png_path).read_bytes()).decode("ascii")
    prompt = (
        f"Avalie este screenshot ({viewport}) de um app Pomodoro em tema escuro.\n"
        "Responda SOMENTE com JSON válido neste formato (sem markdown):\n"
        '{"pass": true/false, "score": 1-10, "issues": ["..."], "fixes": ["..."]}\n'
        "Critérios para pass=true (score >= 8): timer MM:SS bem visível e centralizado, "
        "botões legíveis sem corte/overflow, bom contraste texto/fundo, layout limpo e equilibrado."
    )
    body = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            }
        ],
        "max_tokens": 1024,
        "temperature": 0.0,
        "stream": False,
    }
    req = urllib.request.Request(
        f"{base.rstrip('/')}/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        obj = json.load(resp)
    dt = time.perf_counter() - t0
    raw = obj["choices"][0]["message"].get("content") or ""
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    parsed = None
    if m:
        try:
            parsed = json.loads(m.group(0))
        except Exception:
            parsed = None
    return {
        "wall_s": round(dt, 2),
        "raw": raw[:400],
        "parsed": parsed,
        "ok": isinstance(parsed, dict) and isinstance(parsed.get("pass"), bool),
    }


def check_dom_ids(html: str) -> list[str]:
    missing = []
    for rid in REQUIRED_IDS:
        if f'id="{rid}"' not in html and f"id='{rid}'" not in html:
            missing.append(rid)
    return missing


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8011/v1")
    ap.add_argument("--model", default="qwen4_moe")
    ap.add_argument("--max-rounds", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--out-prefix", default="/tmp/greenfield_pomodoro")
    args = ap.parse_args()

    messages = [
        {
            "role": "system",
            "content": "Você é um gerador de código. Responda SOMENTE com o arquivo HTML completo, sem texto adicional e sem markdown.",
        },
        {"role": "user", "content": SPEC},
    ]

    report = {"config": vars(args), "rounds": []}
    for rnd in range(1, args.max_rounds + 1):
        print(f"=== round {rnd}/{args.max_rounds} ===", flush=True)
        gen = stream_text(args.base, args.model, messages, max_tokens=8192, temperature=args.temperature)
        html = strip_fences(gen["text"])
        html_path = f"{args.out_prefix}_r{rnd}.html"
        Path(html_path).write_text(html, encoding="utf-8")

        missing_ids = check_dom_ids(html)
        has_bounds = html.lower().startswith("<!doctype html") and html.lower().rstrip().endswith("</html>")
        desk_png = f"{args.out_prefix}_r{rnd}_desktop.png"
        mob_png = f"{args.out_prefix}_r{rnd}_mobile.png"
        desk_ok = screenshot(html_path, desk_png, 1280, 800)
        mob_ok = screenshot(html_path, mob_png, 390, 844)

        print(
            f"  gen: ttft={gen['ttft_s']}s tok={gen['tokens']} tok/s={gen['tok_s']} "
            f"bounds={has_bounds} missing_ids={missing_ids} desk_png={desk_ok} mob_png={mob_ok}",
            flush=True,
        )

        desk_rev = vision_review(args.base, args.model, desk_png, "desktop 1280x800") if desk_ok else None
        if desk_rev:
            print(f"  vision desktop ({desk_rev['wall_s']}s): {desk_rev['parsed'] or desk_rev['raw']}", flush=True)

        vpass = bool(desk_rev and desk_rev.get("ok") and desk_rev["parsed"].get("pass"))
        done = has_bounds and not missing_ids and vpass
        report["rounds"].append({
            "round": rnd,
            "html": html_path,
            "desktop_png": desk_png if desk_ok else None,
            "mobile_png": mob_png if mob_ok else None,
            "gen": {k: v for k, v in gen.items() if k != "text"},
            "bounds_ok": has_bounds,
            "missing_ids": missing_ids,
            "vision_desktop": desk_rev,
            "done": done,
        })
        if done:
            print(f"DONE at round {rnd}!", flush=True)
            break

        issues = []
        if not has_bounds:
            issues.append("HTML deve começar com <!DOCTYPE html> e terminar com </html>.")
        if missing_ids:
            issues.append(f"IDs obrigatórios faltando: {missing_ids}")
        if desk_rev and isinstance(desk_rev.get("parsed"), dict):
            issues.extend(desk_rev["parsed"].get("issues") or [])
            issues.extend(desk_rev["parsed"].get("fixes") or [])
        if not issues:
            issues.append("Melhore contraste, espaçamento e centralização do timer e botões.")

        messages.append({"role": "assistant", "content": html})
        messages.append({
            "role": "user",
            "content": "Corrija os seguintes problemas encontrados na verificação automática/visual e devolva o HTML completo atualizado (sem markdown):\n- "
            + "\n- ".join(str(x) for x in issues),
        })

    meta_path = f"{args.out_prefix}.meta.json"
    Path(meta_path).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"WROTE {meta_path}", flush=True)


if __name__ == "__main__":
    main()
