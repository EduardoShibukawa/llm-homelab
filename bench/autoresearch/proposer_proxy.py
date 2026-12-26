#!/usr/bin/env python3
"""LH-I003-S03: Loopback-only HTTP proxy for the local Qwen4 proposer.

hkit autoresearch sends OpenAI-compatible POST /v1/chat/completions requests
with temperature=0 and without server-specific thinking controls. Without a
cap, Qwen4 spends all max_tokens in reasoning_content and emits empty content.
With temperature=0, Qwen4 also repeats the same reverted hypothesis across
iterations. This proxy binds strictly to 127.0.0.1:<listen_port>, forwards
strictly to http://127.0.0.1:<upstream_port>, injects `thinking_budget` (> 0)
or `enable_thinking: false` (== 0), optionally raises sampling temperature
(`top_p: 0.9`), and appends a concrete DO-NOT-REPEAT directive with rotated
kernel focus when prior ledger rows exist in the prompt.
"""
from __future__ import annotations

import http.server
import json
import re
import sys
import urllib.error
import urllib.request

LEDGER_ROW_RE = re.compile(r"^(\d+)\t\d{4}-[^\t]+\tmodel:\d+\t([^\n]*)$", re.M)
KELEM_KERNELS = (
    "k_rms_norm_row",
    "k_tile_embed",
    "k_embed_rows",
    "k_add_rp",
    "k_silu_compiled",
    "k_mean_streams",
    "k_mul_rp",
    "k_round_bf16",
)


def extract_prior_hypotheses(prompt: str) -> list[str]:
    hyps: list[str] = []
    for match in LEDGER_ROW_RE.finditer(prompt):
        cols = match.group(0).split("\t")
        if len(cols) >= 11:
            hyp = cols[10].strip()
            if hyp and hyp not in hyps:
                hyps.append(hyp)
    return hyps


def augment_prompt_diversity(payload: dict) -> None:
    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        return
    last = messages[-1]
    if not isinstance(last, dict) or not isinstance(last.get("content"), str):
        return
    content = last["content"]
    hyps = extract_prior_hypotheses(content)
    if not hyps:
        return
    n_rows = len(LEDGER_ROW_RE.findall(content))
    suggested = KELEM_KERNELS[n_rows % len(KELEM_KERNELS)]
    bullets = "\n".join(f"- {h}" for h in hyps[-15:])
    directive = (
        "\n\n## Diversity Requirement (DO NOT REPEAT)\n"
        f"Already attempted (reverted or tested — DO NOT repeat or paraphrase any of these):\n"
        f"{bullets}\n"
        f"For this iteration (#{n_rows + 1}), target a **different** kernel/mechanism; "
        f"suggested focus: `{suggested}`.\n"
    )
    last["content"] = content + directive


def make_handler(upstream_port: int, thinking_budget: int, temperature: float):
    upstream = f"http://127.0.0.1:{upstream_port}"

    class ProxyHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args) -> None:
            sys.stderr.write(f"[proposer_proxy] {fmt % args}\n")
            sys.stderr.flush()

        def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path not in ("/v1/models", "/health"):
                self._send(404, b'{"error":"not_found"}')
                return
            try:
                req = urllib.request.Request(upstream + self.path, method="GET")
                with urllib.request.urlopen(req, timeout=5) as resp:
                    data = resp.read()
                    ctype = resp.headers.get("Content-Type", "application/json")
                    self._send(resp.status, data, ctype)
            except urllib.error.HTTPError as exc:
                self._send(exc.code, exc.read(), exc.headers.get("Content-Type", "application/json"))
            except OSError:
                self._send(503, b'{"error":"upstream_not_ready"}')

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self._send(404, b'{"error":"not_found"}')
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send(400, b'{"error":"invalid_json"}')
                return
            if not isinstance(payload, dict):
                self._send(400, b'{"error":"expected_json_object"}')
                return

            if thinking_budget <= 0:
                payload.setdefault("enable_thinking", False)
                kwargs = payload.setdefault("chat_template_kwargs", {})
                if isinstance(kwargs, dict):
                    kwargs.setdefault("enable_thinking", False)
            else:
                payload.setdefault("thinking_budget", thinking_budget)

            if temperature > 0.0:
                payload["temperature"] = temperature
                payload.setdefault("top_p", 0.9)

            augment_prompt_diversity(payload)

            out_raw = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                upstream + self.path,
                data=out_raw,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=600) as resp:
                    data = resp.read()
                    ctype = resp.headers.get("Content-Type", "application/json")
                    self._send(resp.status, data, ctype)
            except urllib.error.HTTPError as exc:
                self._send(exc.code, exc.read(), exc.headers.get("Content-Type", "application/json"))
            except OSError as exc:
                err = json.dumps({"error": str(exc)}).encode("utf-8")
                self._send(502, err)

    return ProxyHandler


def main() -> int:
    if len(sys.argv) not in (4, 5):
        sys.stderr.write(
            "usage: proposer_proxy.py <listen_port> <upstream_port> <thinking_budget> [temperature]\n"
        )
        return 2
    listen_port = int(sys.argv[1])
    upstream_port = int(sys.argv[2])
    thinking_budget = int(sys.argv[3])
    temperature = float(sys.argv[4]) if len(sys.argv) == 5 else 0.7
    for port in (listen_port, upstream_port):
        if not (1 <= port <= 65535):
            sys.stderr.write(f"invalid port: {port}\n")
            return 2
    if listen_port == upstream_port:
        sys.stderr.write("listen_port and upstream_port must differ\n")
        return 2
    if not (0.0 <= temperature <= 2.0):
        sys.stderr.write(f"invalid temperature: {temperature}\n")
        return 2
    server = http.server.ThreadingHTTPServer(
        ("127.0.0.1", listen_port),
        make_handler(upstream_port, thinking_budget, temperature),
    )
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
