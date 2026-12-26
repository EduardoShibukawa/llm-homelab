#!/usr/bin/env python3
"""LH-I003-S03: Loopback-only HTTP proxy for the local Qwen4 proposer.

hkit autoresearch sends OpenAI-compatible POST /v1/chat/completions requests
without server-specific thinking controls. Without a cap, Qwen4 spends all
max_tokens in reasoning_content and emits empty content. This proxy binds
strictly to 127.0.0.1:<listen_port> and forwards strictly to
http://127.0.0.1:<upstream_port>, injecting either `thinking_budget` (> 0) or
`enable_thinking: false` (== 0).
"""
from __future__ import annotations

import http.server
import json
import sys
import urllib.error
import urllib.request


def make_handler(upstream_port: int, thinking_budget: int):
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
    if len(sys.argv) != 4:
        sys.stderr.write("usage: proposer_proxy.py <listen_port> <upstream_port> <thinking_budget>\n")
        return 2
    listen_port = int(sys.argv[1])
    upstream_port = int(sys.argv[2])
    thinking_budget = int(sys.argv[3])
    for port in (listen_port, upstream_port):
        if not (1 <= port <= 65535):
            sys.stderr.write(f"invalid port: {port}\n")
            return 2
    if listen_port == upstream_port:
        sys.stderr.write("listen_port and upstream_port must differ\n")
        return 2
    server = http.server.ThreadingHTTPServer(
        ("127.0.0.1", listen_port), make_handler(upstream_port, thinking_budget)
    )
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
