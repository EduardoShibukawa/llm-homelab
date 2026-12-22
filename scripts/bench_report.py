#!/usr/bin/env python3
"""Render a bench_ab.py summary as the static HTML of the `Bench A-B` PR artifact.

The PR artifact page shows HTML as is, so the output is one self-contained page:
inline CSS and SVG, no script, no external request (SPEC-H80 §4.2). The repo is
public, so text from the runs is scrubbed of home paths and non-loopback IPv4
addresses, and the machine state keeps only categorical fields.

  python3 scripts/bench_report.py summary.json \\
      [--machine-state machine_state.jsonl] [--decision "B is promoted: ..."] > bench.html

`summary.json` is what bench_ab.py writes (also the LLMH_BENCH_SUMMARY annotation).
`machine_state.jsonl` is one JSON object per line from .github/scripts/machine_state.sh
(LLMH_CI_STATE_OUT, also the LLMH_MACHINE_STATE annotation).
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
from pathlib import Path

STATE_KEYS = (
    "when",
    "power",
    "pressure",
    "swap_pct",
    "gpu_lock",
    "light_jobs",
    "verdict",
)
_HOME = re.compile(r"(/Users|/home)/[^/\s\"']+")
_IPV4 = re.compile(r"\b(?!127\.0\.0\.1\b)(?:\d{1,3}\.){3}\d{1,3}\b")


def scrub(text: object) -> str:
    """Text safe for a public page: no home directories, no non-loopback IPv4."""
    return _IPV4.sub("<ip>", _HOME.sub("~", str(text)))


def esc(value: object) -> str:
    return html.escape(scrub(value), quote=True)


def fmt(value: object) -> str:
    if value is None:
        return "–"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def reps(row: dict, side: str) -> str:
    return ", ".join(fmt(v) for v in row.get(f"{side}_reps") or [])


def delta_cell(row: dict) -> str:
    delta = row.get("delta_pct")
    if delta is None:
        return '<td class="n">–</td>'
    better = (delta < 0) if row.get("lower_is_better") else (delta > 0)
    cls = "n" if delta == 0 else ("good" if better else "bad")
    return f'<td class="{cls}">{delta:+.2f}%</td>'


def bars(row: dict) -> str:
    """Two inline bars, A and B medians scaled to the larger one."""
    a, b = row.get("A"), row.get("B")
    nums = [v for v in (a, b) if isinstance(v, (int, float))]
    top = max((abs(v) for v in nums), default=0)
    if not top:
        return ""
    parts = []
    for i, (side, val) in enumerate((("A", a), ("B", b))):
        if not isinstance(val, (int, float)):
            continue
        width = round(abs(val) / top * 120, 1)
        parts.append(
            f'<rect x="12" y="{i * 9}" width="{width}" height="7" class="bar{side}"/>'
            f'<text x="0" y="{i * 9 + 7}">{side}</text>'
        )
    return f'<svg width="136" height="17" role="img" aria-label="A vs B">{"".join(parts)}</svg>'


def env_text(env: dict | None) -> str:
    if env is None:
        return "not run"
    return " ".join(f"{k}={v}" for k, v in sorted(env.items())) or "(base preset)"


def render(
    summary: dict, states: list[dict] | None = None, decision: str | None = None
) -> str:
    has_b = summary.get("env_b") is not None
    runs = summary.get("runs") or []
    bad = [r for r in runs if r.get("status") != "ok"]
    sha = summary.get("git_sha") or "unknown"
    head = (
        f"{summary.get('scenario')} ({summary.get('label')}), "
        f"{summary.get('reps')} reps per side, side B at {sha[:12]}"
    )

    metric_rows = []
    for row in summary.get("metrics") or []:
        direction = (
            "lower is better" if row.get("lower_is_better") else "higher is better"
        )
        metric_rows.append(
            f"<tr><td><code>{esc(row.get('metric'))}</code><br><small>{direction}</small></td>"
            f"<td>{esc(fmt(row.get('A')))}<br><small>{esc(reps(row, 'A'))}</small></td>"
            + (
                f"<td>{esc(fmt(row.get('B')))}<br><small>{esc(reps(row, 'B'))}</small></td>"
                f"{delta_cell(row)}<td>{bars(row)}</td>"
                if has_b
                else ""
            )
            + "</tr>"
        )

    run_rows = "".join(
        f"<tr><td>{esc(r.get('label'))}</td><td>{esc(r.get('side'))}</td><td>{esc(r.get('rep'))}</td>"
        f"<td>{esc(r.get('status'))}</td><td>{esc(r.get('wall_s'))}</td>"
        f"<td>{esc(r.get('error') or '')}</td></tr>"
        for r in runs
    )

    state_rows = "".join(
        "<tr>" + "".join(f"<td>{esc(s.get(k, ''))}</td>" for k in STATE_KEYS) + "</tr>"
        for s in states or []
    )

    b_head = "<th>B (median, reps)</th><th>B vs A</th><th></th>" if has_b else ""
    sections = [
        f"<h1>Bench A-B</h1><p>{esc(head)}</p>",
        f"<p><b>Decision:</b> {esc(decision)}</p>" if decision else "",
        (
            "<h2>Sides</h2><ul>"
            f"<li>A: <code>{esc(env_text(summary.get('env_a')))}</code></li>"
            f"<li>B: <code>{esc(env_text(summary.get('env_b')))}</code></li></ul>"
        ),
        (
            f"<h2>Metrics</h2><table><tr><th>metric</th><th>A (median, reps)</th>{b_head}</tr>"
            f"{''.join(metric_rows)}</table>"
        ),
        (
            f"<h2>Runs</h2><p>{len(runs)} runs, {len(bad)} not ok.</p>"
            "<table><tr><th>run</th><th>side</th><th>rep</th><th>status</th><th>wall s</th>"
            f"<th>error</th></tr>{run_rows}</table>"
        ),
        (
            "<h2>Machine state</h2><table><tr>"
            + "".join(f"<th>{k}</th>" for k in STATE_KEYS)
            + f"</tr>{state_rows}</table>"
        )
        if state_rows
        else "",
    ]
    style = (
        "body{font-family:system-ui,sans-serif;margin:1rem;max-width:72rem}"
        "table{border-collapse:collapse;margin:.5rem 0}"
        "td,th{border:1px solid #d0d7de;padding:4px 8px;text-align:left;vertical-align:top}"
        "small{color:#57606a}.good{color:#1a7f37}.bad{color:#cf222e}.n{color:#57606a}"
        ".barA{fill:#8c959f}.barB{fill:#0969da}svg text{font-size:8px}"
    )
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        f"<title>Bench A-B</title><style>{style}</style></head><body>"
        + "".join(sections)
        + "</body></html>\n"
    )


def read_states(text: str) -> list[dict]:
    """JSON objects one per line, or space-separated as in the LLMH_MACHINE_STATE annotation."""
    decoder, states, text, pos = json.JSONDecoder(), [], text.strip(), 0
    while pos < len(text):
        obj, pos = decoder.raw_decode(text, pos)
        states.append({k: obj[k] for k in STATE_KEYS if k in obj})
        while pos < len(text) and text[pos].isspace():
            pos += 1
    return states


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("summary", type=Path)
    ap.add_argument("--machine-state", type=Path)
    ap.add_argument("--decision")
    args = ap.parse_args(argv)
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    states = (
        read_states(args.machine_state.read_text(encoding="utf-8"))
        if args.machine_state
        else None
    )
    sys.stdout.write(render(summary, states, args.decision))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
