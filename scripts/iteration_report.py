#!/usr/bin/env python3
"""Check and search the iteration reports (docs/benchmarks/iterations/README.md, LH-I004-S01).

  python3 scripts/iteration_report.py check [FILE...]      validate reports (default: all)
  python3 scripts/iteration_report.py hash FILE            the `llmh bench` label for a report
  python3 scripts/iteration_report.py find --scenario S --sha X [--env-a E] [--env-b E]
  python3 scripts/iteration_report.py check-run --run ID (--label L | --report FILE)
  python3 scripts/iteration_report.py pr --pr N            the CI check of one PR

`check-run` and `pr` read the GitHub API with `gh api`.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_report import _HOME, _IPV4  # noqa: E402  (same leak patterns as the PR artifact)

ROOT = Path(__file__).resolve().parent.parent
REPORTS = "docs/benchmarks/iterations"
# PRs created before the rule landed are exempt from needing a report.
CUTOFF = "2026-12-25T00:00:00Z"
FIELDS = ("kind", "spec", "n", "date", "scenario", "env_a", "env_b", "git_sha", "runs",
          "expected_hash", "outcome", "decision")
SECTIONS = ("Change and why", "Expected", "Results", "Expected vs got", "Decision and why", "Next")
OUTCOMES = ("met", "partly", "missed", "invalid")
DECISIONS = ("promote", "keep_behind_flag", "discard", "repeat")
BENCH_WORKFLOW = ".github/workflows/llmh-bench.yml"
# Runners with no `label` input: their report must be in the run's head commit.
HEAD_COMMIT_WORKFLOWS = (".github/workflows/cuda-colab.yml",)


def parse(text: str) -> tuple[dict[str, str], str]:
    text = text.replace("\r\n", "\n")
    m = re.match(r"---\n(.*?)\n---\n", text, re.S)
    if not m:
        raise ValueError("no front matter")
    front = {}
    for line in m.group(1).splitlines():
        key, sep, value = line.partition(":")
        if sep:
            front[key.strip()] = value.strip().strip("\"'")
    return front, text[m.end():]


def section(body: str, name: str) -> str | None:
    m = re.search(rf"^## {re.escape(name)}[ \t]*\n(.*?)(?=^## |\Z)", body, re.M | re.S)
    return m.group(1).strip() if m else None


def expected_hash(body: str) -> str:
    return hashlib.sha256((section(body, "Expected") or "").encode()).hexdigest()[:8]


def rows(text: str) -> list[list[str]]:
    """Data rows of the markdown table in `text`; header, separator and unique names required."""
    lines = [l.strip() for l in text.splitlines() if l.strip().startswith("|")]
    if len(lines) < 2 or not re.fullmatch(r"[|:\- ]+", lines[1]) or "-" not in lines[1]:
        raise ValueError("table needs a header and a separator row")
    out = [[c.strip() for c in l.strip("|").split("|")] for l in lines[2:]]
    if len({r[0] for r in out}) != len(out):
        raise ValueError("table repeats a metric")
    return out


def outcome_of(body: str) -> str:
    results = {r[0]: r for r in rows(section(body, "Results") or "") if len(r) >= 3}
    met = []
    for row in rows(section(body, "Expected") or ""):
        m = re.fullmatch(r"(>=|<=)\s*([+-]?\d+(?:\.\d+)?)%", row[1] if len(row) > 1 else "")
        if not m:
            raise ValueError(f"expected row {row[0]!r}: want '>= +N%' or '<= -N%'")
        if row[0] not in results:
            raise ValueError(f"no result row for {row[0]!r}")
        a, b = float(results[row[0]][1]), float(results[row[0]][2])
        if a == 0 or not math.isfinite(a) or not math.isfinite(b):
            raise ValueError(f"result {row[0]!r}: needs finite numbers and a non-zero A")
        delta, limit = (b - a) / abs(a) * 100.0, float(m.group(2))
        met.append(delta >= limit if m.group(1) == ">=" else delta <= limit)
    if not met:
        raise ValueError("no expected rows")
    return "met" if all(met) else "partly" if any(met) else "missed"


def errors_in(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    try:
        front, body = parse(text)
    except ValueError as exc:
        return [str(exc)]
    errors = [f"missing field: {f}" for f in FIELDS if f not in front]
    errors += [f"missing section: {s}" for s in SECTIONS if not section(body, s)]
    if _HOME.search(text):
        errors.append("home path")
    if _IPV4.search(text):
        errors.append("non-loopback IPv4 address")
    if errors:
        return errors
    if front["kind"] != "iteration":
        errors.append("kind must be iteration")
    if path.name != f"{front['date']}-{front['spec']}-{front['n']}.md":
        errors.append("file name must be <date>-<spec>-<n>.md")
    if len(list(path.parent.glob(f"*-{front['spec']}-{front['n']}.md"))) > 1:
        errors.append("two reports with the same SPEC and n")
    if front["outcome"] not in OUTCOMES:
        errors.append(f"outcome must be one of {OUTCOMES}")
    if front["decision"] not in DECISIONS:
        errors.append(f"decision must be one of {DECISIONS}")
    if not re.findall(r"\d+", front["runs"]):
        errors.append("runs: no run id")
    if front["expected_hash"] != expected_hash(body):
        errors.append(f"expected_hash does not match the Expected section ({expected_hash(body)})")
    if front["outcome"] == "invalid":
        if front["decision"] != "repeat":
            errors.append("an invalid outcome can only be decided as repeat")
    else:
        try:
            computed = outcome_of(body)
            if computed != front["outcome"]:
                errors.append(f"outcome is {front['outcome']}, the tables give {computed}")
        except ValueError as exc:
            errors.append(str(exc))
    if not front["n"].isdigit() or int(front["n"]) < 1:
        errors.append("n must be a positive integer")
    elif int(front["n"]) > 1:
        links = re.findall(rf"\]\([^)]*-{re.escape(front['spec'])}-(\d+)\.md\)",
                           section(body, "Change and why"))
        if not any(int(k) < int(front["n"]) and list(path.parent.glob(f"*-{front['spec']}-{k}.md"))
                   for k in links):
            errors.append("n above 1: 'Change and why' must link an earlier report of the SPEC")
    return errors


def report_files(root: Path) -> list[Path]:
    return sorted(p for p in (root / REPORTS).glob("*.md") if p.name != "README.md")


def label_of(path: Path) -> str:
    front, body = parse(path.read_text(encoding="utf-8"))
    return f"{front['spec']}-{front['n']}-{expected_hash(body)}"


def find(root: Path, scenario: str, sha: str, env_a: str = "", env_b: str = "") -> list[Path]:
    out = []
    for path in report_files(root):
        if errors_in(path):
            continue
        front, _ = parse(path.read_text(encoding="utf-8"))
        got = front["git_sha"]
        same_sha = min(len(got), len(sha)) >= 7 and (got.startswith(sha) or sha.startswith(got))
        if (front["outcome"] != "invalid" and front["scenario"] == scenario and same_sha
                and sorted(front["env_a"].split()) == sorted(env_a.split())
                and sorted(front["env_b"].split()) == sorted(env_b.split())):
            out.append(path)
    return out


def gh_get(endpoint: str):
    out = subprocess.run(["gh", "api", endpoint], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def run_errors(repo: str, run_id: str, get, label: str | None = None,
               report: Path | None = None, root: Path = ROOT) -> list[str]:
    """The run proves the expectation was fixed before it: by its title, or by its head commit.

    With `label`, only the title is compared. With `report`, the run must also be finished,
    from a bench runner, and successful unless the report says `invalid`.
    """
    run = get(f"repos/{repo}/actions/runs/{run_id}")
    if label is not None:
        if run["display_title"].endswith(f"({label})"):
            return []
        return [f"run {run_id}: title {run['display_title']!r} does not carry the label {label}"]
    front = parse(report.read_text(encoding="utf-8"))[0]
    workflow = run["path"].split("@")[0]
    if workflow != BENCH_WORKFLOW and workflow not in HEAD_COMMIT_WORKFLOWS:
        return [f"run {run_id}: {workflow} is not a bench runner"]
    if run["status"] != "completed":
        return [f"run {run_id}: not completed"]
    if (run["conclusion"] == "success") == (front["outcome"] == "invalid"):
        return [f"run {run_id}: conclusion {run['conclusion']} does not fit outcome "
                f"{front['outcome']}"]
    if workflow == BENCH_WORKFLOW:
        want = f"llmh bench {front['scenario']} ({label_of(report)})"
        if run["display_title"] == want:
            return []
        return [f"run {run_id}: title {run['display_title']!r} is not {want!r}"]
    rel = report.resolve().relative_to(root.resolve()).as_posix()
    try:
        blob = get(f"repos/{repo}/contents/{rel}?ref={run['head_sha']}")
    except subprocess.CalledProcessError as exc:
        return [f"run {run_id}: cannot read the report at its head commit: {exc.stderr.strip()}"]
    _, then = parse(base64.b64decode(blob["content"]).decode())
    if expected_hash(then) == front["expected_hash"]:
        return []
    return [f"run {run_id}: Expected changed after the run started"]


def needs_report(pr: dict, files: list[dict], root: Path) -> set[str] | None:
    """None when no report is needed; else the SPEC ids needing one (empty: any report)."""
    specs = set()
    for f in files:
        path = root / f["filename"]
        if f["filename"].endswith(".spec.md") and f["status"] != "removed" and path.exists():
            text = path.read_text(encoding="utf-8")
            front, body = parse(text)
            if section(body, "Decision (A/B)") and front.get("state", "").split()[:1] == ["done"]:
                specs.add(front["id"])
    if specs or any(l["name"] == "bench" for l in pr["labels"]):
        return specs
    return None


def pr_errors(repo: str, number: int, get, root: Path = ROOT) -> list[str]:
    errors = [f"{p.name}: {e}" for p in report_files(root) for e in errors_in(p)]
    pr = get(f"repos/{repo}/pulls/{number}")
    files, page = [], 1
    while True:
        batch = get(f"repos/{repo}/pulls/{number}/files?per_page=100&page={page}")
        files += batch
        page += 1
        if len(batch) < 100:
            break
    added = [f["filename"] for f in files
             if f["status"] != "removed" and f["filename"].startswith(REPORTS + "/")
             and f["filename"] != f"{REPORTS}/README.md"]
    errors += [f"{n}: a report is a .md file directly in {REPORTS}" for n in added
               if Path(n).parent.as_posix() != REPORTS or not n.endswith(".md")]
    changed = [root / n for n in added]
    if errors:
        return errors
    for path in changed:
        runs = re.findall(r"\d+", parse(path.read_text(encoding="utf-8"))[0]["runs"])
        for run_id in runs:
            errors += run_errors(repo, run_id, get, report=path, root=root)
    specs = needs_report(pr, files, root)
    if specs is None or pr["created_at"] < CUTOFF:
        return errors
    if any(l["name"] == "bench" for l in pr["labels"]) and not changed:
        errors.append("this PR needs an iteration report (bench label)")
    # A done SPEC is satisfied by a report of its own, added here or already on `main`.
    known = {parse(p.read_text(encoding="utf-8"))[0]["spec"] for p in report_files(root)}
    errors += [f"no iteration report for {s}" for s in sorted(specs - known)]
    return errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY",
                                                     "EduardoShibukawa/llm-homelab"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check").add_argument("files", nargs="*", type=Path)
    sub.add_parser("hash").add_argument("file", type=Path)
    p = sub.add_parser("find")
    p.add_argument("--scenario", required=True)
    p.add_argument("--sha", required=True)
    p.add_argument("--env-a", default="")
    p.add_argument("--env-b", default="")
    p = sub.add_parser("check-run")
    p.add_argument("--run", required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--label")
    g.add_argument("--report", type=Path)
    sub.add_parser("pr").add_argument("--pr", type=int, required=True)
    args = ap.parse_args(argv)

    if args.cmd == "hash":
        print(label_of(args.file))
        return 0
    if args.cmd == "find":
        for path in find(ROOT, args.scenario, args.sha, args.env_a, args.env_b):
            print(path.relative_to(ROOT))
        return 0
    if args.cmd == "check":
        errors = [f"{p}: {e}" for p in (args.files or report_files(ROOT)) for e in errors_in(p)]
    elif args.cmd == "check-run":
        errors = run_errors(args.repo, args.run, gh_get, label=args.label, report=args.report)
    else:
        errors = pr_errors(args.repo, args.pr, gh_get)
    for e in errors:
        print(f"error: {e}")
    return 1 if errors else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except subprocess.CalledProcessError as exc:
        sys.exit(f"error: {' '.join(exc.cmd)}: {exc.stderr.strip()}")
