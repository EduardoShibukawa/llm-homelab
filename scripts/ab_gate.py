#!/usr/bin/env python3
"""Pass or fail an ``llmh bench`` summary against explicit rules (LH-I001-S05).

``ab_gate.py <summary.json> --sha <commit> [rules]`` exits 0 only when every rule
holds and prints one ``LLMH_AB_GATE {json}`` line. A missing metric, a summary of
another commit or a bad rule is a failure, never a pass.

Bounds (``--max``, ``--min``, ``--max-spread``) apply to side B, or to side A when
the run has no B. ``--no-worse`` and ``--max-delta`` compare that side with side A
of the same run, or, with ``--baseline``, side A of this run with side A of the
baseline run. Noise is the spread (max minus min) of the reference side's reps.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys


class Failure(Exception):
    """A rule that does not hold."""


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise Failure(f"bad rule: {message}")


def load(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as fh:
            summary = json.load(fh)
        rows = {row["metric"]: row for row in summary["metrics"]}
        sides = {"A"} | ({"B"} if summary["env_b"] is not None else set())
        return {**summary, "rows": rows, "sides": sorted(sides)}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise Failure(f"unreadable summary: {type(exc).__name__}") from exc


def reps(summary: dict, side: str, metric: str) -> list[float]:
    row = summary["rows"].get(metric)
    values = (row or {}).get(f"{side}_reps")
    if not values or any(not isinstance(v, (int, float)) or isinstance(v, bool) for v in values):
        raise Failure(f"missing metric {metric} on side {side}")
    return values


def median(summary: dict, side: str, metric: str) -> float:
    return statistics.median(reps(summary, side, metric))


def split(rule: str, flag: str) -> tuple[str, float]:
    metric, sep, value = rule.partition("=")
    try:
        if not metric or not sep:
            raise ValueError
        return metric, float(value)
    except ValueError:
        raise Failure(f"bad rule: {flag} {rule}: expected METRIC=NUMBER") from None


def parse_args(argv):
    ap = Parser(description=__doc__.splitlines()[0], allow_abbrev=False)
    ap.add_argument("summary")
    ap.add_argument("--sha", required=True)
    ap.add_argument("--reps", type=int)
    ap.add_argument("--all-ok", action="store_true")
    for flag in ("--max", "--min", "--max-spread", "--no-worse", "--max-delta"):
        ap.add_argument(flag, action="append", default=[])
    ap.add_argument("--baseline")
    return ap.parse_args(argv)


def check_runs(args, summary: dict, name: str) -> None:
    for side in summary["sides"]:
        runs = [r for r in summary.get("runs", []) if r.get("side") == side]
        if args.all_ok and (not runs or any(r.get("status") != "ok" or r.get("rc") != 0 for r in runs)):
            raise Failure(f"--all-ok: {name} side {side} has a run that is not ok")
        if args.reps is not None and len(runs) != args.reps:
            raise Failure(f"--reps {args.reps}: {name} side {side} has {len(runs)} reps")


def gate(args) -> None:
    summary = load(args.summary)
    if not args.sha or summary.get("git_sha") != args.sha:
        raise Failure(f"--sha: the summary is of {summary.get('git_sha')}, not {args.sha}")
    check_runs(args, summary, "run")
    base = None
    if args.baseline:
        base = load(args.baseline)
        if base.get("scenario") != summary.get("scenario"):
            raise Failure("--baseline: another scenario")
        check_runs(args, base, "baseline")
    side = "A" if base or "B" not in summary["sides"] else "B"
    for flag, rules, holds in (
        ("--max", args.max, lambda got, lim: got <= lim),
        ("--min", args.min, lambda got, lim: got >= lim),
    ):
        for rule in rules:
            metric, limit = split(rule, flag)
            got = median(summary, side, metric)
            if not holds(got, limit):
                raise Failure(f"{flag} {rule}: median is {got}")
    for rule in args.max_spread:
        metric, limit = split(rule, "--max-spread")
        values = reps(summary, side, metric)
        mid = statistics.median(values)
        if mid == 0 or (max(values) - min(values)) / abs(mid) * 100 > limit:
            raise Failure(f"--max-spread {rule}: values are {values}")
    if not (args.no_worse or args.max_delta):
        return
    if base:
        reference, ref_name = base, "baseline"
    elif "B" in summary["sides"]:
        reference, ref_name = summary, "side A"
    else:
        raise Failure("--no-worse and --max-delta need a side B or --baseline")
    for metric in args.no_worse:
        ref = reps(reference, "A", metric)
        delta = median(summary, side, metric) - statistics.median(ref)
        lower = reference["rows"][metric].get("lower_is_better")
        if not isinstance(lower, bool):
            raise Failure(f"--no-worse {metric}: unknown direction")
        if (delta if lower else -delta) > max(ref) - min(ref):
            raise Failure(f"--no-worse {metric}: worse than {ref_name} by {abs(delta)}, beyond the noise")
    for rule in args.max_delta:
        metric, limit = split(rule, "--max-delta")
        delta = median(summary, side, metric) - median(reference, "A", metric)
        if delta > limit:
            raise Failure(f"--max-delta {rule}: delta is {delta}")


def main(argv=None) -> int:
    try:
        args = parse_args(argv)
        gate(args)
    except Failure as exc:
        print("LLMH_AB_GATE " + json.dumps({"ok": False, "rule": str(exc)}))
        return 1
    print("LLMH_AB_GATE " + json.dumps({"ok": True, "sha": args.sha}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
