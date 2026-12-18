#!/usr/bin/env python3
"""IDXv2: V14 criterion (d), new/base in the same window.

Blocking check (owner decision 2026-12-17 on IDXv, item 3): the ratio
new/base of `V14.verify3_over_decode1_paired` measured in the same window,
alternating processes, N >= 5 per arm, with an A/A control (the new binary
against a byte-identical copy of itself) within 1%. Pass when
new/base <= 1.01 and |A/A - 1| <= 0.01.

What it does:
  1. Extracts the base commit with `git archive` into <work>/base_src, overlays
     the new `engine/crates/gpu/tests/v14_verify.rs` (the measurement
     harness: `v14_paired_probe`, only `MetalEngine::open` + verify API) so
     both arms run the same measurement code over different engine code, and
     builds it with its own CARGO_TARGET_DIR (<work>/target_base).
  2. Builds the new test binary from the working tree (engine/target) and
     copies it to <work>/bin/ for the A/A arm.
  3. Under `lockf -k /tmp/llmh-pack.lock` (held for the whole series so no
     other GPU job lands inside the window), runs 1 discarded warmup process
     and then `--cycles` cycles of the palindromic order
     new, base, aa, aa, base, new (one fresh process each), sampling the GPU
     clock with bench/tools/gpufreq.py and recording `pmset -g batt/therm`.
  4. Writes <work>/ab_v14d.json and prints the verdict.

Primary ratio: median over cycles of mean(new)/mean(base) inside the cycle
(drift cancels in the palindrome). Ratio of arm medians is also reported.

Usage (from the repo root, on AC power, no other GPU job of yours running):
  python3 bench/tools/ab_v14d.py --base 08b9ffe [--cycles 4] [--work /tmp/idxv2/ab_v14d]
Exit: 0 PASS, 1 FAIL (new/base > 1.01), 2 INVALID (A/A > 1%, battery, error).
"""
import argparse
import csv
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LOCK = "/tmp/llmh-pack.lock"
TEST_REL = "engine/crates/gpu/tests/v14_verify.rs"
PROBE = "v14_paired_probe"
RATIO_MAX = 1.01
AA_TOL = 0.01
MIN_N = 5


def sh(cmd, **kw):
    return subprocess.run(cmd, check=True, text=True, capture_output=True, **kw).stdout


def pmset():
    return {"batt": sh(["pmset", "-g", "batt"]).strip(), "therm": sh(["pmset", "-g", "therm"]).strip()}


def build_test_exe(engine_dir: Path, target_dir: Path | None, log: Path) -> Path:
    env = dict(os.environ)
    if target_dir is not None:
        env["CARGO_TARGET_DIR"] = str(target_dir)
    cmd = ["cargo", "test", "--release", "-p", "gpu", "--test", "v14_verify", "--no-run",
           "--message-format=json"]
    p = subprocess.run(cmd, cwd=engine_dir, env=env, text=True, capture_output=True)
    log.write_text(p.stderr)
    if p.returncode != 0:
        sys.exit(f"build failed in {engine_dir} (see {log})")
    exe = None
    for line in p.stdout.splitlines():
        try:
            m = json.loads(line)
        except json.JSONDecodeError:
            continue
        if m.get("reason") == "compiler-artifact" and m.get("executable") and \
                m.get("target", {}).get("name") == "v14_verify":
            exe = m["executable"]
    if not exe:
        sys.exit(f"no v14_verify executable reported by cargo in {engine_dir}")
    return Path(exe)


def prepare(args, work: Path) -> dict:
    base_rev = sh(["git", "rev-parse", args.base], cwd=REPO).strip()
    head_rev = sh(["git", "rev-parse", "HEAD"], cwd=REPO).strip()
    dirty = sh(["git", "status", "--porcelain", "--", "engine"], cwd=REPO).strip()
    src = work / "base_src"
    stamp = src / ".ab_v14d_rev"
    if not (stamp.exists() and stamp.read_text().strip() == base_rev):
        if src.exists():
            shutil.rmtree(src)
        src.mkdir(parents=True)
        archive = subprocess.Popen(["git", "archive", base_rev], cwd=REPO, stdout=subprocess.PIPE)
        subprocess.run(["tar", "-x", "-C", str(src)], stdin=archive.stdout, check=True)
        if archive.wait() != 0:
            sys.exit(f"git archive {base_rev} failed")
        stamp.write_text(base_rev + "\n")
    # Same measurement harness on both arms.
    shutil.copy2(REPO / TEST_REL, src / TEST_REL)
    print(f"[ab_v14d] building base {base_rev[:9]} in {src} (CARGO_TARGET_DIR={work / 'target_base'})", flush=True)
    base_exe = build_test_exe(src / "engine", work / "target_base", work / "build_base.log")
    print(f"[ab_v14d] building new (working tree, HEAD {head_rev[:9]}{', dirty' if dirty else ''})", flush=True)
    new_exe = build_test_exe(REPO / "engine", None, work / "build_new.log")
    bindir = work / "bin"
    bindir.mkdir(exist_ok=True)
    arms = {"new": bindir / "v14_new", "base": bindir / "v14_base", "aa": bindir / "v14_aa"}
    shutil.copy2(new_exe, arms["new"])
    shutil.copy2(base_exe, arms["base"])
    shutil.copy2(new_exe, arms["aa"])
    return {
        "base_rev": base_rev, "head_rev": head_rev, "new_tree_dirty_engine": bool(dirty),
        "test_harness_overlay": TEST_REL, "arms": {k: str(v) for k, v in arms.items()},
    }


def clock_mean(csv_path: Path, t0_ms: float, t1_ms: float):
    """Activity-weighted mean active GPU MHz between t0 and t1 (None if no samples)."""
    num = den = 0.0
    try:
        with open(csv_path) as f:
            for row in csv.reader(line for line in f if not line.startswith("#")):
                if not row or row[0] == "unix_ms":
                    continue
                t, act, mhz = float(row[0]), float(row[1]), float(row[2])
                if t0_ms <= t <= t1_ms and act > 0:
                    num += act * mhz
                    den += act
    except FileNotFoundError:
        return None
    return num / den if den > 0 else None


def run_probe(exe: str, out: Path, log: Path) -> dict:
    env = dict(os.environ)
    env.setdefault("LLMH_PACK", str(Path.home() / ".cache/llm-homelab/pack-aligned"))
    env["LLMH_V14_PROBE_OUT"] = str(out)
    out.unlink(missing_ok=True)
    t0 = time.time() * 1e3
    p = subprocess.run([exe, "--exact", PROBE, "--ignored", "--nocapture", "--test-threads=1"],
                       env=env, text=True, capture_output=True)
    t1 = time.time() * 1e3
    log.write_text(p.stdout + p.stderr)
    if p.returncode != 0 or not out.exists():
        sys.exit(f"probe failed ({exe}); see {log}")
    doc = json.loads(out.read_text())
    doc["t0_ms"], doc["t1_ms"] = t0, t1
    return doc


def run_series(manifest: dict, cycles: int, work: Path) -> dict:
    if "AC Power" not in sh(["pmset", "-g", "batt"]):
        print("[ab_v14d] not on AC power; aborting", file=sys.stderr)
        sys.exit(2)
    pm_before = pmset()
    gf_csv = work / "gpufreq.csv"
    gf_csv.unlink(missing_ok=True)
    sampler = None
    gf = REPO / "bench/tools/gpufreq.py"
    try:
        sampler = subprocess.Popen([sys.executable, str(gf), str(gf_csv), "100"],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(0.5)
    except OSError:
        sampler = None
    arms = manifest["arms"]
    order = ["new", "base", "aa", "aa", "base", "new"]
    samples = []
    raw = work / "runs"
    raw.mkdir(exist_ok=True)
    try:
        w = run_probe(arms["new"], raw / "warmup.json", raw / "warmup.log")
        print(f"[ab_v14d] warmup (discarded) new={w['value']:.4f}", flush=True)
        for c in range(cycles):
            for slot, arm in enumerate(order):
                tag = f"c{c}_s{slot}_{arm}"
                d = run_probe(arms[arm], raw / f"{tag}.json", raw / f"{tag}.log")
                d.update({"cycle": c, "slot": slot, "arm": arm})
                samples.append(d)
                print(f"[ab_v14d] cycle {c} slot {slot} {arm:4s} paired={d['value']:.4f}", flush=True)
    finally:
        if sampler is not None:
            sampler.terminate()
            sampler.wait(timeout=10)
    pm_after = pmset()
    for d in samples:
        d["gpu_mhz_active_mean"] = clock_mean(gf_csv, d["t0_ms"], d["t1_ms"])
    t0, t1 = samples[0]["t0_ms"], samples[-1]["t1_ms"]
    return {"samples": samples, "pmset_before": pm_before, "pmset_after": pm_after,
            "window_gpu_mhz_active_mean": clock_mean(gf_csv, t0, t1),
            "window_s": (t1 - t0) / 1e3, "gpufreq_csv": str(gf_csv)}


def summarize(manifest: dict, series: dict, cycles: int) -> dict:
    s = series["samples"]
    by = {a: [d["value"] for d in s if d["arm"] == a] for a in ("new", "base", "aa")}
    cyc_ratio, cyc_aa = [], []
    for c in range(cycles):
        m = {a: statistics.fmean(d["value"] for d in s if d["cycle"] == c and d["arm"] == a)
             for a in ("new", "base", "aa")}
        cyc_ratio.append(m["new"] / m["base"])
        cyc_aa.append(m["aa"] / m["new"])
    ratio = statistics.median(cyc_ratio)
    aa = statistics.median(cyc_aa)
    med = {a: statistics.median(v) for a, v in by.items()}
    n = min(len(v) for v in by.values())
    mhz = series["window_gpu_mhz_active_mean"]
    aa_ok = abs(aa - 1.0) <= AA_TOL
    valid = aa_ok and n >= MIN_N and "AC Power" in series["pmset_after"]["batt"]
    passed = valid and ratio <= RATIO_MAX
    return {
        "test": "ab_v14d",
        "metric": "V14.verify3_over_decode1_paired",
        "criterion": f"new/base <= {RATIO_MAX} with |A/A - 1| <= {AA_TOL}, N >= {MIN_N} per arm, same window",
        "order_per_cycle": ["new", "base", "aa", "aa", "base", "new"],
        "cycles": cycles,
        "n_per_arm": n,
        "new_over_base": ratio,
        "aa_new_copy_over_new": aa,
        "new_over_base_per_cycle": cyc_ratio,
        "aa_per_cycle": cyc_aa,
        "new_over_base_of_medians": med["new"] / med["base"],
        "aa_of_medians": med["aa"] / med["new"],
        "arm_median": med,
        "arm_values": by,
        "window_gpu_mhz_active_mean": mhz,
        "window_ge_1200mhz": (mhz is not None and mhz >= 1200.0),
        "aa_ok": aa_ok,
        "valid": valid,
        "pass": passed,
        **manifest,
        **{k: v for k, v in series.items() if k != "samples"},
        "samples": s,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="08b9ffe", help="base commit (default 08b9ffe, before IDXv)")
    ap.add_argument("--cycles", type=int, default=4, help="palindromic cycles; N per arm = 2*cycles (>= 3)")
    ap.add_argument("--work", default="/tmp/idxv2/ab_v14d", help="work dir (sources, targets, raw runs, JSON)")
    ap.add_argument("--out", default=None, help="result JSON (default <work>/ab_v14d.json)")
    ap.add_argument("--_series", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if 2 * args.cycles < MIN_N:
        sys.exit(f"--cycles {args.cycles} gives N={2 * args.cycles} < {MIN_N} per arm")
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)

    if args._series:  # inner run, already under lockf
        manifest = json.loads(Path(args._series).read_text())
        series = run_series(manifest, args.cycles, work)
        (work / "series.json").write_text(json.dumps(series, indent=1))
        return

    manifest = prepare(args, work)
    mpath = work / "manifest.json"
    mpath.write_text(json.dumps(manifest, indent=1))
    # Hold the pack lock for the whole series (the window must be ours alone).
    inner = ["lockf", "-k", LOCK, sys.executable, str(Path(__file__).resolve()),
             "--cycles", str(args.cycles), "--work", str(work), "--_series", str(mpath)]
    print(f"[ab_v14d] running {args.cycles} cycles under lockf {LOCK}", flush=True)
    if subprocess.run(inner).returncode != 0:
        sys.exit(2)
    series = json.loads((work / "series.json").read_text())
    res = summarize(manifest, series, args.cycles)
    out = Path(args.out) if args.out else work / "ab_v14d.json"
    out.write_text(json.dumps(res, indent=1))
    mhz = res["window_gpu_mhz_active_mean"]
    print(f"[ab_v14d] new/base={res['new_over_base']:.4f} (medians {res['new_over_base_of_medians']:.4f}) "
          f"A/A={res['aa_new_copy_over_new']:.4f} N={res['n_per_arm']}/arm "
          f"window={'%.0f' % mhz if mhz else 'n/a'} MHz {res['window_s']:.0f}s")
    print(f"[ab_v14d] arm medians: new={res['arm_median']['new']:.4f} base={res['arm_median']['base']:.4f} "
          f"aa={res['arm_median']['aa']:.4f}")
    verdict = "PASS" if res["pass"] else ("INVALID" if not res["valid"] else "FAIL")
    print(f"[ab_v14d] {verdict} (criterion: {res['criterion']}) -> {out}")
    sys.exit(0 if res["pass"] else (2 if not res["valid"] else 1))


if __name__ == "__main__":
    main()
