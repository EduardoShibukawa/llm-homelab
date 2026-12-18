#!/usr/bin/env python3
"""Named-command runner for ARQ0c.

This module is the single implementation behind the root ``justfile`` and its
``Makefile`` fallback.  GPU recipes fail closed unless the host is on AC,
use ``lockf -k /tmp/llmh-pack.lock``, build release artifacts, and run pack
tests serially.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Iterable, Sequence

ROOT = Path(__file__).absolute().parents[3]
ENGINE = ROOT / "engine"
RUNNER = ROOT / "docs" / "tasks" / "_runner"
LOCK = "/tmp/llmh-pack.lock"
PACK = Path.home() / ".cache" / "llm-homelab" / "pack-aligned"
HOST = "127.0.0.1"
DEFAULT_NONCE_SEED = "arq0c"

PACK_GATES: tuple[tuple[str, bool], ...] = (
    # ARQ-COMMON G-pack: the ignored flag is part of the long-form command.
    ("idxb_sparse", False),
    ("idxc_plan", True),
    ("v9_e2e", True),
    ("v11b_fused", True),
    ("v13b_mtp", True),
    ("v14_verify", True),
    ("v15_spec", True),
    ("idxg_long_mtp", True),
)


class RunnerError(RuntimeError):
    """A named recipe could not complete."""


def command_text(cmd: Sequence[object]) -> str:
    return shlex.join(str(part) for part in cmd)


def run(
    cmd: Sequence[object],
    *,
    cwd: Path = ROOT,
    env: dict[str, str] | None = None,
    check: bool = True,
    capture: bool = False,
) -> subprocess.CompletedProcess[str]:
    rendered = command_text(cmd)
    print(f"+ {rendered}", flush=True)
    result = subprocess.run(
        [str(part) for part in cmd],
        cwd=cwd,
        env=env,
        check=False,
        text=True,
        capture_output=capture,
    )
    if capture and result.stdout:
        print(result.stdout, end="", flush=True)
    if capture and result.stderr:
        print(result.stderr, end="", file=sys.stderr, flush=True)
    if check and result.returncode != 0:
        raise RunnerError(f"command failed with exit {result.returncode}: {rendered}")
    return result


def require_ac() -> str:
    """Abort before any GPU work unless macOS reports AC power."""
    result = run(["pmset", "-g", "batt"], capture=True, check=False)
    output = (result.stdout or "") + (result.stderr or "")
    if result.returncode != 0:
        raise RunnerError("could not read pmset -g batt")
    if "AC Power" not in output:
        raise RunnerError(
            "benchmark requires AC power (pmset -g batt did not report 'AC Power')"
        )
    return output.strip()


def locked_env_cmd(
    cmd: Sequence[object], extra_env: Sequence[tuple[str, str]] = ()
) -> list[str]:
    env_args = [f"LLMH_PACK={PACK}", *(f"{key}={value}" for key, value in extra_env)]
    return ["lockf", "-k", LOCK, "env", *env_args, *(str(part) for part in cmd)]


def validate_test_name(name: str) -> None:
    if not name or not all(ch.isalnum() or ch in "_-" for ch in name):
        raise RunnerError(f"invalid Rust test target: {name!r}")


def recipe_test() -> None:
    require_ac()
    cmd = [
        "cargo",
        "test",
        "--workspace",
        "--release",
        "--",
        "--test-threads=1",
    ]
    run(locked_env_cmd(cmd), cwd=ENGINE)


def run_gate(test_name: str, *, ignored: bool) -> None:
    validate_test_name(test_name)
    require_ac()
    test_args = ["--nocapture", "--test-threads=1"]
    if ignored:
        test_args.insert(0, "--ignored")
    cmd = [
        "cargo",
        "test",
        "--release",
        "-p",
        "gpu",
        "--test",
        test_name,
        "--",
        *test_args,
    ]
    run(locked_env_cmd(cmd), cwd=ENGINE)


def recipe_gate(test_name: str) -> None:
    validate_test_name(test_name)
    source = ENGINE / "crates" / "gpu" / "tests" / f"{test_name}.rs"
    if not source.is_file():
        raise RunnerError(f"Rust integration test does not exist: {source}")
    # Gate semantics: run ignored tests when the target has #[ignore] gates;
    # otherwise run the ordinary test target.  This avoids a false green from
    # `cargo test --ignored` selecting zero tests.  Common targets use their
    # authoritative long-form mapping (notably idxb_sparse is not ignored).
    common = {name: is_ignored for name, is_ignored in PACK_GATES}
    ignored = common.get(test_name, "#[ignore" in source.read_text())
    run_gate(test_name, ignored=ignored)


def recipe_gates_pack() -> None:
    failures: list[str] = []
    for test_name, ignored in PACK_GATES:
        print(f"\n=== ARQ0c G-pack: {test_name} ===", flush=True)
        try:
            run_gate(test_name, ignored=ignored)
        except RunnerError as exc:
            failures.append(test_name)
            print(f"ARQ0c G-pack FAILED: {test_name}: {exc}", file=sys.stderr, flush=True)
    passed = len(PACK_GATES) - len(failures)
    print(
        f"\nARQ0c G-pack: {passed}/{len(PACK_GATES)} gates passed; "
        f"failures={','.join(failures) if failures else 'none'}",
        flush=True,
    )
    if failures:
        raise RunnerError(f"G-pack failures: {', '.join(failures)}")


def build_server(root: Path, target_dir: Path | None = None) -> Path:
    env = dict(os.environ)
    if target_dir is not None:
        env["CARGO_TARGET_DIR"] = str(target_dir)
    run(
        ["cargo", "build", "--release", "-p", "server", "--bin", "serve"],
        cwd=root / "engine",
        env=env,
    )
    if target_dir is not None:
        binary = target_dir / "release" / "serve"
    else:
        binary = root / "engine" / "target" / "release" / "serve"
    if not binary.is_file():
        raise RunnerError(f"release server binary was not produced: {binary}")
    return binary


def wait_health(port: int, proc: subprocess.Popen[str], timeout_s: float = 300.0) -> None:
    deadline = time.monotonic() + timeout_s
    url = f"http://{HOST}:{port}/health"
    last_error = "no response"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RunnerError(f"server exited before becoming healthy (exit {proc.returncode})")
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                payload = json.load(response)
            if payload.get("ok") is True:
                print(f"server healthy on {HOST}:{port}", flush=True)
                return
            last_error = f"health response not ready: {payload!r}"
        except (OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
            last_error = str(exc)
        time.sleep(0.5)
    raise RunnerError(f"server did not become healthy within {timeout_s}s: {last_error}")


def stop_process_group(proc: subprocess.Popen[str] | None) -> None:
    """Terminate the complete lockf/server process group, never leaving a child."""
    if proc is None:
        return
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                print(f"warning: server process group {proc.pid} did not exit", file=sys.stderr)
    else:
        proc.wait()


def wait_port_closed(port: int, timeout_s: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.2)
            if sock.connect_ex((HOST, port)) != 0:
                return True
        time.sleep(0.1)
    return False


def start_server(
    binary: Path,
    port: int,
    log_path: Path,
    *,
    cwd: Path = ROOT,
) -> subprocess.Popen[str]:
    cmd = locked_env_cmd(
        [str(binary)],
        extra_env=(
            ("LLMH_BACKEND", "metal"),
            ("LLMH_QSA_INDEXER", "1"),
            ("LLMH_KV_CAP", "32768"),
            ("LLMH_BIND", f"{HOST}:{port}"),
        ),
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_handle = log_path.open("w")
    print(f"server log: {log_path}", flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    # Keep the descriptor alive until the child is reaped; the child inherited it.
    proc._arq0c_log_handle = log_handle  # type: ignore[attr-defined]
    return proc


def close_server_log(proc: subprocess.Popen[str] | None) -> None:
    if proc is None:
        return
    handle = getattr(proc, "_arq0c_log_handle", None)
    if handle is not None:
        handle.close()


def run_decode_client(
    port: int,
    contexts: Sequence[str],
    output: Path,
    *,
    runs: int,
    warmup: int,
    nonce_seed: str | None = None,
    client: Path | None = None,
) -> dict:
    script = client or (ROOT / "bench" / "decode_bench" / "run_decode.py")
    sampler = ROOT / "bench" / "tools" / "gpufreq.py"
    if not script.is_file():
        raise RunnerError(f"decode client is missing: {script}")
    print(f"GPU clock sampler: {sampler}", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(script),
        "--port",
        str(port),
        "--ctx",
        *contexts,
        "--runs",
        str(runs),
        "--warmup",
        str(warmup),
        "--out",
        str(output),
    ]
    if nonce_seed is not None:
        cmd.extend(("--nonce-seed", nonce_seed))
    run(cmd)
    if not output.is_file():
        raise RunnerError(f"decode client did not write its result: {output}")
    result = json.loads(output.read_text())
    if result.get("power") != "AC Power" or result.get("valid") is not True:
        raise RunnerError(f"decode result is not valid AC evidence: {output}")
    return result


def recipe_bench_server(
    port: int, contexts: Sequence[str], nonce_seed: str | None = None
) -> None:
    if not contexts:
        raise RunnerError("bench-server requires at least one context (1k, 8k or 32k)")
    runs = int(os.environ.get("BENCH_RUNS", "3"))
    warmup = int(os.environ.get("BENCH_WARMUP", "1"))
    if runs < 1 or warmup < 0:
        raise RunnerError("BENCH_RUNS must be >= 1 and BENCH_WARMUP must be >= 0")
    require_ac()
    binary = build_server(ROOT)
    work = Path(os.environ.get("BENCH_WORK", "/tmp/arq0c/bench-server"))
    stamp = time.strftime("%Y%m%d-%H%M%S")
    output = Path(
        os.environ.get(
            "BENCH_OUT", str(work / f"decode-{port}-{stamp}.json")
        )
    )
    log_path = work / f"server-{port}-{stamp}.log"
    proc: subprocess.Popen[str] | None = None
    try:
        proc = start_server(binary, port, log_path)
        wait_health(port, proc)
        result = run_decode_client(
            port,
            contexts,
            output,
            runs=runs,
            warmup=warmup,
            nonce_seed=nonce_seed,
        )
        for context in contexts:
            item = result["ctx"][context]
            print(
                f"ARQ0c bench-server {context}: median decode "
                f"{item['median_decode_tok_s']} tok/s; all_ok={item['all_ok']}; "
                f"clock={result.get('gpu_mhz_active_mean')} MHz "
                f"(active={result.get('gpu_active_frac')})",
                flush=True,
            )
        if not all(result["ctx"][ctx]["all_ok"] for ctx in contexts):
            raise RunnerError(f"one or more decode runs failed: {output}")
        print(f"ARQ0c bench-server result: {output}", flush=True)
    finally:
        stop_process_group(proc)
        close_server_log(proc)
        if not wait_port_closed(port):
            raise RunnerError(f"server port {port} remained open after cleanup")


def resolve_ref(ref: str) -> str:
    result = run(
        ["git", "rev-parse", "--verify", f"{ref}^{{commit}}"],
        capture=True,
        check=False,
    )
    commit = (result.stdout or "").strip()
    if result.returncode != 0 or not commit:
        raise RunnerError(f"invalid git ref: {ref}")
    return commit


def safe_scratch(path: Path) -> Path:
    """Refuse to delete/recreate anything outside /tmp (or /private/tmp) or inside the repo."""
    resolved = path.expanduser().resolve()
    allowed = (Path("/tmp").resolve(), Path("/private/tmp"))
    if not any(resolved == a or a in resolved.parents for a in allowed) or resolved in allowed:
        raise RunnerError(f"scratch path must be a subdirectory of /tmp: {path}")
    if resolved == ROOT.resolve() or ROOT.resolve() in resolved.parents:
        raise RunnerError(f"scratch path must not be inside the repository: {path}")
    return path


def extract_ref(commit: str, destination: Path) -> Path:
    safe_scratch(destination)
    stamp = destination / ".arq0c_ref"
    if destination.is_dir() and stamp.is_file() and stamp.read_text().strip() == commit:
        return destination
    if destination.exists() or destination.is_symlink():
        if destination.is_dir() and not destination.is_symlink():
            shutil.rmtree(destination)
        else:
            destination.unlink()
    destination.mkdir(parents=True)
    archive = subprocess.Popen(
        ["git", "archive", commit],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        text=False,
    )
    assert archive.stdout is not None
    extracted = subprocess.run(
        ["tar", "-x", "-C", str(destination)],
        stdin=archive.stdout,
        check=False,
    )
    archive.stdout.close()
    archive_rc = archive.wait()
    if extracted.returncode != 0 or archive_rc != 0:
        raise RunnerError(f"git archive failed for {commit}")
    stamp.write_text(commit + "\n")
    return destination


def link_bench(source: Path) -> None:
    bench = source / "bench"
    if bench.exists() and not bench.is_symlink():
        shutil.rmtree(bench)
    elif bench.is_symlink():
        bench.unlink()
    bench.symlink_to(ROOT / "bench", target_is_directory=True)


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((HOST, 0))
        return int(sock.getsockname()[1])


def abba_order(runs_per_arm: int) -> list[str]:
    if runs_per_arm < 1:
        raise RunnerError("AB_RUNS must be >= 1")
    order: list[str] = []
    while len(order) < runs_per_arm * 2:
        order.extend(("base", "new", "new", "base"))
    return order[: runs_per_arm * 2]


def recipe_ab(
    base_ref: str,
    new_ref: str,
    contexts: Sequence[str],
    nonce_seed: str = DEFAULT_NONCE_SEED,
) -> None:
    if not contexts:
        raise RunnerError("ab requires at least one context (1k, 8k or 32k)")
    runs_per_arm = int(os.environ.get("AB_RUNS", "3"))
    if runs_per_arm < 1:
        raise RunnerError("AB_RUNS must be >= 1")
    require_ac()
    base_commit = resolve_ref(base_ref)
    new_commit = resolve_ref(new_ref)
    work = Path(os.environ.get("AB_WORK", "/tmp/arq0c/ab"))
    work.mkdir(parents=True, exist_ok=True)
    base_src = extract_ref(base_commit, work / "base_src")
    new_src = base_src if base_commit == new_commit else extract_ref(new_commit, work / "new_src")
    link_bench(base_src)
    if new_src is not base_src:
        link_bench(new_src)

    base_binary = build_server(base_src, work / "target_base")
    new_binary = base_binary if base_commit == new_commit else build_server(new_src, work / "target_new")
    base_port = free_port()
    new_port = free_port()
    order = abba_order(runs_per_arm)
    samples: list[dict] = []

    for slot, arm in enumerate(order):
        require_ac()
        source = base_src if arm == "base" else new_src
        binary = base_binary if arm == "base" else new_binary
        port = base_port if arm == "base" else new_port
        tag = f"slot-{slot:02d}-{arm}"
        log_path = work / f"server-{tag}.log"
        output = work / f"decode-{tag}.json"
        proc: subprocess.Popen[str] | None = None
        try:
            proc = start_server(binary, port, log_path, cwd=source)
            wait_health(port, proc)
            result = run_decode_client(
                port,
                contexts,
                output,
                runs=1,
                warmup=0,
                nonce_seed=nonce_seed,
            )
        finally:
            stop_process_group(proc)
            close_server_log(proc)
            if not wait_port_closed(port):
                raise RunnerError(f"server port {port} remained open after cleanup")
        samples.append(
            {
                "slot": slot,
                "arm": arm,
                "result": str(output),
                "ctx": result["ctx"],
                "gpu_mhz_active_mean": result.get("gpu_mhz_active_mean"),
                "gpu_active_frac": result.get("gpu_active_frac"),
            }
        )
        values = {
            context: result["ctx"][context]["median_decode_tok_s"] for context in contexts
        }
        print(f"ARQ0c ab slot {slot} {arm}: {values}", flush=True)

    summary: dict = {
        "base_ref": base_ref,
        "base_commit": base_commit,
        "new_ref": new_ref,
        "new_commit": new_commit,
        "contexts": list(contexts),
        "nonce_seed": nonce_seed,
        "runs_per_arm": runs_per_arm,
        "order": order,
        "samples": samples,
    }
    summary["median_decode_tok_s"] = {}
    summary["new_over_base"] = {}
    summary["median_ttft_s"] = {}
    summary["new_over_base_ttft"] = {}
    for context in contexts:
        decode_by_arm = {
            arm: [
                sample["ctx"][context]["median_decode_tok_s"]
                for sample in samples
                if sample["arm"] == arm
            ]
            for arm in ("base", "new")
        }
        ttft_by_arm = {
            arm: [
                sample["ctx"][context]["median_ttft_s"]
                for sample in samples
                if sample["arm"] == arm
            ]
            for arm in ("base", "new")
        }
        decode_medians = {
            arm: statistics.median(values) for arm, values in decode_by_arm.items()
        }
        ttft_medians = {arm: statistics.median(values) for arm, values in ttft_by_arm.items()}
        summary["median_decode_tok_s"][context] = decode_medians
        summary["new_over_base"][context] = decode_medians["new"] / decode_medians["base"]
        summary["median_ttft_s"][context] = ttft_medians
        summary["new_over_base_ttft"][context] = ttft_medians["new"] / ttft_medians["base"]
    summary_path = Path(os.environ.get("AB_OUT", str(work / "summary.json")))
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"ARQ0c ab summary: {summary_path}", flush=True)
    for context in contexts:
        print(
            f"ARQ0c ab {context}: base={summary['median_decode_tok_s'][context]['base']} "
            f"new={summary['median_decode_tok_s'][context]['new']} "
            f"new/base={summary['new_over_base'][context]}; "
            f"TTFT base={summary['median_ttft_s'][context]['base']} "
            f"new={summary['median_ttft_s'][context]['new']} "
            f"new/base={summary['new_over_base_ttft'][context]}",
            flush=True,
        )


def recipe_ab_v14d(base_ref: str) -> None:
    require_ac()
    commit = resolve_ref(base_ref)
    cycles = int(os.environ.get("AB_V14D_CYCLES", "4"))
    if cycles < 3:
        raise RunnerError("AB_V14D_CYCLES must be >= 3 (N >= 6 per arm)")
    work = Path(os.environ.get("AB_V14D_WORK", f"/tmp/arq0c/ab_v14d/{commit}"))
    output = Path(os.environ.get("AB_V14D_OUT", str(work / "ab_v14d.json")))
    script = ROOT / "bench" / "tools" / "ab_v14d.py"
    if not script.is_file():
        raise RunnerError(f"ab_v14d helper is missing: {script}")
    cmd = [
        sys.executable,
        str(script),
        "--base",
        base_ref,
        "--cycles",
        str(cycles),
        "--work",
        str(work),
        "--out",
        str(output),
    ]
    run(cmd)


def recipe_ratchet() -> None:
    run([sys.executable, str(RUNNER / "ratchet.py"), "check"])


def replace_with_symlink(path: Path, target: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not path.is_symlink():
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
    elif path.is_symlink():
        path.unlink()
    path.symlink_to(target, target_is_directory=target.is_dir())


def recipe_judge_copy(tag: str) -> None:
    commit = resolve_ref(tag)
    slug = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in tag)
    destination = Path(
        os.environ.get("JUDGE_COPY_DIR", f"/tmp/arq0c/judge-copy/{slug}")
    )
    safe_scratch(destination)
    if destination.exists() or destination.is_symlink():
        if destination.is_dir() and not destination.is_symlink():
            shutil.rmtree(destination)
        else:
            destination.unlink()
    destination.mkdir(parents=True)
    archive = subprocess.Popen(
        ["git", "archive", commit],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        text=False,
    )
    assert archive.stdout is not None
    extracted = subprocess.run(
        ["tar", "-x", "-C", str(destination)],
        stdin=archive.stdout,
        check=False,
    )
    archive.stdout.close()
    archive_rc = archive.wait()
    if extracted.returncode != 0 or archive_rc != 0:
        raise RunnerError(f"git archive failed for {tag}")

    # The archive intentionally omits ignored bench data and current tooling.
    replace_with_symlink(destination / "bench", ROOT / "bench")
    replace_with_symlink(
        destination / "docs" / "benchmarks" / "ratchet.json",
        ROOT / "docs" / "benchmarks" / "ratchet.json",
    )
    replace_with_symlink(
        destination / "docs" / "tasks" / "_runner" / "ratchet.py",
        ROOT / "docs" / "tasks" / "_runner" / "ratchet.py",
    )
    replace_with_symlink(
        destination / "docs" / "tasks" / "_runner" / "arq0c.py",
        ROOT / "docs" / "tasks" / "_runner" / "arq0c.py",
    )
    replace_with_symlink(destination / "justfile", ROOT / "justfile")
    replace_with_symlink(destination / "Makefile", ROOT / "Makefile")
    manifest = {
        "tag": tag,
        "commit": commit,
        "destination": str(destination),
        "bench": str(destination / "bench"),
        "ratchet": str(destination / "docs" / "benchmarks" / "ratchet.json"),
        "tooling": str(destination / "docs" / "tasks" / "_runner" / "arq0c.py"),
    }
    (destination / ".arq0c-judge-copy.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    print(f"ARQ0c judge copy: {destination}", flush=True)
    print(json.dumps(manifest, indent=2), flush=True)


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="recipe", required=True)

    sub.add_parser("test")
    gate = sub.add_parser("gate")
    gate.add_argument("--test", required=True)
    sub.add_parser("gates-pack")
    bench = sub.add_parser("bench-server")
    bench.add_argument("--port", type=int, required=True)
    bench.add_argument("--ctx", nargs="+", required=True)
    bench.add_argument("--nonce-seed")
    ab = sub.add_parser("ab")
    ab.add_argument("--base", required=True)
    ab.add_argument("--new", required=True)
    ab.add_argument("--ctx", nargs="+", required=True)
    ab.add_argument("--nonce-seed", default=DEFAULT_NONCE_SEED)
    abv14 = sub.add_parser("ab-v14d")
    abv14.add_argument("--base", required=True)
    sub.add_parser("ratchet")
    judge = sub.add_parser("judge-copy")
    judge.add_argument("--tag", required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])
    try:
        if args.recipe == "test":
            recipe_test()
        elif args.recipe == "gate":
            recipe_gate(args.test)
        elif args.recipe == "gates-pack":
            recipe_gates_pack()
        elif args.recipe == "bench-server":
            recipe_bench_server(args.port, args.ctx, args.nonce_seed)
        elif args.recipe == "ab":
            recipe_ab(args.base, args.new, args.ctx, args.nonce_seed)
        elif args.recipe == "ab-v14d":
            recipe_ab_v14d(args.base)
        elif args.recipe == "ratchet":
            recipe_ratchet()
        elif args.recipe == "judge-copy":
            recipe_judge_copy(args.tag)
        else:
            raise RunnerError(f"unknown recipe: {args.recipe}")
    except RunnerError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
