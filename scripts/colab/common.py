"""Helpers shared by the Colab measurement jobs (probe, references).

Runs inside the Colab runtime. Imported by `colab_job.py` after the source
archive is unpacked; it has no dependency outside the standard library.
"""

import json
import os
import shutil
import subprocess
import sys
import threading
import time

CONTENT = "/content"
WORKDIR = os.path.join(CONTENT, "llmh")
CARGO_HOME = os.path.expanduser("~/.cargo")


def log(message):
    print(f"[colab-job] {message}", flush=True)


class Heartbeat:
    """Prints a line every `every` seconds while a long Python step runs.

    `colab exec` gives up when the kernel sends nothing for 30 s, so every step
    that can be silent longer than that runs inside one of these.
    """

    def __init__(self, label, every=15):
        self.label, self.every = label, every
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._beat, daemon=True)

    def _beat(self):
        started = time.time()
        while not self.done.wait(self.every):
            log(f"... {self.label} ({int(time.time() - started)} s)")

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.done.set()
        self.thread.join()
        return False


def run(cmd, cwd=None, env=None, check=True):
    """Runs `cmd`, streams its output and returns (returncode, output)."""
    log("$ " + " ".join(cmd))
    proc = subprocess.Popen(
        cmd, cwd=cwd, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=1
    )
    lines = []
    with Heartbeat("still running"):
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lines.append(line)
        proc.wait()
    output = "".join(lines)
    if check and proc.returncode != 0:
        raise RuntimeError(f"failed ({proc.returncode}): {' '.join(cmd)}")
    return proc.returncode, output


def rust_env():
    env = dict(os.environ)
    env["PATH"] = os.pathsep.join([os.path.join(CARGO_HOME, "bin"), "/usr/local/cuda/bin", env.get("PATH", "")])
    return env


def install_rust(env):
    """Installs the toolchain pinned by engine/rust-toolchain.toml."""
    if shutil.which("rustup", path=env["PATH"]) is None:
        run(["bash", "-c", "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain none"])
    run(["rustup", "toolchain", "install"], cwd=os.path.join(WORKDIR, "engine"), env=env)


def missing_fields(value, prefix=""):
    """Dotted paths of every None leaf in a nested dict (lists are leaves)."""
    if value is None:
        return [prefix or "<root>"]
    if not isinstance(value, dict):
        return []
    out = []
    for key, item in value.items():
        out += missing_fields(item, f"{prefix}.{key}" if prefix else key)
    return out


def result_line(result):
    return "LLMH_COLAB_RESULT " + json.dumps(result, separators=(",", ":"), sort_keys=True)
