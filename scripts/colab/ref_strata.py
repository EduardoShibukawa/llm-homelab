"""Reference R1: Strata on the free Colab T4 (LH-I002-S01, scope item 4).

Runs inside the runtime through colab_job.py (`job=ref-strata`). Strata is built from
source for CUDA `sm_75` at a release tag (`job["strata_tag"]`, or the latest release,
recorded in the result) with the commands of its docs/SOURCE_INSTALL.md.

Strata documents no one-shot command line: every inference path goes through its own
HTTP server. So the job has two modes:

- `discover` (while LAUNCH below is None): build, then record the engine's own `--help`
  and the build layout, without downloading any weights. One cheap session that tells the
  next commit how to start the engine without guessing flags.
- `measure` (LAUNCH set): download the Qwen4-35B-A3B Compact pack, the PLE (engram) table
  and the MTP draft file from strata-engine/Qwen4-35B-A3B-Strata, start the server bound to
  127.0.0.1 (no tunnel, stopped before the job ends), and measure, 3 repetitions each:
  prefill of the 512 and 4096-token fixed prompts, 256 greedy decode tokens on the code-edit
  and prose prompts with and without the MTP draft, and VRAM and host RAM peaks. Timings
  come from the `timings` object of each reply. If the engine does not start, the result
  keeps the log tail; the SPEC asks for that plus Strata's stated requirement ("every pack
  starts on a graphics card with 6 GB of memory"; no host RAM figure is published).
"""

import glob
import json
import os
import shutil
import statistics
import subprocess
import time
import urllib.request

from common import CONTENT, Heartbeat, log, run
from probe import download
from ref_llamacpp import PeakSampler, http_json, load_prompts, spread, tail

REPO = "https://github.com/Niko1221/Strata"
PACK_REPO = "strata-engine/Qwen4-35B-A3B-Strata"
PACK_FILES = ["Qwen4-35B-A3B-Compact.strata", "Qwen4-35B-A3B-PLE-Q4.gguf", "Qwen4-35B-A3B-MTP.strata"]
WORK = os.path.join(CONTENT, "llmh_strata")
SRC = os.path.join(WORK, "Strata")
MODEL_DIR = os.path.join(WORK, "model")
PORT = 8080  # Strata's default, loopback only
REPS = 3
DISCOVERY_CHARS = 12000

# Engine command once discovery has shown the flags; {bin}, {pack}, {ple}, {mtp}, {port}
# are filled in. None = discover mode. `mtp_flags` are added for the "with MTP" side.
LAUNCH = None
MTP_FLAGS = []


def latest_tag(opener=urllib.request.urlopen):
    with opener("https://api.github.com/repos/Niko1221/Strata/releases/latest") as response:
        return json.load(response)["tag_name"]


def checked(sh, cmd):
    """Runs a build step; on failure the error carries the output tail."""
    code, out = sh(cmd, check=False)
    if code != 0:
        raise RuntimeError(f"exit {code}: {' '.join(cmd[:3])}: {tail(out, 12)}")
    return out


def build(tag, sh=run, src=SRC):
    shutil.rmtree(src, ignore_errors=True)
    checked(sh, ["git", "clone", "-q", "--depth", "1", "--branch", tag, REPO + ".git", src])
    started = time.perf_counter()
    checked(sh, ["cmake", "-S", os.path.join(src, "engine"), "-B", os.path.join(src, "build"), "-DCMAKE_BUILD_TYPE=Release",
        "-DSTRATA_ENABLE_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=75"])
    checked(sh, ["cmake", "--build", os.path.join(src, "build"), "--target", "strata", "-j", str(os.cpu_count() or 2)])
    return {"tag": tag, "build_s": round(time.perf_counter() - started, 1), "cuda_arch": "75"}


def engine_binary(src=SRC):
    for path in sorted(glob.glob(os.path.join(src, "build", "**", "strata"), recursive=True)):
        if os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    raise RuntimeError("strata binary not found under build/")


def discover(sh=run, src=SRC):
    exe = engine_binary(src)
    _, help_text = sh([exe, "--help"], check=False)
    layout = sorted(os.path.relpath(p, src) for p in glob.glob(os.path.join(src, "build", "*")))
    serve = sorted(os.path.relpath(p, src) for p in glob.glob(os.path.join(src, "terminal", "serve", "*.py")))
    return {"binary": os.path.relpath(exe, src), "help": help_text[:DISCOVERY_CHARS],
            "build_layout": layout[:80], "serve_scripts": serve[:40]}


def launch_command(exe, mtp, files=None, launch=None, port=PORT):
    launch = launch or LAUNCH
    files = files or {name: os.path.join(MODEL_DIR, name) for name in PACK_FILES}
    values = {"bin": exe, "pack": files[PACK_FILES[0]], "ple": files[PACK_FILES[1]], "mtp": files[PACK_FILES[2]],
              "port": str(port)}
    cmd = [part.format(**values) for part in launch]
    if mtp:
        cmd += [part.format(**values) for part in MTP_FLAGS]
    if "127.0.0.1" not in cmd and "--host" in cmd:
        raise ValueError("the server must bind to 127.0.0.1")
    return cmd


def wait_ready(get, seconds=1200):
    started = time.time()
    with Heartbeat("waiting for the Strata server"):
        while time.time() - started < seconds:
            try:
                get(f"http://127.0.0.1:{PORT}/v1/models")
                return True
            except Exception:
                time.sleep(3)
    return False


def chat(post, text, max_tokens):
    reply = post(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                 {"messages": [{"role": "user", "content": text}], "max_tokens": max_tokens, "temperature": 0,
                  "stream": False})
    t = reply.get("timings") or {}
    return {"prompt_tokens": t.get("prompt_n"), "prompt_tok_s": t.get("prompt_per_second"),
            "decode_tokens": t.get("predicted_n"), "decode_tok_s": t.get("predicted_per_second"),
            "timings": t}


def measure_side(cmd, prompts, popen=subprocess.Popen, get=http_json, post=http_json):
    log("$ " + " ".join(cmd))
    log_path = os.path.join(WORK, "strata-server.log")
    with open(log_path, "w") as server_log:
        proc = popen(cmd, stdout=server_log, stderr=subprocess.STDOUT)
    try:
        if not wait_ready(get):
            with open(log_path) as handle:
                raise RuntimeError("Strata server did not start: " + tail(handle.read(), 15))
        out = {}
        for name in ("code_edit_512", "code_edit_4096"):
            reps = [chat(post, prompts[name], 1)["prompt_tok_s"] for _ in range(REPS)]
            out[f"prefill_{name}"] = {"reps": reps, "median": statistics.median([r or 0 for r in reps]),
                                      "spread": spread(reps)}
        for name in ("code_edit_512", "prose_512"):
            with Heartbeat(f"decode {name}"):
                reps = [chat(post, prompts[name], 256)["decode_tok_s"] for _ in range(REPS)]
            out[f"decode_{name}"] = {"reps": reps, "median": statistics.median([r or 0 for r in reps]),
                                     "spread": spread(reps)}
        return out
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=60)
        except Exception:
            proc.kill()


def all_prompts(folder):
    prompts = load_prompts(folder)
    with open(os.path.join(folder, "manifest.json")) as handle:
        manifest = json.load(handle)
    with open(os.path.join(folder, manifest["prompts"]["code_edit_4096"]["file"])) as handle:
        prompts["code_edit_4096"] = handle.read()
    return prompts


def measure(exe, prompts, deps):
    os.makedirs(MODEL_DIR, exist_ok=True)
    started = time.perf_counter()
    for name in PACK_FILES:
        deps["download"](PACK_REPO, name, os.path.join(MODEL_DIR, name))
    out = {"download_s": round(time.perf_counter() - started, 1)}
    with PeakSampler(deps["smi"]) as peaks:
        out["without_mtp"] = deps["side"](launch_command(exe, mtp=False), prompts)
        if MTP_FLAGS:
            out["with_mtp"] = deps["side"](launch_command(exe, mtp=True), prompts)
    out["peak_vram_mib"], out["peak_host_ram_mib"] = peaks.vram_mib, peaks.ram_mib
    return out


def main(job, deps=None, prompts_dir=None):
    os.makedirs(WORK, exist_ok=True)
    tag = job.get("strata_tag") or latest_tag()
    result = {"engine": "strata", "pack_repo": PACK_REPO, "mode": "discover" if LAUNCH is None else "measure",
              "stated_requirement": "every pack starts on a graphics card with 6 GB of memory; no host RAM figure"}
    deps = deps or {"build": build, "discover": discover, "download": download, "side": measure_side, "smi": True}
    try:
        result["build"] = deps["build"](tag)
        if LAUNCH is None:
            result["discovery"] = deps["discover"]()
            result["ok"] = True
            return result
        prompts = all_prompts(prompts_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts"))
        result["measure"] = measure(engine_binary(), prompts, deps)
        result["ok"] = True
    except Exception as error:
        result["ok"], result["error"] = False, f"{type(error).__name__}: {error}"
    finally:
        shutil.rmtree(MODEL_DIR, ignore_errors=True)
    return result
