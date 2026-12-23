"""Reference R1: Strata on the free Colab T4 (LH-I002-S01, scope item 4).

Runs inside the runtime through colab_job.py (`job=ref-strata`). Strata is built from
source for CUDA `sm_75` at a release tag (`job["strata_tag"]`, or DEFAULT_TAG, the release
the discover run resolved), with the commands of its docs/SOURCE_INSTALL.md.

The discover run (LOG.md, 2026-12-23) found a one-shot command line in the engine's help:
`strata generate --pack DIR --tokens-file PATH --ple-gguf PATH --max-new N --greedy`, with a
pretokenized prompt. So no server is started. The measure run:

1. downloads the Qwen4-35B-A3B Compact pack, the PLE (engram) table and the MTP draft file
   from strata-engine/Qwen4-35B-A3B-Strata, and the official tokenizer;
2. records the full `generate --help` and smoke-tests how `--pack` takes the `.strata`
   file (the file, or the folder that holds it) and whether `--mtp` starts;
3. times whole `generate` runs and takes differences, so model load cancels out:
   prefill = (N - 16) tokens / (t(N tokens, 1 new) - t(16 tokens, 1 new)) for N = 512, 4096;
   decode = 256 / (t(512 tokens, 257 new) - t(512 tokens, 1 new)) on the code-edit and prose
   prompts. Prompts are the fixed prompts, cut to exactly N tokens with the official
   tokenizer. 3 repetitions, with and without the MTP draft, VRAM and host RAM peaks;
4. keeps the engine's own timing lines for comparison.

If the engine does not start on the free box, the result keeps the output tail and Strata's
stated requirement ("every pack starts on a graphics card with 6 GB of memory"; no host RAM
figure is published).
"""

import glob
import json
import os
import shutil
import statistics
import time
import urllib.request

from common import CONTENT, Heartbeat, log, run
from probe import download
from ref_llamacpp import PeakSampler, spread, tail

REPO = "https://github.com/Niko1221/Strata"
PACK_REPO = "strata-engine/Qwen4-35B-A3B-Strata"
PACK_FILES = ["Qwen4-35B-A3B-Compact.strata", "Qwen4-35B-A3B-PLE-Q4.gguf", "Qwen4-35B-A3B-MTP.strata"]
WORK = os.path.join(CONTENT, "llmh_strata")
SRC = os.path.join(WORK, "Strata")
MODEL_DIR = os.path.join(WORK, "model")
REPS = 3
DISCOVERY_CHARS = 12000
DEFAULT_TAG = "v0.2.40"
TOKENIZER_REPO = "Qwen/Qwen4-35B-A3B"
BASE_TOKENS = 16

MODE = "measure"  # "discover" records the help and the build layout only (run of 2026-12-23)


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
    checked(sh, ["cmake", "-S", os.path.join(src, "engine"), "-B", os.path.join(src, "build"),
                 "-DCMAKE_BUILD_TYPE=Release", "-DSTRATA_ENABLE_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=75"])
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
    return {"binary": os.path.relpath(exe, src), "help": help_text[:DISCOVERY_CHARS], "build_layout": layout[:80]}


# --- prompts --------------------------------------------------------------------------

def token_prompts(folder, encode):
    """Fixed prompts cut to exact token counts: {name: [ids]}."""
    with open(os.path.join(folder, "manifest.json")) as handle:
        manifest = json.load(handle)

    def ids(name, n):
        with open(os.path.join(folder, manifest["prompts"][name]["file"])) as handle:
            tokens = encode(handle.read())
        if len(tokens) < n:
            raise RuntimeError(f"prompt {name} has {len(tokens)} tokens, fewer than {n}")
        return tokens[:n]

    return {"base": ids("prose_512", BASE_TOKENS), "code_edit_512": ids("code_edit_512", 512),
            "prose_512": ids("prose_512", 512), "code_edit_4096": ids("code_edit_4096", 4096)}


def official_encoder(model_dir, fetch=download):
    from tokenizers import Tokenizer  # ships in the Colab runtime

    path = os.path.join(model_dir, "tokenizer.json")
    fetch(TOKENIZER_REPO, "tokenizer.json", path)
    tokenizer = Tokenizer.from_file(path)
    return lambda text: tokenizer.encode(text, add_special_tokens=False).ids


# --- generate runs ----------------------------------------------------------------------

def has_flag(help_text, flag):
    return f"{flag} " in help_text or f"{flag}\n" in help_text


def timed(sh, cmd):
    started = time.perf_counter()
    code, out = sh(cmd, check=False)
    seconds = time.perf_counter() - started
    if code != 0:
        raise RuntimeError(f"generate exit {code}: {tail(out, 12)}")
    return seconds, out


class Generator:
    def __init__(self, exe, pack_args, ple, help_text, sh=run, work=None):
        self.exe, self.pack_args, self.ple, self.sh, self.work = exe, pack_args, ple, sh, work or WORK
        self.common = ["--greedy"]
        if has_flag(help_text, "--ignore-eos"):
            self.common.append("--ignore-eos")  # decode timing needs all 257 tokens

    def cmd(self, tokens, max_new, extra=()):
        path = os.path.join(self.work, "prompt.tokens")
        with open(path, "w") as handle:
            handle.write(",".join(str(t) for t in tokens))
        return [self.exe, "generate", *self.pack_args, "--ple-gguf", self.ple, "--tokens-file", path,
                "--max-new", str(max_new), "--max-context", "8192", *self.common, *extra]

    def run(self, tokens, max_new, extra=()):
        return timed(self.sh, self.cmd(tokens, max_new, extra))


def find_pack_args(files, smoke):
    """The `.strata` file itself, or its folder: the first that a 1-token run accepts."""
    pack = files[PACK_FILES[0]]
    errors = []
    for args in (["--pack", pack], ["--pack", os.path.dirname(pack)]):
        try:
            smoke(args)
            return args, errors
        except RuntimeError as error:
            errors.append(f"{' '.join(args[:1])} {os.path.basename(args[1])}: {error}")
    raise RuntimeError("generate did not start with the Compact pack: " + " | ".join(errors))


def find_mtp_args(help_text, smoke):
    """`--mtp` with the setup's default depth, if the engine takes it."""
    if not has_flag(help_text, "--mtp"):
        return None, "no --mtp flag in generate --help"
    candidates = [["--mtp", "--spec", "4", "--spec-min-p", "0.5"], ["--mtp"]]
    errors = []
    for extra in candidates:
        try:
            smoke(extra)
            return extra, None
        except RuntimeError as error:
            errors.append(str(error))
    return None, " | ".join(errors)


TIMING_WORDS = ("tok/s", "timing", "prefill", "decode")


def timing_lines(out, limit=12):
    lines = [line.strip() for line in out.splitlines() if any(w in line.lower() for w in TIMING_WORDS)]
    return lines[-limit:]


def measure_side(gen, prompts, extra=()):
    rows = {"prefill_512": [], "prefill_4096": [], "decode_code_edit_512": [], "decode_prose_512": []}
    engine_lines = []
    for _ in range(REPS):
        with Heartbeat("strata generate"):
            base, _ = gen.run(prompts["base"], 1, extra)
            code1, _ = gen.run(prompts["code_edit_512"], 1, extra)
            code257, out = gen.run(prompts["code_edit_512"], 257, extra)
            engine_lines = timing_lines(out)
            long1, _ = gen.run(prompts["code_edit_4096"], 1, extra)
            prose1, _ = gen.run(prompts["prose_512"], 1, extra)
            prose257, _ = gen.run(prompts["prose_512"], 257, extra)
        rows["prefill_512"].append(rate(512 - BASE_TOKENS, code1 - base))
        rows["prefill_4096"].append(rate(4096 - BASE_TOKENS, long1 - base))
        rows["decode_code_edit_512"].append(rate(256, code257 - code1))
        rows["decode_prose_512"].append(rate(256, prose257 - prose1))
    out = {name: {"reps": reps, "median": statistics.median([r or 0 for r in reps]), "spread": spread(reps)}
           for name, reps in rows.items()}
    out["engine_timing_lines"] = engine_lines
    return out


def rate(tokens, seconds):
    return round(tokens / seconds, 2) if seconds > 0 else None


def measure(exe, deps, prompts_dir):
    os.makedirs(MODEL_DIR, exist_ok=True)
    files = {name: os.path.join(MODEL_DIR, name) for name in PACK_FILES}
    started = time.perf_counter()
    for name in PACK_FILES:
        deps["download"](PACK_REPO, name, files[name])
    out = {"download_s": round(time.perf_counter() - started, 1)}
    _, help_text = deps["sh"]([exe, "generate", "--help"], check=False)
    out["help_chars"] = len(help_text)
    prompts = token_prompts(prompts_dir, deps["encoder"](MODEL_DIR))
    with PeakSampler(deps["smi"]) as peaks:
        pack_args, out["pack_errors"] = find_pack_args(
            files, lambda args: timed(deps["sh"], Generator(exe, args, files[PACK_FILES[1]], help_text, deps["sh"])
                                      .cmd(prompts["base"], 1)))
        gen = Generator(exe, pack_args, files[PACK_FILES[1]], help_text, deps["sh"])
        out["pack_args"] = [os.path.basename(a) if os.sep in a else a for a in pack_args]
        out["without_mtp"] = measure_side(gen, prompts)
        mtp, out["mtp_error"] = find_mtp_args(help_text, lambda extra: gen.run(prompts["base"], 1, extra))
        if mtp:
            out["mtp_args"] = mtp
            out["with_mtp"] = measure_side(gen, prompts, mtp)
    out["peak_vram_mib"], out["peak_host_ram_mib"] = peaks.vram_mib, peaks.ram_mib
    return out


def default_deps():
    return {"build": build, "discover": discover, "download": download, "sh": run, "encoder": official_encoder,
            "smi": True}


def main(job, deps=None, prompts_dir=None):
    os.makedirs(WORK, exist_ok=True)
    tag = job.get("strata_tag") or DEFAULT_TAG
    result = {"engine": "strata", "pack_repo": PACK_REPO, "mode": MODE,
              "stated_requirement": "every pack starts on a graphics card with 6 GB of memory; no host RAM figure"}
    deps = deps or default_deps()
    try:
        result["build"] = deps["build"](tag)
        if MODE == "discover":
            result["discovery"] = deps["discover"]()
            result["ok"] = True
            return result
        prompts_dir = prompts_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts")
        result["measure"] = measure(deps.get("binary") or engine_binary(), deps, prompts_dir)
        result["ok"] = True
    except Exception as error:
        result["ok"], result["error"] = False, f"{type(error).__name__}: {error}"
    finally:
        shutil.rmtree(MODEL_DIR, ignore_errors=True)
    return result
