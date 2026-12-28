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
import re
import os
import shutil
import statistics
import sys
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

# "discover" records the help and the build layout (2026-12-23); "inspect" clones without building
# and returns how Strata's own setup starts a Qwen4 pack (2026-12-25); "measure" times the runs.
MODE = "measure"


def latest_tag(opener=urllib.request.urlopen):
    with opener("https://api.github.com/repos/Niko1221/Strata/releases/latest") as response:
        return json.load(response)["tag_name"]


def checked(sh, cmd):
    """Runs a build step; on failure the error carries the output tail."""
    code, out = sh(cmd, check=False)
    if code != 0:
        raise RuntimeError(f"exit {code}: {' '.join(cmd[:3])}: {tail(out, 12)}")
    return out


def build(tag, sh=run, src=None, precheck=None):
    src = src or SRC
    shutil.rmtree(src, ignore_errors=True)
    checked(sh, ["git", "clone", "-q", "--depth", "1", "--branch", tag, REPO + ".git", src])
    if precheck:
        precheck(src)  # fail before the 37-minute compile, not after it
    started = time.perf_counter()
    checked(sh, ["cmake", "-S", os.path.join(src, "engine"), "-B", os.path.join(src, "build"),
                 "-DCMAKE_BUILD_TYPE=Release", "-DSTRATA_ENABLE_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=75",
                 # Qwen4 runs on the q4_lite shape (Strata's setup installs that engine); the default shape
                 # (flash_next) has no Q4S expert route and refuses the v6 table iq_pack writes (attempt 7)
                 "-DSTRATA_GEOMETRY=q4_lite"])
    # Strata's setup says Qwen4 `.strata` packs run on a model-shape engine program; build every
    # target whose name mentions qwen4 next to `strata` (attempt 3 built `strata` alone).
    _, targets_text = sh(["cmake", "--build", os.path.join(src, "build"), "--target", "help"], check=False)
    # `... name` lines are targets; object files (`tests/qwen4/x.o`) are not (attempt 4 picked "qwen4")
    names = [line[4:].split()[0] for line in targets_text.splitlines() if line.startswith("... ") and line[4:].strip()]
    targets = sorted({t for t in names if "qwen4" in t.lower() and "/" not in t and "." not in t})
    for target in ["strata", *targets]:
        checked(sh, ["cmake", "--build", os.path.join(src, "build"), "--target", target, "-j", str(os.cpu_count() or 2)])
    return {"tag": tag, "build_s": round(time.perf_counter() - started, 1), "cuda_arch": "75", "qwen4_targets": targets}


def engine_binaries(src=None):
    """Executables to try, a Qwen4 shape engine first, then the main `strata`."""
    src = src or SRC
    found = []
    for pattern in ("strata*qwen4*", "strata"):
        for path in sorted(glob.glob(os.path.join(src, "build", "**", pattern), recursive=True)):
            if os.path.isfile(path) and os.access(path, os.X_OK) and path not in found:
                found.append(path)
    if not found:
        raise RuntimeError("no strata engine binary under build/")
    return found


def engine_binary(src=None):
    src = src or SRC
    return engine_binaries(src)[0]


def discover(sh=run, src=None):
    src = src or SRC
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
    """The official tokenizer, through transformers (ships in the runtime) or tokenizer.json.

    Run of 2026-12-23: `tokenizer.json` is not at the root of the checkpoint repo (404), so
    transformers resolves the files itself; the fallback finds tokenizer.json anywhere in the tree.
    """
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_REPO)
        return lambda text: tokenizer.encode(text, add_special_tokens=False)
    except Exception as error:  # noqa: BLE001 - fall back to the raw file
        log(f"transformers tokenizer failed ({error}); looking for tokenizer.json")
    from tokenizers import Tokenizer

    with urllib.request.urlopen(f"https://huggingface.co/api/models/{TOKENIZER_REPO}/tree/main?recursive=true") as response:
        paths = [e["path"] for e in json.load(response) if e.get("path", "").endswith("tokenizer.json")]
    if not paths:
        raise RuntimeError("no tokenizer.json in the checkpoint repo")
    path = os.path.join(model_dir, "tokenizer.json")
    fetch(TOKENIZER_REPO, paths[0], path)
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
        # attempt 3: the binary takes no `generate` word ("unknown argument: generate")
        # extra (the MTP words) replaces the same flag in pack_args instead of repeating it
        base = list(self.pack_args)
        if extra:
            extra_flags = {a for a in extra if a.startswith("--")}
            kept, i = [], 0
            while i < len(base):
                a = base[i]
                if a in extra_flags:
                    i += 1
                    if i < len(base) and not base[i].startswith("--"):
                        i += 1
                    continue
                kept.append(a)
                i += 1
            base = kept
        return [self.exe, *base, "--ple-gguf", self.ple, "--tokens-file", path,
                "--max-new", str(max_new), "--max-context", "8192", *self.common, *extra]

    def run(self, tokens, max_new, extra=()):
        return timed(self.sh, self.cmd(tokens, max_new, extra))


def pack_format(path):
    """What a `.strata` file is: an archive to extract, or a file the engine reads as is."""
    import tarfile
    import zipfile

    with open(path, "rb") as handle:
        magic = handle.read(16)
    return {"magic_hex": magic.hex(), "tar": tarfile.is_tarfile(path), "zip": zipfile.is_zipfile(path)}


def prepare(path, fmt):
    """A pack directory for `--pack`/`--mtp`: the extracted archive, or a folder holding the file."""
    import tarfile
    import zipfile

    folder = os.path.splitext(path)[0]
    os.makedirs(folder, exist_ok=True)
    with Heartbeat(f"preparing {os.path.basename(path)}"):
        if fmt["tar"]:
            with tarfile.open(path) as archive:
                archive.extractall(folder, filter="data")
            os.remove(path)
        elif fmt["zip"]:
            with zipfile.ZipFile(path) as archive:
                archive.extractall(folder)
            os.remove(path)
        else:
            os.replace(path, os.path.join(folder, os.path.basename(path)))
    entries = sorted(os.listdir(folder))
    # an archive with a single top folder: that folder is the pack
    if len(entries) == 1 and os.path.isdir(os.path.join(folder, entries[0])):
        folder = os.path.join(folder, entries[0])
    return folder


def clone(tag, sh=run, src=None):
    src = src or SRC
    shutil.rmtree(src, ignore_errors=True)
    checked(sh, ["git", "clone", "-q", "--depth", "1", "--branch", tag, REPO + ".git", src])


def qwen4_setup_code(src=None, max_chars=30000):
    """The functions of Strata's setup that build a Qwen4 engine command: every `def` whose name or
    first lines mention qwen4 and an engine, argument list or pack (read in the runtime)."""
    src = src or SRC
    chunks, total = [], 0
    for path in sorted(glob.glob(os.path.join(src, "terminal", "**", "*.py"), recursive=True)):
        try:
            with open(path, errors="replace") as handle:
                lines = handle.readlines()
        except OSError:
            continue
        starts = [i for i, line in enumerate(lines) if re.match(r"\s*def \w+", line)]
        for n, start in enumerate(starts):
            end = starts[n + 1] if n + 1 < len(starts) else len(lines)
            head = "".join(lines[start:start + 6]).lower()
            body = "".join(lines[start:end])
            if "qwen4" in head and any(w in body.lower() for w in ("engine", "args", "--pack", "argv", "cmd")):
                text = f"# {os.path.relpath(path, src)}:{start + 1}\n" + "".join(lines[start:min(end, start + 80)])
                if total + len(text) > max_chars:
                    return chunks
                chunks.append(text)
                total += len(text)
    return chunks


def engine_arg_code(src=None, max_chars=60000):
    """Where Strata writes the engine's command for a Qwen4 pack (inspect run 2, 2026-12-25): the
    top-level blocks of every `qwen4_family.py` whose name holds args, flags, exe, program, build or
    model; the `add_executable` lines of the CMake files; and the launch docs' lines that name the
    Qwen4 engine or its flags. Read from the clone in the runtime; nothing runs."""
    src = src or SRC
    chunks, total = [], 0

    def add(text):
        nonlocal total
        if total + len(text) > max_chars:
            return False
        chunks.append(text)
        total += len(text)
        return True

    want = re.compile(r"args|flags|exe|program|build|model|engine|binary", re.I)
    for path in sorted(glob.glob(os.path.join(src, "**", "qwen4_family.py"), recursive=True)):
        with open(path, errors="replace") as handle:
            lines = handle.readlines()
        starts = [(i, m.group(1)) for i, line in enumerate(lines)
                  for m in [re.match(r"(?:def |class )?([A-Za-z_]\w*)\s*[(:=]", line)] if m]
        for n, (start, name) in enumerate(starts):
            if not want.search(name):
                continue
            end = starts[n + 1][0] if n + 1 < len(starts) else len(lines)
            text = f"# {os.path.relpath(path, src)}:{start + 1}\n" + "".join(lines[start:min(end, start + 60)])
            if not add(text):
                return chunks
    cmake = []
    for path in sorted(glob.glob(os.path.join(src, "**", "CMakeLists.txt"), recursive=True)):
        with open(path, errors="replace") as handle:
            for number, line in enumerate(handle, 1):
                if "add_executable(" in line:
                    cmake.append(f"{os.path.relpath(path, src)}:{number}: {line.strip()[:200]}")
    if cmake and not add("# add_executable\n" + "\n".join(cmake[:200])):
        return chunks
    docs = []
    for path in sorted(glob.glob(os.path.join(src, "docs", "**", "*.md"), recursive=True)):
        with open(path, errors="replace") as handle:
            for number, line in enumerate(handle, 1):
                if re.search(r"q4-lite|--ram-gib|--vram-gib|--mtp\b|--model\b|--native\b", line):
                    docs.append(f"{os.path.relpath(path, src)}:{number}: {line.strip()[:300]}")
    if docs:
        add("# docs\n" + "\n".join(docs[:200]))
    return chunks


def convert_code(src=None, max_chars=60000):
    """How Strata's setup turns a Qwen4 `.strata` tier into what the main `strata` engine runs
    (inspect run 3, 2026-12-25): on CUDA since 0.2.32 a tier runs on `strata` with `--pack`,
    `--native <gguf>`, `--native-dense-gguf <gguf>` and `--expert-profile`, made at install. This
    dumps every Python block under `terminal/` and `tools/` whose name holds convert, profile,
    install_qwen4, main_paths or hf_dir, and setup's command-line options. Nothing runs."""
    src = src or SRC
    chunks, total = [], 0
    want = re.compile(r"convert|profile|install_qwen4|main_paths|hf_dir|dense_gguf|tier_paths", re.I)
    files = sorted(glob.glob(os.path.join(src, "terminal", "**", "*.py"), recursive=True)
                   + glob.glob(os.path.join(src, "tools", "**", "*.py"), recursive=True))
    for path in files:
        with open(path, errors="replace") as handle:
            lines = handle.readlines()
        rel = os.path.relpath(path, src)
        if "qwen4" not in rel.lower() and not any("qwen4" in line.lower() for line in lines[:400]):
            continue
        starts = [(i, m.group(1)) for i, line in enumerate(lines)
                  for m in [re.match(r"(?:def |class )?([A-Za-z_]\w*)\s*[(:=]", line)] if m]
        for n, (start, name) in enumerate(starts):
            if not want.search(name):
                continue
            end = starts[n + 1][0] if n + 1 < len(starts) else len(lines)
            text = f"# {rel}:{start + 1}\n" + "".join(lines[start:min(end, start + 50)])
            if total + len(text) > max_chars:
                return chunks
            chunks.append(text)
            total += len(text)
    opts = []
    for path in files:
        if os.path.basename(path) != "setup.py" and "qwen4" not in os.path.basename(path).lower():
            continue
        with open(path, errors="replace") as handle:
            for number, line in enumerate(handle, 1):
                if "add_argument(" in line and re.search(r"model|backend|qwen|gguf|dir|yes|engine|convert", line, re.I):
                    opts.append(f"{os.path.relpath(path, src)}:{number}: {line.strip()[:250]}")
    if opts and total < max_chars:
        chunks.append("# options\n" + "\n".join(opts[:150]))
    return chunks


def install_code(src=None, max_chars=60000):
    """The rest of Strata's main-route install of a Qwen4 tier (inspect run 4): the whole of
    `install_qwen4_main` (inspect run 3 saw only its first 50 lines), the blocks that name the
    conversion tools (`qwen4_main_tool`, any `*MAIN_TOOL*` table), and setup's command-line options
    that a Qwen4 install reads. Nothing runs."""
    src = src or SRC
    chunks, total = [], 0
    whole = {"install_qwen4_main": 400}
    want = re.compile(r"main_tool|MAIN_TOOL|qwen4_engine_first|qwen4_pick_engine|qwen4_backend", re.I)
    for path in sorted(glob.glob(os.path.join(src, "terminal", "**", "*.py"), recursive=True)):
        with open(path, errors="replace") as handle:
            lines = handle.readlines()
        starts = [(i, m.group(1)) for i, line in enumerate(lines)
                  for m in [re.match(r"(?:def |class )?([A-Za-z_]\w*)\s*[(:=]", line)] if m]
        for n, (start, name) in enumerate(starts):
            if name not in whole and not want.search(name):
                continue
            end = starts[n + 1][0] if n + 1 < len(starts) else len(lines)
            text = f"# {os.path.relpath(path, src)}:{start + 1}\n" + "".join(lines[start:min(end, start + whole.get(name, 60))])
            if total + len(text) > max_chars:
                return chunks
            chunks.append(text)
            total += len(text)
    opts = []
    setup = os.path.join(src, "terminal", "setup.py")
    if os.path.exists(setup):
        with open(setup, errors="replace") as handle:
            for number, line in enumerate(handle, 1):
                if "add_argument(" in line:
                    opts.append(f"setup.py:{number}: {line.strip()[:220]}")
    if opts:
        chunks.append("# setup options\n" + "\n".join(opts[:300])[:20000])  # past the cap: the options are short
    return chunks


def repo_mentions(src=None, limit=30):
    """How Strata's own setup starts a Qwen4 `.strata` pack: lines that name Qwen4 together with
    an engine program or its arguments (read from the clone in the runtime)."""
    src = src or SRC
    out = []
    for path in sorted(glob.glob(os.path.join(src, "terminal", "**", "*.py"), recursive=True)):
        try:
            with open(path, errors="replace") as handle:
                lines = handle.readlines()
        except OSError:
            continue
        for number, line in enumerate(lines, 1):
            low = line.lower()
            if "qwen4" in low and any(w in low for w in ("engine", "program", "args", "--pack", "binary")):
                out.append(f"{os.path.relpath(path, src)}:{number}: {line.strip()[:400]}")
                if len(out) >= limit:
                    return out
    return out


def find_pack_args(pack_dir, smoke):
    """The pack folder, or the `.strata` file inside it: the first that a 1-token run accepts."""
    inner = [os.path.join(pack_dir, f) for f in sorted(os.listdir(pack_dir)) if f.endswith(".strata")]
    errors = []
    for args in [["--pack", pack_dir]] + [["--pack", f] for f in inner]:
        try:
            smoke(args)
            return args, errors
        except RuntimeError as error:
            errors.append(f"{' '.join(args[:1])} {os.path.basename(args[1])}: {error}")
    raise RuntimeError("generate did not start with the Compact pack: " + " | ".join(errors))


def find_mtp_args(mtp_dir, smoke):
    """`--mtp DIR` (the engine's help: "--mtp DIR is still needed for DIR/draft_vocab.bin") with
    the main route's `--spec 2` first, then `--spec 4 --spec-min-p 0.5`, else bare `--mtp DIR`."""
    candidates = [
        ["--mtp", mtp_dir, "--spec", "2"],
        ["--mtp", mtp_dir, "--spec", "4", "--spec-min-p", "0.5"],
        ["--mtp", mtp_dir],
    ]
    errors = []
    for extra in candidates:
        try:
            smoke(extra)
            return extra, None
        except RuntimeError as error:
            errors.append(str(error))
    return None, " | ".join(errors)


TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "generation_config.json",
)
REQUIRED_TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json")


def repo_tree(repo=TOKENIZER_REPO):
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}/tree/main?recursive=true") as response:
        return [e["path"] for e in json.load(response) if e.get("type", "file") == "file"]


def tokenizer_paths(tree=None):
    """Where each tokenizer file sits in the checkpoint repo (attempt 6 asked for a file at the root
    that was not there and got a 404). Optional files that are absent are left out."""
    tree = repo_tree() if tree is None else tree
    found = {}
    for name in TOKENIZER_FILES:
        hits = sorted((p for p in tree if os.path.basename(p) == name), key=lambda p: (p.count("/"), p))
        if hits:
            found[name] = hits[0]
    missing = [n for n in REQUIRED_TOKENIZER_FILES if n not in found]
    if missing:
        raise RuntimeError(f"tokenizer files not in {TOKENIZER_REPO}: {', '.join(missing)}")
    return found


def measure_precheck(src):
    """Everything the measure run needs that can be checked before the 37-minute compile."""
    main_tools(src)
    tokenizer_paths()


def _ensure_hf_dir(src, model_dir, fetch=download, tree=None):
    """Build the HF tokenizer directory expected by qwen4_strata_to_gguf.py."""
    hf_dir = os.path.join(model_dir, "hf")
    os.makedirs(hf_dir, exist_ok=True)
    shipped = os.path.join(src, "tests", "data", "qwen4")
    remote = None
    tok_map = {}
    for name in TOKENIZER_FILES:
        dest = os.path.join(model_dir, name)
        if not os.path.isfile(dest):
            vendored = os.path.join(shipped, name)
            if name != "tokenizer.json" and os.path.isfile(vendored):
                dest = vendored
            else:
                remote = tokenizer_paths(tree) if remote is None else remote
                if name not in remote:
                    continue  # optional and absent from the repo
                try:
                    fetch(TOKENIZER_REPO, remote[name], dest)
                except Exception as error:  # noqa: BLE001 - name the file; attempt 6 said only "404"
                    raise RuntimeError(f"fetching {remote[name]} from {TOKENIZER_REPO}: {error}") from error
        tok_map[name] = dest
    term_dir = os.path.join(src, "terminal")
    try:
        from pathlib import Path

        if term_dir not in sys.path:
            sys.path.insert(0, term_dir)
        from strata_control import qwen4_family

        qwen4_family.build_hf_dir({k: Path(v) for k, v in tok_map.items()}, Path(hf_dir))
    except Exception:  # noqa: BLE001 - fall back to copying tokenizer files directly
        for name, path in tok_map.items():
            dst = os.path.join(hf_dir, name)
            if os.path.abspath(path) != os.path.abspath(dst):
                shutil.copy2(path, dst)
    return hf_dir


def _write_main_profile(src, profile_path, compact_strata):
    """Write STRP expert profile via Strata's own helper, else leave uniform bytes."""
    from pathlib import Path

    term_dir = os.path.join(src, "terminal")
    if term_dir not in sys.path:
        sys.path.insert(0, term_dir)
    from strata_control import qwen4_family

    qwen4_family.write_main_profile(Path(profile_path), strata_path=Path(compact_strata))


MAIN_TOOL_FILES = ("qwen4_strata_to_gguf.py", "iq_pack.py", "qwen4_strata_pack_fix.py", "qwen4_mtp_strata_rt.py")


def find_tool(src, name):
    """Where this Strata keeps a conversion tool (attempt 5 looked only in `tools/` at the root and
    fell back to the raw `.strata` pack; setup resolves them against its own folder)."""
    for base in (os.path.join(src, "terminal", "tools"), os.path.join(src, "tools")):
        if os.path.isfile(os.path.join(base, name)):
            return os.path.join(base, name)
    hits = sorted(h for h in glob.glob(os.path.join(src, "**", name), recursive=True)
                  if os.sep + "build" + os.sep not in h)
    return hits[0] if hits else None


def main_tools(src):
    """Every main-route conversion tool, or a RuntimeError that names the missing ones: the raw
    `.strata` pack is the AVX-512 Q2_0 pack, which the free T4's CPU cannot run (attempt 5)."""
    found = {name: find_tool(src, name) for name in MAIN_TOOL_FILES}
    missing = [name for name, path in found.items() if not path]
    if missing:
        raise RuntimeError("Strata's main-route conversion tools not found: " + ", ".join(missing))
    return found


def prepare_main_tier(src, model_dir, compact_strata, ple, mtp_strata, sh=run, fetch=download,
                      write_profile=_write_main_profile, ensure_hf=_ensure_hf_dir, tools=None):
    """Replicate Strata v0.2.40 `qwen4_main_prepare` for a `.strata` tier on CUDA."""
    try:
        import zstandard  # noqa: F401
    except ImportError:
        checked(sh, [sys.executable, "-m", "pip", "install", "-q", "zstandard"])

    tools = tools or main_tools(src)
    hf_dir = ensure_hf(src, model_dir, fetch)
    out_dir = os.path.join(model_dir, "main", "compact")
    gguf = os.path.join(out_dir, "Compact.gguf")
    pack = os.path.join(out_dir, "pack")
    profile = os.path.join(out_dir, "profile")
    mtp_rt = os.path.join(out_dir, "mtp", "rt")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.dirname(mtp_rt), exist_ok=True)

    with Heartbeat("converting Strata Compact tier"):
        checked(sh, [
            "env", "Q4S_ROT=0", sys.executable,
            tools["qwen4_strata_to_gguf.py"],
            "--strata", compact_strata, "--hf-dir", hf_dir,
            "--ple-gguf", ple, "--out", gguf,
        ])
        checked(sh, [
            sys.executable, tools["iq_pack.py"],
            "--gguf", gguf, "--out", pack, "--compat-bf16",
        ])
        checked(sh, [
            sys.executable, tools["qwen4_strata_pack_fix.py"],
            pack, "--q4s", "--strata", compact_strata,
        ])
        write_profile(src, profile, compact_strata)

    mtp_ok = False
    mtp_convert_error = None
    try:
        checked(sh, [
            sys.executable, tools["qwen4_mtp_strata_rt.py"],
            "--strata", mtp_strata, "--out", mtp_rt,
        ])
        mtp_ok = True
    except RuntimeError as error:
        mtp_convert_error = str(error)

    pack_args = [
        "--pack", pack,
        "--native", gguf,
        "--native-dense-gguf", gguf,
        "--expert-profile", profile,
        "--ple-io", "direct",
        "--expert-cache", "auto",
        "--kv-grow",
        "--prefill", "4096",
        "--kv", "int8",
        # attempt 8: a native (IQ) pack "needs --native SHARD1, --spec T (T >= 2) and --prefill CHUNK";
        # Strata's own start passes --spec 2 when no MTP runtime is given (MAIN_SPEC_ARGS)
        "--spec", "2",
    ]
    return {
        "pack_args": pack_args,
        "mtp_rt": mtp_rt if mtp_ok else None,
        "mtp_convert_error": mtp_convert_error,
    }


TIMING_WORDS = ("tok/s", "timing", "prefill", "decode")


def timing_lines(out, limit=12):
    lines = [line.strip() for line in out.splitlines() if any(w in line.lower() for w in TIMING_WORDS)]
    return lines[-limit:]


ENGINE_RATE = re.compile(r"^\s*(prefill|decode)\s+(\d+)\s+tokens\s+in\s+[\d.]+\s*ms\s*->\s*([\d.]+)\s*tok/s")
MAX_SPREAD = 0.05  # G2: a fourth repetition when a decode cell spreads more than this


def engine_rates(out):
    """Strata's own summary lines ("decode  257 tokens in 7611.1 ms  ->  33.77 tok/s"), the SPEC's
    "timing output". Attempt 9 timed whole runs instead; the start-up (page-locking the experts took
    2.7 s in one run and 11 s in another) swamped the difference and gave 7.5 to 369 tok/s."""
    rates = {}
    for line in out.splitlines():
        m = ENGINE_RATE.match(line)
        if m:
            rates[m.group(1)] = (int(m.group(2)), float(m.group(3)))
    return rates


def measure_side(gen, prompts, extra=()):
    rows = {"prefill_512": [], "prefill_4096": [], "decode_code_edit_512": [], "decode_prose_512": []}
    source = {name: [] for name in rows}
    engine_lines = []

    def take(name, rates, kind, wall):
        if kind in rates:
            rows[name].append(round(rates[kind][1], 2))
            source[name].append("engine")
        else:  # no summary line: the whole run's time, marked so the doc can say which is which
            rows[name].append(wall)
            source[name].append("wall")

    def one_rep():
        nonlocal engine_lines
        with Heartbeat("strata generate"):
            base, _ = gen.run(prompts["base"], 1, extra)
            code, out = gen.run(prompts["code_edit_512"], 257, extra)
            engine_lines = timing_lines(out)
            code_r = engine_rates(out)
            long, long_out = gen.run(prompts["code_edit_4096"], 1, extra)
            prose, prose_out = gen.run(prompts["prose_512"], 257, extra)
        take("prefill_512", code_r, "prefill", None)
        take("prefill_4096", engine_rates(long_out), "prefill", rate(4096 - BASE_TOKENS, long - base))
        take("decode_code_edit_512", code_r, "decode", None)
        take("decode_prose_512", engine_rates(prose_out), "decode", None)

    for _ in range(REPS):
        one_rep()
    decode_cells = ("decode_code_edit_512", "decode_prose_512")
    if any((spread(rows[c]) or 0) > MAX_SPREAD for c in decode_cells):
        one_rep()  # G2: one fourth repetition, never a fifth
    out = {name: {"reps": reps, "median": statistics.median([r or 0 for r in reps]), "spread": spread(reps),
                  "source": source[name]}
           for name, reps in rows.items()}
    out["engine_timing_lines"] = engine_lines
    return out


def rate(tokens, seconds):
    return round(tokens / seconds, 2) if seconds > 0 else None


def measure(exe, deps, prompts_dir, out=None):
    """Fills `out` as it goes, so a failure keeps what was learned before it."""
    out = {} if out is None else out
    os.makedirs(MODEL_DIR, exist_ok=True)
    out["repo_mentions"] = deps.get("mentions", repo_mentions)()
    _, help_text = deps["sh"]([exe, "--help"], check=False)
    out["help_chars"] = len(help_text)
    # tokenizer before the 23 GB download, so a tokenizer failure costs nothing
    prompts = token_prompts(prompts_dir, deps["encoder"](MODEL_DIR))
    files = {name: os.path.join(MODEL_DIR, name) for name in PACK_FILES}
    started = time.perf_counter()
    for name in PACK_FILES:
        deps["download"](PACK_REPO, name, files[name])
    out["download_s"] = round(time.perf_counter() - started, 1)
    ple = files[PACK_FILES[1]]
    # The raw tier is the AVX-512 Q2_0 pack (attempt 5): always take the main route, and stop with
    # the missing tool's name rather than fall back to a pack this CPU cannot run.
    # (`raw_pack` is for the unit test of the timing logic only; the job never sets it.)
    use_main = bool(deps.get("prepare_main")) or (not deps.get("raw_pack") and bool(main_tools(SRC)))
    with PeakSampler(deps["smi"]) as peaks:
        if use_main:
            conv_start = time.perf_counter()
            prep_fn = deps.get("prepare_main") or prepare_main_tier
            prep = prep_fn(
                SRC, MODEL_DIR, files[PACK_FILES[0]], ple, files[PACK_FILES[2]],
                sh=deps["sh"], fetch=deps["download"],
            )
            out["convert_s"] = round(time.perf_counter() - conv_start, 1)
            pack_args = prep["pack_args"]
            mtp_dir = prep.get("mtp_rt")
            if prep.get("mtp_convert_error"):
                out["mtp_convert_error"] = prep["mtp_convert_error"]
            gen = Generator(exe, pack_args, ple, help_text, deps["sh"])
            gen.run(prompts["base"], 1)
            out["pack_errors"] = []
        else:
            out["pack_format"] = pack_format(files[PACK_FILES[0]])
            pack_dir = prepare(files[PACK_FILES[0]], out["pack_format"])
            mtp_dir = prepare(files[PACK_FILES[2]], pack_format(files[PACK_FILES[2]]))
            out["pack_entries"] = sorted(os.listdir(pack_dir))[:40]
            pack_args, out["pack_errors"] = find_pack_args(
                pack_dir, lambda args: timed(deps["sh"], Generator(exe, args, ple, help_text, deps["sh"])
                                             .cmd(prompts["base"], 1)))
            gen = Generator(exe, pack_args, ple, help_text, deps["sh"])
        out["pack_args"] = [os.path.basename(a) if os.sep in a else a for a in pack_args]
        out["without_mtp"] = measure_side(gen, prompts)
        if mtp_dir:
            mtp, out["mtp_error"] = find_mtp_args(mtp_dir, lambda extra: gen.run(prompts["base"], 1, extra))
        else:
            mtp = None
            out["mtp_error"] = out.get("mtp_convert_error") or "MTP draft runtime not available"
        if mtp:
            out["mtp_args"] = [os.path.basename(a) if os.sep in a else a for a in mtp]
            out["with_mtp"] = measure_side(gen, prompts, mtp)
    out["prefill"] = {
        "512": out["without_mtp"]["prefill_512"],
        "4096": out["without_mtp"]["prefill_4096"],
    }
    out["decode"] = {
        "code_edit_512": out["without_mtp"]["decode_code_edit_512"],
        "prose_512": out["without_mtp"]["decode_prose_512"],
    }
    if out.get("with_mtp"):
        out["mtp"] = {
            "code_edit_512": out["with_mtp"]["decode_code_edit_512"],
            "prose_512": out["with_mtp"]["decode_prose_512"],
        }
    else:
        out["mtp"] = None
        out["mtp_reason"] = out.get("mtp_error") or "Strata MTP draft failed to start"
    out["ppl_reason"] = "Strata v0.2.40 exposes no perplexity tool in its CLI"
    out["peak_vram_mib"], out["peak_host_ram_mib"] = peaks.vram_mib, peaks.ram_mib
    return out


def default_deps():
    precheck = measure_precheck if MODE == "measure" else None
    return {"build": lambda tag: build(tag, precheck=precheck), "discover": discover, "download": download, "sh": run, "encoder": official_encoder,
            "smi": True}


def main(job, deps=None, prompts_dir=None):
    os.makedirs(WORK, exist_ok=True)
    tag = job.get("strata_tag") or DEFAULT_TAG
    result = {"engine": "strata", "pack_repo": PACK_REPO, "mode": MODE,
              "stated_requirement": "every pack starts on a graphics card with 6 GB of memory; no host RAM figure"}
    deps = deps or default_deps()
    try:
        if MODE == "inspect":
            deps.get("clone", clone)(tag)
            result["mentions"] = deps.get("mentions", repo_mentions)()
            result["qwen4_setup_code"] = deps.get("setup_code", qwen4_setup_code)()
            for chunk in result["qwen4_setup_code"]:
                print("STRATA_SETUP_CODE\n" + chunk, flush=True)  # the log keeps what the annotation cuts
            for chunk in deps.get("install_code", install_code)():
                print("STRATA_INSTALL_CODE\n" + chunk, flush=True)  # inspect runs 2 and 3 dumped the rest
            engine_code = deps.get("engine_code", lambda: [])()  # inspect run 2's dump is in its log
            for chunk in engine_code:
                print("STRATA_ENGINE_CODE\n" + chunk, flush=True)
            result["engine_code_chunks"] = len(engine_code)  # the text is in the log only
            result["ok"] = bool(engine_code or result["qwen4_setup_code"] or result["mentions"])
            return result
        result["build"] = deps["build"](tag)
        if MODE == "discover":
            result["discovery"] = deps["discover"]()
            result["ok"] = True
            return result
        prompts_dir = prompts_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts")
        result["measure"] = {}
        exes = [deps["binary"]] if deps.get("binary") else engine_binaries()
        result["measure"]["binaries"] = [os.path.basename(e) for e in exes]
        measure(exes[0], deps, prompts_dir, out=result["measure"])
        result["ok"] = True
    except Exception as error:
        result["ok"], result["error"] = False, f"{type(error).__name__}: {error}"
    finally:
        if not os.environ.get("LLMH_KEEP_MODEL"):
            shutil.rmtree(MODEL_DIR, ignore_errors=True)
    return result
