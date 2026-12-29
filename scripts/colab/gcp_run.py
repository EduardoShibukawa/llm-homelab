"""Run an LH-I002 benchmark job (ref-strata, ref-llamacpp or ref-ikllamacpp) on a GCP GPU VM
with a persistent cache.

Inside the VM. The Mac side (`gcp_bench.py`) creates the VM, uploads `scripts/colab/`
and a job JSON, runs this file, and downloads the result. The cache disk is mounted at
`/mnt/llmh-cache` (or `LLMH_CACHE`); Strata sources, packs and the converted tier stay
there between runs, so a second run skips clone, build, download and convert.

The cache is keyed by Strata tag, CUDA architecture, geometry and the local patch
version (`PATCH_VERSION`). A new key drops only the build and the converted tier; the
downloaded pack files (tag-independent, from the Hugging Face repo) are kept.

usage: gcp_run.py --job job.json --out result.json
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import ref_ikllamacpp  # noqa: E402
import ref_llamacpp  # noqa: E402
import ref_strata  # noqa: E402
from common import log, run  # noqa: E402
from probe import download  # noqa: E402

PATCH_VERSION = 1
ARCH = 89
CACHE = os.environ.get("LLMH_CACHE", "/mnt/llmh-cache")
WORK = os.path.join(CACHE, "work")
SRC = os.path.join(WORK, "Strata")
MODEL_DIR = os.path.join(WORK, "model")
KEY_FILE = os.path.join(WORK, ".cache_key")
# llama.cpp side: its own source tree, GGUF shards and the WikiText-2 raw file
LLAMA_SRC = os.path.join(WORK, "llama.cpp")
IK_SRC = os.path.join(WORK, "ik_llama.cpp")
MODELS = os.path.join(WORK, "llamacpp")  # GGUF shards, shared by llama.cpp and ik_llama.cpp
WIKITEXT_DIR = os.path.join(WORK, "wikitext")


def cache_key(tag, arch):
    return f"{tag}|cuda{arch}|q4_lite|p{PATCH_VERSION}"


def reset_on_key_change(key):
    """A new key invalidates the build and the converted tier, not the downloads."""
    if os.path.isfile(KEY_FILE):
        with open(KEY_FILE) as handle:
            have = handle.read().strip()
        if have == key:
            return False
        shutil.rmtree(SRC, ignore_errors=True)
        shutil.rmtree(os.path.join(MODEL_DIR, "main"), ignore_errors=True)
    os.makedirs(WORK, exist_ok=True)
    with open(KEY_FILE, "w") as handle:
        handle.write(key)
    return True


def _cached_binary():
    try:
        return ref_strata.engine_binaries(SRC)[0]
    except RuntimeError:
        return None


def build_cached(tag, sh=run, src=None):
    """Clone, patch and build Strata once per cache key; reuse the binary after that."""
    src = src or SRC
    arch = str(ARCH)
    key = cache_key(tag, arch)
    marker = os.path.join(src, ".llmh_build_key")
    exe = _cached_binary()
    if exe and os.path.isfile(marker):
        with open(marker) as handle:
            if handle.read().strip() == key:
                log(f"cache: reuse Strata build for {key}")
                return {"tag": tag, "build_s": 0.0, "cuda_arch": arch,
                        "qwen4_targets": [], "cached": True}
    started = time.perf_counter()
    ref_strata.clone(tag, sh=sh, src=src)
    kernels = os.path.join(src, "engine", "src", "prefill", "kernels.cu")
    if os.path.isfile(kernels):
        with open(kernels) as handle:
            text = handle.read()
        old = "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890"
        new = "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900"
        if old in text:  # FP8 instruction is sm_90-only; sm_89 (L4) must skip it
            with open(kernels, "w") as handle:
                handle.write(text.replace(old, new, 1))
            log("patched kernels.cu: CUDA_ARCH guard 890 -> 900")
    ref_strata.checked(sh, [
        "cmake", "-S", os.path.join(src, "engine"), "-B", os.path.join(src, "build"),
        "-DCMAKE_BUILD_TYPE=Release", "-DSTRATA_ENABLE_CUDA=ON",
        "-DSTRATA_GEOMETRY=q4_lite", f"-DCMAKE_CUDA_ARCHITECTURES={arch}",
    ])
    _, targets_text = sh(["cmake", "--build", os.path.join(src, "build"), "--target", "help"],
                         check=False)
    names = [line[4:].split()[0] for line in targets_text.splitlines()
             if line.startswith("... ") and line[4:].strip()]
    targets = sorted({t for t in names if "qwen4" in t.lower() and "/" not in t and "." not in t})
    for target in ["strata", *targets]:
        ref_strata.checked(sh, ["cmake", "--build", os.path.join(src, "build"),
                                "--target", target, "-j", str(os.cpu_count() or 2)])
    with open(marker, "w") as handle:
        handle.write(key)
    return {"tag": tag, "build_s": round(time.perf_counter() - started, 1),
            "cuda_arch": arch, "qwen4_targets": targets, "cached": False}


def download_cached(repo, name, dest, opener=None):
    """Download once: a `.done` marker next to the file means the file is complete."""
    done = dest + ".done"
    if os.path.isfile(done) and os.path.isfile(dest):
        log(f"cache: reuse {name}")
        return
    fetch = download if opener is None else (lambda r, n, d: download(r, n, d, opener=opener))
    fetch(repo, name, dest)
    open(done, "w").close()


def prepare_main_cached(src, model_dir, compact_strata, ple, mtp_strata, sh=run, fetch=None):
    """Convert the tier once; later runs read the saved pack arguments from prep.json."""
    out_dir = os.path.join(model_dir, "main", "compact")
    meta = os.path.join(out_dir, "prep.json")
    if os.path.isfile(meta):
        with open(meta) as handle:
            prep = json.load(handle)
        if "--spec" in prep.get("pack_args", []):
            log("cache: reuse converted Strata tier")
            return prep
        log("cache: converted tier has no --spec (old prep.json): re-preparing")
    prep = ref_strata.prepare_main_tier(
        src, model_dir, compact_strata, ple, mtp_strata, sh=sh, fetch=fetch or download_cached,
    )
    os.makedirs(out_dir, exist_ok=True)
    with open(meta, "w") as handle:
        json.dump(prep, handle)
    return prep


# --- llama.cpp side ------------------------------------------------------------------

def llamacpp_key(tag):
    return f"{tag}|cuda{ARCH}|llamacpp|p{PATCH_VERSION}"


def build_llamacpp_cached(tag, sh=run, src=None):
    """Build llama.cpp once per tag and CUDA architecture; reuse the binaries after that."""
    src = src or LLAMA_SRC
    key = llamacpp_key(tag)
    marker = os.path.join(src, ".llmh_build_key")
    have_bins = all(os.path.isfile(ref_llamacpp.binary(name, src))
                    for name in ("llama-bench", "llama-server", "llama-perplexity"))
    if have_bins and os.path.isfile(marker):
        with open(marker) as handle:
            if handle.read().strip() == key:
                log(f"cache: reuse llama.cpp build for {key}")
                return {"tag": tag, "build_s": 0.0, "cuda_arch": str(ARCH), "cached": True}
    result = ref_llamacpp.build(tag, sh=sh, src=src, arch=str(ARCH))
    with open(marker, "w") as handle:
        handle.write(key)
    result["cached"] = False
    return result


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def wikitext_cached():
    """Extract WikiText-2 once; later runs reuse the raw file and its recorded hash."""
    sha_file = os.path.join(WIKITEXT_DIR, "raw.sha256")
    if os.path.isfile(sha_file):
        with open(sha_file) as handle:
            sha = handle.read().strip()
        for root, _dirs, files in os.walk(WIKITEXT_DIR):
            if "wiki.test.raw" in files:
                log("cache: reuse WikiText-2 raw")
                return os.path.join(root, "wiki.test.raw"), sha
    os.makedirs(WIKITEXT_DIR, exist_ok=True)
    path, sha = ref_llamacpp.wikitext(WIKITEXT_DIR)
    with open(sha_file, "w") as handle:
        handle.write(sha)
    return path, sha


def run_llamacpp(job):
    tag = job.get("llamacpp_tag") or ref_llamacpp.DEFAULT_TAG
    os.environ["LLMH_KEEP_MODEL"] = "1"
    ref_llamacpp.WORK, ref_llamacpp.SRC = MODELS, LLAMA_SRC
    build_info = build_llamacpp_cached(tag)
    deps = ref_llamacpp.default_deps()
    deps["download"] = download_cached
    deps["wikitext"] = wikitext_cached
    result = ref_llamacpp.main(job, deps=deps)
    result["build"] = build_info  # main() with deps only records the tag
    return result


def ikllamacpp_key(ref="main", ls_remote=None):
    """ik_llama.cpp has no release tag, so the key carries the commit `ref` points at now."""
    if ref_ikllamacpp.is_commit(ref):
        return f"{str(ref)[:12]}|cuda{ARCH}|ikllamacpp|p{PATCH_VERSION}"
    cmd = ["git", "ls-remote", ref_ikllamacpp.REPO, f"refs/heads/{ref}"]
    code, out = (ls_remote or run)(cmd, check=False)
    parts = out.split()
    commit = parts[0][:12] if code == 0 and parts else ref
    return f"{commit}|cuda{ARCH}|ikllamacpp|p{PATCH_VERSION}"


def build_ikllamacpp_cached(ref="main", sh=run, src=None, ls_remote=None):
    """Build ik_llama.cpp once per commit; reuse the binaries after that."""
    src = src or IK_SRC
    key = ikllamacpp_key(ref, ls_remote=ls_remote)
    marker = os.path.join(src, ".llmh_build_key")
    have_bins = all(os.path.isfile(ref_ikllamacpp.binary(name, src))
                    for name in ("llama-bench", "llama-server", "llama-perplexity"))
    recorded = os.path.join(src, ".llmh_build.json")
    if have_bins and os.path.isfile(marker):
        with open(marker) as handle:
            if handle.read().strip() == key:
                log(f"cache: reuse ik_llama.cpp build for {key}")
                if os.path.isfile(recorded):  # keep the commit of the reused build
                    with open(recorded) as handle:
                        result = json.load(handle)
                    result.update({"build_s": 0.0, "cached": True})
                    return result
                return {"ref": ref, "build_s": 0.0, "cuda_arch": str(ARCH), "cached": True}
    shutil.rmtree(src, ignore_errors=True)
    result = ref_ikllamacpp.build(ref, sh=sh, src=src, arch=str(ARCH))
    with open(marker, "w") as handle:
        handle.write(key)
    with open(recorded, "w") as handle:
        json.dump(result, handle)
    result["cached"] = False
    return result


def run_ikllamacpp(job):
    ref = job.get("ik_ref") or "main"
    os.environ["LLMH_KEEP_MODEL"] = "1"
    ref_ikllamacpp.WORK, ref_ikllamacpp.SRC = MODELS, IK_SRC
    build_info = build_ikllamacpp_cached(ref)
    deps = ref_ikllamacpp.default_deps(rtr=bool(job.get("ik_rtr")))
    deps["download"] = download_cached
    deps["wikitext"] = wikitext_cached
    result = ref_ikllamacpp.main(job, deps=deps)
    result["build"] = build_info  # main() with deps only records the ref
    return result


def run_strata(job):
    tag = job.get("strata_tag") or ref_strata.DEFAULT_TAG
    os.environ["LLMH_KEEP_MODEL"] = "1"
    ref_strata.WORK, ref_strata.SRC, ref_strata.MODEL_DIR = WORK, SRC, MODEL_DIR
    changed = reset_on_key_change(cache_key(tag, ARCH))
    if changed:
        log(f"cache key is new ({cache_key(tag, ARCH)}): rebuild")

    deps = ref_strata.default_deps()
    deps["build"] = build_cached
    deps["download"] = download_cached
    deps["prepare_main"] = prepare_main_cached
    exe = _cached_binary()
    if exe:
        deps["binary"] = exe
    return ref_strata.main(job, deps=deps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    with open(args.job) as handle:
        job = json.load(handle)
    global ARCH
    ARCH = int(job.get("cuda_arch", 89))
    name = job.get("job") or "ref-strata"
    os.makedirs(WORK, exist_ok=True)

    started = time.time()
    key = "unknown"
    try:
        if name == "ref-llamacpp":
            result = run_llamacpp(job)
            key = llamacpp_key(job.get("llamacpp_tag") or ref_llamacpp.DEFAULT_TAG)
        elif name == "ref-ikllamacpp":
            result = run_ikllamacpp(job)
            key = ikllamacpp_key(job.get("ik_ref") or "main")
        else:
            result = run_strata(job)
            key = cache_key(job.get("strata_tag") or ref_strata.DEFAULT_TAG, ARCH)
    except Exception as error:  # a build or download failure still gives a result file
        result = {"ok": False, "error": f"{type(error).__name__}: {error}"}
    result.update({"job": job.get("job"), "sha": job.get("sha"), "ref": job.get("ref"),
                   "cuda_arch": ARCH, "cache_key": key,
                   "duration_s": round(time.time() - started, 1)})
    with open(args.out, "w") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
    print("LLMH_GCP_RESULT " + json.dumps(result, separators=(",", ":"), sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
