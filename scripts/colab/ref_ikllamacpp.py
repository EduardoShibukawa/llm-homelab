"""Third engine (R3, optional): ik_llama.cpp on the GCP L4.

ik_llama.cpp (ikawrakow/ik_llama.cpp) is a fork of llama.cpp tuned for CPU and
low-bit quantised weights. It reads the same GGUFs, so it is the only fair third
engine for this benchmark: vLLM, SGLang, TensorRT-LLM and ExLlamaV2 cannot load
UD-IQ2_M, and Ollama and llama-box only wrap llama.cpp.

The measurement is the one of `ref_llamacpp` (same shards, same WikiText-2 file,
same llama-bench flags), so the numbers are comparable:

1. `llama-bench`: pp512, pp4096 and tg128 with FlashAttention on and q8_0 KV;
2. MTP decode on the two fixed prompts through `llama-server` on 127.0.0.1;
3. `llama-perplexity` on 16 chunks of 512 tokens of WikiText-2 raw.

Differences from llama.cpp that the job has to know:
- there is no release tag to pin, so the build records `main`'s commit instead;
- the speculative stages are set with `--spec-type mtp:n_max=N` (one option, no
  `--spec-type draft-mtp` and no `--spec-draft-n-max`);
- `--lazy-mode` and `--no-webui` do not exist, so they are not passed;
- `f8.cu` emits FP8 `mma` that ptxas refuses for plain sm_89 (it needs sm_89a or
  sm_90), so `patch_fp8` moves those guards to 900; the engine then uses its
  W8A16 fallback, which this model with no FP8 weights never reaches;
- the perplexity line reads "PPL over N chunks for n_ctx=... = x +/- y", so its
  parser accepts both spellings.

The GGUF shards and the WikiText file are shared with the llama.cpp run: the GCP
runner points WORK at the same cache folder and the download cache skips them.
"""

import os
import re
import statistics
import subprocess
import time

import ref_llamacpp
from common import Heartbeat, log, run

REPO = "https://github.com/ikawrakow/ik_llama.cpp"
GGUF_REPO = ref_llamacpp.GGUF_REPO
CANDIDATES = ["UD-IQ2_M"]
DRAFT_MAX = 2  # the llama.cpp run drafts 2 tokens; same here
WORK = ref_llamacpp.WORK
SRC = os.path.join(WORK, "ik_llama.cpp")
PORT = 8090  # loopback only; 8089 belongs to a llama-server of the llama.cpp run


def binary(name, src=None):
    return os.path.join(src or SRC, "build", "bin", name)


# --- build ---------------------------------------------------------------------------

FP8_FILES = ("ggml/src/ggml-cuda/mm-f8.cuh", "ggml/src/ggml-cuda/mmv-f8.cuh")


def patch_fp8(arch, src=None):
    """sm_89 cannot assemble the FP8 `mma`: the same kernel needs sm_89a or sm_90.

    The fallback is the one the engine itself prints ("this build has no code for
    compute capability 8.9 or higher"): W8A16 instead of W8A8. The model of this
    benchmark has no FP8 weights, so nothing measured changes.
    """
    if str(arch) not in ("89", "89a"):
        return []
    src = src or SRC
    changed = []
    for name in FP8_FILES:
        path = os.path.join(src, name)
        if not os.path.isfile(path):
            continue
        with open(path) as handle:
            text = handle.read()
        new = text.replace("__CUDA_ARCH__ >= 890", "__CUDA_ARCH__ >= 900").replace(
            "ggml_cuda_highest_compiled_arch(cc) >= CC_ADA_LOVELACE",
            "ggml_cuda_highest_compiled_arch(cc) >= 900")
        if new != text:
            with open(path, "w") as handle:
                handle.write(new)
            changed.append(name)
    return changed


def is_commit(ref):
    return bool(re.fullmatch(r"[0-9a-f]{7,40}", str(ref)))


def checkout(sh, ref, src):
    """A branch or tag clones directly; a commit needs a depth-1 fetch of that commit."""
    if is_commit(ref):
        os.makedirs(src, exist_ok=True)
        ref_llamacpp.checked(sh, ["git", "-C", src, "init", "-q"])
        ref_llamacpp.checked(sh, ["git", "-C", src, "fetch", "-q", "--depth", "1", REPO, ref])
        ref_llamacpp.checked(sh, ["git", "-C", src, "checkout", "-q", "FETCH_HEAD"])
    else:
        ref_llamacpp.checked(sh, ["git", "clone", "-q", "--depth", "1", "--branch", ref, REPO, src])


def build(ref="main", sh=None, src=None, arch="75"):
    """Clone and build ik_llama.cpp; the result records the commit that was built."""
    sh = sh or run
    src = src or SRC
    checkout(sh, ref, src)
    _, commit = sh(["git", "-C", src, "rev-parse", "HEAD"], check=False)
    patched = patch_fp8(arch, src=src)
    started = time.perf_counter()
    ref_llamacpp.checked(sh, ["cmake", "-S", src, "-B", os.path.join(src, "build"),
        "-DCMAKE_BUILD_TYPE=Release", "-DGGML_CUDA=ON", f"-DCMAKE_CUDA_ARCHITECTURES={arch}",
        "-DBUILD_SHARED_LIBS=OFF", "-DLLAMA_CURL=OFF"])
    ref_llamacpp.checked(sh, ["cmake", "--build", os.path.join(src, "build"), "--config", "Release",
        "-j", str(os.cpu_count() or 2), "--target", "llama-bench", "llama-server", "llama-perplexity"])
    return {"ref": ref, "commit": commit.strip()[:12],
            "build_s": round(time.perf_counter() - started, 1), "cuda_arch": str(arch),
            "fp8_patched": patched}


# --- measurements --------------------------------------------------------------------

def rtr_flags(rtr=False):
    """Run-time repack: repack tensors to the row-interleaved form while loading."""
    return ["-rtr"] if rtr else []


def common_flags(n_cpu_moe):
    return ["-ngl", "99", "--n-cpu-moe", str(n_cpu_moe), "-ot", "per_layer_token_embd=CPU"]


def drop_first(samples):
    """The first pass of a process is cold in this engine: v1 measured 797 and v2 1 517
    tok/s on pp512 against 2 544..2 602 after it, so one extra repetition runs and the
    first sample of each test stays in the result but leaves the average."""
    return samples[1:] if len(samples) > 1 else samples


def bench(model, n_cpu_moe, sh=None, rtr=False):
    sh = sh or run
    ref_llamacpp.warm_shards(model)  # never time reads from the cold cache disk
    cmd = [binary("llama-bench"), "-m", model, *common_flags(n_cpu_moe), *rtr_flags(rtr),
           "-fa", "1", "-ctk", "q8_0", "-ctv", "q8_0", "-p", "512,4096", "-n", "128",
           "-r", str(ref_llamacpp.REPS + 1), "-o", "json"]
    code, out = sh(cmd, check=False)
    if code != 0:
        raise RuntimeError(f"llama-bench exit {code}: {ref_llamacpp.tail(out)}")
    rows = ref_llamacpp.parse_bench(out)
    for row in rows.values():
        samples = drop_first(row["samples_ts"])
        row["samples_ts_all"] = row["samples_ts"]
        row["samples_ts"] = samples
        row["avg_ts"] = round(statistics.fmean(samples), 2)
        row["stddev_ts"] = round(statistics.stdev(samples), 2) if len(samples) > 1 else row["stddev_ts"]
        row["spread"] = ref_llamacpp.spread(samples)
    return rows


def parse_ppl(text):
    """Reads both lines: llama.cpp "PPL = x +/- y" and ik_llama.cpp "PPL over N chunks ... = x +/- y"."""
    match = re.search(r"Final estimate:[^\n]*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", text)
    return {"ppl": float(match.group(1)), "stderr": float(match.group(2))} if match else None


def perplexity(model, n_cpu_moe, text_path, sh=None, rtr=False):
    sh = sh or run
    code, out = sh([binary("llama-perplexity"), "-m", model, *common_flags(n_cpu_moe), *rtr_flags(rtr),
                    "-fa", "on", "-f", text_path, "-c", "512", "--chunks", "16"], check=False)
    result = parse_ppl(out)
    if code != 0 or result is None:
        raise RuntimeError(f"llama-perplexity exit {code}: {ref_llamacpp.tail(out)}")
    return result


def server_cmd(model, placement, rtr=False):
    return [binary("llama-server"), "-m", model, *placement, "-ot", "per_layer_token_embd=CPU",
            *rtr_flags(rtr),
            "--host", "127.0.0.1", "--port", str(PORT), "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
            "-c", "8192", "--spec-type", f"mtp:n_max={DRAFT_MAX}", "-np", "1"]


def mtp_decode(model, n_cpu_moe, prompts, popen=subprocess.Popen, get=None, post=None, placement=None,
               rtr=False):
    """The llama.cpp measurement, with ik_llama.cpp's options and port."""
    get = get or ref_llamacpp.http_json
    post = post or ref_llamacpp.http_json
    placement = placement or ["-ngl", "99", "--n-cpu-moe", str(n_cpu_moe)]
    cmd = server_cmd(model, placement, rtr=rtr)
    log("$ " + " ".join(cmd))
    log_path = os.path.join(WORK, "ik-llama-server.log")
    os.makedirs(WORK, exist_ok=True)
    with open(log_path, "w") as server_log:
        proc = popen(cmd, stdout=server_log, stderr=subprocess.STDOUT)
    try:
        if not ref_llamacpp.wait_ready(get, port=PORT):
            with open(log_path) as handle:
                raise RuntimeError("ik_llama.cpp server did not start: " + ref_llamacpp.tail(handle.read()))
        out = {}
        for name, text in prompts.items():
            text = ref_llamacpp.cut_tokens(post, text, 512, port=PORT)
            reps, greedy = [], None
            with Heartbeat(f"ik MTP decode {name}"):
                for rep in range(ref_llamacpp.REPS + 1):
                    reply = post(f"http://127.0.0.1:{PORT}/completion",
                                 {"prompt": text, "n_predict": 256, "temperature": 0, "top_k": 1,
                                  "cache_prompt": False, "ignore_eos": True})
                    t = reply.get("timings", {})
                    if rep == 0:
                        continue  # warm-up: the CPU experts enter the page cache
                    if greedy is None:
                        greedy = reply.get("content")
                    reps.append({"decode_tok_s": round(t.get("predicted_per_second", 0), 2),
                                 "prompt_tokens": t.get("prompt_n"),
                                 "prompt_tok_s": round(t.get("prompt_per_second", 0), 2),
                                 "draft_n": t.get("draft_n"), "draft_accepted": t.get("draft_n_accepted")})
            decode = [r["decode_tok_s"] for r in reps]
            out[name] = {"reps": reps, "decode_median": statistics.median(decode),
                         "spread": ref_llamacpp.spread(decode), "prompt_text": text, "greedy_text": greedy}
        return out
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except Exception:
            proc.kill()


# --- job -----------------------------------------------------------------------------

def mtp_optional(model, n_cpu_moe, prompts, placement=None, rtr=False):
    """MTP decode is an extra here: a failure is recorded, the bench and the PPL still count."""
    try:
        return mtp_decode(model, n_cpu_moe, prompts, placement=placement, rtr=rtr)
    except Exception as error:
        return {"error": f"{type(error).__name__}: {error}"}


def default_deps(rtr=False):
    files = ref_llamacpp.default_deps()
    files.update({
        "bench": lambda model, n: bench(model, n, rtr=rtr),
        "mtp": lambda model, n, prompts, placement=None: mtp_optional(
            model, n, prompts, placement=placement, rtr=rtr),
        "ppl": lambda model, n, path: perplexity(model, n, path, rtr=rtr),
    })
    return files


def main(job, deps=None, prompts_dir=None):
    os.makedirs(WORK, exist_ok=True)
    rtr = bool(job.get("ik_rtr"))
    result = {"engine": "ik_llama.cpp", "repo": GGUF_REPO, "source": REPO, "rtr": rtr}
    if deps is None:
        result["build"] = build(job.get("ik_ref") or "main", arch=str(job.get("cuda_arch") or "75"))
        deps = default_deps(rtr=rtr)
    else:
        result["build"] = {"ref": job.get("ik_ref") or "main"}
    prompts = ref_llamacpp.load_prompts(
        prompts_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts"))
    text_path, sha = (deps["wikitext"]() if "wikitext" in deps else ref_llamacpp.wikitext(WORK))
    result["wikitext_sha256"] = sha
    rows = [ref_llamacpp.measure_candidate(q, prompts, text_path, deps, work=WORK)
            for q in job.get("candidates") or CANDIDATES]
    result["candidates"] = rows
    result["r3"] = next((r["quant"] for r in rows if r.get("ok")), None)
    result["ok"] = result["r3"] is not None
    if not result["ok"]:
        result["error"] = "no candidate ran: " + "; ".join(
            f"{r['quant']}: {r.get('error')}" for r in rows)
    return result
