"""Reference R2: llama.cpp on the free Colab T4 (LH-I002-S01, scope item 5).

Runs inside the runtime through colab_job.py (`job=ref-llamacpp`). For each GGUF
candidate (default UD-IQ2_M and UD-IQ3_XXS from unsloth/Qwen4-35B-A3B-GGUF):

1. downloads the candidate's GGUF shards (the last one holds the engram);
2. `llama-bench`: pp512, pp4096 and tg128, 3 repetitions, FlashAttention on, q8_0 KV,
   the engram kept on the CPU (`-ot per_layer_token_embd=CPU`), and as many MoE layers on
   the CPU as the VRAM needs (`--n-cpu-moe`, raised on an out-of-memory failure);
3. greedy decode of 256 tokens with the MTP draft (draft 2) on the fixed code-edit and
   prose prompts, 3 repetitions each, through `llama-server` bound to 127.0.0.1 inside the
   runtime (no tunnel, nothing reachable from outside; stopped before the next step);
4. `llama-perplexity` on the first 16 chunks of 512 tokens of WikiText-2 raw test;
5. VRAM and host RAM peaks, sampled during every step.

llama.cpp is built for `sm_75` at a release tag: `job["llamacpp_tag"]`, or DEFAULT_TAG
(the tag run 1 resolved as the latest release); the tag is in the result.
R2 is the candidate with the highest MTP decode that ran without running out of memory.

Run 2 (after run 1, see the LH-I002 LOG): the MoE layers left on the CPU are sized from
the free VRAM, every decode prompt gets one discarded warm-up request and is cut to 512
tokens with the server's own tokenizer, and a second server side tries the GPU expert
cache of the published T4 run (`--cpu-moe --moe-cache-mib`). Run 1 measured both
candidates; UD-IQ2_M won by 1.7x at the same perplexity, so run 2 measures it alone.
"""

import glob
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import threading
import time
import urllib.request

from common import CONTENT, Heartbeat, log, run
from probe import download

GGUF_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
CANDIDATES = ["UD-IQ2_M"]  # run 1 measured UD-IQ2_M and UD-IQ3_XXS
DEFAULT_TAG = "v1.2.0"
WORK = os.path.join(CONTENT, "llmh_ref")
SRC = os.path.join(WORK, "llama.cpp")
PORT = 8089  # loopback only
WIKITEXT_URL = "https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip"
VRAM_RESERVE_GB = 1.0  # free VRAM kept for KV, compute buffers and the MTP head (run 1 peaks: ~0.3 GB)
OOM_STEP = 2
REPS = 4  # run 3: G2 asks for a fourth repetition when the decode spread passes 5% (runs 1-2 used 3)


# --- small helpers ----------------------------------------------------------------

def spread(values):
    """(max - min) / median, the SPEC's G2 measure."""
    values = [v for v in values if v]
    if len(values) < 2:
        return None
    return round((max(values) - min(values)) / statistics.median(values), 4)


class PeakSampler:
    """Samples VRAM used (nvidia-smi) and host RAM used (/proc/meminfo) every 0.5 s."""

    def __init__(self, smi=True):
        self.smi, self.vram_mib, self.ram_mib = smi, 0, 0
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        while not self.done.wait(0.5):
            try:
                if self.smi:
                    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                         capture_output=True, text=True, timeout=5).stdout
                    self.vram_mib = max(self.vram_mib, int(float(out.split()[0])))
                mem = {}
                with open("/proc/meminfo") as handle:
                    for line in handle:
                        key, _, rest = line.partition(":")
                        mem[key] = int(rest.split()[0]) // 1024
                self.ram_mib = max(self.ram_mib, mem["MemTotal"] - mem["MemAvailable"])
            except Exception:
                pass

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.done.set()
        self.thread.join()
        return False


# --- build --------------------------------------------------------------------------

def latest_tag(opener=urllib.request.urlopen):
    with opener("https://api.github.com/repos/ggml-org/llama.cpp/releases/latest") as response:
        return json.load(response)["tag_name"]


def checked(sh, cmd):
    """Runs a build step; on failure the error carries the output tail."""
    code, out = sh(cmd, check=False)
    if code != 0:
        raise RuntimeError(f"exit {code}: {' '.join(cmd[:3])}: {tail(out, 12)}")
    return out


def build(tag, sh=run, src=None, arch="75"):
    src = src or SRC
    shutil.rmtree(src, ignore_errors=True)
    checked(sh, ["git", "clone", "-q", "--depth", "1", "--branch", tag, "https://github.com/ggml-org/llama.cpp", src])
    started = time.perf_counter()
    checked(sh, ["cmake", "-S", src, "-B", os.path.join(src, "build"), "-DCMAKE_BUILD_TYPE=Release", "-DGGML_CUDA=ON",
        f"-DCMAKE_CUDA_ARCHITECTURES={arch}", "-DBUILD_SHARED_LIBS=OFF", "-DLLAMA_CURL=OFF"])
    checked(sh, ["cmake", "--build", os.path.join(src, "build"), "--config", "Release", "-j", str(os.cpu_count() or 2),
        "--target", "llama-bench", "llama-server", "llama-perplexity"])
    return {"tag": tag, "build_s": round(time.perf_counter() - started, 1), "cuda_arch": str(arch)}


def binary(name, src=None):
    # src resolved at call time: the GCP runner moves SRC onto its cache disk
    return os.path.join(src or SRC, "build", "bin", name)


# --- model files -------------------------------------------------------------------

def gguf_files(quant, repo=GGUF_REPO, opener=urllib.request.urlopen):
    with opener(f"https://huggingface.co/api/models/{repo}/tree/main/{quant}") as response:
        entries = json.load(response)
    return sorted((e["path"], int(e.get("size") or 0)) for e in entries
                  if e.get("type") == "file" and e["path"].endswith(".gguf"))


def free_vram_gb(sh=run):
    _, out = sh(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], check=False)
    try:
        return int(float(out.split()[0])) * 1024 * 1024 / 1e9
    except (ValueError, IndexError):
        return 14.9 * 1.048576  # the probe's 14,913 MiB


def cpu_moe_layers(main_bytes, budget_gb, layers=40):
    """MoE layers to keep on the CPU so the main weights fit the VRAM budget (experts ~90%)."""
    excess = main_bytes - budget_gb * 1e9
    if excess <= 0:
        return 0
    return min(layers, math.ceil(layers * excess / (0.9 * main_bytes)))


# --- measurements --------------------------------------------------------------------

def common_flags(n_cpu_moe):
    return ["-ngl", "99", "--n-cpu-moe", str(n_cpu_moe), "-ot", "per_layer_token_embd=CPU"]


def parse_bench(text):
    """llama-bench -o json -> {"pp512": {...}, "pp4096": {...}, "tg128": {...}}."""
    start = text.find("[")
    rows = json.loads(text[start:text.rfind("]") + 1])
    out = {}
    for row in rows:
        name = f"pp{row['n_prompt']}" if row.get("n_prompt") else f"tg{row['n_gen']}"
        samples = row.get("samples_ts") or [row.get("avg_ts")]
        out[name] = {"avg_ts": round(row["avg_ts"], 2), "stddev_ts": round(row.get("stddev_ts", 0), 2),
                     "samples_ts": [round(s, 2) for s in samples], "spread": spread(samples)}
    return out


def warm_shards(model):
    """Read the GGUF shards once so the page cache, not the disk, feeds llama-bench.

    Part of the weights stays in host RAM (the VRAM budget is smaller than the file).
    A cold cache disk cut pp512 on the L4 by 8x, so llama-bench must not time disk reads.
    """
    directory = os.path.dirname(os.path.abspath(model))
    stem = os.path.basename(model).rsplit("-00001-of-", 1)[0]
    started, total = time.perf_counter(), 0
    with Heartbeat("warming the page cache"):
        for name in sorted(os.listdir(directory)):
            if not (name.endswith(".gguf") and name.startswith(stem)):
                continue
            with open(os.path.join(directory, name), "rb") as handle:
                while block := handle.read(16 * 1024 * 1024):
                    total += len(block)
    return {"s": round(time.perf_counter() - started, 1), "bytes": total}


def bench(model, n_cpu_moe, sh=run):
    warm_shards(model)
    cmd = [binary("llama-bench"), "-m", model, *common_flags(n_cpu_moe), "-fa", "1", "-ctk", "q8_0", "-ctv", "q8_0",
           "-p", "512,4096", "-n", "128", "-r", str(REPS), "-o", "json"]
    code, out = sh(cmd, check=False)
    if code != 0:
        raise RuntimeError(f"llama-bench exit {code}: {tail(out)}")
    return parse_bench(out)


def tail(text, lines=8):
    return " | ".join(text.strip().splitlines()[-lines:])


def is_oom(error):
    return bool(re.search(r"out of memory|cudaMalloc failed|failed to allocate|CUDA error", str(error), re.I))


def wait_ready(get, seconds=900, port=PORT):
    started = time.time()
    with Heartbeat("waiting for llama-server"):
        while time.time() - started < seconds:
            try:
                if get(f"http://127.0.0.1:{port}/health").get("status") == "ok":
                    return True
            except Exception:
                pass
            time.sleep(2)
    return False


def http_json(url, payload=None, timeout=900):
    data = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def cut_tokens(post, text, n, port=PORT):
    """Cuts `text` to its first `n` tokens with the server's own tokenizer."""
    tokens = post(f"http://127.0.0.1:{port}/tokenize", {"content": text})["tokens"]
    return post(f"http://127.0.0.1:{port}/detokenize", {"tokens": tokens[:n]})["content"]


def server_cmd(model, placement):
    return [binary("llama-server"), "-m", model, *placement, "-ot", "per_layer_token_embd=CPU",
            "--host", "127.0.0.1", "--port", str(PORT), "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-c", "8192",
            "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--lazy-mode", "on", "--no-webui", "-np", "1"]


def mtp_decode(model, n_cpu_moe, prompts, popen=subprocess.Popen, get=http_json, post=http_json, placement=None):
    placement = placement or ["-ngl", "99", "--n-cpu-moe", str(n_cpu_moe)]
    cmd = server_cmd(model, placement)
    log("$ " + " ".join(cmd))
    log_path = os.path.join(WORK, "llama-server.log")
    with open(log_path, "w") as server_log:
        proc = popen(cmd, stdout=server_log, stderr=subprocess.STDOUT)
    try:
        if not wait_ready(get):
            with open(log_path) as handle:
                raise RuntimeError("llama-server did not start: " + tail(handle.read()))
        out = {}
        for name, text in prompts.items():
            text = cut_tokens(post, text, 512)
            reps, greedy = [], None
            with Heartbeat(f"MTP decode {name}"):
                for rep in range(REPS + 1):
                    reply = post(f"http://127.0.0.1:{PORT}/completion",
                                 {"prompt": text, "n_predict": 256, "temperature": 0, "top_k": 1,
                                  "cache_prompt": False, "ignore_eos": True})
                    t = reply.get("timings", {})
                    if rep == 0:
                        continue  # warm-up: the CPU experts enter the page cache
                    if greedy is None:
                        greedy = reply.get("content")  # R2's greedy output, the agreement reference of LH-I002-S09
                    reps.append({"decode_tok_s": round(t.get("predicted_per_second", 0), 2),
                                 "prompt_tokens": t.get("prompt_n"), "prompt_tok_s": round(t.get("prompt_per_second", 0), 2),
                                 "draft_n": t.get("draft_n"), "draft_accepted": t.get("draft_n_accepted")})
            decode = [r["decode_tok_s"] for r in reps]
            out[name] = {"reps": reps, "decode_median": statistics.median(decode), "spread": spread(decode),
                         "prompt_text": text, "greedy_text": greedy}
        return out
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except Exception:
            proc.kill()


def wikitext(dest_dir, sh=run, opener=urllib.request.urlopen):
    import hashlib
    import zipfile

    archive = os.path.join(dest_dir, "wikitext-2-raw-v1.zip")
    download_url(WIKITEXT_URL, archive, opener)
    with open(archive, "rb") as handle:
        sha = hashlib.sha256(handle.read()).hexdigest()
    with zipfile.ZipFile(archive) as zipped:
        zipped.extractall(dest_dir)
    path = glob.glob(os.path.join(dest_dir, "**", "wiki.test.raw"), recursive=True)[0]
    return path, sha


def download_url(url, dest, opener=urllib.request.urlopen):
    with opener(url) as response, open(dest, "wb") as handle:
        shutil.copyfileobj(response, handle, 16 * 1024 * 1024)


def parse_ppl(text):
    match = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", text)
    return {"ppl": float(match.group(1)), "stderr": float(match.group(2))} if match else None


def perplexity(model, n_cpu_moe, text_path, sh=run):
    code, out = sh([binary("llama-perplexity"), "-m", model, *common_flags(n_cpu_moe), "-fa", "on",
                    "-f", text_path, "-c", "512", "--chunks", "16"], check=False)
    result = parse_ppl(out)
    if code != 0 or result is None:
        raise RuntimeError(f"llama-perplexity exit {code}: {tail(out)}")
    return result


# --- one candidate -----------------------------------------------------------------

def measure_candidate(quant, prompts, text_path, deps, work=None):
    work = work or WORK  # a second engine keeps its shards in the same folder
    files = deps["files"](quant)
    if not files:
        return {"quant": quant, "ok": False, "error": "no GGUF files listed"}
    model_dir = os.path.join(work, quant)
    os.makedirs(model_dir, exist_ok=True)
    total = sum(size for _, size in files)
    row = {"quant": quant, "files": len(files), "download_bytes": total}
    try:
        started = time.perf_counter()
        for name, _ in files:
            deps["download"](GGUF_REPO, name, os.path.join(model_dir, os.path.basename(name)))
        row["download_s"] = round(time.perf_counter() - started, 1)
        model = os.path.join(model_dir, os.path.basename(files[0][0]))
        main_bytes = total - files[-1][1] if len(files) > 1 else total  # last shard: the engram
        budget_gb = deps["free_vram_gb"]() - VRAM_RESERVE_GB
        n_cpu_moe = cpu_moe_layers(main_bytes, budget_gb)
        row["vram_budget_gb"] = round(budget_gb, 2)
        with PeakSampler(deps["smi"]) as peaks:
            for attempt in range(4):
                try:
                    row["bench"] = deps["bench"](model, n_cpu_moe)
                    break
                except RuntimeError as error:
                    if not is_oom(error) or attempt == 3:
                        raise
                    n_cpu_moe = min(40, n_cpu_moe + OOM_STEP)
                    log(f"{quant}: out of memory, retrying with --n-cpu-moe {n_cpu_moe}")
            for attempt in range(3):
                try:
                    row["mtp_decode"] = deps["mtp"](model, n_cpu_moe, prompts)
                    break
                except RuntimeError as error:  # the server adds an 8K KV and its buffers
                    if not is_oom(error) or attempt == 2:
                        raise
                    n_cpu_moe = min(40, n_cpu_moe + OOM_STEP)
            row["n_cpu_moe"] = n_cpu_moe
            cache_mib = int((budget_gb - 0.1 * main_bytes / 1e9) * 1000)
            try:  # the published T4 run: all experts on the CPU plus a GPU expert cache
                row["mtp_decode_cache"] = deps["mtp"](model, n_cpu_moe, prompts,
                                                      placement=["-ngl", "99", "--cpu-moe", "--moe-cache-mib", str(cache_mib)])
                row["moe_cache_mib"] = cache_mib
            except Exception as error:
                row["mtp_decode_cache"] = {"error": f"{type(error).__name__}: {error}"}
            row["perplexity"] = deps["ppl"](model, n_cpu_moe, text_path)
        row["peak_vram_mib"], row["peak_host_ram_mib"] = peaks.vram_mib, peaks.ram_mib
        row["ok"] = True
    except Exception as error:
        row["ok"], row["error"] = False, f"{type(error).__name__}: {error}"
        row["oom"] = is_oom(error)
    finally:
        if not os.environ.get("LLMH_KEEP_MODEL"):  # the GCP runner keeps the shards in its cache disk
            shutil.rmtree(model_dir, ignore_errors=True)
    return row


def pick_r2(rows):
    def mtp_median(row):
        best = 0
        for side in ("mtp_decode", "mtp_decode_cache"):
            decodes = [p["decode_median"] for p in row.get(side, {}).values() if isinstance(p, dict)]
            best = max(best, statistics.median(decodes) if decodes else 0)
        return best

    ok = [r for r in rows if r.get("ok")]
    return max(ok, key=mtp_median)["quant"] if ok else None


def load_prompts(folder):
    with open(os.path.join(folder, "manifest.json")) as handle:
        manifest = json.load(handle)
    prompts = {}
    for name in ("code_edit_512", "prose_512"):  # decode prompts; the long ones are for prefill
        with open(os.path.join(folder, manifest["prompts"][name]["file"])) as handle:
            prompts[name] = handle.read()
    return prompts


def default_deps():
    return {
        "files": gguf_files,
        "download": download,
        "bench": bench,
        "mtp": mtp_decode,
        "ppl": perplexity,
        "free_vram_gb": free_vram_gb,
        "smi": True,
    }


def main(job, deps=None, prompts_dir=None):
    os.makedirs(WORK, exist_ok=True)
    tag = job.get("llamacpp_tag") or DEFAULT_TAG
    result = {"engine": "llama.cpp", "repo": GGUF_REPO}
    if deps is None:
        result["build"] = build(tag, arch=str(job.get("cuda_arch") or "75"))
        deps = default_deps()
    else:
        result["build"] = {"tag": tag}
    prompts = load_prompts(prompts_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts"))
    text_path, sha = (deps["wikitext"]() if "wikitext" in deps else wikitext(WORK))
    result["wikitext_sha256"] = sha
    rows = [measure_candidate(q, prompts, text_path, deps) for q in job.get("candidates") or CANDIDATES]
    result["candidates"] = rows
    result["r2"] = pick_r2(rows)
    result["ok"] = result["r2"] is not None
    if not result["ok"]:
        result["error"] = "no candidate ran: " + "; ".join(f"{r['quant']}: {r.get('error')}" for r in rows)
    return result
