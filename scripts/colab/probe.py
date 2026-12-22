"""Machine specs of a free Colab T4 session (LH-I002-S01, scope items 2 and 3).

Runs inside the runtime through colab_job.py (`job=probe`). It measures:

- GPU: name, driver, CUDA version, compute capability, VRAM total and free;
- host: RAM total and available, vCPU count and model, free disk under /content;
- device-to-device, host-to-device and device-to-host bandwidth (256 MB, pinned and
  pageable, median of 5) and FP16 tensor-core GEMM throughput (4096^3, median of 5),
  with the torch build that ships in the runtime;
- disk: sequential read and 4 KiB random read (queue depth 1) on a 2 GB file, with
  O_DIRECT so the page cache does not answer;
- weight source (owner's answer to INTENT question 1): the official checkpoint's file
  list and sizes from the Hugging Face API, the download time of one shard of at least
  1 GB, and the time `hf2pack` takes to convert it on the Colab CPU. Everything
  downloaded or written is deleted before the job ends.

Every field is a number, string or bool; a field that could not be measured is null
and listed in `missing`, so G1 ("all probe fields non-null") reads from one list.
"""

import json
import mmap
import os
import random
import re
import shutil
import statistics
import time
import urllib.request

from common import CONTENT, WORKDIR, Heartbeat, install_rust, log, missing_fields, run, rust_env

HF_REPO = "Qwen/Qwen4-35B-A3B"
MIB = 1024 * 1024
SCRATCH = os.path.join(CONTENT, "llmh_probe")


# --- GPU and host -------------------------------------------------------------

def gpu_specs(sh=run):
    _, csv = sh(
        ["nvidia-smi", "--query-gpu=name,driver_version,compute_cap,memory.total,memory.free",
         "--format=csv,noheader,nounits"]
    )
    name, driver, cap, total, free = [part.strip() for part in csv.strip().splitlines()[0].split(",")]
    _, header = sh(["nvidia-smi"])
    match = re.search(r"CUDA Version:\s*([0-9.]+)", header)
    return {
        "name": name,
        "driver": driver,
        "compute_cap": cap,
        "cuda_version": match.group(1) if match else None,
        "vram_total_mib": int(float(total)),
        "vram_free_mib": int(float(free)),
    }


def host_specs(meminfo="/proc/meminfo", cpuinfo="/proc/cpuinfo", disk_path=CONTENT):
    mem = {}
    with open(meminfo) as handle:
        for line in handle:
            key, _, rest = line.partition(":")
            mem[key] = int(rest.split()[0]) // 1024  # kB -> MiB
    model = None
    with open(cpuinfo) as handle:
        for line in handle:
            if line.startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
    return {
        "ram_total_mib": mem.get("MemTotal"),
        "ram_available_mib": mem.get("MemAvailable"),
        "vcpus": os.cpu_count(),
        "cpu_model": model,
        "disk_free_gb": round(shutil.disk_usage(disk_path).free / 1e9, 1),
    }


# --- GPU throughput (torch) ---------------------------------------------------

def _median_seconds(torch, fn, reps=5):
    fn()  # warm-up
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) / 1000.0)
    return statistics.median(times)


def gpu_throughput(torch, size_mb=256, gemm_n=4096, reps=5):
    nbytes = size_mb * MIB
    dev = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
    dev2 = torch.empty_like(dev)
    pinned = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
    pageable = torch.empty(nbytes, dtype=torch.uint8)

    def gbs(seconds, factor=1):
        return round(factor * nbytes / seconds / 1e9, 2)

    out = {
        # a device copy reads and writes every byte
        "d2d_gbs": gbs(_median_seconds(torch, lambda: dev2.copy_(dev), reps), factor=2),
        "h2d_pinned_gbs": gbs(_median_seconds(torch, lambda: dev.copy_(pinned, non_blocking=True), reps)),
        "h2d_pageable_gbs": gbs(_median_seconds(torch, lambda: dev.copy_(pageable), reps)),
        "d2h_pinned_gbs": gbs(_median_seconds(torch, lambda: pinned.copy_(dev, non_blocking=True), reps)),
        "d2h_pageable_gbs": gbs(_median_seconds(torch, lambda: pageable.copy_(dev), reps)),
    }
    a = torch.randn(gemm_n, gemm_n, dtype=torch.float16, device="cuda")
    b = torch.randn(gemm_n, gemm_n, dtype=torch.float16, device="cuda")
    seconds = _median_seconds(torch, lambda: torch.matmul(a, b), reps)
    out["fp16_gemm_tflops"] = round(2 * gemm_n ** 3 / seconds / 1e12, 2)
    del dev, dev2, pinned, pageable, a, b
    torch.cuda.empty_cache()
    return out


# --- disk ---------------------------------------------------------------------

def disk_speed(path, size_gb=2, block_mb=8, random_seconds=10.0):
    """Sequential and 4 KiB random read on a fresh file, O_DIRECT when the fs allows."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    nbytes = int(size_gb * 1024 * MIB)
    chunk = os.urandom(min(64 * MIB, nbytes))
    with Heartbeat("writing the disk test file"):
        with open(path, "wb") as handle:
            for _ in range(nbytes // len(chunk)):
                handle.write(chunk)
            handle.flush()
            os.fsync(handle.fileno())
    direct = hasattr(os, "O_DIRECT")
    try:
        fd = os.open(path, os.O_RDONLY | (os.O_DIRECT if direct else 0))
    except OSError:
        direct = False
        fd = os.open(path, os.O_RDONLY)
    if not direct and hasattr(os, "posix_fadvise"):
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    try:
        block = mmap.mmap(-1, block_mb * MIB)  # page aligned, as O_DIRECT needs
        with Heartbeat("sequential read"):
            started, offset = time.perf_counter(), 0
            while offset < nbytes:
                got = os.preadv(fd, [block], offset)
                if got <= 0:
                    break
                offset += got
            seq_mbs = offset / (time.perf_counter() - started) / 1e6
        small = mmap.mmap(-1, 4096)
        pages = nbytes // 4096
        rng = random.Random(0)
        with Heartbeat("random 4 KiB reads"):
            started, count = time.perf_counter(), 0
            while time.perf_counter() - started < random_seconds:
                os.preadv(fd, [small], rng.randrange(pages) * 4096)
                count += 1
            iops = count / (time.perf_counter() - started)
    finally:
        os.close(fd)
        os.remove(path)
    return {"seq_read_mbs": round(seq_mbs, 1), "rand4k_iops_qd1": round(iops), "direct_io": direct, "file_gb": size_gb}


# --- weight source --------------------------------------------------------------

def hf_files(repo, opener=urllib.request.urlopen):
    """Files and sizes of the checkpoint, from the public Hugging Face API."""
    with opener(f"https://huggingface.co/api/models/{repo}/tree/main?recursive=true") as response:
        entries = json.load(response)
    files = sorted((e["path"], int(e.get("size") or 0)) for e in entries if e.get("type") == "file")
    return files


def pick_shard(files, min_bytes=1_000_000_000):
    shards = [(name, size) for name, size in files if name.endswith(".safetensors") and size >= min_bytes]
    return min(shards, key=lambda item: item[1]) if shards else None


def download(repo, name, dest, opener=urllib.request.urlopen):
    url = f"https://huggingface.co/{repo}/resolve/main/{name}"
    started, done = time.perf_counter(), 0
    with opener(url) as response, open(dest, "wb") as handle, Heartbeat(f"downloading {name}"):
        while True:
            data = response.read(16 * MIB)
            if not data:
                break
            handle.write(data)
            done += len(data)
    return done, time.perf_counter() - started


def weight_source(repo, scratch=SCRATCH, sh=run, opener=urllib.request.urlopen, install=install_rust,
                  engine=os.path.join(WORKDIR, "engine")):
    files = hf_files(repo, opener)
    safetensors = [(n, s) for n, s in files if n.endswith(".safetensors")]
    out = {
        "repo": repo,
        "files": len(files),
        "total_bytes": sum(s for _, s in files),
        "safetensors_files": len(safetensors),
        "safetensors_bytes": sum(s for _, s in safetensors),
        "shard": None,
        "download_mbs": None,
        "hf2pack": None,
    }
    shard = pick_shard(files)
    if shard is None:
        return out
    hf_dir, pack_dir = os.path.join(scratch, "hf"), os.path.join(scratch, "pack")
    shutil.rmtree(scratch, ignore_errors=True)
    os.makedirs(hf_dir)
    try:
        download(repo, "config.json", os.path.join(hf_dir, "config.json"), opener)
        try:  # kept for byte_budget.py (DRAFT task 7); main() moves it out of the probe fields
            with open(os.path.join(hf_dir, "config.json")) as handle:
                out["config"] = json.load(handle)
        except ValueError:
            out["config"] = None
        size, seconds = download(repo, shard[0], os.path.join(hf_dir, os.path.basename(shard[0])), opener)
        out["shard"] = {"name": shard[0], "bytes": size, "download_s": round(seconds, 1)}
        out["download_mbs"] = round(size / seconds / 1e6, 1)
        env = rust_env()
        started = time.perf_counter()
        install(env)
        sh(["cargo", "build", "--release", "-p", "server", "--bin", "hf2pack"], cwd=engine, env=env)
        build_s = time.perf_counter() - started
        started = time.perf_counter()
        sh([os.path.join(engine, "target", "release", "hf2pack"), "--hf", hf_dir, "--out", pack_dir,
            "--quant", "q4", "--max-shard-size", "4GB", "--align", "16384"], env=env)
        convert_s = time.perf_counter() - started
        out_bytes = sum(os.path.getsize(os.path.join(pack_dir, f)) for f in os.listdir(pack_dir))
        out["hf2pack"] = {
            "build_s": round(build_s, 1),
            "convert_s": round(convert_s, 1),
            "in_bytes": size,
            "out_bytes": out_bytes,
            "convert_mbs": round(size / convert_s / 1e6, 1),
        }
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return out


# --- job ----------------------------------------------------------------------

def guarded(name, fn, errors):
    try:
        return fn()
    except Exception as error:  # one failed probe must not hide the others
        log(f"{name} failed: {error}")
        errors[name] = f"{type(error).__name__}: {error}"
        return None


def main(job, torch_module=None):
    errors = {}
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    log("probe: GPU and host")
    specs = {
        "gpu": guarded("gpu", gpu_specs, errors),
        "host": guarded("host", host_specs, errors),
    }

    def throughput():
        torch = torch_module
        if torch is None:
            import torch  # ships in the Colab runtime
        return gpu_throughput(torch)

    log("probe: GPU bandwidth and GEMM")
    specs["gpu_throughput"] = guarded("gpu_throughput", throughput, errors)
    log("probe: disk")
    specs["disk"] = guarded("disk", lambda: disk_speed(os.path.join(SCRATCH, "disk.bin")), errors)
    log("probe: weight source")
    specs["weights"] = guarded("weights", lambda: weight_source(job.get("hf_repo") or HF_REPO), errors)
    config = specs["weights"].pop("config", None) if specs["weights"] else None
    missing = missing_fields(specs)
    return {
        "ok": not missing and not errors,
        "probe": specs,
        "config": config,
        "started_at": started,
        "missing": missing,
        "errors": errors,
    }
