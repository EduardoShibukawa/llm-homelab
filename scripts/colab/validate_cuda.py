"""Validação do backend CUDA do llm-homelab num runtime do Google Colab.

Roda DENTRO do runtime (T4 grátis ou outra GPU NVIDIA). Quem dispara é o
`scripts/colab/run.sh` no Mac, via Colab CLI oficial, ou uma célula de notebook
(ver `scripts/colab/README.md`).

Entrada (uma das duas fontes de código):
  /content/llmh_src.tgz   `git archive` do diretório engine/ (via run.sh), ou
  clone do GitHub feito aqui mesmo, quando não há o .tgz: usa `repo` e `ref`
  do job e o token de leitura em LLMH_GH_TOKEN (o notebook
  scripts/colab/validate_cuda.ipynb lê esse token dos Secrets do Colab).
  /content/llmh_job.json  {"sha": "...", "ref": "...", "tests": [...], "cpu": false}

Saída:
  /content/llmh_report.json e uma linha final `LLMH_REPORT {json}` no stdout.

Não abre porta, túnel nem SSH, e não deixa nada rodando: as regras do Colab
grátis estão em scripts/colab/README.md.
"""

import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time

CONTENT = "/content"
SRC_TGZ = os.path.join(CONTENT, "llmh_src.tgz")
JOB_JSON = os.path.join(CONTENT, "llmh_job.json")
WORKDIR = os.path.join(CONTENT, "llmh")
REPORT = os.path.join(CONTENT, "llmh_report.json")
CARGO_HOME = os.path.expanduser("~/.cargo")
DEFAULT_TESTS = ["nvrtc_compile", "v0_infra"]


def log(message):
    print(f"[validate_cuda] {message}", flush=True)


class Result:
    def __init__(self, returncode, stdout):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = ""


def run(cmd, cwd=None, env=None, check=True):
    """Roda `cmd` e repassa a saída linha a linha.

    O Colab CLI desiste se o kernel ficar 30 s sem mandar nada (`colab exec`),
    e um `cargo build` pode passar disso calado. Por isso a saída é repassada
    na hora, e uma linha de vida sai a cada 15 s de silêncio.
    """
    log("$ " + " ".join(cmd))
    proc = subprocess.Popen(
        cmd, cwd=cwd, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=1
    )
    started = time.time()
    last = [time.time()]
    done = threading.Event()

    def heartbeat():
        while not done.wait(5):
            if time.time() - last[0] >= 15:
                log(f"... ainda rodando ({int(time.time() - started)} s)")
                last[0] = time.time()

    beat = threading.Thread(target=heartbeat, daemon=True)
    beat.start()
    lines = []
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        lines.append(line)
        last[0] = time.time()
    proc.wait()
    done.set()
    beat.join()
    if check and proc.returncode != 0:
        raise RuntimeError(f"falhou ({proc.returncode}): {' '.join(cmd)}")
    return Result(proc.returncode, "".join(lines))


def gpu_info():
    if shutil.which("nvidia-smi") is None:
        raise RuntimeError("sem nvidia-smi: o runtime não tem GPU NVIDIA")
    proc = run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version,compute_cap",
            "--format=csv,noheader",
        ]
    )
    name, memory, driver, capability = [part.strip() for part in proc.stdout.splitlines()[0].split(",")]
    return {"name": name, "memory": memory, "driver": driver, "compute_cap": capability}


def cuda_env():
    """PATH com nvcc (o cudarc detecta a versão por ele) e LD_LIBRARY_PATH com a libnvrtc."""
    env = dict(os.environ)
    env["PATH"] = os.pathsep.join([os.path.join(CARGO_HOME, "bin"), "/usr/local/cuda/bin", env.get("PATH", "")])
    lib_dirs = ["/usr/local/cuda/lib64", "/usr/lib64-nvidia"]
    lib_dirs += sorted(glob.glob("/usr/local/lib/python3*/dist-packages/nvidia/cuda_nvrtc/lib"))
    env["LD_LIBRARY_PATH"] = os.pathsep.join([d for d in lib_dirs if os.path.isdir(d)] + [env.get("LD_LIBRARY_PATH", "")])
    nvcc = shutil.which("nvcc", path=env["PATH"])
    nvrtc = [p for d in lib_dirs for p in glob.glob(os.path.join(d, "libnvrtc.so*"))]
    if not nvrtc:
        raise RuntimeError("libnvrtc não encontrada em " + ", ".join(lib_dirs))
    return env, {"nvcc": nvcc, "nvrtc": nvrtc[0]}


def install_rust(env):
    if shutil.which("rustup", path=env["PATH"]) is None:
        run(["bash", "-c", "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain none"])
    # engine/rust-toolchain.toml fixa a versão; `rustup toolchain install` sem
    # argumentos instala exatamente essa.
    run(["rustup", "toolchain", "install"], cwd=os.path.join(WORKDIR, "engine"), env=env)


def clone(job):
    """Clona `repo` no `ref` pedido. O token vai por variável de ambiente do
    git (http.extraHeader), então não aparece no log nem fica no .git/config."""
    import base64

    token = os.environ.get("LLMH_GH_TOKEN", "")
    repo = job.get("repo", "EduardoShibukawa/llm-homelab")
    ref = job.get("ref") or "main"
    env = dict(os.environ)
    if token:
        basic = base64.b64encode(f"x-access-token:{token}".encode()).decode()
        env.update(
            {
                "GIT_CONFIG_COUNT": "1",
                "GIT_CONFIG_KEY_0": "http.https://github.com/.extraheader",
                "GIT_CONFIG_VALUE_0": f"AUTHORIZATION: basic {basic}",
                "GIT_TERMINAL_PROMPT": "0",
            }
        )
    shutil.rmtree(WORKDIR, ignore_errors=True)
    run(["git", "init", "-q", WORKDIR])
    run(["git", "-C", WORKDIR, "fetch", "-q", "--depth", "1", f"https://github.com/{repo}.git", ref], env=env)
    run(["git", "-C", WORKDIR, "checkout", "-q", "FETCH_HEAD"])
    return run(["git", "-C", WORKDIR, "rev-parse", "--short=12", "HEAD"]).stdout.strip()


def unpack():
    shutil.rmtree(WORKDIR, ignore_errors=True)
    os.makedirs(WORKDIR)
    with tarfile.open(SRC_TGZ) as archive:
        try:
            archive.extractall(WORKDIR, filter="data")
        except TypeError:  # Python sem o parâmetro `filter`
            archive.extractall(WORKDIR)


def parse_lines(output):
    device, rows = None, []
    for line in output.splitlines():
        if line.startswith("DEVICE "):
            device = json.loads(line[len("DEVICE "):])
        elif line.startswith("PARITY "):
            rows.append(json.loads(line[len("PARITY "):]))
    return device, rows


def cargo_test(env, args):
    proc = run(["cargo", "test", "--release", *args], cwd=os.path.join(WORKDIR, "engine"), env=env, check=False)
    output = proc.stdout
    summary = [line for line in output.splitlines() if line.startswith("test result:")]
    return proc.returncode == 0, output, summary


def main():
    started = time.time()
    job = {"tests": DEFAULT_TESTS, "cpu": False}
    if os.path.exists(JOB_JSON):
        with open(JOB_JSON) as handle:
            job.update(json.load(handle))
    report = {"sha": job.get("sha"), "ref": job.get("ref"), "ok": False, "steps": []}
    try:
        report["gpu"] = gpu_info()
        env, report["toolchain"] = cuda_env()
        if os.path.exists(SRC_TGZ):
            unpack()
        else:
            report["sha"] = clone(job)
        install_rust(env)
        if job.get("cpu"):
            ok, _, summary = cargo_test(env, ["-p", "loader", "-p", "model", "-p", "tokenizer", "-p", "harness-io"])
            report["steps"].append({"name": "cpu", "ok": ok, "summary": summary})
        ok, _, summary = cargo_test(env, ["-p", "cuda", "--features", "cuda", "--lib"])
        report["steps"].append({"name": "cuda::lib", "ok": ok, "summary": summary})
        for test in job["tests"]:
            ok, output, summary = cargo_test(
                env, ["-p", "cuda", "--features", "cuda", "--test", test, "--", "--nocapture", "--test-threads=1"]
            )
            device, rows = parse_lines(output)
            if device:
                report["device"] = device
            report["steps"].append({"name": test, "ok": ok, "summary": summary, "parity": rows})
        report["ok"] = all(step["ok"] for step in report["steps"])
    except Exception as error:  # o relatório sai mesmo quando algo falha
        report["error"] = str(error)
    report["duration_s"] = round(time.time() - started, 1)
    with open(REPORT, "w") as handle:
        json.dump(report, handle, indent=2)
    print("LLMH_REPORT " + json.dumps(report), flush=True)


main()
