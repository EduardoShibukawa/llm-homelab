"""Gerencia VMs de benchmark (GCP L4) com imagem base e cache persistente.

O estado da máquina fica salvo numa "machine image" (drivers NVIDIA, CUDA, build
tools e o venv Python) e num disco persistente com o cache (Strata compilado, packs
baixados e o tier convertido). Assim cada rodada não reinstala nem rebaixa nada.

Uso:
  uv run scripts/colab/gcp_bench.py image            cria a imagem base (uma vez, ~15 min)
  uv run scripts/colab/gcp_bench.py run ref-strata   roda um job numa VM nova a partir da imagem
  uv run scripts/colab/gcp_bench.py status           lista VM, disco e imagem
  uv run scripts/colab/gcp_bench.py down             apaga a VM (mantém imagem e disco)

Variáveis:
  LLMH_GCP_PROJECT   projeto (padrão gen-lang-client-0117394612)
  LLMH_GCP_ZONE      zona (padrão asia-southeast1-b)
  LLMH_GCP_MACHINE   tipo (padrão g2-standard-8, L4 24 GB)
  LLMH_GCP_CACHE_GB  tamanho do disco de cache (padrão 120)
  LLMH_GCP_SPOT=1    usa Spot (mais barato, pode ser interrompido)
  LLMH_GCP_TAG       tag do Strata (padrão v0.2.40)
  LLMH_GCP_IK_REF    branch ou commit do ik_llama.cpp (padrão main; use o commit
                     da rodada anterior para reusar o build em cache)
  LLMH_GCP_IK_RTR=1  passa -rtr (run-time repack) ao ik_llama.cpp

A VM se apaga sozinha no fim do tempo máximo (padrão 2 h). Em erro, a VM é apagada.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

PROJECT = os.environ.get("LLMH_GCP_PROJECT", "gen-lang-client-0117394612")
ZONE = os.environ.get("LLMH_GCP_ZONE", "asia-southeast1-b")
MACHINE = os.environ.get("LLMH_GCP_MACHINE", "g2-standard-8")
CACHE_GB = os.environ.get("LLMH_GCP_CACHE_GB", "120")
SPOT = os.environ.get("LLMH_GCP_SPOT", "0") == "1"
TAG = os.environ.get("LLMH_GCP_TAG", "v0.2.40")
MAX_RUN = os.environ.get("LLMH_GCP_MAX_RUN", "2h")
IK_REF = os.environ.get("LLMH_GCP_IK_REF", "main")
IK_RTR = os.environ.get("LLMH_GCP_IK_RTR", "0") == "1"

IMAGE = "llmh-bench-base"
CACHE_DISK = "llmh-bench-cache"
VM = "llmh-bench"
CACHE_MOUNT = "/mnt/llmh-cache"
BASE_FAMILY = "ubuntu-accelerator-2404-amd64-with-nvidia-580"
BASE_PROJECT = "ubuntu-os-accelerator-images"
REPO_ROOT = Path(__file__).resolve().parents[2]
COLAB_DIR = REPO_ROOT / "scripts" / "colab"

SSH_FLAGS = ["--ssh-flag=-o StrictHostKeyChecking=no"]
SCP_FLAGS = ["--scp-flag=-o StrictHostKeyChecking=no"]


def g(*args, check=True, capture=False):
    cmd = ["gcloud", f"--project={PROJECT}", *args]
    if capture:
        return subprocess.run(cmd, check=check, capture_output=True, text=True)
    return subprocess.run(cmd, check=check)


def ssh_vm(command, check=True):
    return g(
        "compute",
        "ssh",
        VM,
        f"--zone={ZONE}",
        "--quiet",
        f"--command={command}",
        *SSH_FLAGS,
        check=check,
    )


def scp_up(local, remote):
    g("compute", "scp", str(local), f"{VM}:{remote}", f"--zone={ZONE}", "--quiet", *SCP_FLAGS)


def scp_down(remote, local):
    g("compute", "scp", f"{VM}:{remote}", str(local), f"--zone={ZONE}", "--quiet", *SCP_FLAGS)


def image_exists():
    result = g(
        "compute", "machine-images", "describe", IMAGE, "--format=value(name)",
        check=False, capture=True,
    )
    return result.returncode == 0


def delete_vm():
    g("compute", "instances", "delete", VM, f"--zone={ZONE}", "--quiet",
      check=False, capture=True)


def cmd_image(force=False):
    if image_exists() and not force:
        print(f"imagem {IMAGE} já existe (use --force para recriar)")
        return 0
    tmp = "llmh-bench-base-tmp"
    g("compute", "instances", "delete", tmp, f"--zone={ZONE}", "--quiet",
      check=False, capture=True)
    print(f"criando VM temporária {tmp}...")
    g(
        "compute", "instances", "create", tmp,
        f"--zone={ZONE}", f"--machine-type={MACHINE}",
        f"--image-family={BASE_FAMILY}", f"--image-project={BASE_PROJECT}",
        "--boot-disk-size=100GB", "--boot-disk-type=pd-balanced",
        "--maintenance-policy=TERMINATE", "--no-restart-on-failure",
    )
    print("esperando o SSH da VM temporária...")
    for attempt in range(1, 7):
        ok = g("compute", "ssh", tmp, f"--zone={ZONE}", "--quiet", "--command=true",
               *SSH_FLAGS, check=False, capture=True).returncode == 0
        if ok:
            break
        print(f"ssh ainda subindo ({attempt})")
    print("instalando dependências (pode levar ~10 min)...")
    g("compute", "ssh", tmp, f"--zone={ZONE}", "--quiet", *SSH_FLAGS,
      "--command=" + SETUP_SCRIPT)
    print(f"parando {tmp} e criando a imagem {IMAGE}...")
    g("compute", "instances", "stop", tmp, f"--zone={ZONE}", "--quiet")
    g("compute", "machine-images", "delete", IMAGE, "--quiet", check=False, capture=True)
    g("compute", "machine-images", "create", IMAGE,
      f"--source-instance={tmp}", f"--source-instance-zone={ZONE}")
    g("compute", "instances", "delete", tmp, f"--zone={ZONE}", "--quiet")
    print(f"imagem {IMAGE} pronta")
    return 0


SETUP_SCRIPT = """
set -euo pipefail
sudo apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \\
  build-essential cmake git curl ca-certificates \\
  python3-venv python3-pip nvidia-cuda-toolkit
sudo python3 -m venv /opt/llmh-venv
sudo /opt/llmh-venv/bin/pip install -q --upgrade pip
sudo /opt/llmh-venv/bin/pip install -q \\
  transformers tokenizers tiktoken numpy safetensors huggingface_hub \\
  zstandard sentencepiece protobuf
nvcc --version | tail -1
"""


def ensure_disk():
    result = g("compute", "disks", "describe", CACHE_DISK, f"--zone={ZONE}",
               "--format=value(name)", check=False, capture=True)
    if result.returncode != 0:
        print(f"criando disco de cache {CACHE_DISK} ({CACHE_GB}GB)...")
        g("compute", "disks", "create", CACHE_DISK, f"--zone={ZONE}",
          f"--size={CACHE_GB}GB", "--type=pd-balanced")


def wait_ssh():
    for attempt in range(1, 13):
        if ssh_vm("true", check=False).returncode == 0:
            return
        print(f"ssh ainda subindo ({attempt})")
    sys.exit("SSH não respondeu a tempo")


MOUNT_SCRIPT = f"""
set -euo pipefail
dev=/dev/disk/by-id/google-cache
if [ ! -e "$dev" ]; then echo "disco de cache não anexado: $dev" >&2; ls -l /dev/disk/by-id >&2; exit 1; fi
sudo mkdir -p {CACHE_MOUNT}
if ! sudo blkid "$dev" >/dev/null 2>&1; then sudo mkfs.ext4 -F -q "$dev"; fi
if ! mountpoint -q {CACHE_MOUNT}; then sudo mount -o discard,defaults "$dev" {CACHE_MOUNT}; fi
sudo chown -R "$(id -u):$(id -g)" {CACHE_MOUNT}
test -w {CACHE_MOUNT}
"""


def _git_ref():
    try:
        return subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short=12", "HEAD"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "local"


def _make_tarball(work_dir):
    for path in COLAB_DIR.glob("*.py"):
        shutil.copy2(path, work_dir / path.name)
    shutil.copytree(COLAB_DIR / "prompts", work_dir / "prompts")
    archive = work_dir.parent / "src.tgz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(work_dir, arcname="colab")
    return archive


def cmd_run(job="ref-strata", out="llmh_result.json"):
    if not image_exists():
        sys.exit(f"imagem {IMAGE} ausente: rode 'image' primeiro")
    ensure_disk()
    delete_vm()
    out_path = Path(out).resolve()
    try:
        print(f"criando VM {VM} a partir da imagem...")
        create = [
            "compute", "instances", "create", VM,
            f"--zone={ZONE}", f"--machine-type={MACHINE}",
            f"--source-machine-image={IMAGE}",
            "--maintenance-policy=TERMINATE",
            f"--max-run-duration={MAX_RUN}", "--instance-termination-action=DELETE",
        ]
        if SPOT:
            create.append("--provisioning-model=SPOT")
        g(*create)
        print("anexando o disco de cache...")
        g("compute", "instances", "attach-disk", VM, f"--zone={ZONE}",
          f"--disk={CACHE_DISK}", "--device-name=cache", "--mode=rw", "--quiet")
        wait_ssh()
        print("montando o cache...")
        if ssh_vm(MOUNT_SCRIPT, check=False).returncode != 0:
            sys.exit("falha ao montar o cache")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            work = tmp / "colab"
            work.mkdir()
            archive = _make_tarball(work)
            job_file = tmp / "job.json"
            job_file.write_text(
                json.dumps({"job": job, "strata_tag": TAG, "cuda_arch": 89,
                            "ik_ref": IK_REF, "ik_rtr": IK_RTR, "ref": _git_ref()}) + "\n"
            )
            print("enviando código e job...")
            scp_up(archive, "/tmp/llmh_src.tgz")
            scp_up(job_file, "/tmp/llmh_job.json")
            ssh_vm('set -euo pipefail; rm -rf "$HOME/llmh" && mkdir -p "$HOME/llmh" '
                   '&& tar -xzf /tmp/llmh_src.tgz -C "$HOME/llmh"')
            print(f"rodando {job} na VM...")
            log_path = tmp / "run.log"
            code = subprocess.Popen(
                [
                    "gcloud", f"--project={PROJECT}", "compute", "ssh", VM,
                    f"--zone={ZONE}", "--quiet", *SSH_FLAGS,
                    "--command="
                    'export PATH="/opt/llmh-venv/bin:$PATH"; '
                    'cd "$HOME/llmh/colab" && '
                    "/opt/llmh-venv/bin/python gcp_run.py "
                    "--job /tmp/llmh_job.json --out /tmp/llmh_result.json",
                ],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            )
            with log_path.open("w") as log_file:
                for line in code.stdout:
                    sys.stdout.write(line)
                    log_file.write(line)
            code.wait()
            if code.returncode != 0:
                print(f"job falhou (código {code.returncode})")
            result = tmp / "result.json"
            scp_down("/tmp/llmh_result.json", result)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(result, out_path)
            if code.returncode != 0:
                shutil.copy2(log_path, out_path.with_suffix(".log"))
                print(f"log: {out_path.with_suffix('.log')}")
            print(f"resultado: {out_path}")
            return code.returncode
    finally:
        delete_vm()


def cmd_status():
    print("--- instâncias ---")
    g("compute", "instances", "list",
      "--format=table(name,zone.basename(),status,machineType.basename())")
    print("--- discos ---")
    g("compute", "disks", "list", "--format=table(name,zone.basename(),sizeGb,status)")
    print("--- imagens ---")
    g("compute", "machine-images", "list", "--format=table(name,status)")


def cmd_down():
    delete_vm()
    print(f"VM {VM} apagada (imagem e disco mantidos)")


def main(argv=None):
    # mantém a ordem das mensagens quando o gcloud escreve direto no terminal
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except AttributeError:
        pass
    parser = argparse.ArgumentParser(
        description="VMs de benchmark na GCP com imagem base e cache persistente.",
        epilog=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_image = sub.add_parser("image", help="cria a imagem base (uma vez)")
    p_image.add_argument("--force", action="store_true", help="recria a imagem")
    p_run = sub.add_parser("run", help="roda um job numa VM nova")
    p_run.add_argument("job", nargs="?", default="ref-strata")
    p_run.add_argument("--out", default="llmh_result.json",
                       help="arquivo local do resultado (padrão llmh_result.json)")
    sub.add_parser("status", help="lista VM, disco e imagem")
    sub.add_parser("down", help="apaga a VM; imagem e disco ficam")

    args = parser.parse_args(argv)
    if args.cmd == "image":
        return cmd_image(force=args.force)
    if args.cmd == "run":
        return cmd_run(args.job, args.out)
    if args.cmd == "status":
        return cmd_status()
    return cmd_down()


if __name__ == "__main__":
    sys.exit(main())
