#!/usr/bin/env bash
# Dispara a validação CUDA no Google Colab a partir do Mac (Colab CLI oficial).
#
# uso: scripts/colab/run.sh [ref] [teste ...]
#   ref     commit ou branch a testar (padrão: HEAD)
#   teste   testes de engine/crates/cuda/tests (padrão: nvrtc_compile v0_infra)
#   LLMH_COLAB_GPU=T4   GPU pedida (padrão T4, a da conta grátis)
#   LLMH_COLAB_CPU=1    roda também os testes de CPU (loader, model, tokenizer, harness-io)
#
# Uma rodada por chamada: cria o runtime, envia o código, roda, baixa o
# relatório e para o runtime, inclusive em erro. Sem SSH, túnel ou servidor.
# O relatório fica fora do git, em ~/.cache/llm-homelab/colab-runs/<sha>.json.
set -euo pipefail

command -v colab >/dev/null || {
  echo "colab CLI ausente: uv tool install google-colab-cli (ver scripts/colab/README.md)" >&2
  exit 2
}

repo=$(git rev-parse --show-toplevel)
ref=${1:-HEAD}
shift || true
sha=$(git -C "$repo" rev-parse --short=12 "$ref")
gpu=${LLMH_COLAB_GPU:-T4}
cpu=${LLMH_COLAB_CPU:-0}
session="llmh-$sha"
out_dir="${XDG_CACHE_HOME:-$HOME/.cache}/llm-homelab/colab-runs"
tmp=$(mktemp -d)
mkdir -p "$out_dir"

if [ "$#" -gt 0 ]; then
  tests=$(printf '"%s",' "$@"); tests="[${tests%,}]"
else
  tests='["nvrtc_compile","v0_infra"]'
fi
cpu_json=false; [ "$cpu" = 1 ] && cpu_json=true

git -C "$repo" archive --format=tar.gz -o "$tmp/llmh_src.tgz" "$sha" engine
printf '{"sha":"%s","ref":"%s","tests":%s,"cpu":%s}\n' "$sha" "$ref" "$tests" "$cpu_json" > "$tmp/llmh_job.json"

cleanup() {
  colab stop -s "$session" >/dev/null 2>&1 || true
  rm -rf "$tmp"
}
trap cleanup EXIT

echo "colab: runtime $session com $gpu para $ref ($sha)"
colab new -s "$session" --gpu "$gpu"
colab upload -s "$session" "$tmp/llmh_src.tgz" /content/llmh_src.tgz
colab upload -s "$session" "$tmp/llmh_job.json" /content/llmh_job.json
colab exec -s "$session" -f "$repo/scripts/colab/validate_cuda.py" | tee "$tmp/exec.log"
colab download -s "$session" /content/llmh_report.json "$out_dir/$sha.json"

python3 - "$out_dir/$sha.json" <<'PY'
import json, sys
report = json.load(open(sys.argv[1]))
gpu = report.get("gpu", {})
print(f"\nrelatório: {sys.argv[1]}")
print(f"GPU: {gpu.get('name')} cc {gpu.get('compute_cap')} · driver {gpu.get('driver')} · {report.get('duration_s')} s")
if "error" in report:
    print(f"ERRO: {report['error']}")
for step in report.get("steps", []):
    print(f"{'ok  ' if step['ok'] else 'FALHA'} {step['name']}: {' | '.join(step.get('summary', []))}")
    for row in step.get("parity", []):
        print(f"      {row['tier']} {row['test']} [{row['tensor']}] mismatch={row['mismatch_frac']} ulp={row['max_ulp_bf16']} rel_l2={row['rel_l2']} {'PASS' if row['pass'] else 'FAIL'}")
sys.exit(0 if report.get("ok") else 1)
PY
