#!/usr/bin/env bash
# Dispara a validação CUDA no Google Colab pelo Colab CLI oficial.
#
# Roda no Mac, à mão ou pelo workflow `cuda (Colab T4)` no runner self-hosted.
#
# uso: scripts/colab/run.sh [ref] [teste ...]
#   ref     commit ou branch a testar (padrão: HEAD)
#   teste   testes de engine/crates/cuda/tests (padrão: nvrtc_compile v0_infra)
#   LLMH_COLAB_JOB=tests   job: `tests` (padrão, os testes do crate CUDA) ou um job
#                          de medida (`probe`, `ref-strata`, `ref-llamacpp`, LH-I002-S01),
#                          que roda scripts/colab/colab_job.py e imprime uma linha
#                          `LLMH_COLAB_RESULT {json}` (e uma annotation no GitHub Actions)
#   LLMH_COLAB_GPU=T4      GPU pedida (padrão T4, a da conta grátis)
#   LLMH_COLAB_CPU=1       roda também os testes de CPU do workspace
#   LLMH_COLAB_AUTH=adc    usa as credenciais do gcloud (ADC) em vez do OAuth2 padrão do CLI
#   LLMH_COLAB_SILENCE_S=600  measurement jobs: seconds `colab exec` waits for a silent kernel
#                          (the CLI's default is 30 s; a 12 GB download on 2 vCPUs went past it)
#   LLMH_COLAB_OUT=<dir>   onde gravar o relatório (padrão: $RUNNER_TEMP no CI,
#                          senão ~/.cache/llm-homelab/colab-runs)
#
# Uma rodada por chamada: cria o runtime, envia o código, roda, baixa o
# relatório e para o runtime, inclusive em erro. Sem SSH, túnel ou servidor.
# O relatório fica fora do git. A saída do CLI passa por `scrub`, que troca
# e-mails e o caminho da home por marcadores, para não irem parar em logs.
set -euo pipefail

command -v colab >/dev/null || {
  echo "colab CLI ausente: uv tool install google-colab-cli (ver scripts/colab/README.md)" >&2
  exit 2
}

repo=$(git rev-parse --show-toplevel)
cd "$repo"
ref=${1:-HEAD}
shift || true
sha=$(git rev-parse --short=12 "$ref")
gpu=${LLMH_COLAB_GPU:-T4}
cpu=${LLMH_COLAB_CPU:-0}
if [ -n "${LLMH_COLAB_OUT:-}" ]; then
  out_dir=$LLMH_COLAB_OUT
elif [ -n "${RUNNER_TEMP:-}" ]; then
  out_dir=$RUNNER_TEMP/colab-runs   # no runner: some com a pasta temporária do job
else
  out_dir=${XDG_CACHE_HOME:-$HOME/.cache}/llm-homelab/colab-runs
fi
session="llmh-$sha"
auth=()
[ -n "${LLMH_COLAB_AUTH:-}" ] && auth=(--auth "$LLMH_COLAB_AUTH")
tmp=$(mktemp -d)
mkdir -p "$out_dir"

scrub() {
  sed -E \
    -e 's/[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}/<email>/g' \
    -e "s#${HOME}#~#g" \
    -e "s#${tmp}#<tmp>#g"
}

colab_() { colab ${auth[@]+"${auth[@]}"} "$@" 2>&1 | scrub; return "${PIPESTATUS[0]}"; }

if [ "$#" -gt 0 ]; then
  tests=$(python3 -c 'import json,sys; print(json.dumps(sys.argv[1:]))' "$@")
else
  tests='["nvrtc_compile","v0_infra"]'
fi
cpu_json=false; [ "$cpu" = 1 ] && cpu_json=true
job=${LLMH_COLAB_JOB:-tests}

cleanup() {
  colab ${auth[@]+"${auth[@]}"} stop -s "$session" >/dev/null 2>&1 || true
  rm -rf "$tmp"
}

if [ "$job" != tests ]; then
  case "$job" in
    probe|ref-strata|ref-llamacpp) ;;
    *) echo "job desconhecido: $job" >&2; exit 2 ;;
  esac
  session="llmh-$sha-$job"
  result="$out_dir/$sha-$job.json"
  rm -f "$result"
  git archive --format=tar.gz -o "$tmp/llmh_src.tgz" "$sha" engine scripts
  printf '{"job":"%s","sha":"%s","ref":"%s"}\n' "$job" "$sha" "$ref" > "$tmp/llmh_job.json"
  trap cleanup EXIT
  echo "colab: runtime $session com $gpu, job $job em $ref ($sha)"
  status=0
  {
    colab_ new -s "$session" --gpu "$gpu" &&
      colab_ upload -s "$session" "$tmp/llmh_src.tgz" /content/llmh_src.tgz &&
      colab_ upload -s "$session" "$tmp/llmh_job.json" /content/llmh_job.json &&
      colab_ exec -s "$session" --timeout "${LLMH_COLAB_SILENCE_S:-600}" -f scripts/colab/colab_job.py
    colab_ download -s "$session" /content/llmh_result.json "$result"
  } || status=$?
  # Uma linha de resultado em todo caminho de saída, mesmo sem o JSON do runtime.
  python3 - "$result" "$job" "$sha" "$status" "${GITHUB_STEP_SUMMARY:-}" <<'PY' | scrub
import json, os, sys
path, job, sha, status, summary = sys.argv[1:6]
try:
    result = json.load(open(path))
except (OSError, ValueError) as error:
    result = {"job": job, "sha": sha, "ok": False, "error": f"no result from the runtime (exit {status}): {error}"}
line = json.dumps(result, separators=(",", ":"), sort_keys=True)
print("LLMH_COLAB_RESULT " + line)
if os.environ.get("GITHUB_ACTIONS") == "true":
    print("::notice title=LLMH_COLAB_RESULT::" + line[:60000])
if summary:
    with open(summary, "a") as handle:
        handle.write(f"### Colab `{job}`: {'ok' if result.get('ok') else 'FALHOU'} em `{sha}`\n\n")
        handle.write("```json\n" + json.dumps(result, indent=2, sort_keys=True) + "\n```\n")
sys.exit(0 if result.get("ok") else 1)
PY
  exit "${PIPESTATUS[0]}"
fi

git archive --format=tar.gz -o "$tmp/llmh_src.tgz" "$sha" engine
printf '{"sha":"%s","ref":"%s","tests":%s,"cpu":%s}\n' "$sha" "$ref" "$tests" "$cpu_json" > "$tmp/llmh_job.json"

trap cleanup EXIT

echo "colab: runtime $session com $gpu para $ref ($sha)"
colab_ new -s "$session" --gpu "$gpu"
colab_ upload -s "$session" "$tmp/llmh_src.tgz" /content/llmh_src.tgz
colab_ upload -s "$session" "$tmp/llmh_job.json" /content/llmh_job.json
colab_ exec -s "$session" -f scripts/colab/validate_cuda.py
colab_ download -s "$session" /content/llmh_report.json "$out_dir/$sha.json"

python3 - "$out_dir/$sha.json" "${GITHUB_STEP_SUMMARY:-}" <<'PY'
import json, sys
report = json.load(open(sys.argv[1]))
gpu = report.get("gpu", {})
lines = [
    f"### Colab: {'ok' if report.get('ok') else 'FALHOU'} em `{report.get('sha')}`",
    "",
    f"GPU {gpu.get('name')} (cc {gpu.get('compute_cap')}), driver {gpu.get('driver')}, {report.get('duration_s')} s",
    "",
]
if "error" in report:
    lines += [f"Erro: {report['error']}", ""]
for step in report.get("steps", []):
    lines.append(f"- {'ok' if step['ok'] else 'FALHA'} `{step['name']}`: {' | '.join(step.get('summary', []))}")
    for row in step.get("parity", []):
        lines.append(
            f"  - {row['tier']} {row['test']} [{row['tensor']}] ulp={row['max_ulp_bf16']} "
            f"rel_l2={row['rel_l2']} {'PASS' if row['pass'] else 'FAIL'}"
        )
text = "\n".join(lines)
print("\n" + text)
print(f"\nrelatório: colab-runs/{report.get('sha')}.json")
if len(sys.argv) > 2 and sys.argv[2]:
    with open(sys.argv[2], "a") as summary:
        summary.write(text + "\n")
sys.exit(0 if report.get("ok") else 1)
PY
