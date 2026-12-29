# Validação CUDA no Google Colab

Roda os testes do crate `engine/crates/cuda` numa GPU NVIDIA do Colab (a T4 da
conta grátis basta) e devolve um relatório JSON. Plano completo em
[`docs/specs/2026-12-22-cuda-backend-colab-validation-spec.md`](../../docs/specs/2026-12-22-cuda-backend-colab-validation-spec.md).

| Arquivo | Onde roda | O que faz |
|---|---|---|
| `validate_cuda.ipynb` | Colab, aberto direto do GitHub | lê o token dos Secrets do Colab, baixa o script e roda tudo; **não precisa do Mac** |
| `validate_cuda.py` | dentro do runtime | confere GPU e NVRTC, pega o código (clone do GitHub ou `.tgz` enviado), instala o Rust do `rust-toolchain.toml`, roda `cargo test -p cuda --features cuda` e grava o relatório |
| `colab_job.py`, `probe.py`, `common.py` | inside the runtime | LH-I002 measurement jobs (section below) |
| `run.sh` | Mac, à mão ou pelo workflow `cuda (Colab T4)` | cria o runtime pelo Colab CLI, envia o código, roda, baixa o relatório e para o runtime |
| `../../.github/workflows/cuda-colab.yml` | runner self-hosted do Mac | chama o `run.sh` quando o PR recebe o label `cuda-colab` ou por *Run workflow* |

## Measurement jobs (LH-I002-S01)

The `job` input of `cuda (Colab T4)` (and `LLMH_COLAB_JOB` for `run.sh`) runs a
measurement job instead of the CUDA tests. `run.sh` sends `engine/` and `scripts/`,
`colab_job.py` runs the job inside the runtime, and the job's result comes back as one
`LLMH_COLAB_RESULT {json}` line in the log, as a job annotation and in the job summary.

| Job | Script | What it measures |
|---|---|---|
| `probe` | `probe.py` | GPU, host RAM, disk, vCPUs, PCIe and device bandwidth, FP16 GEMM, disk read, checkpoint download and `hf2pack` time |
| `ref-strata` | `ref_strata.py` | reference R1 (Strata) |
| `ref-llamacpp` | `ref_llamacpp.py` | reference R2 (llama.cpp) |
| `ref-ikllamacpp` | `ref_ikllamacpp.py` | third engine, optional: ik_llama.cpp (mesmos shards GGUF) |

Unit tests, with the GPU, network and cargo faked:
`python3 -m unittest discover -s scripts/colab -p 'test_*.py'`.

## Benchmark na GCP (L4) com imagem base e cache

Para benchmark em várias engines (Strata, llama.cpp e o nosso engine) sem reinstalar
tudo a cada rodada. O estado da máquina fica salvo numa **machine image** (driver
NVIDIA, CUDA, build tools e o venv Python) e num **disco persistente** com o cache
(`Strata` compilado, packs baixados e o tier convertido).

Uma vez, crie a imagem base (~15 min):

```bash
uv run scripts/colab/gcp_bench.py image
```

A cada rodada, uma VM nova a partir da imagem, com o disco de cache anexado:

```bash
uv run scripts/colab/gcp_bench.py run ref-strata     # --out strata_l4_result.json
uv run scripts/colab/gcp_bench.py run ref-llamacpp   # --out llamacpp_l4_result.json
uv run scripts/colab/gcp_bench.py run ref-ikllamacpp # --out ikllamacpp_l4_result.json
uv run scripts/colab/gcp_bench.py status
uv run scripts/colab/gcp_bench.py down    # apaga a VM; imagem e disco ficam
```

O `run` grava o JSON do resultado no arquivo de `--out` (padrão `llmh_result.json`).

Os três motores usam o mesmo disco. O Strata guarda a fonte, o build e o tier
convertido; o llama.cpp guarda a fonte, o build, os shards GGUF e o WikiText-2. Cada
um tem sua chave de cache (`tag|cuda89|q4_lite|p1`, `tag|cuda89|llamacpp|p1` e
`commit|cuda89|ikllamacpp|p1`), então uma segunda rodada pula clone, build e download.
Os shards GGUF ficam no cache (`LLMH_KEEP_MODEL`), então só o primeiro
`run ref-llamacpp` baixa ~26 GB, e o ik_llama.cpp lê os mesmos arquivos.

O ik_llama.cpp não tem release tag: a chave guarda o commit de `main`. O build dele
leva ~58 min e precisa do patch `patch_fp8` (o `mma` de FP8 não monta em sm_89).
Para reusar o build, fixe o commit da rodada anterior:

```bash
LLMH_GCP_IK_REF=2a8ec1ae2525 uv run scripts/colab/gcp_bench.py run ref-ikllamacpp --out ...
```

`gcp_run.py` roda dentro da VM e reusa o que já está no cache, numa chave
tag + arquitetura CUDA + geometria + `PATCH_VERSION`. Chave nova invalida só o build
e o tier convertido; os packs baixados ficam. A imagem e o disco ficam na zona
`LLMH_GCP_ZONE` (padrão `asia-southeast1-b`); o disco custa ~US$ 6–12/mês e a imagem
~US$ 2–3/mês, o resto é só o tempo ligado.

Ajustes por variável: `LLMH_GCP_PROJECT`, `LLMH_GCP_ZONE`, `LLMH_GCP_MACHINE`,
`LLMH_GCP_CACHE_GB`, `LLMH_GCP_SPOT=1` (Spot, mais barato e interrompível) e
`LLMH_GCP_TAG`. `LLMH_GCP_IK_RTR=1` passa `-rtr` (run-time repack) ao ik_llama.cpp. A VM se apaga sozinha no fim de `LLMH_GCP_MAX_RUN` (padrão 2 h);
num erro o `trap` apaga a VM e mantém a imagem e o disco.

## Pelo runner do Mac, sem clicar no Colab

O workflow `cuda (Colab T4)` roda no runner self-hosted do Mac
([setup do runner](../../docs/ci-self-hosted-runner.md)) e chama o `run.sh`. Não usa a
GPU do Mac. Só roda sob pedido: label `cuda-colab` no PR (tirar e pôr de novo
repete) ou *Actions → cuda (Colab T4) → Run workflow*.

Configuração no Mac, uma vez, no mesmo usuário que roda o serviço do runner:

1. Instale o CLI: `uv tool install google-colab-cli` (o `uv` vem por `brew install uv`).
2. Faça o login pelo gcloud (Application Default Credentials). O OAuth padrão do CLI
   guarda o token no chaveiro do macOS, e o serviço do runner não consegue ler o
   chaveiro (erro -25308 no primeiro teste, em 2026-12-22). As credenciais do gcloud
   ficam num arquivo, que o serviço lê:

   ```bash
   brew install --cask google-cloud-sdk
   gcloud auth application-default login \
     --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
   ```

   O workflow detecta esse arquivo e usa `--auth adc` sozinho. A *variable*
   `LLMH_COLAB_AUTH` (*Settings → Secrets and variables → Actions → Variables*) só
   serve para forçar `oauth2` ou `adc`.
3. Teste à mão: `LLMH_COLAB_AUTH=adc scripts/colab/run.sh`. É esse teste que confirma se a conta grátis
   recebe T4 pelo CLI.
4. Se o job disser que não achou o `colab`, acrescente `~/.local/bin` no arquivo `.path`
   da pasta do runner e reinicie o serviço (`./svc.sh stop` e `./svc.sh start`).

A credencial fica só no Mac. A saída do CLI passa por um filtro que troca e-mails e o
caminho da home por marcadores antes de chegar ao log do job, e o relatório vai para a
pasta temporária do runner e para o resumo do job, não para o git.

## Pelo próprio Colab, com Run all

O repositório é público: abra `scripts/colab/validate_cuda.ipynb` pela aba
**GitHub** de *File → Open notebook* (ou pela URL do arquivo no GitHub) e siga a
primeira célula:

1. Uma vez: crie no GitHub um *fine-grained personal access token* só para este
   repositório, com **Contents: Read-only** e data de expiração, e guarde-o nos
   **Secrets** do Colab como `LLMH_GH_TOKEN`
   ([Secrets do Colab](https://prof-rossetti.github.io/python-for-finance/notes/dev-tools/google-colab/notebook-secrets.html),
   [tokens fine-grained](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/managing-your-personal-access-tokens)).
2. A cada rodada: runtime T4, ajuste `REF`, *Run all*, e no fim
   *Disconnect and delete runtime*.

O token vai para o `git` por variável de ambiente (`http.extraheader`): não aparece
no log nem fica salvo no `.git/config` do runtime.

O Colab grátis não agenda execuções sozinho: agendamento é do Colab Enterprise,
pago no Google Cloud ([docs](https://docs.cloud.google.com/colab/docs/schedule-notebook-run)).
Então alguém precisa apertar *Run all*.

## Pelo Colab CLI, à mão

Uma vez, no Mac:

```bash
uv tool install google-colab-cli   # ou: pip install google-colab-cli
colab --help                       # o primeiro comando pede o login OAuth da conta Google
```

A cada validação:

```bash
scripts/colab/run.sh                         # HEAD, testes padrão (nvrtc_compile, v0_infra)
scripts/colab/run.sh feat/cuda-c2 v0_infra   # outro ref, só um teste
LLMH_COLAB_CPU=1 scripts/colab/run.sh        # inclui os testes de CPU do workspace
```

O relatório fica em `~/.cache/llm-homelab/colab-runs/<sha>.json`, **fora do git**
(regra de artefatos do `CONTRIBUTING.md` §2.6). No PR vai só o resumo que o
`run.sh` imprime.

Os nomes das flags seguem o README do
[google-colab-cli](https://github.com/googlecolab/google-colab-cli). Se a versão
instalada mudar alguma, confira com `colab <comando> --help`.

## Uso manual com upload (sem token)

1. No Mac: `git archive --format=tar.gz -o llmh_src.tgz HEAD engine`.
2. No Colab: Runtime → Change runtime type → T4 GPU.
3. Envie `llmh_src.tgz` e `scripts/colab/validate_cuda.py` para `/content`
   (painel de arquivos à esquerda).
4. Numa célula: `%run /content/validate_cuda.py`.
5. Baixe `/content/llmh_report.json`.

## Regras do Colab grátis que este fluxo segue

Fontes: [FAQ do Colab](https://research.google.com/colaboratory/faq.html) e
[termos adicionais](https://research.google.com/colaboratory/tos_v6.html).

- Sem SSH, túnel, desktop remoto ou servidor web no runtime: o FAQ proíbe isso no
  grátis sem compute units.
- Reference jobs (LH-I002-S01) start the engine's own HTTP server bound to `127.0.0.1`
  inside the runtime, driven by the job script and stopped before the job ends: no tunnel,
  nothing reachable from outside, no web UI. The FAQ's free-tier list is about remote
  control and "bypassing the notebook UI to interact primarily via a web UI"; a loopback
  process the job itself calls is neither.
- Sob demanda, uma rodada por mudança, com alguém acompanhando. Não ligar o
  Colab grátis a um CI que dispara a cada push: o grátis prioriza uso
  interativo, e a credencial Google pessoal não deve ir para secrets de CI.
- Uma conta só. O runtime é parado no fim de cada rodada (`trap` no `run.sh`).
- O repositório é público. O notebook clona sem token; o `run.sh` e o upload
  manual usam `git archive`. O token dos Secrets do Colab só volta a ser
  necessário se o repositório ficar privado.

## Limites da T4

`sm_75`, ~15 GB utilizáveis, sem bf16 nativo, ~12 GB de RAM no runtime. O
Qwen4-35B-A3B (~20 GB em q4) não cabe: a T4 valida kernels e blocos contra o
oráculo CPU, não o modelo inteiro. Tempos medidos na T4 são só informativos.
