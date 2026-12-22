# Validação CUDA no Google Colab

Roda os testes do crate `engine/crates/cuda` numa GPU NVIDIA do Colab (a T4 da
conta grátis basta) e devolve um relatório JSON. Plano completo em
[`docs/specs/2026-12-22-cuda-backend-colab-validation-spec.md`](../../docs/specs/2026-12-22-cuda-backend-colab-validation-spec.md).

| Arquivo | Onde roda | O que faz |
|---|---|---|
| `validate_cuda.ipynb` | Colab, aberto direto do GitHub | lê o token dos Secrets do Colab, baixa o script e roda tudo; **não precisa do Mac** |
| `validate_cuda.py` | dentro do runtime | confere GPU e NVRTC, pega o código (clone do GitHub ou `.tgz` enviado), instala o Rust do `rust-toolchain.toml`, roda `cargo test -p cuda --features cuda` e grava o relatório |
| `run.sh` | Mac (ou qualquer máquina com o Colab CLI) | alternativa por linha de comando: cria o runtime, envia o código, roda, baixa o relatório e para o runtime |

## Uso pelo próprio Colab (recomendado)

O Colab abre notebooks de repositórios privados pela aba **GitHub** de
*File → Open notebook* (marque "Include private repos" e autorize o GitHub).
Abra `scripts/colab/validate_cuda.ipynb` e siga a primeira célula:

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

## Uso pelo Colab CLI oficial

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
- Sob demanda, uma rodada por mudança, com alguém acompanhando. Não ligar o
  Colab grátis a um CI que dispara a cada push: o grátis prioriza uso
  interativo, e a credencial Google pessoal não deve ir para secrets de CI.
- Uma conta só. O runtime é parado no fim de cada rodada (`trap` no `run.sh`).
- O repositório é privado. No notebook, o código vem por um token só de
  leitura, de um repositório, com expiração, guardado nos Secrets do Colab. No
  `run.sh` e no upload manual, vem por `git archive`, sem token nenhum.

## Limites da T4

`sm_75`, ~15 GB utilizáveis, sem bf16 nativo, ~12 GB de RAM no runtime. O
Qwen4-35B-A3B (~20 GB em q4) não cabe: a T4 valida kernels e blocos contra o
oráculo CPU, não o modelo inteiro. Tempos medidos na T4 são só informativos.
