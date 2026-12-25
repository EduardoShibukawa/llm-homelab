# botdev-port

Port fiel do `botdev-metal` v0.12.0 em C++20 + Objective-C++ + Metal (mesma linguagem do original).
Estado atual: **M0–M2 + M1 + M3 (CPU + kernels MSL) + M4 (servidor HTTP/SSE + batch contínuo com pool de 4 slots) + M5 (MTP GPU + spec decode verify/rollback)** (CLI, CRC32C, rolling hash, cache SSD `CSEA` v2 / `CREA`, loader safetensors mmap zero-copy e `config.json`, tokenizer BPE byte-level do `tokenizer.json`, pre-fault + `MTLResidencySet` + buffers Metal no-copy, engine Qwen4 validado contra a referência MLX, motor GPU completo em MSL (um command buffer por token) e servidor OpenAI/Anthropic).

## Build e teste

```bash
cd botdev-port
make            # build/botdev-port
make test       # corre --self-test
```

Requer `clang++` (macOS). Sem dependências externas.

## Comandos

```bash
botdev-port --version
botdev-port --self-test
botdev-port hash <token>...                 # hash de cada janela de 64 tokens
botdev-port cache <dir> info                # header do índice CSEA
botdev-port cache <dir> verify              # valida CRC32C de todas as entradas
botdev-port cache <dir> put <token>...
botdev-port cache <dir> get <offset>
botdev-port model <dir> info                # config Qwen4 + shards/tensores
botdev-port model <dir> tensor <name>      # dtype/shape/offset no shard
botdev-port tokenizer <dir> info            # vocab/eos/pad
botdev-port tokenizer <dir> encode <texto>  # ids
botdev-port tokenizer <dir> decode <id>...  # texto (sem tokens especiais)
botdev-port gpu <dir> info                  # mmap shards + pre-fault + buffers no-copy + residency
botdev-port qwen4 <dir> generate --prompt "The capital of France is" --max-tokens 8
botdev-port qwen4 <dir> generate --raw-tokens 760,6511,314,9338,369 --max-tokens 6 \
    --logits-out prefill_logits.bin --top-logits 5 [--metal]
botdev-port serve --model <dir> [--host 127.0.0.1] [--port 8099] [--ctx-size 65536] \
    [--max-concurrent 64] [--batch-slots 4] [--no-metal]
botdev-port qwen4 <dir> generate --raw-tokens ... --max-tokens N --metal [--spec --mtp-depth 2]
```

O servidor expõe `POST /v1/chat/completions` (stream SSE com `reasoning_content`/
`content`, `usage` e `timings`), `POST /v1/completions`, `POST /v1/messages`,
`POST /v1/messages/count_tokens`, `GET /v1/models` e `GET /health`. O template de
chat é o Qwen (`<|im_start|>role`, ` thinking`/``, `<|im_end|>`);
`reasoning_effort=none` desliga o bloco de pensamento. Com `--metal` o servidor usa um pool de slots (default 4, `--batch-slots`) com estado próprio por sequência (KV, GDN, PLE) e um scheduler de batch contínuo: pedidos concorrentes partilham a mesma passagem de pesos e os deltas SSE seguem por fila. Com `--metal` todo o forward corre na GPU (GEMV afinidade/bf16, RMSNorm, GDN, atenção, MoE top-8, PLE e mHC) num command buffer por token; medido no Qwen4 real ~62 tok/s em decode e ~3,5 tok/s em prefill (o original MLX faz ~113 tok/s). Sem `--metal` o caminho CPU continua disponível. `BOTDEV_DUMP=<prefixo>` grava ativações intermédias para depuração.

O engine (`src/engine/qwen4_engine.cpp`) implementa o Qwen4-MoE (Qwen4-35B-A3B MLX 32GB):
quantização affine MLX (bits 4/5/6/8, grupo 32/64/128, empacotamento little-endian
verificado contra `mlx.core`), streams mHC (`GatedResidual`), GatedDeltaNet,
atenção GQA com RoPE parcial (64 dims, metade), MoE 256 experts top-8 + shared expert,
PLE n-gram (hash splitmix64, 16 cabeças, tabela 4-bit g32) e LM head.

Com `--metal` os GEMV affine, GEMV BF16 e RMSNorm correm em kernels MSL
(`src/engine/metal_ops.mm`, compilados em runtime com `newLibraryWithSource`).
Os kernels leem o bitstream affine com deslocamento de bits porque os tensores do
checkpoint não estão alinhados a 4 bytes. O resto (atenção, GDN, top-k do MoE,
PLE) ainda corre em CPU. Medido no Qwen4 real: 10,5 s para 10 forwards (~1 s/token)
com `--metal` vs 30,7 s sem `--metal`; logits do prefill iguais aos da CPU
(erro máximo 4e-5, top-1 igual).

Ficheiros de cache (iguais aos do original): `<dir>/botdev_kv_store.bin` e
`<dir>/botdev_kv_index.bin`.

## Referências

- `docs/reference/botdev-rea-port-report.md` — relatório REA + plano de port (fases M0–M6), formatos e algoritmos decompilados.
- `docs/reference/botdev-port-iterations.md` — registo incremental de iterações (baseline, medições antes/depois).
- `docs/reference/botdev-rea-findings.md` — achados REA/strings.
- `docs/benchmarks/2026-12-22-botdev-qwen4-m3max48.md` — benchmark da original.
