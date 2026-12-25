# bot.dev local (`mlx-serve`) + Qwen4-35B-A3B no M3 Max 48 GB — 2026-12-22

Teste de referência (não é mudança no engine). Objetivo: medir o runtime do bot.dev no mesmo modelo Qwen4-35B-A3B do nosso engine, usando uma instalação isolada em `.tmp-botdev/` (ignorada pelo git).

## Setup

- Máquina: Apple M3 Max 48 GB, macOS 27.2.1. Swap 535 MB usados antes e depois (sem delta). Wired: 22,05 → 23,85 GiB durante os testes.
- CLI: `botdev-local 0.2.7`; runtime `mlx-serve v26.12.4-botdev.12` (Zig + MLX).
- Modelo: tier 32gb = `botdevhq/Qwen4-35B-A3B-MLX-32GB` (31,0 GiB baixados, 19,0 GiB carregados em RAM; PLE fora do GPU com `--no-ple-gpu`).
- Flags: `--ctx-size 65536 --max-concurrent 4 --kv-quant 8 --no-ple-gpu --mtp --no-drafter --max-resident-models 1`.
- Porta 8090 (a 8080 estava ocupada pelo `agentsview`). Nenhum `serve` do nosso engine estava rodando; GPU livre para o teste. Servidor parado depois do teste (`botdev-local stop --port 8090`).
- Cliente: API OpenAI em streaming, `stream=True`, `stream_options.include_usage=true`, `temperature=0`, `reasoning_effort=low`; tempos vindos do campo `timings` da resposta (servidor) e TTFT medido no cliente.
- Prompt: código Python repetido; testes frios com um nonce único no começo para impedir cache. `4k` = 4.918 tokens; `13k` = 15.821 tokens.
- Artefatos (ignorados pelo git): `.tmp-botdev/perf-botdev-qwen4-cold.json`, `.tmp-botdev/perf-botdev-qwen4.json`, logs em `.tmp-botdev/botdev-data/logs/`.

## Resultados (single request)

| Cenário | prompt tokens | cached | prefill (ms) | prefill tok/s | TTFT (s) | completion | decode tok/s (servidor) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4k frio | 4.918 | 0 | 3.529 | **1.394** | 3,59 | 23 | **113,3** |
| 4k repetido | 4.918 | 4.887 | 89 | 350 (cache) | **0,15** | 23 | 114,9 |
| 13k frio | 15.821 | 0 | 12.069 | **1.311** | 12,42 | 65 | **108,9** |
| 13k repetido | 15.821 | 15.790 | 93 | 334 (cache) | **0,43** | 65 | 113,3 |
| ~1k (cache parcial) | 1.157 | 298 | 707 | 1.215 | 0,88 | 37 | 119,8 |

Batch B=4 (4 × ~1.171 tokens, 96 tokens de saída cada, `reasoning_effort=low`):
- wall 4,81 s; prefill concorrente ~2,5 s por requisição;
- decode por requisição **42,3 tok/s** (≈ **169 tok/s** agregado durante decode, 4 × 42,3);
- `completion_tokens/wall` = 79,8 tok/s (o wall inclui o prefill e só 96 tokens de saída; todos os 96 foram tokens de raciocínio, sem conteúdo final).

Log do servidor mostra hot-cache de prefixo ativo (2.048 MB de teto) e MTP/`--mtp`; o `start` aquece o modelo com 6 requisições antes de reportar `ok`.

## Comparação com números registrados do nosso `llmh`

Números do nosso engine vêm do handoff de 2026-12-21 (`docs/handoff/2026-12-21-s8c-and-refactor-handoff.md`) — não foram re-medidos hoje; quantização, contexto e modelo de cache não são idênticos (o pack do bot.dev é MLX-32GB; o nosso é pack MTPLX q4/g64 com q8 misto).

| Métrica | bot.dev (`mlx-serve`, Qwen4 MLX-32GB) | `llmh` (registrado) |
|---|---|---|
| Decode single 1k | ~120 tok/s (parcial em cache) | 137–151 tok/s |
| Decode single ~4–16k | 109–113 tok/s | 8K int8: 92,4–94,5 tok/s (pico 96,9); 32K→42K quente: 91,8–106,5 tok/s |
| Prefill frio | 1.311–1.394 tok/s (4–16k) | ~1,1K tok/s (8K em ~7,38 s) |
| TTFT cache quente | 4k: 0,15 s; 15,8k: 0,43 s | 32K→42K quente: 1,11–1,23 s |
| Batch | B=4: ~42 tok/s por requisição (~169 agregado no decode) | B=8: 180,9 tok/s agregado (`same_prompt`) |

**Leitura:** no M3 Max 48 GB, o bot.dev (`mlx-serve`) com Qwen4 MLX-32GB é competitivo: prefill frio ~1,3K tok/s, decode ~109–113 tok/s em 4K–16K, cache de prefixo quente em <0,5 s. Nosso engine é mais rápido em contexto curto (1k) e no batch B=8; em 8K–16K o `mlx-serve` está à frente ou empatado nos números registrados. Medição não é maçã-com-maçã: repetir os dois no mesmo prompt/seed/quant antes de tirar conclusão de performance.

## Reproduzir

```bash
cd .tmp-botdev
./botdev-local start 32gb --port 8090 --dir "$PWD/botdev-data"
python3 -u perf_botdev.py
# teste frio: mesmo script com nonce único (ver perf-botdev-qwen4-cold.json)
./botdev-local stop --port 8090 --dir "$PWD/botdev-data"
```

Os 31 GiB do modelo + runtime ficam em `.tmp-botdev/botdev-data` (ignorado pelo git); remover com `rm -rf .tmp-botdev/botdev-data` quando não precisar mais.
