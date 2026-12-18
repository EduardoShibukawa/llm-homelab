# ARQ9 — Model profile + import HF (Qwen4 oficial)

Leia `ARQ-COMMON.md`. Recurso: **janela exclusiva** (GPU só para validar). Depende de ARQ3.

## Objetivo
Rodar modelos Qwen4 oficiais do Hugging Face (ex.: `Qwen/Qwen4-35B-A3B`, `Qwen/Qwen4-35B-A3B-FP8`) no nosso engine, sem depender do pack MTPLX como único caminho.

## Alvo
1. **`model_profile.json`** (runtime): arquitetura/shapes, ctx, rope, tokenizer/chat template, stop ids, mtp_depth_default, mapeamento de tensores. `serve` lê o profile (não hardcoda Qwen4/MTPLX).
2. **Serve genérico**: `--model <dir>` / `LLMH_MODEL` aceita dir de pack com profile; mantém compat com pack MTPLX atual. Defaults vindos do profile (inclui mtp_depth_default, como PR MTPLX #780).
3. **Importador HF → pack** (ferramenta CLI): lê safetensors HF (shards) + config.json + tokenizer -> gera pack alinhado no formato dos kernels (q4/q8 conforme suportado). FP8: dequant->requant no import (sem kernel FP8 nativo nesta fatia).
4. **Validação**: carregar modelo oficial (ou subset de tensores) e comparar logits/argmax em prompt curto vs referência (CPU/MLX) quando disponível; pelo menos smoke do server `/v1/models` + geração.

## Não-objetivos
- Suporte a arquiteturas diferentes de Qwen4-35B-A3B.
- Kernel FP8 nativo.
- Push/deploy.

## Posse
`engine/crates/server/` (serve/profile), novo importador em crate/bin dedicado, docs.

## Gates
G-build. Smoke: `serve` sobe com pack MTPLX atual (regressão) e com pack importado de HF (quando disponível). Sem mudança numérica no caminho MTPLX.
