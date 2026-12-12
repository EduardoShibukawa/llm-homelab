# capture_mtp.py — captura da cabeça MTP do MTPLX (fatia V13a)

Referência do oráculo CPU `engine/crates/model/src/mtp.rs` (fatia V13a do plano
V1, `docs/reviews/2026-12-12-plano-v1-fatias.md` §3).

## O que captura

Duas passes, ambas no **caminho eager** (nenhum kernel compilado/fundido):

| Passe | Conteúdo |
|---|---|
| `P3` (teacher-forced, 156 posições) | stream widened pré-mixer do tronco por posição, `next_token_ids`, os intermediários de `_prepare_inputs_eager` (`pre_fc_norm_hidden`, `pre_fc_norm_embedding`, `fc_embedding`, `fc_hidden`), a entrada preparada da camada, a saída pré-mixer da camada MTP (`fuse_and_run`), o mixer da cabeça, os logits de draft depth 1 e depth 2 (recursão com `return_hidden`), e a cache QSA da cabeça (keys/values de cada depth) |
| `P3_GREEDY` (32 passos, depth 2) | o laço de draft de deploy (`generation.generate_mtpa`): cache MTPLX persistente criada uma vez, profundidade 2, `return_hidden`; os mesmos intermediários por chamada, além do offset da cache, das linhas de KV escritas e dos tokens do tronco |

Contrato reproduzido: `lm_head` do tronco compartilhado (untied), posições a
partir do offset da cache QSA própria (`mtp_position_mode="cache"`), grupos de
quantização medidos do próprio pack (QSA e experts roteados em g32; roteador e
shared expert em g64).

## Gate

```bash
cd /Users/shibuka/Projetos/llm-homelab
lockf -k /tmp/llmh-pack.lock /Users/shibuka/Projetos/mtplx/.venv/bin/python -I \
  docs/tasks/TASK-003-artifacts/capture_mtp/capture_mtp.py \
  --out "$HOME/.cache/llm-homelab/dumps/v2/MTP"
python3 -I docs/tasks/TASK-003-artifacts/capture_mtp/capture_mtp.py \
  --self-check "$HOME/.cache/llm-homelab/dumps/v2/MTP"
```

A captura leva ~12 s e grava 41 arquivos (~390 MB, dominados pelos logits
`[156, 248320]` do depth 1 e do depth 2) mais `CAPTURE_MANIFEST.json`.

## Kill switches e prova da rota eager

As variáveis abaixo são fixadas **antes** de importar o `mtplx` (o `load`
instala os grafos compilados quando os flags defaultam em ON) e ficam
registradas no manifesto:

`MTPLX_FUSED_HC`, `MTPLX_FUSED_HC_V3`, `MTPLX_FUSED_MOE_DECODE`,
`MTPLX_FUSED_MOE_VERIFY`, `MTPLX_FUSED_QSA_QKV`, `MTPLX_QWEN4_HC_PREFILL_READ`,
`MTPLX_QWEN4_COMPILED_MTP_PREPARE`, `MTPLX_QWEN4_COMPILED_MTP_DRAFT`,
`MTPLX_QWEN4_MTP_HISTORY_CACHE_ONLY`, `MTPLX_QWEN4EXP_COMPILE`,
`MTPLX_COMPILED_GDN`, `MTPLX_QSA_DENSE_BAND_SDPA`, `MTPLX_QWEN4_VERIFY_GLUE`,
`MTPLX_QWEN4_RELAXED_DRAFT_TIES`, `MTPLX_FRSPEC_LEGACY`.

Além do ambiente, `assert_eager_route` falha ruidosamente se

- `_mtp_prepare_inputs_impl` não for o `_prepare_inputs_eager` da classe;
- `_mtp_draft_tail_impl` estiver instalado (tail compilada do draft);
- `layers[0].self_attn.qkv_fused` estiver instalado;
- a camada MTP não for uma camada full-attention sem PLE.

A instrumentação é feita por proxies de gravação ao redor dos módulos que o
caminho eager chama (`pre_fc_norm_hidden`, `pre_fc_norm_embedding`,
`fc_embedding`, `fc_hidden`, `layers[0]`, `hyper_connection_mixer`); a
aritmética executada é sempre a da referência.

## Fail-closed

O script aborta se: a extração limpa divergir dos blobs de `3e6782b2`; houver
`llama-server`/`mtplx serve` ativo ou Ollama carregado; o tokenizer não for
`Qwen4Tokenizer`; a codificação do P3 divergir do dump v2 (mesmos `ids`);
qualquer passo greedy divergir de `P3/greedy_tokens.npy`; os grupos medidos não
forem 32/64; ou o venv/pack não baterem com os sha do manifesto.

O `--self-check` (só numpy, sem MLX) reverifica sha256/formato de todos os
arquivos, a proveniência (`MTPLX_*`, kill switches, sha do script), os shapes, o
`argmax`/margem de cada matriz de logits contra os tensores capturados, o
broadcast add da preparação (com arredondamento BF16), os offsets da cache
(0..63) e o encadeamento `next_token_ids` → `trunk argmax` / `draft1 argmax`.

## Consumidor

`engine/crates/model/tests/parity_v13a_mtp.rs` (gate da V13a) compara o
oráculo CPU com estes artefatos e escreve
`docs/tasks/TASK-003-artifacts/compare_V13a.json` e `bench_V13a.json`.