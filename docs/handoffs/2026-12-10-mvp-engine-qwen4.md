# Handoff — MVP engine Rust Qwen4 (llm-homelab)

Data: 2026-12-10  
Repo: `/Users/shibuka/Projetos/llm-homelab` (não é git; nada commitado)  
Objetivo: engine Rust/Metal para `Qwen4-35B-A3B-MTPLX-Bare-Speed` com paridade por componente/bloco contra MTPLX, API OpenAI+SSE, thinking/tool-calling e gates Fases 0-2.

## Resumo executivo

MVP **não concluído**. A base de Fase 0.1 e o plumbing de forward estão implementados e verificados; faltam as 40 camadas reais (GDN/QSA/MoE/HC por bloco), paridade por bloco, geração real na API e gates.

## O que está pronto (evidência)

### Testes
- `cd engine && cargo test --workspace` verde.
- `cd engine && cargo test -p model` → **22 passed, 0 failed, 5 ignored**.
- `cd engine && cargo test -p server` → 2 passed.
- Goldens tokenizer/encoder (rodados antes, `--ignored`): tokenizer **35/35 PASS**, encoder **11/11 PASS** (arquivos atuais em `docs/tasks/TASK-002-artifacts/goldens/` têm 55/12 casos; ver nota de inconsistência abaixo).

### Loader/manifest/config
- `engine/crates/loader/src/lib.rs`: safetensors mmap/header (`U32/BF16/I64/F32/F16/I32/U8`) + `Pack` multi-arquivo.
- `docs/tasks/TASK-002-artifacts/manifest/manifest.json`: 2452 tensores (kind counts: trunk_text=2058, vision=333, mtp=58, ngram=3). Inferência de bits por shape+scales corrigida (embed/lm_head = 8-bit g64).
- `engine/crates/model/src/config.rs`, `manifest.rs`, `graph.rs`: config/manifest/grafo por layer; teste real config+manifest PASS (`--ignored`).

### Tokenizer/encoder
- `engine/crates/tokenizer/src/core.rs`, `chat.rs`: BPE+pretok (`fancy-regex`)+specials+chat/pyjson.
- Goldens gerados via extração limpa `mtplx@3e6782b2` com `TokenizerWrapper/Qwen4Tokenizer` (`docs/tasks/TASK-002-artifacts/goldens/MANIFEST.json`).

### Forward/plumbing real (pack real)
Pack: `~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed` (33 GB).

- `engine/crates/model/src/real_forward.rs`: `forward_one_lowmem` (embed+norm fallback+lm_head, on-the-fly dequant) e `forward_plumbing_with_top_mixer` (embed→4 streams identity→mixer top real→lm_head).
- `engine/crates/model/src/dequant.rs`: `dequant_affine_u32` + `dot_row_quantized_u32`.
- `engine/crates/model/src/hc.rs`: `GroupedRMSNorm` + `gated_residual_mix_no_combine`.
- `engine/crates/model/src/attn.rs`: SDPA toy; `moe.rs`: top-k gate; `rope.rs`: RoPE mínimo; `sampler.rs` + `generate.rs`: loop de geração/sampler.

Evidências reais (`--ignored`/execuções):
- `real_pack_read_hc_norm_tensor` PASS (`hc_norm shape=[8192] ... finite`).
- `real_pack_hc_mixer_top_smoke` PASS (`down=[256,8192] up=[8192,256]`, mixed [2048] finito).
- `real_pack_embed_norm_lmhead_lowmem` PASS (token 0, 16.85s, low-mem).
- `real_pack_plumbing_top_mixer` PASS (token 9419, `best=4401 top5=[4401,125440,102745,108464,2938]`, 17.09s).
- `engine/target/debug/forward_smoke --pack ... --token 9419` → `{"vocab":248320,"best":2365,"logit":3.6612988}`.

### Referência MTPLX (capturada, limpa)
Captura feita com extração limpa `/tmp/mtplx-clean` de `mtplx@3e6782b2`, `PYTHONPATH=/tmp/mtplx-clean`, venv `/Users/shibuka/Projetos/mtplx/.venv`, GPU série, 1 processo, sem `local.mtplx.qwen4`.

Artefatos em `docs/tasks/TASK-002-artifacts/dumps/`:
- `CAPTURE_MANIFEST.json` (prompt `Hello`, ids `[9419]`, `Qwen4Tokenizer`).
- `logits_last.npy` (argmax 11, top5 `[11,4858,0,321,660]`).
- `embed_out.npy`, `layer_00_out.npy`, `layer_01_out.npy`, `layer_02_out.npy`, `layer_03_out.npy`, `layer_04_out.npy`, `layer_39_out.npy`, `final_mixed.npy`.
- `compare_smoke_hello.json` (top1_match false, esperado).
- `compare_embed_9419.json` (**embed OK**, `max_abs_diff=0.00012207`, `mean_abs_diff=1.34455e-05`).

Sanity Python (mixer top real vs `final_mixed.npy`): `max_abs_diff=0.1508`, `mean_abs_diff=0.00445` (estrutura correta; diferença de precisão/semântica a fechar).

### API
- `engine/crates/server/src/lib.rs`: stub OpenAI-shaped `/health`, `/v1/models`, `/v1/chat/completions` (SSE + non-stream), testes PASS. Não ligado à geração real.

## O que falta (MVP / Fases 0-2)

1. **Forward 40 camadas reais** (30 `linear_attention` GDN + 10 `full_attention` QSA/indexer): HC read/write por bloco, MoE router+256 experts+shared, GDN (in_proj qkv/z/a/b, conv1d, gated delta rule, norm, out_proj), QSA (q/k/v/o, norms, RoPE, indexer/top-k), PLE/mtplx specifics, KV cache, MTP.
2. **Paridade por bloco** contra dumps: `layer_00/01/02/03/04/39`, `final_mixed`, `logits_last` (KL/top-1/greedy; meta TASK-002/PLANO).
3. **Geração real na API SSE** (`/v1/chat/completions`) com tokenizer+sampler+stop.
4. **Thinking/sampling completo** (temperatura/top_p/top_k/repetition/penalties conforme contrato) e tool-calling end-to-end.
5. **Gates Fase 0/2** (golden parity, métricas, LiveBench/harness).

## Inconsistências a corrigir

- TASK-002 menciona tokenizer 35/35 e encoder 11/11; `goldens/` atuais têm 55/12 casos. Atualizar doc com contagem real.
- `CAPTURE_MANIFEST.json` não lista `layer_captures`/proveniência completa dos dumps de camada; regenerar manifest de captura com commit/env/sha/script.
- `forward_one_lowmem`/plumbing usam norm fallback/identidade de camadas (não é paridade). Manter marcado como smoke.
- Mixer top sanity teve `max_abs_diff=0.1508` vs `final_mixed.npy` (possível bf16/f32/semântica de peso). Investigar antes de declarar paridade.

## Próximos passos (ordem recomendada pelo juiz Claude)

P0:
1. Fechar harness de captura limpa `mtplx@3e6782b2` com proveniência completa (commit/env/pack sha/prompt/config/script) e dumps por bloco reproduzíveis.
2. Validar `layer_39_out -> final_mixed -> logits` (mixer top + lm_head) até paridade numérica aceitável.
3. Implementar CPU oracle por blocos com dequant on-the-fly: HC por camada, MoE, GDN fp32, PLE ngram, QSA+RoPE+indexer; encadear 40 camadas e medir KL/top-1/greedy.
4. Em paralelo: reproduzir/medir SIGSEGV `mlx-c` (GPU série) para decisão de rota.

P1: sampler completo, server real com SSE/stop ids, thinking on/off+budget, baseline tok/s.  
P2: parser tool-call e LiveBench (gate MVP).

## Arquivos-chave

- Plano/tarefas/reviews: `docs/PLANO_ENGINE.md`, `docs/MVP.md`, `docs/tasks/TASK-002-fase-0-1-loader-tokenizer-encoder.md`, `docs/reviews/2026-12-10-review-task-002-fase-0-1.md`, `docs/reviews/2026-12-10-tokenizer-rust-arch.md`.
- Engine: `engine/crates/{loader,model,tokenizer,server,backend}/`.
- Artefatos: `docs/tasks/TASK-002-artifacts/{manifest, goldens, dumps}/`, `generate_tokenizer_encoder_goldens.py`, `generate_weight_manifest.py`, `capture_reference.py`, `compare_logits.py`.
- Referência MTPLX limpa: `git -C /Users/shibuka/Projetos/mtplx archive --format=tar 3e6782b2 | tar -x -C /tmp/mtplx-clean --strip-components=0 mtplx`.

## Comandos úteis

```bash
cd engine && cargo test --workspace
cd engine && cargo test -p model
cd engine && cargo test -p model real_pack_hc_mixer_top_smoke -- --ignored --nocapture
cd engine && cargo test -p model real_pack_plumbing_top_mixer -- --ignored --nocapture
PYTHONPATH=/tmp/mtplx-clean /Users/shibuka/Projetos/mtplx/.venv/bin/python /tmp/capture_layers2.py
```

## Restrições operacionais

- Não tocar `/Users/shibuka/Projetos/mtplx` (read-only de referência). Usar extração limpa de `3e6782b2`.
- GPU em série, 1 processo por vez. Não religar `local.mtplx.qwen4` sem necessidade.
- Judge Orca/Claude sempre em sessão nova; workers de execução preferencialmente PI/NVIDIA.
