---
id: TASK-002
title: "TASK-002: Fase 0.1 — Setup Rust + Loader + Tokenizer/Encoder + Harness de Paridade"
type: task
status: ready
layer: "6. Tasks & Execution Tracking"
updated: 2026-12-10
parent: TASK-001
depends_on:
  - TASK-000
  - "Spike Fase -1 (ADR-002)"
---

# TASK-002: Fase 0.1 — Setup Rust + Loader + Tokenizer/Encoder + Harness de Paridade

## Objetivo

Abrir a Fase 0 do engine (Rust, ADR-002) com o recorte mínimo que destrava paridade real no alvo Qwen4: projeto Rust, loader de pesos do pack MTPLX, tokenizer/encoder com golden tests, e harness de captura/comparação pronto para gerar dumps de referência.

Esta task **não** declara forward/paridade de modelo pronta; ela entrega a base para que os blocos da Fase 0 sejam validados por paridade (PLANO: "Paridade é o método da Fase 0").

## Alvo (fonte de verdade)

- Modelo/pack: `~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed` (pack MTPLX; `resolved_sha fb6fbb53…`; q4/g64 com q8 misto, MTP/n-gram q4/g32 conforme config/header).
- Referência de comportamento: `/Users/shibuka/Projetos/mtplx` @ `3e6782b2`. **Dumps/goldens devem sair de extração limpa de `3e6782b2`** (`git archive`), não do working tree sujo (4 arquivos modificados localmente; um patch troca cache GDN/PLE). Registrar `git diff --stat`/hash se árvore suja for usada.
- Inventário de trabalho Fase 0: 91 ops + 4 integrações = 95 unidades (Fase 4 separada: 24 kernels fundidos). Fonte: `docs/tasks/TASK-000-artifacts/op_inventory_qwen4_exp.json` / `phase0_reestimate_by_route.md`.
- Referência de paridade numérica: **MTPLX no mesmo pack quantizado** (não HF bf16; HF bf16 só sanidade qualitativa — `mtplx_runtime.json` mede top-1 94,53% / KL 0,045 vs bf16).

## Condições faltantes (pré/início da Fase 0) — Qwen alvo

### C1 — Rota padrão ainda sem medição mlx-c (bloqueio de 0.2/rota, não de scaffold 0.1)
- Spike Metal direto: válido (Zig/Obj-C/Rust v2, sha `257d4656…`, 314.5–319.8 GB/s, 88.8–90.3% roofline). Decisão Rust ok pela regra do ADR-002.
- `rust_mlx_c_gemv_4bit.json` registra SIGSEGV (`mlx_matmul`/`mlx_quantized_matmul`, exit 139), sem `kernel_sha256`/benchmark. `validate_results.py` marca FAIL esperado.
- PLANO recomenda mlx-c como rota padrão e fallback "overhead mlx-c > 2× Metal direto". **Sem medição mlx-c, o critério de fallback não tem dado.**
- Ação: reproduzir/medir mlx-c em tarefa paralela (GPU em série). Scaffold/loader/tokenizer em Rust podem começar em paralelo. **Gate de entrada da 0.2 = rota decidida.**

### C2 — Paridade golden real bloqueada (bloqueio de "pronto" por bloco)
- Harness existe (compare_logits/compare_greedy, golden smoke), mas smoke tests usam pesos aleatórios + `MockTokenizer` e **não** provam paridade numérica.
- Faltam dumps de referência com pack weights real: tokenizer/encoder real, logits/hidden states selecionados, greedy decode, estados GDN/QSA/PLE (MTP fora da 0.1; formato deve prevê-lo).
- Bloqueadores herdados (TASK-000/VALIDATION_REPORT): #5 e #6 paridade golden real bloqueada; #7 parcial.
- Ação: primeira entrega de paridade da Fase 0 = capturar dumps de referência (teacher-forced) do MTPLX no pack alvo, antes de declarar qualquer bloco pronto.

### C3 — Dependências de ambiente/artefatos
- Pack local presente (verificado): `~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed` (33 GB; trunk 5 shards + `model-vision.safetensors` + `mtp.safetensors` + `ngram-table.safetensors`).
- MTPLX local `/Users/shibuka/Projetos/mtplx` @ `3e6782b2` como referência; venv com `tiktoken 0.14.0`, `transformers 5.26.0`, `xgrammar` ok (verificado). `AutoTokenizer(trust_remote_code=True, local_files_only=True)` no pack retorna `Qwen4Tokenizer` (verificado).
- `local.mtplx.qwen4` (launchd, porta 8010) está parado por decisão operacional; não religar sem necessidade. Benchmarks/capturas GPU em série, um processo de modelo por vez.
- M3 Max 48 GB: pack 33 GB não cabe junto com outro processo de modelo. Captura de referência **offline** (MTPLX roda, grava dump, sai; depois Rust compara). Sem Ollama/llama-server durante captura.

### C4 — Critérios de paridade (gate por bloco, não "no final")
- Métrica de erro relativo: usar a função/métrica de `docs/tasks/TASK-000-artifacts/compare_logits_activations.py` (nomear explicitamente no harness).
- Erro relativo por camada < 1e-2 (bf16). Estados fp32 (GDN SSM `mamba_ssm_dtype=float32`) têm tolerância separada a definir (≤1e-4 relativo) — não usar tolerância bf16 para fp32.
- KL(p_mtplx || p_rust) < 1e-3 nos pontos comparados.
- Top-1 agreement >= 99.5%.
- Greedy decode idêntico até quase-empate (margem top1-top2 >= ε, ε em ULP bf16 como em `compare_greedy_decode.py`, com log).
- Tokenizer/encoder: golden tests byte-a-byte contra referência gerada pelo MTPLX.

## Condições específicas do Qwen alvo (review TASK-002)

- **Tokenizer:** referência = `Qwen4Tokenizer` (tiktoken + `encoding_qwen4.py`) carregado via `mtplx.runtime.load_tokenizer` em extração limpa de `3e6782b2`. O script de golden deve **afirmar** `type(tok._tokenizer).__name__ == "Qwen4Tokenizer"` e falhar em fallback para `tokenizer.json`/jinja. Registrar versões (`tiktoken`, `xgrammar`, `transformers`) e sha256 de `tiktoken.model`.
- **Encoder:** cobrir matriz `reasoning_effort ∈ {xhigh,high,low,off}` × {com/sem tools} × {com/sem histórico de thinking} × `add_generation_prompt`, multi-turn com tool result. `parse_assistant_response_ids` (parser de saída) fica fora da 0.1 (Fase 2).
- **Layout pack:** 5 shards texto (2.058 tensores no index) + `model-vision.safetensors` (333 tensores, ignorar) + `mtp.safetensors` (58 tensores, fora do index, só manifestar na 0.1) + `ngram-table.safetensors` (fora do index, sidecar). Suportar dtypes `U32/BF16/I64` (I64 em 3 tensores PLE).
- **Quantização:** 285 entradas em `config.quantization` (default 4-bit g64, 282 overrides 8-bit g64). MTP/ngram 4-bit g32. Manifest resolve bits/group_size por tensor e valida shape.
- **PLE:** `ple_layer_ids=[2]` no config é 1-indexed; camada interna 1 (`layers.1.ple.*`). Off-by-one deve constar no manifest.
- **HC:** sem `input_layernorm`/`post_attention_layernorm`/`model.norm`; norm via `hyper_connection*` + `hc_norm`/`hyper_connection_mixer`.
- **Sanitize/load transforms:** `sanitize` funde gate_up/GDN in_proj/QSA qkv e desloca +1 em pre_fc norms MTP. Manifest deve ter coluna `load_transform` derivada do código, não suposição.
- **GDN:** estado fp32; caminho fused GDN step não dispara no alvo (8192/32). Dumps na 0.1: 1 camada GDN + camada PLE (1) + 1 QSA (camada 3), prompt curto; pelo menos 1 prompt > 2048 tokens para cobrir QSA/indexer quando houver dump de logits.
- **Env congelado:** registrar env `MTPLX_*` completo nos dumps; usar extração limpa 3e6782b2.

## Escopo Fase 0.1 (recorte revisado)

1. [x] Setup projeto Rust (`engine/` com crates `loader`, `tokenizer`, `harness-io` ou layout equivalente) + `cargo test`/`clippy`.
2. [x] Loader Safetensors (mmap, header, U32/BF16/I64, multi-arquivo + extra tensors; excluir vision; ler header de mtp/ngram). Testes unitários + smoke pack real + **validação 100% manifest-vs-pack automatizada** (`validate_manifest_vs_pack_real` em `engine/crates/loader/src/lib.rs`, `#[ignore]` quando pack/manifest ausente). Evidência: `cargo test -p loader validate_manifest_vs_pack_real -- --ignored --nocapture` → PASS.
3. [x] Manifest de pesos derivado do pack (gerado em `docs/tasks/TASK-002-artifacts/manifest/manifest.json`; contagens: trunk_text=2058, vision=333, mtp=58, ngram=3, total=2452). Inclui `load_transform`, classificação bloco/camada, PLE 1-indexed->0 explícito, sha256 por arquivo. Validado contra pack real.
4. [x] Gerador de goldens (Python, via `load_tokenizer` MTPLX limpo): tokenizer + encoder, com assert de classe, env/versões registrados. (goldens gerados em `docs/tasks/TASK-002-artifacts/goldens/`, TokenizerWrapper/Qwen4Tokenizer confirmado). **Corpus ampliado com edge cases** (whitespace, unicode combining, CJK longo, emojis ZWJ/flags, literal `<|...|>`, JSON/tool-call como texto). **55 casos tokenizer, 12 casos encoder**.
5. [x] Tokenizer Rust (tiktoken BPE + 276 especiais + `pat_str`) + golden tests byte-a-byte. (core BPE+pretok+specials implementado com `fancy-regex`; **55/55 goldens passando** em `cargo test -p tokenizer --test golden_tokenizer -- --ignored --nocapture`).
6. [x] Encoder Rust (`Qwen4ChatEncoder`, sem parser) + golden tests byte-a-byte na matriz definida. (segmentos+render de system/user/assistant/tool/tools/generation prompt implementados; pyjson compat; **12/12 encoder goldens passando** em `cargo test -p tokenizer --test golden_encoder -- --ignored --nocapture`). Matriz: `reasoning_effort ∈ {xhigh,high,low,off}` × tools {True,False} × `enable_thinking ∈ {True,False}` × multi-turn com `reasoning_content`/`preserve_thinking` × special tokens in user content. Tool-result reorder e parser fora (Fase 2).
7. [~] Harness de dump/comparação: formato (safetensors + JSON sidecar com dtype/tolerância por tensor) + `capture_reference.py` (MTPLX limpo, env congelado) + adaptador para `compare_*`. (esqueleto `docs/tasks/TASK-002-artifacts/capture_reference.py` criado; não executado contra modelo)
8. [x] Smoke de carga sem compute: carregar pack real, validar 100% do manifest (shape/dtype/quant), tokenizar/encodar prompt real e conferir ids com golden. Sem forward scaffold (depende da rota 0.2). **Validação 100% manifest-vs-pack automatizada no Rust** (`validate_manifest_vs_pack_real`). Evidência: `cargo test -p loader validate_manifest_vs_pack_real -- --ignored --nocapture` → PASS; tokenizer 55/55, encoder 12/12 no pack real.

## Fora de escopo (Fase 0.1)

- Forward completo/correto de blocos (0.2+ por bloco).
- Item 7 antigo "1 forward scaffold" (movido para 0.2 após gate de rota).
- Kernels fundidos da Fase 4 (24 `mtplx.kernels`).
- MTP/spec decode (Fase 5) e dumps de estado MTP (só manifestar mtp na 0.1).
- Parser de saída `parse_assistant_response_ids`, detector, processor de visão.
- API HTTP/SSE completa.
- Fix do mlx-c SIGSEGV (task paralela de spike).

## Critérios de aceite

- [x] `cargo test` passa no scaffold (workspace).
- [x] Loader lê pack alvo e cobre 100% dos tensores texto (2.058) + MTP (58) + ngram (3); vision (333) explicitamente ignorada; I64 suportado. Evidência: `validate_manifest_vs_pack_real` PASS.
- [x] Tokenizer golden tests byte-a-byte passam (corpus multilíngue/bordas expandido: 55 casos) e golden gerado por `Qwen4Tokenizer` confirmado. Evidência: `cargo test -p tokenizer --test golden_tokenizer -- --ignored --nocapture` → 55/55 PASS.
- [x] Encoder golden tests byte-a-byte passam na matriz `reasoning_effort × tools × thinking × multi-turn` (12 casos). Evidência: `cargo test -p tokenizer --test golden_encoder -- --ignored --nocapture` → 12/12 PASS.
- [ ] Harness produz dump de referência reprodutível (commit MTPLX limpo + diff/env + pack path/sha + prompt + config + versões registrados).
- [x] Documento de limites: o que é smoke vs paridade real está explícito (`docs/tasks/TASK-002-artifacts/SMOKE_VS_PARIDADE.md`).

## Artefatos esperados

- Código Rust do scaffold/loader/tokenizer/encoder.
- `docs/tasks/TASK-002-artifacts/` (goldens, manifest de pesos, dumps de referência, notas).
- Atualização de status neste TASK com evidência.

## Riscos

- Fallback silencioso para tokenizer.json/jinja (mitigar: assert de classe + fail on warning).
- Dumps contaminados por working tree sujo do MTPLX (mitigar: git archive 3e6782b2 limpo).
- OOM por pack 33 GB em 48 GB (mitigar: captura offline, 1 processo por vez).
- Layout real do pack diverge de suposições (mitigar: manifest derivado do pack).
- mlx-c continua desconhecido; não bloquear 0.1 por isso.

## Revisão pré-início

- [x] Análise Claude (sessão nova) concluída: `docs/reviews/2026-12-10-review-task-002-fase-0-1.md` (GO condicional, recorte reduzido aplicado nesta revisão).
- [x] Conflito TASK-001/TASK-002 tratado (TASK-001 ajustada para épico; subtarefas 1-4 delegadas).
- [x] Checklist de ambiente base verificado: pack presente, mtplx `3e6782b2`, rust/cargo 1.100, venv com tiktoken/transformers/xgrammar, `Qwen4Tokenizer` carregado por trust_remote_code local.
- [ ] Abrir task paralela para SIGSEGV mlx-c (dono/dispatch) — não bloqueia 0.1.
- [ ] Corrigir PLANO:252-264/64/77 (números Fase -1/rota) — não bloqueia 0.1.
