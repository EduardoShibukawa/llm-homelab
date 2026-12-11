# Review pré-início — TASK-002 (Fase 0.1: Loader + Tokenizer/Encoder + Harness)

**Data:** 2026-12-10
**Revisor:** Claude (sessão nova, só leitura; este é o único arquivo escrito)
**Objeto:** `docs/tasks/TASK-002-fase-0-1-loader-tokenizer-encoder.md` (status `draft`)
**Cruzado com:** `PLANO_ENGINE.md`, `TASK-001-baseline.md`, `ADRs/002-language-choice.md`, `TASK-000-artifacts/VALIDATION_REPORT.md`, `TASK-000-artifacts/phase0_reestimate_by_route.md`, `reviews/2026-12-10-validacao-final-spike-task000-r9.md`
**Evidência primária inspecionada (só leitura):**
- Pack `~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed`: `config.json`, `mtplx_runtime.json`, `.mtplx-source.json`, `generation_config.json`, `tokenizer_config.json`, os cabeçalhos safetensors de todos os shards e `model.safetensors.index.json`.
- MTPLX `/Users/shibuka/Projetos/mtplx` @ `3e6782b2`, lido por `git show`/`git grep`. O working tree tem 4 arquivos modificados.

---

## Veredito curto

**GO condicional, com recorte reduzido.** A 0.1 pode começar pelo scaffold, pelo loader/manifest e pelo tokenizer. Antes de escrever o encoder e o harness de dump, porém, a TASK-002 precisa de quatro correções:

1. **Fixar qual referência gera os goldens.** O MTPLX tem dois caminhos de tokenizer/template e pode trocar de um para o outro em silêncio (ver §2.1).
2. **Tirar da 0.1 o item 7, "1 forward scaffold".** Ele depende da rota (mlx-c × Metal direto), que ainda está indefinida (C1).
3. **Congelar o estado de referência.** Os dumps devem sair de `3e6782b2` limpo, sem os patches do working tree. Um desses patches muda a classe do cache GDN/PLE (§2.6).
4. **Desfazer a sobreposição com a TASK-001.** A TASK-001 está `active` e tem as mesmas sub-tarefas 1–4, com pré-requisitos que hoje bloqueiam a 0.1 (§1).

---

## 1. Conflitos e sobreposição (TASK-002 × TASK-001 × PLANO/ADR)

| # | Conflito | Onde | Ajuste recomendado |
|---|---|---|---|
| K1 | **Sub-tarefas duplicadas.** TASK-001 1–4 (setup, Safetensors+sidecar, tokenizer, encoder) = TASK-002 itens 1, 2, 4 e 5. Os critérios de aceite de tokenizer/encoder também se repetem. | TASK-001:24-27, :45-46 × TASK-002:55-59, :75-76 | Converter a TASK-001 em *épico* da Fase 0. Marcar 1–4 como "delegado → TASK-002" e o critério da l.49 (I/O do sidecar) como "parcial → TASK-002 item 2". Adicionar `parent: TASK-001` no front-matter da TASK-002. |
| K2 | **Pré-requisitos da TASK-001 bloqueiam a 0.1.** A TASK-001 exige "Rota decidida (mlx-c ou do zero)", e isso é falso hoje (mlx-c em SIGSEGV). Também ainda diz "Zig ou Rust". | TASK-001:17-18, :24 | Atualizar para "Linguagem: Rust (ADR-002)". Mover "Rota decidida" para pré-requisito **da sub-tarefa 5 (forward)**, não do épico. Assim a TASK-002 C1 ("scaffold pode começar em paralelo", l.33) deixa de contradizer a TASK-001. |
| K3 | **Status inconsistente.** A TASK-001 está `active` sem nenhum item feito; a TASK-002 está `draft` e é quem de fato abre a fase. | TASK-001:5 × TASK-002:5 | TASK-001 → `active (épico)`; TASK-002 → `ready` depois deste GO. |
| K4 | **A referência de paridade "HF transformers" é incompatível com o gate.** A TASK-001 lista HF `qwen4_moe` "para paridade sem MLX". O pack é q4/q8 e o próprio `mtplx_runtime.json` mede **top-1 94,53%** e **KL médio 0,045** contra o bf16. Isso nunca passaria em top-1 ≥ 99,5% / KL < 1e-3. | TASK-001:62; pack `mtplx_runtime.json` `kl_vs_bf16` | Declarar na TASK-002 (C4) que a **única** referência de paridade é o MTPLX sobre o mesmo pack quantizado, como no PLANO:584. O HF bf16 serve só para sanidade qualitativa. |
| K5 | **O PLANO ainda carrega números da Fase -1 que o ADR invalidou.** O PLANO cita "Rust 12,6 GB/s, 59,8 ms" e o "braço mlx-c medido" (via MLX Python), com *ratio 0,5× (< 2×) → mlx-c viável*. O ADR diz Rust v2 = 314,5 GB/s e "mlx-c: nenhum benchmark válido". O critério de fallback da rota (PLANO:354) parece satisfeito por um dado que não existe. | PLANO:252-264 × ADR-002:94-95, :112-114 | Reescrever PLANO:252-264 com a tabela do ADR e marcar "mlx-c: não medido (SIGSEGV)". A TASK-002 C1 já diz o certo (l.32); o PLANO não. |
| K6 | **"Rota mlx-c selecionada como padrão" × "hipótese a validar".** | PLANO:64, :77 × ADR-002:52, :129 | Alinhar o PLANO ao ADR ("hipótese padrão, a validar"). Corrigir também o path dos headers: PLANO:78 cita `/private/tmp/mlx-c`, o ADR cita `third_party/mlx-c`. |
| K7 | **A "1.165 linhas" do encoder está mal rotulada.** No pack, `encoding_qwen4.py` tem **814** linhas e `tokenization_qwen4.py` tem **351**; 814 + 351 = 1.165. Além disso, o `encoding_qwen4.py` contém o *parser* de saída (`parse_assistant_response_ids`, l.743-814), que é escopo de tool-calling (Fase 2). | PLANO:51, :82, :281; TASK-001:27 | Na TASK-002, dividir o item 5 em "encoder (`Qwen4ChatEncoder`, l.120-731)" e deixar o parser explicitamente fora da 0.1. |
| K8 | **Item 7 (forward scaffold) exige backend de compute.** Isso conflita com "não bloquear 0.1 por mlx-c" (l.91) e com C1. | TASK-002:61 × :33, :91 | Cortar da 0.1 (ver §4). |
| K9 | **C2 lista estados MTP como dump da 0.1, mas MTP está fora de escopo.** | TASK-002:37 × :67 | Remover MTP de C2. Na 0.1 basta *manifestar* os pesos do `mtp.safetensors` (só leitura de header), sem dump. |
| K10 | **Os critérios C4 estão sub-especificados.** "Erro relativo por camada" não diz se é ‖a−b‖/‖b‖ ou max elementwise; o ε do quase-empate é indefinido; a tolerância "bf16" é aplicada a estados que são **fp32** (`mamba_ssm_dtype=float32`, estado recorrente GDN). | TASK-002:47-50; PLANO:37-38 | Referenciar a métrica exata de `compare_logits_activations.py`. Fixar ε em ULP bf16, como em `compare_greedy_decode.py`. Separar a tolerância por dtype: bf16 1e-2, fp32 a definir (≤1e-4 relativo). |
| K11 | **A reestimativa do item 20 conta "Tokenizer/Encoder" como 1 integração.** O loader + sidecar também. A TASK-002 entrega ~2,5 das 4 integrações, e isso não está rastreado. | phase0_reestimate:16-18 × TASK-002:25 | Registrar na TASK-002 quais unidades das 95 ela fecha. Proposta: loader (1), tokenizer/encoder (1) e a parte "harness" da integração paridade. 0 das 91 ops. |

---

## 2. Condições do Qwen alvo que a TASK-002 não capturou

### 2.1 Tokenizer/encoder: qual é a referência de fato? (crítico)
- **O pack tem dois caminhos.** (a) `tiktoken.model` + `tokenization_qwen4.py` + `encoding_qwen4.py` (`Qwen4ChatEncoder`), via `trust_remote_code`. (b) `tokenizer-compat/{tokenizer.json, chat_template.jinja}`. O `README-tokenizer.md` do pack diz que o jinja é "for backward compatibility only".
- **O MTPLX @3e6782b2 tenta (a) e cai para (b) só com um warning.** Em `runtime.py:1625-1650`, `tokenizer_class = Qwen4Tokenizer` + `auto_map` fazem o MTPLX chamar `AutoTokenizer(trust_remote_code=True)`. Qualquer exceção (por exemplo, `tiktoken` ou `xgrammar` ausente no venv, já que `tokenization_qwen4.py:11,121` importa os dois) cai em `except → logger.warning` e segue para `tokenizer.json` + jinja (`runtime.py:1668-1695`). **Golden gerado num ambiente que caiu no fallback compara o Rust contra o encoder errado.**
- **Condição:** o script de golden precisa (1) carregar o tokenizer **pelo mesmo `load_tokenizer` do MTPLX**, porque ele aplica `_repair_included_chat_template` e `restore_qwen3_pretokenizer`, e (2) **afirmar** `type(tok._tokenizer).__name__ == "Qwen4Tokenizer"` e falhar se não for. O venv do MTPLX tem `tiktoken 0.14.0` e `mlx 0.32.2`; registrar essas versões e a de `xgrammar` no manifest do golden.
- **Teste cruzado barato:** encode via (a) × encode via `tokenizer-compat/tokenizer.json` no mesmo corpus. A divergência entre eles é informação útil (detecta deriva de regex/pretokenizer), não gate.
- **Vocab:** 248.044 base + 276 especiais/reservados = 248.320 = `vocab_size` (`tokenization_qwen4.py:29-30`). Os ids reservados viram `<|reserved_token_N|>`. O Rust precisa reproduzir exatamente esse preenchimento e o `pat_str` (l.32). O sha256 de `tiktoken.model` já está em `.mtplx-source.json` (`0962a705…7315`); verificar no carregamento.
- **Matriz do encoder:** `apply_chat_template` aceita `reasoning_effort ∈ {xhigh, high, low, off}`, `enable_thinking`, `preserve_thinking=True` (default) e `tools`, e **levanta erro em kwargs desconhecidos** (l.302-320). O golden precisa cobrir o produto `reasoning_effort × {com/sem tools} × {com/sem histórico de thinking} × add_generation_prompt`, além de multi-turn com tool result.
- **EOS divergente:** `generation_config.json` tem `eos_token_id = [248046, 248044]`, mas `text_config.eos_token_id = 248044` e não há eos no topo do `config.json`. O MTPLX lê `config.eos_token_id` e depois `text_config` (`runtime.py:1634-1636`). Registrar no manifest qual conjunto de stop ids a referência usa (relevante para o greedy decode).

### 2.2 Layout do pack (loader/manifest)
- **5 arquivos de pesos de natureza diferente:** trunk em 5 shards (2.058 tensores de texto no index), `model-vision.safetensors` (333 tensores bf16 que **devem ser ignorados**; o próprio `sanitize` descarta `vision_tower.`, `qwen4_exp.py:7446`), `mtp.safetensors` (58 tensores, **fora do index**), `ngram-table.safetensors` (12,8 GB, **fora do index**, declarado em `config.mlx_lm_extra_tensors`). O loader não pode partir só do `model.safetensors.index.json`.
- **dtypes no pack:** `U32` (pesos quantizados empacotados), `BF16` (scales/biases/norms), **`I64`** (3 tensores: `layers.1.ple.ple_embedding.{layer_multipliers[3], ngram_heads_offsets[16], ngram_heads_vocab_sizes[16]}`). O loader precisa suportar I64. Não há F32/F16.
- **Quantização mista por tensor:** `config.quantization` tem 285 chaves (default 4-bit g64 + 282 overrides 8-bit g64, por exemplo `lm_head`, `embed_tokens`, `linear_attn.out_proj`, `mlp.gate`). **MTP é 4-bit g32** e o **n-gram é 4-bit g32** (`mtplx_recipe` e `__metadata__` do ngram). O manifest precisa resolver bits/gs **por tensor** e validar contra o shape (`U32[N, K·bits/32]`, scales `[N, K/gs]`).
- **Metadata dos cabeçalhos:** todos têm `{"format":"mlx"}`. O ngram traz `rows=160003584, dim=128, ngram_bits=4, ngram_group_size=32`. Atenção: o comentário em `qwen4_exp.py:20-25` fala em "320M rows × 160", o que **não bate com este pack**. A fonte de verdade é o header do pack, não o comentário.
- **Integridade:** `.mtplx-source.json` tem o sha256 de cada shard, do `mtp` e do `ngram`. O manifest deve registrar esses valores; o hash completo dos 33 GB é opcional (é caro), mas tamanho + sha do header é obrigatório.
- **Sem `input_layernorm`/`post_attention_layernorm`/`model.norm`.** A normalização vive no HC (`attn_hyper_connection`/`mlp_hyper_connection.hc_norm`, e no topo `language_model.model.hyper_connection_mixer`). O manifest não pode assumir o layout Qwen3 clássico.

### 2.3 Transformações de load que o MTPLX faz (e que o pack não "contém")
O pack é "convertido" (não-raw), mas o `sanitize` (`qwen4_exp.py:7436-7520`) ainda aplica:
- **Fusões em load:** `_fuse_gate_up_sanitize`, `_fuse_gdn_in_proj_sanitize` (o pack tem `in_proj_qkv/z/a/b` separados) e `_fuse_qsa_qkv_sanitize`. Hidden states intermediários "pós-projeção" no dump vêm da forma **fundida**. O harness precisa mapear o que sai do dump para o que o Rust calcula, ou dumpar só nas fronteiras de bloco.
- **Norm shift +1 nas pre_fc norms do MTP** (`qwen4_exp.py:7319-7330`), que ficam zero-centered no pack. Não se aplica à 0.1 (MTP fora), mas o manifest deve anotar a regra.
- **Convenção de RMSNorm:** o trunk já vem com +1 aplicado; a gated norm GDN é one-centered e **não** é deslocada (cabeçalho do `qwen4_exp.py`). Anotar isso no manifest por tensor (`transform: none|+1|fuse:…`).
- **Condição:** o manifest da 0.1 deve ter uma coluna `load_transform` derivada do código do `sanitize`, não de suposição.

### 2.4 Geometria (do `config.json` real)
- 40 camadas: `full_attention_interval=4` → QSA nos índices 3, 7, …, 39 (10 camadas) e GDN nas outras 30.
- `hidden=2048`, `hc_count=4` → estado residual HC de 8192 (4×2048), `hc_lowrank=256`.
- GDN: 16 heads de K e 32 de V, dim 128, `linear_conv_kernel_dim=4`, **estado SSM em fp32** (`mamba_ssm_dtype=float32`).
- QSA: 16 heads Q, 2 KV, `head_dim=256`; indexer com 4 heads, dim 128, 1 KV head, `compress_ratio=4`, `indexer_budget=2048`.
- MoE: 256 experts, top-8, inter 512, shared 512.
- **PLE:** `ple_layer_ids=[2]` no config é **1-indexed**; internamente vira a camada 1 (`qwen4_exp.py:125,171-173`), e os pesos estão em `layers.1.ple.*`. Off-by-one clássico, e precisa estar no manifest.
- **RoPE:** `partial_rotary_factor=0.25` → 64 dims rotacionadas de 256; `rope_theta=1e7`; mrope interleaved `[11,11,10]` é **numericamente igual ao RoPE parcial padrão para texto puro** (`qwen4_exp.py:26-29`); tabela cos/sin em **fp32**. `rope_type=default`, `max_position_embeddings=1.048.576`; há caminho YaRN estático (`qwen4_exp.py:239`). A 0.1 só precisa registrar esses parâmetros no manifest; a implementação vem na 0.2+.

### 2.5 Estados e caminhos que os dumps precisam exercitar (para o harness da 0.1 desenhar o formato)
- **QSA só fica esparso acima de 2048 tokens** (`indexer_budget`). Um prompt curto exercita só o caminho denso; o conjunto de prompts do harness precisa de **pelo menos 1 prompt > 2048 tokens** para cobrir o indexer. Há também o limiar `QSA_PREFILL_DIRECT_MIN_CONTEXT=32768` (`qwen4_exp.py:2406`), que muda o caminho de prefill.
- **Cache QSA = 4 tensores** (keys, values, raw_keys, pooled; setter em `qwen4_exp.py:3357`). Cache GDN = 2 slots; camada PLE = 4 slots (conv, recorrente, PLE conv, histórico n-gram).
- **Fused GDN step não dispara no alvo** (só com `conv_dim==10240 && num_v_heads==48`; no alvo é 8192/32). A referência precisa usar o caminho não fundido.
- **53 flags + 3 thresholds de ambiente** (inventário) alteram o caminho executado. Sem congelar o env, o dump não é reprodutível.

### 2.6 Estado do MTPLX de referência (crítico)
- O working tree diverge de `3e6782b2` justamente em `qwen4_exp.py:6975-6984`: troca `ArraysCache` por `OwnedRecurrentStateCache` nas camadas GDN/PLE. Também muda `request_policy.py:858` (o thinking off passa a ser forçado por `thinking_enabled`). **Dumps de estado GDN/PLE e goldens do encoder via servidor podem mudar conforme o estado da árvore.**
- **Condição:** capturar a partir de uma extração limpa (`git archive 3e6782b2`, o mesmo procedimento do r9/C6) e registrar `git diff --stat` + o hash do diff se a árvore suja for usada.

### 2.7 Ambiente
- M3 Max com **48 GB** (`hw.memsize=51539607552`). O pack tem **33 GB** no disco (20,4 GB de trunk + 0,9 de vision + 0,57 de MTP + 12,8 de n-gram via memmap). **Não cabem o MTPLX de referência e o engine Rust carregados ao mesmo tempo.** O harness precisa ser *offline*: o MTPLX roda, grava o dump em disco e sai; depois o Rust carrega e compara. Isso respeita o slot único de GPU.
- Página de 16 KB. Se a rota for Metal direto, `newBufferWithBytesNoCopy` exige alinhamento de página, mas os offsets de dados do safetensors não são alinhados. O loader da 0.1 deve expor *views* mmap no host e **não** decidir a criação de buffers GPU (é decisão da rota).
- Rust 1.100 / cargo 1.100 instalados. `local.mtplx.qwen4` (porta 8010) parado: os dumps devem usar o modelo em processo (Python), não o servidor HTTP.
- O memory `bench-pitfalls-m3max` vale: tomada ligada e nenhum outro processo de LLM (Ollama/llama-server/orch.py) antes de capturar referência ou carregar 20 GB.

---

## 3. Riscos e pré-requisitos para começar a 0.1 com segurança

| Risco | Prob./Impacto | Mitigação / pré-requisito |
|---|---|---|
| R1. Golden gerado pelo caminho de fallback (jinja) em vez do `Qwen4Tokenizer` | Média / **Alto** (todo o encoder valida contra a coisa errada) | Assert de classe no script; falhar se houver warning `[tokenizer] … falling back`. |
| R2. Dumps feitos na árvore suja do MTPLX | Alta / Alto | Extração limpa de `3e6782b2` + `PYTHONPATH`; o manifest do dump registra commit, diff e env. |
| R3. OOM/swap capturando e comparando ao mesmo tempo | Alta / Médio | Captura offline; um processo por vez; prompts ≤ 64 tokens nos dumps por camada e 1 prompt > 2048 só com logits finais. |
| R4. Loader acoplado à rota (mlx_array × MTLBuffer) antes do C1 | Média / Médio | O loader devolve `TensorView{dtype, shape, quant{bits,gs}, bytes: &[u8]}` sobre o mmap; nenhum tipo de GPU na 0.1. |
| R5. Manifest supõe nomes/normas do Qwen3 | Média / Médio | Gerar o manifest **do pack** (headers + `config.quantization` + regras do `sanitize`) e testar contra os 2.058 tensores de texto + 58 de MTP + 3 de ngram. |
| R6. Escopo do encoder inflado com o parser de tool-call | Média / Baixo | Parser fora da 0.1 (K7). |
| R7. Tolerância bf16 aplicada a estado fp32 esconde erro | Média / Médio na 0.2+ | Definir já no formato do dump: dtype por tensor + tolerância por dtype (K10). |
| R8. mlx-c continua sem medição e a 0.2 começa sem rota | Alta / Alto para a 0.2, nenhum para a 0.1 | Abrir já a task paralela do SIGSEGV (ADR-002:135); **gate da 0.2 = rota decidida**. |
| R9. Golden do tokenizer pequeno demais (só ASCII) | Média / Médio | Corpus com CJK, Devanagari, Thai, árabe vocalizado (o `restore_qwen3_pretokenizer` existe exatamente por isso), emoji/ZWJ, whitespace longo, dígitos longos, strings de tokens especiais literais e bytes UTF-8 inválidos no decode. |

**Pré-requisitos hard (antes do primeiro commit de código):**
1. TASK-001 ajustada (K1–K3) para não haver dois donos das mesmas sub-tarefas.
2. Decisão registrada na TASK-002: a referência do tokenizer/encoder é `Qwen4Tokenizer` (tiktoken + `encoding_qwen4.py`), carregado pelo `load_tokenizer` do MTPLX @3e6782b2 limpo.
3. Item 7 retirado ou reescrito (§4).

---

## 4. Recorte 0.1 recomendado: **encolher**

**Manter:** itens 1, 2, 3, 4, 5 (só o encoder) e 6 (formato + captura).
**Cortar/mover:** o item 7, "rodar 1 forward scaffold", vai para a 0.2, depois do gate de rota. Fica no lugar dele um **smoke de carga sem compute**: carregar o pack real, validar 100% do manifest (shape/dtype/quant), tokenizar e encodar um prompt real e conferir que os ids batem com o golden.
**Remover de C2:** estados MTP e rope cache/indexer como *entrega* da 0.1. O formato do dump deve prevê-los, mas a captura de estado na 0.1 se limita a uma camada GDN, a camada PLE (1) e uma QSA (3), com prompt curto.
**Fora explicitamente:** parser de saída (`parse_assistant_response_ids`), detector (`qwen4_detector.py`), processor de visão (`processing_qwen4.py`), `model-vision.safetensors`.

**Ordem das subtarefas (com dependências):**

| Ordem | Subtarefa | Depende de | Pronto quando |
|---|---|---|---|
| 0 | Ajustes documentais K1–K3, K5, K7, K10 | — | TASK-001/PLANO/TASK-002 coerentes |
| 1 | Scaffold Rust: workspace `engine/` com crates `loader`, `tokenizer`, `harness-io`, mais `cargo test`/`clippy` e um `Makefile` com `make test` | 0 | `cargo test` verde, sem dependência de GPU |
| 2 | Loader safetensors (mmap, header, U32/BF16/I64, multi-arquivo + extra tensors, exclusão da vision) | 1 | Lê os 5 shards + mtp + ngram (só header); os testes de unidade usam um safetensors sintético pequeno |
| 3 | Manifest derivado do pack (nome → bloco/camada/tipo de camada; quant por tensor; `load_transform`; PLE 1-indexed→0; ngram meta) + `manifest.json` em `TASK-002-artifacts/` | 2 | 100% dos tensores de texto/MTP/ngram classificados; zero "desconhecido"; os shapes batem com a fórmula de quant |
| 4 | Gerador de goldens (Python, fora do engine): tokenizer + encoder via `load_tokenizer` do MTPLX limpo, com assert de classe e o env registrado | 0 | `goldens/*.jsonl` + `goldens/MANIFEST.json` (commit, sha do `tiktoken.model`, versões) |
| 5 | Tokenizer Rust (tiktoken BPE + 276 especiais + `pat_str`) | 1, 4 | Encode/decode byte a byte = golden em 100% do corpus |
| 6 | Encoder Rust (`Qwen4ChatEncoder`: matriz `reasoning_effort` × tools × thinking × multi-turn) | 5, 4 | Ids byte a byte = golden |
| 7 | Harness: formato do dump (safetensors + JSON sidecar com dtype/tolerância por tensor) + `capture_reference.py` (MTPLX limpo, eager, AR, sem MTP, env congelado) + adaptador que alimenta `compare_logits_activations.py` | 3, 4 | 1 dump reprodutível: duas capturas seguidas dão sha igual, ou diferença ≤ ruído documentado |
| 8 | Smoke de carga sem compute + documento "smoke × paridade real" | 3, 6 | Checklist de aceite da TASK-002 marcado com evidência |

Os passos 2–3 e 4 rodam em paralelo (o 4 é só CPU). O passo 7 é o único que carrega o MTPLX, que deve rodar sozinho na máquina.

---

## 5. Checklist objetivo — GO/NO-GO para iniciar a 0.1

Todos os itens marcados **[GO]** precisam estar verdes para começar. Os marcados **[0.1-exit]** são gate de *saída* da 0.1, não de entrada.

**Documentação/escopo**
- [ ] [GO] TASK-001 virou épico; sub-tarefas 1–4 delegadas à TASK-002; "Zig ou Rust" → Rust; "Rota decidida" movida para a sub-tarefa 5 (K1–K3).
- [ ] [GO] TASK-002: item 7 cortado ou reescrito como "smoke de carga sem compute"; MTP removido de C2; parser fora (K7–K9).
- [ ] [GO] TASK-002 C4: métrica de erro relativo nomeada (função do `compare_logits_activations.py`), ε definido, tolerância por dtype (bf16 × fp32) (K10).
- [ ] [GO] TASK-002 declara: referência de paridade = MTPLX no mesmo pack; HF bf16 não é referência (K4).
- [ ] [GO] TASK-002 declara: referência do tokenizer/encoder = `Qwen4Tokenizer` via `mtplx.runtime.load_tokenizer` @3e6782b2 limpo, com assert de classe (§2.1).
- [ ] (não bloqueia) PLANO:252-264 corrigido com os números do ADR; PLANO:64/77 → "hipótese" (K5, K6).

**Ambiente** (cada item verificável por comando)
- [x] [GO] Pack presente: `ls ~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed/{config.json,tiktoken.model,encoding_qwen4.py,mtp.safetensors,ngram-table.safetensors}`. Verificado nesta revisão: 33 GB, `resolved_sha fb6fbb53…`.
- [x] [GO] MTPLX HEAD = `3e6782b28173969eeedf4de7210e49edbb83d4b5`. Verificado; árvore suja em 4 arquivos.
- [ ] [GO] Extração limpa de `3e6782b2` disponível (`git archive`) e o `.venv` do MTPLX consegue importar `tiktoken`, `xgrammar` e `transformers`, com `AutoTokenizer(trust_remote_code=True)` sobre o pack retornando `Qwen4Tokenizer`.
- [x] [GO] Toolchain Rust: `cargo 1.100.0`, `rustc 1.100.0`.
- [ ] [GO] Política de máquina anotada na TASK: um processo de modelo por vez, `local.mtplx.qwen4` parado, tomada ligada, sem Ollama/llama-server.

**Rota (não bloqueia a 0.1, bloqueia a 0.2)**
- [ ] [GO] Task paralela do SIGSEGV mlx-c aberta, com dono (ADR-002:135-138).
- [ ] [0.2-entry] Overhead mlx-c medido (80 kernels encadeados) e rota decidida pelo critério do PLANO:354.

**Saída da 0.1**
- [ ] [0.1-exit] `make test` (→ `cargo test`) verde no scaffold.
- [ ] [0.1-exit] O manifest classifica 100% dos tensores de texto (2.058), MTP (58) e ngram (3); vision (333) explicitamente ignorados; I64 lidos.
- [ ] [0.1-exit] Tokenizer: 100% byte a byte no corpus multilíngue e de bordas (R9), encode e decode.
- [ ] [0.1-exit] Encoder: 100% byte a byte na matriz `reasoning_effort` × tools × thinking × multi-turn.
- [ ] [0.1-exit] 1 dump de referência reprodutível com `MANIFEST` (commit, diff, env `MTPLX_*` completo, pack sha, prompt, versões), incluindo GDN (fp32), PLE (camada 1) e QSA (camada 3), e 1 prompt > 2048 tokens com logits finais.
- [ ] [0.1-exit] Documento "smoke × paridade real" listando o que continua bloqueado (bloqueadores 5/6 do VALIDATION_REPORT só fecham por bloco na 0.2+).

**Decisão atual:** **NO-GO até os 5 itens [GO] de documentação e o item de ambiente "extração limpa + venv" estarem verdes.** Os três itens já verificados acima estão OK. Estimo que as correções pendentes sejam só edição de texto mais um comando de verificação do venv; nenhuma exige código.
