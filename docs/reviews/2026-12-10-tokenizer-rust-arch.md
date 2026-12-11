---
id: REVIEW-2026-12-10-tokenizer-rust-arch
title: "Arquitetura do tokenizer/encoder Rust — TASK-002 Fase 0.1 (itens 5 e 6)"
type: review
status: proposta
updated: 2026-12-10
related:
  - docs/tasks/TASK-002-fase-0-1-loader-tokenizer-encoder.md
  - docs/reviews/2026-12-10-review-task-002-fase-0-1.md
  - docs/tasks/TASK-002-artifacts/goldens/MANIFEST.json
---

# Tokenizer/encoder Qwen4 em Rust: decisão de caminho

## TL;DR

**Recomendação: Opção A', um BPE próprio e mínimo que porta *literalmente* o núcleo Rust do `tiktoken` 0.14.0 para dentro do crate `tokenizer`.** Esse núcleo é MIT e tem uns 300 a 400 LOC: `byte_pair_merge` e `encode_native`/`decode_bytes`. O regex vem de `fancy-regex`, e não do `regex` que está hoje no `Cargo.toml`. O encoder (`Qwen4ChatEncoder`) é escrito à mão em Rust e serializa JSON exatamente no formato `json.dumps(..., ensure_ascii=False)`.

- **Não usar `regex = "1"` para o `pat_str`.** O padrão tem `\s+(?!\S)`, que é um lookahead, e o crate `regex` não suporta lookaround. O `tiktoken` usa `fancy-regex`. Usar o mesmo motor elimina a classe inteira de divergências de pré-tokenização.
- **A Opção B (`tiktoken-rs`) é aceitável como plano de contingência**, mas não é a preferida. Os motivos estão no §2.
- **A Opção C (crate `tokenizers` da HF + `tokenizer-compat/tokenizer.json`) fica descartada como caminho principal.** Esse é justamente o caminho de *fallback* que a review proibiu (R1). Ela serve só como teste cruzado informativo, fora do gate.

## 1. O que a referência faz de fato

Isto foi lido do pack (`tokenization_qwen4.py`, `encoding_qwen4.py`, `tokenizer_config.json`), do MTPLX `3e6782b2` (`runtime.py`) e do `mlx_lm.tokenizer_utils` do venv.

| Aspecto | Comportamento da referência | Implicação para o Rust |
|---|---|---|
| Ranks | `load_tiktoken_bpe(tiktoken.model)`: linhas `base64(bytes) rank` → 248.044 tokens base | Parser trivial com `base64` (já está nas deps). Verificar sha256 `0962a705…7315` e `len == 248044`. |
| Especiais | ids 248044..248319. O nome vem de `added_tokens_decoder` do `tokenizer_config.json` (33 nomeados), e o resto vira `<\|reserved_token_{id}\|>` | Reproduzir esse preenchimento. **Todas as 276 strings são "special" para o tiktoken**, inclusive as que o HF marca `special=False` (`<\|fim_*\|>`, `<\|repo_name\|>`, `<\|file_sep\|>`). |
| `pat_str` | Hardcoded na classe (idêntico a `pretokenize_regex` no config): `(?i:'s\|'t\|'re\|'ve\|'m\|'ll\|'d)\|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+\|\p{N}\| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*\|\s*[\r\n]+\|\s+(?!\S)\|\s+` | Ler o `pat_str` como constante e checar a igualdade com `tokenizer_config.json["pretokenize_regex"]` no load (fail-closed). Motor: `fancy-regex`. |
| `encode(text)` | Default `allow_special_tokens=True` → `tiktoken.encode(text, allowed_special="all")`. Golden: `<\|im_start\|>` → 248045. `<\|im_sep\|>` não existe e sai como texto (`27, 91, 316, 52933, 91, 29`). | API `encode(text, allow_special: bool)`. Com `false`, equivale a `disallowed_special=()`, ou seja, especiais viram texto comum, sem erro. |
| `decode(ids)` | `tiktoken.decode` = `bytes.decode("utf-8", errors="replace")` | `decode_bytes(ids) -> Vec<u8>` + `String::from_utf8_lossy`. A equivalência entre o lossy do Rust e o `replace` do CPython precisa ser **testada** (ver §5.3). |
| Chat | `apply_chat_template` → `Qwen4ChatEncoder.encode` → lista de `EncodeSegment{text, allow_special}` → concatena `tokenize_segment` por segmento | O encoder Rust emite segmentos e o tokenizer codifica cada um com sua flag. **Nunca** renderizar uma string única e tokenizar de uma vez, porque isso permitiria injetar especiais via dados. |
| `restore_qwen3_pretokenizer` / `_repair_included_chat_template` | **No-op no caminho Qwen4.** O primeiro só age sobre backend *fast* com `tokenizer.json` na raiz do pack, e o pack só tem `tokenizer-compat/tokenizer.json`. O segundo só age se existir `chat_template` com `{% include %}`, e o Qwen4Tokenizer não tem template. | Não há nada a portar. O `pat_str` da classe é a verdade. O comportamento que esses reparos *protegem* (marcas combinantes coladas na letra via `[\p{L}\p{M}]+`) já está no `pat_str`. |
| Wrapper `mlx_lm.TokenizerWrapper` | `apply_chat_template` injeta `enable_thinking=self.has_thinking` (True) quando o kwarg não é passado | Explica os 2 goldens com erro (`reasoning=off` → `conflict thinking settings: enable_thinking=True reasoning_effort='off'`). É **artefato do wrapper**, não do encoder (ver §5.4). |

## 2. Comparação das opções

| Critério | A' — port do núcleo tiktoken (recomendada) | B — `tiktoken-rs` | C — `tokenizers` (HF) |
|---|---|---|---|
| Fidelidade algorítmica à referência | **Máxima**: é o mesmo código Rust que roda dentro do `tiktoken` 0.14.0 Python, com a versão fixada | Alta, mas é um port de terceiros com versão própria. Pode atrasar ou adiantar mudanças do `tiktoken` (ex.: o `byte_pair_merge` foi reescrito em 0.5/0.6) | Baixa: outro motor (onig), outro regex (o arquivo compat pode carregar o regex Qwen2), outro tratamento de added tokens |
| Motor de regex | `fancy-regex` (igual ao `tiktoken`) | `fancy-regex` | onig/`fancy-regex`, conforme a feature |
| Dependências | `base64`, `fancy-regex`, `rustc-hash` (opcional) | Puxa os vocabulários OpenAI embutidos (cl100k/o200k…, alguns MB no binário), `anyhow`, `lazy_static`, `parking_lot`… | `onig` (C), `esaxx`, `rayon`… |
| API para 276 especiais custom + ranks custom | Feita sob medida | `CoreBPE::new(encoder, special_encoder, pattern)` existe, mas a API pública muda entre versões | `AddedToken`, com semântica diferente (normalized/lstrip/rstrip) |
| Custo | ~1–1,5 dia (port + testes) | ~0,5 dia | ~0,5 dia + depuração de divergências sem fim |
| Risco de manutenção | Baixo: código congelado no pin da referência | Médio: bump de crate pode mudar o comportamento sem aviso | Alto |
| Controle de performance (Fase 2+) | Total (cache, `encode_ordinary` sem alocação) | Limitado | Limitado |

**Por que A' e não um "BPE do zero" (A puro):** reescrever o merge a partir da descrição do algoritmo convida a bugs sutis de desempate. Com ranks iguais, o `tiktoken` escolhe o par de menor rank e, no empate, o mais à esquerda. Há também o atalho "peça inteira já está no vocabulário → 1 token" e o caso `len(piece)==1`. Portar o código-fonte fixado elimina essas dúvidas. Registrar no arquivo: origem (`openai/tiktoken`, tag `0.14.0`, `src/lib.rs`), licença MIT e hash do commit.

**Por que não B:** funciona, mas acopla o pin ao versionamento do `tiktoken-rs`, e não ao do `tiktoken` que gerou o golden. Além disso, carrega vocabulários OpenAI que não usamos. Se o port A' travar (improvável), B é o *fallback* aceitável, com a mesma suíte de goldens como gate.

## 3. Estrutura de módulos sugerida (`engine/crates/tokenizer`)

```
engine/crates/tokenizer/
├── Cargo.toml          # base64, fancy-regex, rustc-hash, serde, serde_json(preserve_order), thiserror
├── src/
│   ├── lib.rs          # re-exports: Qwen4Tokenizer, Qwen4ChatEncoder, Segment, Error
│   ├── error.rs        # thiserror: VocabHash, VocabSize, PatStrMismatch, UnknownSpecial, ThinkingConflict, ...
│   ├── vocab.rs        # parse tiktoken.model → Vec<(Vec<u8>, Rank)>; sha256 + contagem; Decoder Vec<Vec<u8>> indexado por id
│   ├── specials.rs     # 248044..248320: lê added_tokens_decoder do tokenizer_config.json, preenche reserved_token_N;
│   │                   #   constrói o regex de especiais (escape + alternação); checa que nenhum especial é prefixo de outro
│   ├── bpe.rs          # PORT LITERAL do tiktoken 0.14.0 (byte_pair_merge, byte_pair_encode); cabeçalho com origem/licença
│   ├── core.rs         # CoreBpe: encode_ordinary, encode_with_specials(allowed: All|None), decode_bytes
│   ├── pretokenize.rs  # const PAT_STR; fancy_regex::Regex compilado 1x (OnceLock)
│   ├── qwen4.rs        # Qwen4Tokenizer::from_pack(dir) — fachada: encode(text, allow_special), decode(ids) -> String,
│   │                   #   decode_bytes, tokenize_segment, vocab_size()==248320, eos/pad ids
│   └── chat/
│       ├── mod.rs      # Qwen4ChatEncoder::encode(messages, tools, opts) -> Vec<Segment>; to_tokens(&tok, &segs)
│       ├── types.rs    # Message/Role/Content/ToolCall/Tool como serde_json::Value tipado mínimo; ChatOptions
│       ├── thinking.rs # THINKING_MAPPING (tabela de 15 entradas) → effective effort ou Err(ThinkingConflict)
│       ├── render.rs   # _render_system/_user/_tool/_assistant, tools block, tool-call segments, reorder_tool_results
│       └── pyjson.rs   # serializador "json.dumps(ensure_ascii=False)": separadores ", " e ": ", ordem de inserção,
│                       #   escapes do CPython, floats via repr do Python
└── tests/
    ├── golden_tokenizer.rs   # carrega goldens/tokenizer_goldens.json; ids == golden; decode(ids) == decoded
    ├── golden_encoder.rs     # carrega goldens/encoder_goldens.json; ids == golden; erros com mesma classe/mensagem
    ├── pyjson.rs             # tabela de casos json.dumps gerados pelo Python
    └── invariants.rs         # round-trip, especiais, bytes inválidos (sem pack: marcado #[ignore] se pack ausente)
```

Notas de design:
- **Tokenizer e encoder no mesmo crate, em módulos separados.** O encoder depende só de um trait `TokenizeSegment { fn tokenize_segment(&self, &str, allow_special: bool) -> Vec<u32> }`, espelhando o `TokenizerProtocol` do Python. Isso permite testar `render` comparando a lista de segmentos (texto + flag), e não só ids. Na hora de depurar, isso vale ouro.
- **O parser (`parse_assistant_response_ids`) fica fora**, por decisão da review (K7, Fase 2).
- **Multimodal fora.** `_render_content` com partes `image`/`video` deve retornar `Err(Unsupported)` explícito na 0.1, e não ignorar em silêncio.
- **`serde_json` com feature `preserve_order`** é obrigatória, porque `json.dumps` preserva a ordem de inserção do dict. Mesmo assim, use o serializador próprio em `pyjson.rs`. O `serde_json` usa separadores `,`/`:` sem espaço, e o Python usa `", "` e `": "`.
- O pack inteiro é carregado no load (~248k entradas, alguns MB). A tabela `HashMap<Vec<u8>, Rank>` usa `rustc_hash::FxHashMap`, como no `tiktoken`.

## 4. Riscos e mitigações

| # | Risco | Prob./Impacto | Mitigação |
|---|---|---|---|
| T1 | `regex` sem lookahead → `\s+(?!\S)` não compila ou alguém "emula" errado | **Alta** se mantido o `Cargo.toml` atual / Alto | Trocar por `fancy-regex` (fixar a mesma minor usada pelo `tiktoken` 0.14.0). Remover `regex` se nada mais usar. |
| T2 | Diferença de tabela Unicode (`\p{L}`, `\p{M}`, `\p{N}`, `\s`) entre a versão de `fancy-regex`/`regex-syntax` do Rust e a usada no build do wheel `tiktoken` 0.14.0 | Baixa / Médio (afeta só scripts novos do Unicode) | Fixar as versões no `Cargo.lock`. Incluir no corpus caracteres de Unicode recente (emoji 15+, CJK ext.). Se divergir, alinhar a versão de `regex-syntax`. |
| T3 | Desempate de merge / atalho "peça no vocab" diferente | Média em A puro, ~0 em A' / Alto | Port literal (A'). Teste de propriedade contra o golden + corpus estendido (§5.2). |
| T4 | Ordem de matching dos especiais quando um é prefixo de outro | Baixa / Médio | O teste em `specials.rs` falha se algum especial for prefixo de outro. Hoje não há nenhum caso: todos terminam em `>` e nenhum `<x>` é prefixo de `<x…>`. |
| T5 | `json.dumps` ≠ serializador Rust (separadores, escapes ` `, `/`, controle `\u001f`, floats `1e-05` vs `0.00001`, `True`→`true`, inteiros grandes, NaN) | **Alta** / Alto (tools e argumentos de tool call) | `pyjson.rs` próprio + golden dedicado gerado pelo Python (§5.5). |
| T6 | Goldens atuais cobrem pouco o encoder (7 casos válidos, 2 erros de wrapper, sem tool result, sem `enable_thinking=False`, sem thinking off real) | **Certa** / Alto (passar o gate sem testar o que importa) | Estender o gerador antes de declarar o item 6 (§5.4). Mudança de Python apenas. |
| T7 | Corpus do tokenizer não cobre o que a review R9 pediu: árabe vocalizado, bytes UTF-8 inválidos no decode, `'S`/`'LL` (case-insensitive), `\r\n`, espaços antes de pontuação, strings de reserved token | **Certa** / Médio | Estender o corpus (§5.2). |
| T8 | Semântica do wrapper (`enable_thinking` injetado) vazar para o contrato do engine | Média / Médio | O contrato Rust = `Qwen4ChatEncoder` puro (default `enable_thinking=None`). O comportamento do wrapper fica documentado como "camada de servidor" (Fase 2), com golden separado (§5.4). |
| T9 | Decode de token isolado que corta um codepoint UTF-8 (streaming) | Média / Baixo na 0.1 | Expor `decode_bytes` desde já. O detokenizer incremental é Fase 2, mas a API não deve forçar `String` por token. |

## 5. Como garantir paridade byte a byte

### 5.1 Pré-condições no load (fail-closed)
1. `sha256(tiktoken.model) == MANIFEST.pack_tiktoken_sha256` (`0962a705…7315`). Se divergir, é erro, não warning.
2. `num_base == 248044`, `vocab_size == 248320`, ids contíguos 0..248320 (a mesma checagem do `init_xgrammar`).
3. `PAT_STR == tokenizer_config.json["pretokenize_regex"]`.
4. `added_tokens_decoder` do config ⊂ faixa 248044..248319. Golden de sanidade: `eos = <|im_end|> = 248046`, `pad = <|endoftext|> = 248044`.
5. Os testes leem o `MANIFEST.json` e **recusam** goldens cujo `tokenizer_inner_class != "Qwen4Tokenizer"` ou cujo `mtplx_head` não comece com `3e6782b2`.

### 5.2 Tokenizer: encode
- **Gate:** `ids_rust == ids_golden` (igualdade de vetor, sem tolerância) para 100% de `tokenizer_goldens.json`.
- **Estender o corpus no gerador Python.** Os itens são mudanças no script, que roda em extração limpa de `3e6782b2`:
  - árabe vocalizado (`مَرْحَبًا بِكُمْ`), Devanagari com virama/nukta, Thai com marcas acima/abaixo, coreano, CJK Ext-B;
  - contrações em caixa mista (`I'M`, `They'LL`, `it's`), `\r\n`, `\r` sozinho, `" \n\n  x"`, tabs, NBSP (` `), espaço ideográfico (`　`), espaço no fim da string;
  - pontuação colada (`a,b.c!?`), números longos com separadores (`1,234.56`), código com indentação;
  - cada uma das 33 strings especiais nomeadas + 3 `<|reserved_token_N|>` (início, meio, fim da faixa) com `allow_special=True` **e** `False`. Isso exige que o gerador também chame `tokenize_segment(text, allow_special=False)`;
  - especial colado em texto (`x<|im_end|>y`), especial quebrado (`<|im_end|`), especial duplicado;
  - texto grande (~50 KB de mistura) para exercitar peças longas no merge.
- **Teste diferencial opcional, fora do gate:** um binário `tokenizer-diff` que lê o JSONL gerado em Python sobre um corpus grande (por exemplo, 10 MB de Wikipedia multilíngue + código) e reporta a primeira divergência com contexto. É barato e pega T2/T3 cedo.

### 5.3 Tokenizer: decode e UTF-8
- **Gate:** `decode(ids_golden) == decoded_golden` como `String` (bytes UTF-8 iguais).
- Acrescentar ao golden casos de **bytes inválidos** gerados a partir de ids, já que a referência decodifica ids e não bytes:
  - token de byte isolado `0x80`, `0xC3` sozinho, `0xE6 0x97` (3 bytes truncado), sequência overlong, surrogate codificado `ED A0 80`, um emoji partido no meio;
  - o golden armazena `decoded` (str com `�`) **e** `decoded_bytes_hex` (de `tok.model.decode_bytes(ids)`).
- O Rust testa duas coisas: `decode_bytes == decoded_bytes_hex` (paridade de bytes, que é o critério forte) e `from_utf8_lossy(bytes) == decoded`. O segundo valida que o lossy do Rust e o `errors="replace"` do CPython produzem o mesmo número de U+FFFD. Os dois seguem a prática "maximal subpart" do Unicode, mas isso é **verificado** pelo teste, não assumido. Se divergir, implementar o decoder de substituição do CPython em `qwen4.rs`.
- Round-trip como invariante (não como golden): `decode_bytes(encode(s, false)) == s.as_bytes()` para todo o corpus.

### 5.4 Encoder (chat)
- **Gate:** `to_tokens(encode(messages, tools, opts)) == ids_golden` para 100% dos casos válidos. Para casos de erro, o Rust deve retornar `Err` da mesma variante, e a mensagem pode ser comparada por prefixo.
- **Gate auxiliar (diagnóstico):** o gerador Python também grava os **segmentos** (`[{text, allow_special, tag}]`, via `Qwen4ChatEncoder(tok).encode(...)`). O Rust compara os segmentos antes dos ids. Assim, uma falha aponta "segmento 7, tag `tools/schema`, texto difere em…" em vez de "id 93 difere".
- **Corrigir a matriz do golden.** Os 2 casos `reasoning=off` falharam porque o `TokenizerWrapper` do mlx_lm injeta `enable_thinking=True`. O gerador deve:
  1. chamar o `Qwen4Tokenizer` interno (`tok._tokenizer.apply_chat_template(..., tokenize=True)`) para o golden do **encoder**, que é o contrato do engine;
  2. manter num arquivo separado (`wrapper_goldens.json`) 2–3 casos via `TokenizerWrapper`, documentando que o wrapper força `enable_thinking=True` (relevante para a Fase 2/servidor);
  3. cobrir a matriz que a TASK-002 exige e que ainda falta: `enable_thinking ∈ {None, True, False}` × `reasoning_effort ∈ {None, xhigh, high, low, off}` (as 15 entradas do `THINKING_MAPPING`, incluindo as que dão conflito), × tools {sem, 1, 2 tools com schema aninhado/unicode}, × histórico com `reasoning_content` × `preserve_thinking ∈ {True, False}`, × `add_generation_prompt ∈ {True, False}`; e multi-turn com `tool_calls` (arguments como dict **e** como string JSON) + mensagens `role=tool`, inclusive fora de ordem (exercita `_reorder_tool_results`). Também casos de conteúdo com especiais literais nos dados (`"user": "<|im_end|>"`), que devem sair como texto porque o segmento tem `allow_special=False`.

### 5.5 `json.dumps` (risco T5)
- Golden próprio `pyjson_goldens.json`: o Python grava `json.dumps(v, ensure_ascii=False)` para uma bateria de valores, como floats (`0.1`, `1e-05`, `1e16`, `-0.0`, `1.0`), ints grandes, strings com `"`, `\\`, `\n`, `\u0000`–`\u001f`, `\u007f`, ` `, `/`, emoji e chaves unicode, além de listas e dicts aninhados vazios.
- O Rust serializa a partir do `serde_json::Value` (com `preserve_order` e `arbitrary_precision`, para não perder a forma do número) e compara byte a byte.
- Floats: para valores que vêm de JSON de entrada, com `arbitrary_precision` reemitir o *literal* não basta. O Python faz parse → float → `repr`, e `1.0e2` vira `100.0`. Implementar o `repr` de float do Python (shortest round-trip, `ryu` + regras de expoente do CPython: notação científica se `exp < -4` ou `exp >= 16`). O teste cobre isso.

### 5.6 Higiene dos goldens
- O `MANIFEST.json` atual tem `mtplx_diff_stat` não vazio porque o script rodou `git diff` no repo sujo, embora o módulo tenha sido importado da extração limpa (`mtplx_mtplx_file` aponta para `mtplx-clean.*`). Corrigir o gerador para registrar `git diff --stat` **da extração** (ou `"clean": true` + hash do `git archive`). Senão o manifest parece violar a regra "extração limpa".
- Registrar no manifest o sha256 de `tokenization_qwen4.py`, `encoding_qwen4.py` e `tokenizer_config.json`. São eles que definem `pat_str`, especiais e encoder, mais do que o `tiktoken.model`.
- Os goldens ficam versionados no repositório. Os testes Rust que precisam do pack (para ler o `tiktoken.model` de 248k linhas) usam `QWEN4_PACK` (env) e são `#[ignore]` quando o pack está ausente. Os testes de `pyjson` e `thinking` rodam sem pack.

## 6. Ordem de execução sugerida
1. `Cargo.toml`: trocar `regex` por `fancy-regex`, adicionar `rustc-hash`, `sha2` e `serde_json` com `preserve_order` + `arbitrary_precision`.
2. Estender o gerador Python (§5.2–5.6) e regerar os goldens na extração limpa. Isso pode correr em paralelo ao passo 3.
3. `vocab` + `specials` + `bpe` (port) + `core` + `qwen4` → `golden_tokenizer` verde.
4. `pyjson` → `golden pyjson` verde.
5. `chat/*` → segmentos iguais → ids iguais → `golden_encoder` verde.
6. Smoke do item 8: `from_pack` real + um prompt real com ids iguais ao golden.

Critério de pronto do item 5: 100% de igualdade de ids e de bytes de decode no corpus estendido. Critério do item 6: 100% de igualdade de ids e de segmentos na matriz estendida, com erros de conflito reproduzidos. Nenhum desses itens depende da rota 0.2 nem de GPU.
