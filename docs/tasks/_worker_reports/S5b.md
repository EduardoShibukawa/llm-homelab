# Worker S5b — Decode incremental, cache e greedy

**Status: PASS**  
**Modelo worker: nvidia/moonshotai/kimi-k3.1-pro**

## Implementação

- `engine/crates/model/src/model40.rs`
  - `Qwen4Model` agora mantém `Arc<Pack>`, as **40 `DecoderLayer` persistentes**, os 40 estados
    (GDN conv/rec, QSA KV e PLE na camada 1) e o histórico da sequência.
  - `prefill` reinicia os estados sem recarregar pesos; `decode` executa exatamente uma posição.
  - A API inerente de S5a continua devolvendo `[S,V]`; `decode` devolve `[V]`.
  - Erros tipados `EngineError`: prefill vazio, token fora do vocabulário, decode sem prefill e
    estouro de 2048 tokens. O unitário confirma `ContextOverflow { new_len: 2049 }` por downcast.
  - A referência `'static` das camadas aponta para a alocação estável do `Arc<Pack>`; o bloco
    `SAFETY` documenta a invariante e `Drop` destrói estados/camadas antes de liberar o pack.
  - Para cumprir a invariância F32 da E1 sem editar `qsa.rs`, o prefill F32 executa o decoder uma
    posição por vez e conserva todos os logits. Isso evita trocar os kernels QSA por largura.
    `Bf16Emu` continua em batch, com o despacho MLX validado na S5a.
- `engine/crates/model/src/decoder.rs`: reset de GDN/PLE/QSA e acesso read-only ao estado PLE.
- `engine/crates/model/src/engine_api.rs`: `impl LmEngine for Qwen4Model`; o `prefill` da trait
  devolve somente a última linha, sem refazer o forward.
- `engine/crates/model/src/bin/generate_cli.rs` (novo): `--ids`, `--dump-ids`, `--prompt`,
  `--n` e `--greedy`, validação de contexto e média de exatamente N decodes.
- `engine/crates/model/tests/parity_s5b_decode.rs` (novo): consistência F32 dos logits e de todos
  os estados, greedy P3 de 32 tokens, quase-empates, piso MLX B e timing.
- `docs/tasks/TASK-002-artifacts/dumps/v2/compare_S5b.json` (novo): `pass:true`, `failures:[]`.
- `docs/benchmarks/ratchet.json`: métricas iniciais S5b de cache, prefixo greedy e s/token.
- `docs/tasks/TASK-002-artifacts/dumps/v2/compare_S5a.json`: regenerado pela regressão oficial S5a;
  os números Bf16Emu de gate ficaram inalterados.

## Resultado dos aceites

| Critério | Medido | Resultado |
|---|---:|---|
| `prefill(n)` ≡ `prefill(n-1)+decode`, F32, logits | `rel_l2=0`, `max_abs=0`, `cos=1` | PASS |
| Top-1 da consistência | referência 2, incremental 2 | PASS |
| Estados GDN/QSA | 80/80 tensores `rel_l2=0` | PASS |
| PLE camada 1 | conv `rel_l2=0`; histórico `[248068,248069]` idêntico | PASS |
| Greedy P3 | **32/32 tokens**, primeira divergência `null` | PASS |
| Piso MLX variante B | também 32/32; primeira divergência `null` | PASS |
| Quase-empates da referência | nenhum (`[]`) | registrado |
| Decode médio de 32 passos (gate final) | **0,649412 s/token = 1,539854 tok/s** | PASS |
| Contexto >2048 | erro tipado antes de mutar estado | PASS |
| Workspace sem `--ignored` | 40 blocos `test result: ok`, zero falhas | PASS |
| Ratchet E2 | `RATCHET OK`, nenhuma regressão | PASS |

Tokens produzidos pelo engine e pelo MLX stock/B:

```text
[2, 4707, 17234, 25, 65004, 76214, 321, 7831, 29445, 271, 4277, 271,
 550, 220, 16, 13, 65004, 57880, 4707, 17234, 303, 264, 43197, 717,
 271, 13962, 19107, 321, 29815, 271, 623, 27882]
```

## Piso greedy da Emenda E1

Adaptei temporariamente `s5a_bf16emu_probes/floor.py` para free-running greedy e rodei sob
`lockf`, primeiro o MLX stock como sanidade e depois somente `compute_g` com `exp` CR.
Ambos reproduziram exatamente os 32 ids oficiais; `first_divergence_vs_stock=null` nas duas
variantes. O engine também não divergiu, portanto passa mesmo com o piso mais estrito (B sem
divergência), sem precisar da exceção de quase-empate. Script/JSON temporários foram removidos;
a saída relevante foi:

```text
A_stock             first_divergence=None
B_compute_g_CR_exp  first_divergence=None
11.48 real; maximum resident set size 18041782272 bytes
```

## Gates e saídas

### 1. Paridade S5b — comando oficial

```bash
cd engine
lockf -k /tmp/llmh-pack.lock cargo test --release -p model \
  --test parity_s5b_decode -- --ignored --nocapture
```

Cauda da execução final (exit 0):

```text
{"test":"S5b.cache.F32.logits","tensor":"prefill(n)_vs_prefill(n-1)+decode","rel_l2":0.0,"max_abs":0.0,"cos":1.0000000000000002,"pass":true}
{"cache_logits_rel_l2":0.0,"cache_pass":true,"decode_seconds_per_token":0.64941236853125,"decode_tokens_per_second":1.5398536407023786,"elapsed_seconds":282.329566,"greedy_first_divergence":null,"greedy_matched_prefix":32,"greedy_pass":true,"mlx_floor_first_divergence":null,"output":".../compare_S5b.json","pass":true,"reference_near_tie_steps":[],"test":"S5b"}
test parity_s5b_cache_and_greedy ... ok
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 282.42s
286.80 real
13489733632 maximum resident set size
```

### 2. CLI — comando oficial

```bash
cd engine
PACK="$HOME/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed"
lockf -k /tmp/llmh-pack.lock cargo run --release -p model --bin generate_cli -- \
  --pack "$PACK" --dump-ids "$HOME/.cache/llm-homelab/dumps/v2/P3/ids.npy" --n 32 --greedy
```

Exit 0; saída JSON:

```text
{"decode_seconds_per_token":0.615480687375,"decode_seconds_total":19.695381996,"decode_steps":32,"generated_tokens":[2,4707,17234,25,65004,76214,321,7831,29445,271,4277,271,550,220,16,13,65004,57880,4707,17234,303,264,43197,717,271,13962,19107,321,29815,271,623,27882],"greedy":true,"prefill_seconds":39.565086875,"prompt_tokens":156,"tokens_per_second":1.624746349499542}
59.64 real
13385564160 maximum resident set size
```

Também validei `--prompt "Hello" --n 1 --greedy` com o venv Python permitido: 1 token de prompt,
token gerado 11, exit 0.

### 3. Regressão S5a

```bash
lockf -k /tmp/llmh-pack.lock cargo test --release -p model \
  --test parity_s5a_full -- --ignored --nocapture
```

Exit 0. P1 permaneceu bit-exato; P2 40/40, pior L26 `0.0012604219938350805`; P3 elegível
`KL=0.1777126187962956`, top-1 `0.8993288590604027` e 7 quase-empates — todos idênticos ao
resultado aprovado. `test result: ok`, 167,78 s.

### 4. Workspace

```bash
cd engine && cargo test --workspace
```

Exit 0, sem `--ignored`: **40 blocos `test result: ok` e zero falhas**. Model lib:
`47 passed; 0 failed; 5 ignored`; todos os doc-tests verdes. Warnings restantes são os já
existentes em `real_forward.rs` e outros arquivos fora da fatia.

### 5. Ratchet

```text
S5b.cache.logits_rel_l2       best=0         now=0         ok
S5b.greedy.matched_prefix     best=32        now=32        ok
S5b.decode.seconds_per_token  best=0.699037  now=0.649412  improved
RATCHET OK
```

O `best` de tempo foi semeado com a primeira execução verde (0,699037 s/token); a execução final
melhorou para 0,649412. Não rodei `ratchet.py update`, reservado ao fluxo pós-juiz.

## Desvios e observações

- Na primeira implementação, o prefill F32 em batch falhou a invariância (`rel_l2=0,135499`),
  pois QSA alterna kernels por largura e a deriva se propaga. O prefill F32 sequencial corrigiu a
  causa, sem alterar testes/limiares e sem tocar arquivos de blocos fora do escopo; o resultado
  final é bit-exato. `Bf16Emu` e todos os números oficiais S5a continuam inalterados.
- `--prompt` usa `AutoTokenizer` via `LLMH_PYTHON` (default `python3`) para não editar
  `Cargo.toml`, fora da lista autorizada. `--ids` e `--dump-ids` são Rust puro; o gate oficial não
  depende de Python.
- Não houve commit/reset/checkout/stash/clean, escrita nos dumps oficiais ou alteração de
  `/Users/shibuka/Projetos/mtplx` (somente o interpretador do venv). `kvcache.rs` não precisou de
  alteração: o cache contíguo e seu limite já aprovados na S4b foram reutilizados.
