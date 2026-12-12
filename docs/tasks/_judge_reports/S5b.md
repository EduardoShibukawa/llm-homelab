# Juiz S5b — Decode incremental, cache e greedy

**Modelo juiz: nvidia/stepfun-ai/step-5-preview**
**Data: 2026-12-11 (sessão de juízo, somente leitura + execução de gates)**
**Veredito: PASS**

Escopo julgado: `docs/reviews/2026-12-10-juiz-j1-plano-fatias-mvp.md` seção "### S5b" + tabela §3 (linha S5b),
`docs/tasks/_worker_specs/S5b.md` (incluindo Emenda E1, herança S5a e ratchet E2), relatório do worker
`docs/tasks/_worker_reports/S5b.md`.

## 1. Comandos rodados pelo juiz (todos os que tocam o pack sob `lockf -k /tmp/llmh-pack.lock`, `--release`)

 Ambiente: lock livre no início (`lockf -kn` ok); nenhum Ollama/llama-server detectado concorrendo
(`ps` não é permitido neste sandbox — a ausência de colisão foi constatada pelo lockf livre e pelas
medições abaixo). `cargo clean` não foi rodado; git usado só para leitura.

### 1.1 Gate oficial 1 — paridade S5b

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
lockf -k /tmp/llmh-pack.lock /usr/bin/time -l cargo test --release -p model --test parity_s5b_decode -- --ignored --nocapture
```

Saída (juiz, exit 0):

```text
{"test":"S5b.cache.F32.logits","tensor":"prefill(n)_vs_prefill(n-1)+decode","rel_l2":0.0,"max_abs":0.0,"cos":1.0000000000000002,"pass":true}
{"cache_logits_rel_l2":0.0,"cache_pass":true,"decode_seconds_per_token":0.6224932773125001,"decode_tokens_per_second":1.6064430515897545,"elapsed_seconds":263.181835333,"greedy_first_divergence":null,"greedy_matched_prefix":32,"greedy_pass":true,"mlx_floor_first_divergence":null,"output":".../compare_S5b.json","pass":true,"reference_near_tie_steps":[],"test":"S5b"}
test parity_s5b_cache_and_greedy ... ok
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 263.25s
263.73 real      3030.77 user       776.01 sys
13905395712  maximum resident set size   (~13.9 GB; pico 22.3 GB de footprint)
```

O JSON `docs/tasks/TASK-002-artifacts/dumps/v2/compare_S5b.json` foi regenerado pelo juiz e contém:
80/80 tensores de estado (GDN conv/rec e QSA keys/values das 40 camadas) com `rel_l2=0.0`; PLE camada 1
`conv_rel_l2=0.0` e histórico `[248068, 248069]` idêntico; 32 passos greedy com `matches:true` em todos e
logits candidatos distintos dos de referência (ex.: passo 0 candidato 25.125 vs ref 26.125 — não é cópia).

### 1.2 Gate oficial 2 — CLI

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
PACK="$HOME/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed"
lockf -k /tmp/llmh-pack.lock cargo run --release -p model --bin generate_cli -- \
  --pack "$PACK" --dump-ids "$HOME/.cache/llm-homelab/dumps/v2/P3/ids.npy" --n 32 --greedy
```

Saída (juiz, exit 0):

```text
{"decode_seconds_per_token":0.62405244128125,"decode_seconds_total":19.969678121,"decode_steps":32,
 "generated_tokens":[2,4707,17234,25,65004,76214,321,7831,29445,271,4277,271,550,220,16,13,65004,57880,4707,
 17234,303,264,43197,717,271,13962,19107,321,29815,271,623,27882],"greedy":true,"prefill_seconds":38.335786208,
 "prompt_tokens":156,"tokens_per_second":1.6024294335695366}
```

Tokens idênticos aos 32 oficiais de `P3/greedy_tokens.npy`. RSS 13,35 GB.

### 1.3 Workspace

```bash
cd engine && cargo test --workspace
```

Exit 0. **41 blocos `test result: ok`, zero falhas** (sem `--ignored`); modelo lib `47 passed; 0 failed; 5 ignored`;
doc-tests verdes. Warnings restantes são os pré-existentes em `real_forward.rs` (fora da fatia).

### 1.4 Ratchet (E2)

```text
S5a.P3.mean_kl_eligible_vs_mlx     best=0.177713  now=0.177713  ok
S5a.P2.worst_layer_rel_l2          best=0.00126042 now=0.00126042 ok
S5b.cache.logits_rel_l2            best=0         now=0         ok
S5b.greedy.matched_prefix          best=32        now=32        ok
S5b.decode.seconds_per_token       best=0.699037  now=0.622493  improved
... (S1, S3a-S4c todos ok)
RATCHET OK
```

Rodado após as regenerações dos JSONs pelo juiz. Nenhuma REGRESSION.

### 1.5 Regressão S5a (o worker regenerou `compare_S5a.json`; juiz reverificou)

```bash
lockf -k /tmp/llmh-pack.lock cargo test --release -p model --test parity_s5a_full -- --ignored --nocapture
```

Exit 0 (185,6 s). Números de gate **idênticos aos aprovados no S5a**: P1 `pass`, P2 40/40 com pior
`rel_l2=0.0012604219938350805` (L26), P3 `mean_kl_eligible=0.1777126187962956 ≤ 0.212894`,
`top1=0.8993288590604027 ≥ 0.8926`, 7 quase-empates excluídos, `pass:true`. Única diferença no JSON:
bloco `f32_informational` (gate=False) — consequência esperada e documentada do prefill F32 agora
token-sequencial (ver §3.1).

### 1.6 Reprodução do experimento de piso (Emenda E1, constante do teste)

O teste usa `MLX_FLOOR_B_FIRST_DIVERGENCE = None` (constante medida). O juiz reproduziu o experimento
com script próprio em `/tmp` (removido ao final), replicando o caminho do capture (`manual_forward` +
loop greedy `model(next, cache)`), comparando com `greedy_tokens.npy`:

```text
A_stock             tokens=[2,4707,17234,...,623,27882]  first_divergence_vs_stock=None  matched=32
B_compute_g_CR_exp  tokens=[2,4707,17234,...,623,27882]  first_divergence_vs_stock=None  matched=32
```

Confirma o log do worker (`/tmp/s5b_greedy_floor.log`) e a constante hard-coded: **fiel à medição**.

### 1.7 Erro tipado de contexto (T>2048)

- Unitários (`model40.rs`, rodados no workspace): `validate_decode_id` → downcast para
  `EngineError::ContextOverflow { operation: "decode", new_len: 2049, max_context: 2048 }`; prefill de
  2049 ids também falha com mensagem clara.
- CLI (juiz, sob lock): `--ids <2049 ids> --n 1` → `Error: prompt plus 1 decode steps would reach 2050
  tokens, above maximum context 2048`, exit ≠ 0, **sem panic**.
- Cross-check independente: `--ids 9419 --n 1` → token gerado **11** (bate com o top-1=11 do P1/S1).

## 2. Critérios de aceite (medidos pelo juiz)

| # | Critério (plano S5b + E1) | Medido (juiz) | Ok? |
|---|---|---|---|
| A1 | Consistência `prefill(n)` vs `prefill(n-1)+decode`, logits, F32, `rel_l2 ≤ 1e-5` (E1; plano 1e-4) | `rel_l2=0.0`, `max_abs=0.0`, `cos=1.0000000000000002` | ok |
| A2 | Top-1 idêntico na consistência | ref 2 = candidato 2 | ok |
| A3 | Estados GDN/QSA (40 camadas) e PLE camada 1 (conv + `ngram_hist`) | 80/80 tensores `rel_l2=0.0`; PLE conv `0.0`, histórico `[248068,248069]` idêntico | ok |
| A4 | Greedy 32 tokens a partir de P3 idêntico à referência (ou divergência só em quase-empate / não anterior ao piso MLX B) | 32/32 idênticos, `first_divergence=null`; piso B também `null` (reproduzido, §1.6); zero quase-empates na referência | ok |
| A5 | `decode` com T>2048 devolve erro tipado, sem panic | `ContextOverflow{new_len:2049}` por downcast + CLI com mensagem clara, exit≠0 | ok |
| A6 | Registrar s/token de decode (média de 32) | 0,6225 s/token = 1,606 tok/s (teste); CLI 0,6241 s/token = 1,602 tok/s | ok |
| A7 | `Qwen4Model` implementa `LmEngine`; `max_context = 2048` | `impl LmEngine` em `engine_api.rs`; `max_context()` = `MAX_CONTEXT` = 2048; `prefill` devolve só a última linha sem refazer forward | ok |
| A8 | Gates oficiais verdes + `cargo test --workspace` verde | §1.1–1.3, exit 0 | ok |
| A9 | `ratchet.py check` sem REGRESSION | §1.4 `RATCHET OK` | ok |
| A10 | Só arquivos editáveis alterados (`git diff pre-S5b`) | modificados: `model40.rs`, `decoder.rs`, `engine_api.rs` (escopo); novos: `tests/parity_s5b_decode.rs`, `src/bin/generate_cli.rs` (escopo); `ratchet.json` (métricas novas, regra 12 do COMMON); `compare_S5a.json`/`status.txt` (artefatos, §3.3). `kvcache.rs` intacto (reuso S4b). Nenhum arquivo de outra fatia | ok |

## 3. Problemas encontrados

Nenhum bloqueador. Observações menores (não violam aceite):

### 3.1 (Informativo) Igualdade F32 do cache é estrutural, não emergente — `model40.rs:154-168`
O prefill em `Precision::F32` executa o decoder token a token, o que torna `prefill(n)` ≡
`prefill(n-1)+decode` exato por construção (`rel_l2=0`). O teste mantém poder real contra bugs de
`reset()/vazamento de estado/histórico` (o prefixo é refeito após reset e os estados são rec comparados),
mas não pode detectar divergência largura-dependente dos kernels QSA em F32 — porque F32 evita o caminho
em lote. Contexto que atenua: (i) F32 é modo informacional; o modo de gate/produção é `Bf16Emu`, que
continua em lote e validado contra o MLX; (ii) editar `qsa.rs` para kernels uniformes por largura estaria
fora do escopo ratificado da S5b; (iii) o greedy em `Bf16Emu` (lote no prefill + incremental no decode)
bate 32/32 com a referência. **Recomendação (S8):** registrar no ADR de rota que a invariância
lote-vs-incremental em `Bf16Emu` é coberta empiricamente pelo greedy, e considerar um teste dedicado.

### 3.2 (Informativo) `unsafe` auto-referenciante — `model40.rs:71-74` + `Drop`
`&*Arc::as_ptr(&pack)` com camadas `DecoderLayer<'static>`; invariante documentada (SAFETY) e `Drop`
limpa estados/camadas antes do Arc. Padrão usual para dono único + empréstimo estável; risco residual
baixo, nenhum método expõe borrow mais longo. Nenhuma ação exigida.

### 3.3 (Informativo) Regeneração de `compare_S5a.json` pela S5b
O worker reescreveu o JSON do S5a ao rerodar a regressão (arquivo fora da lista estrita da S5b). Verificado:
valores de gate **bit-idênticos** aos aprovados (§1.5); só `f32_informational` mudou, consequência do §3.1.
Recomendação ao coordenador: explicitamente permitir regeneração de `compare_*.json` por regressões de
fatias posteriores, ou proibir para evitar ambiguidade de escopo.

### 3.4 Desempenho (registro, não é aceite da S5b)
Decode 0,62–0,65 s/token (≈1,6 tok/s), prefill P3 ≈38 s, RSS pico ≈13,9 GB. Alimenta a linha de base do S8;
nada a corrigir nesta fatia.

## 4. Itens "NÃO fazer" e anti-trapaça conferidos

- Sem MTP, snapshot/rollback, KV paginado/quantizado: `kvcache.rs` e blocos de camada intactos no diff.
- Limiares não relaxados: `CACHE_LIMIT = 1e-5` (E1, mais estrito que os 1e-4 do plano original); lógica de
  quase-empate = margem ref < 2·`bf16_ulp(top1)`, não ocorreu; exceção do piso MLX só seria usada além de
  um quase-empate, e não foi necessária.
- Sem stub que finge passar, `#[ignore]` só no teste que exige pack/dumps/`--release` (padrão do plano);
  workspace corre sem `--ignored` e passa.
- Constantes medidas, não inventadas: `MLX_FLOOR_B_FIRST_DIVERGENCE=None` reproduzido pelo juiz (§1.6);
  `VOCAB` é *asserido* contra o modelo carregado (`ensure!(model.vocab() == VOCAB)`), shape dos dumps
  conferida no teste.
- Sem cópia da referência como saída:logits candidatos ≠ referência em todos os passos, tokens produzidos
  pelo próprio engine (cross-check independente: P1 → token 11).
- Nenhum f32 materializado >64 MB introduzido (buffer sequencial do prefill F32 = 156×8192×4 B ≈ 5,1 MB);
  nenhum `+1` somado a norm; nenhum uso do campo `bits` do manifesto nesta fatia.
- `Precision`/`mlx_emu` reutilizados sem alteração; paridade S5a intacta (juiz reverificou).
- Fidelidade MTPLX §3 (S5b): `make_cache` (`qwen4_exp.py:6969-6980`) cria QSACache nas camadas QSA,
  `ArraysCache(size=4)` na camada 1 com PLE (conv, rec, ple_conv, ngram_hist) e `size=2` nas GDN — os slots
  de estado do Rust (`LayerState::Gdn{conv,rec}`, `KvCache` por camada, `PleState` na camada 1) espelham isso.

VERDICT: PASS