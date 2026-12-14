# IDXa — indexer QSA: oráculo CPU, spec e cap configurável

Modelo worker: DeepSeek V4.1 Flash (Freebuff), na sessão do coordenador, em vez de um worker Orca.

## O que foi entregue

1. **Spec** `docs/tasks/IDXa-spec-indexer-qsa.md`: parâmetros do pack, fluxo de pooling e seleção, interface Rust, buffers propostos para a IDXb, fallback e regra do cap.
2. **Oráculo CPU** `engine/crates/model/src/qsa_indexer.rs` (novo, 6 testes):
   - `IndexerConfig` com os valores do `config.json` (4 cabeças de consulta, 1 de chave, 128 de dimensão, orçamento 2048, razão 4 → `block_topk = 512`, RoPE parcial de 64 dims com θ = 1e7);
   - `round_bf16` (arredondamento para o par mais próximo), `prepare_blocks` (média em f32 → bf16 → RMSNorm → RoPE na posição do início do bloco) e `select_blocks` (pontuação `sum(max(q·k,0))/sqrt(head_dim)`, máscara de blocos futuros, top-k com desempate por menor índice, ids em ordem crescente e `block_valid` por linha);
   - `needs_selection`: denso == esparso quando `blocos <= block_topk`.
3. **Cap configurável** (`engine/crates/server/src/engine_thread.rs`): `ContextCap` lê `LLMH_KV_CAP` e `LLMH_QSA_INDEXER`. Pedido acima de 2.048 sem indexer é recusado no arranque com mensagem que diz o que ligar. Com o indexer ligado, o efetivo continua preso a `KERNEL_CONTEXT_LIMIT` (2.048) até a IDXb, com aviso no log. `/health` passa a publicar `context_limit`, `kv_cap_requested`, `indexer` e `indexer_block_topk`.

## Verificado

- `cargo test --release -p model qsa_indexer`: **6 passed**. Inclui média + norma + RoPE conferidos à mão, RoPE que gira só as primeiras dimensões, desempate por índice, máscara de bloco futuro, bloco mais parecido escolhido primeiro e a regra denso == esparso (512 blocos).
- `cargo test --release -p server --lib context_cap`: **4 passed** (padrão, recusa sem indexer, efetivo preso ao teto do kernel, valores inválidos).
- `cargo test --release -p server --test api_mock`: **7 passed**, com o `/health` novo.
- `cargo test --release -p model --test idxa_indexer_parity`: **1 passed**, com as duas capturas MLX (tabela acima).
- `cargo test --workspace`: **75 suítes ok, 0 falhas**.
- `python3 docs/tasks/_runner/ratchet.py check`: **RATCHET OK**.
- Servidor real, com o pack e `LLMH_BACKEND=metal`:
  - `LLMH_KV_CAP=8192` sem flag → `Error: LLMH_KV_CAP=8192 passa do teto atual de 2048 tokens e o indexer QSA está desligado. Ligue com LLMH_QSA_INDEXER=1 (trilha T-IDX) ou reduza o cap.` e o processo não sobe.
  - `LLMH_KV_CAP=8192 LLMH_QSA_INDEXER=1` → sobe com `aviso: LLMH_KV_CAP=8192 limitado a 2048 tokens (teto do kernel até a IDXb)`.

## Paridade contra a referência MLX (fechada)

`engine/scripts/capture_idxa_indexer.py` roda as **próprias funções** do `qwen4_exp.py` (`QSAIndexer._pool_keys_eager` e `_select_eager`, MLX 0.32.2, pesos determinísticos, caminho denso) e grava entradas e saídas em `.npy` em `docs/tasks/TASK-003-artifacts/capture_idxa{,_dense}/`. O teste `engine/crates/model/tests/idxa_indexer_parity.rs` compara o oráculo contra essas capturas.

| caso | blocos | top_k | pooled rel_l2 | max_abs | seleção |
|---|---:|---:|---:|---:|---|
| acima do orçamento (2.052 tokens) | 513 | 512 | 3,008e-3 | 3,125e-2 | **idêntica** (512/512, nenhum faltando ou sobrando) |
| denso (64 tokens) | 16 | 16 | 2,961e-3 | 1,562e-2 | **idêntica** (16/16) |

O resíduo do pooling tem causa medida, não é erro de conta: o `nn.RMSNorm` do MLX calcula em bf16 quando a entrada é bf16. Rodei a norma da referência contra a mesma conta em f32 e a diferença entre as duas é **2,7e-3 (rel)** — o mesmo tamanho do resíduo do oráculo. O oráculo usa f32 de propósito: bit-exatidão com a referência obrigaria a copiar a perda de precisão dela. O piso do teste é 1e-2 (o mesmo do gate de camada contra o MLX) e a **lista de blocos**, que é o que o motor consome, é comparada exata — e bateu nas duas capturas, inclusive quando 513 blocos precisam caber em 512.

O teste roda com o `cargo test --workspace` normal (as capturas estão no repositório).

## O que não foi verificado
- **Kernels de GPU** e **atenção esparsa:** não existem. O cap efetivo continua 2.048, então o servidor não aceita contexto longo novo.
- **TTFT 8K/32K:** continua n/d.

## Riscos para a IDXb

1. O oráculo usa `f32` em toda a conta e converte para bf16 nos mesmos pontos da referência; se o kernel usar bf16 no acumulador, a paridade com este oráculo vai divergir. O gate precisa fixar o acumulador em f32.
2. O desempate `- bloco * 1e-12` é sensível: dois blocos com pontuação idêntica só se separam por ele. Um top-k ingênuo no kernel devolve ordem diferente da referência.
3. `needs_selection` é a chave para não regredir o que já passa: qualquer caminho novo tem de continuar bit-exato com `blocos <= block_topk`.
4. O `block_valid` existe porque as primeiras posições não têm blocos suficientes. A atenção esparsa tem de tratar esses slots como ausentes, não como bloco 0.

## Arquivos

- `docs/tasks/IDXa-spec-indexer-qsa.md` (novo)
- `engine/crates/model/src/qsa_indexer.rs` (novo), `engine/crates/model/src/lib.rs`
- `engine/crates/server/src/engine_thread.rs`, `engine/crates/server/src/lib.rs`
- `engine/crates/server/tests/api_mock.rs`
