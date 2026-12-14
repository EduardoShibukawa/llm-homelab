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
- `cargo test --workspace`: **74 suítes ok, 0 falhas**.
- `python3 docs/tasks/_runner/ratchet.py check`: **RATCHET OK**.
- Servidor real, com o pack e `LLMH_BACKEND=metal`:
  - `LLMH_KV_CAP=8192` sem flag → `Error: LLMH_KV_CAP=8192 passa do teto atual de 2048 tokens e o indexer QSA está desligado. Ligue com LLMH_QSA_INDEXER=1 (trilha T-IDX) ou reduza o cap.` e o processo não sobe.
  - `LLMH_KV_CAP=8192 LLMH_QSA_INDEXER=1` → sobe com `aviso: LLMH_KV_CAP=8192 limitado a 2048 tokens (teto do kernel até a IDXb)`.

## O que não foi verificado

- **Paridade contra `qwen4_exp.py` em dump/npy:** não rodada. O gate da spec pede uma captura MLX com prompt de 8K, e os dumps em `~/.cache/llm-homelab/dumps/v2` só têm P1/P2/P3/MTP. Sem essa captura, o oráculo está provado contra cálculo à mão e contra a leitura do código de referência, não contra números do MLX. É o primeiro item a fechar antes da IDXb.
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
