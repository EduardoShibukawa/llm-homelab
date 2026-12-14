# IDXb — indexer QSA na GPU (parte 1: pooling e seleção)

Modelo worker: DeepSeek V4.1 Flash (Freebuff), na sessão do coordenador.

## O que foi entregue

- `engine/crates/gpu/kernels/k_index.metal` com três kernels:
  - `k_index_pool`: um thread por bloco. Média dos `ratio` tokens em f32, arredonda para bf16, RMSNorm com `norm_weight`, RoPE parcial na posição do início do bloco, arredonda de novo.
  - `k_index_score`: um thread por (consulta, bloco). Soma `max(q·k, 0)` sobre as 4 cabeças, divide por `sqrt(head_dim)`, mascara blocos futuros com `-inf` e aplica o desempate `-bloco * 1e-12`.
  - `k_index_topk`: um thread por consulta. Insere em ordem decrescente, corta em `top_k = min(512, n_blocos)` e devolve os ids em ordem cronológica com flags de validade.
- `engine/crates/gpu/src/k_index.rs`: wrappers (`pool_blocks`, `score_blocks`, `topk_blocks`), `IndexDims` e as `PipelineKey`. O arquivo entra na biblioteca única por `metal_engine::kernel_source` e o teste `combined_source_has_every_decode_kernel_once` passa a exigir os três kernels.
- `engine/crates/gpu/tests/idxb_indexer.rs`: paridade contra o oráculo CPU e contra as capturas do MLX.

## Verificado

| caso | blocos | top_k | GPU × oráculo | GPU × MLX | seleção |
|---|---:|---:|---:|---:|---|
| acima do orçamento | 513 | 512 | 5,055e-5 | 3,009e-3 | **idêntica** (512, nenhum faltando ou sobrando) |
| denso | 16 | 16 | **0,0** | 2,961e-3 | **idêntica** (16) |

- O resíduo de 5e-5 contra o oráculo vem de `pow`/`sin`/`cos` da GPU contra `powf`/`sin_cos` do Rust. O passo de bf16 é ~4e-3, então a folga é 80×. O caso de 16 blocos sai **bit-exato** contra o oráculo.
- `cargo test --release -p gpu --test idxb_indexer`: 2 passed.
- `cargo test --workspace`: **76 suítes ok, 0 falhas**.
- `ratchet.py check`: **RATCHET OK**.

## O que NÃO foi feito (e o que isso custa)

- **Não está ligado ao motor.** Os kernels têm teste, mas nada no decode ou no prefill os chama. O cap efetivo continua 2.048.
- **É lento de propósito.** Um thread por bloco e soma sequencial, para a paridade ser comparável. Medido não foi; o custo estimado é 512 multiplicações por bloco por consulta. Para 16.384 blocos (65K de contexto) isso dá ~8,4 milhões de operações por camada por token, o que não serve para decode. Antes de ligar no motor é preciso a versão com redução por simdgroup.
- **`k_index_topk` tem teto de 512** (`MAX_TOP_K`, o tamanho do array em memória de threadgroup). As duas capturas usam 512 e 16; não testei acima.
- **Sem softmax esparsa:** os ids ainda não são consumidos por nenhuma atenção.

## Armadilhas encontradas (para não repetir)

1. `block`, `half` e `position` são **palavras reservadas** no Metal. Usar essas palavras como variável quebra a compilação com "cannot combine with previous 'type-name' declaration specifier". Renomeei para `blk`, `rot_half` e `block_start`/`query_pos`.
2. Compilar o fonte combinado com `xcrun metal` fora do projeto dá erro em kernels alheios (espaços de endereço) que **não** aparecem no `PipelineCache`. Só o compilador do projeto é referência.
3. `include_str!` do kernel não força recompilação do binário de teste em todos os casos; um `touch` no `.rs` do módulo resolve.

## Próximo passo

1. Versão paralela dos kernels (redução por simdgroup no pooling e na pontuação; top-k por partes), com a mesma paridade. Sem isso, ligar no motor deixa o decode lento.
2. Ligar no `metal_engine`: alocar o cache por blocos (`cap / ratio`), chamar pool+score+topk por camada QSA e passar as listas para a atenção.
3. Atenção esparsa consumindo `block_ids`/`block_valid`.
4. Gate de 8K/32K contra o MTPLX.
