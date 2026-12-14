# IDXb — indexer QSA na GPU (pooling, seleção, top-k paralelo e ligação no pack)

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
- `cargo test --release -p gpu --test idxb_indexer`: 5 passed (paridade das capturas, compilação das pipelines, teste de 16K nos dois caminhos do top-k, preparação das consultas e separação q/k).
- `cargo test --release -p gpu --test idxb_pack`: 1 passed (cadeia inteira com os pesos da camada 11).
- `cargo test --workspace`: **77 suítes ok, 0 falhas**.
- `ratchet.py check`: **RATCHET OK**.

## Top-k paralelo (segunda parte da fatia)

O gargalo real era o top-k: um thread por linha fazia `n_blocos × top_k` comparações em série. O `k_index_topk_parallel` usa um threadgroup de 256 threads por consulta:

1. conta os blocos válidos (redução por `simd_sum`);
2. acha o corte por busca binária na chave monotônica do f32 (32 rodadas de contagem paralela);
3. sem empate, cada thread reivindica as vagas do seu pedaço em paralelo; com empate no corte, o thread 0 escolhe por (chave desc, id asc), que é o desempate da referência;
4. ordena os ids e corta em `top_k`.

Medido em 16.384 blocos (o tamanho de 65K de contexto), `top_k = 512`, um threadgroup:

| dados | serial | paralelo | ganho | ids |
|---|---:|---:|---:|---|
| pontuações distintas (caso normal) | 5,821 ms | **0,508 ms** | 11,5× | idênticos |
| pontuações empatadas (força o caminho do desempate) | 111,697 ms | **0,220 ms** | 508× | idênticos |

O pooling e a pontuação já eram paralelos por bloco (um thread por bloco, até 16 mil threads), então ficaram como estavam: a ordem da soma é a do oráculo e a paridade continua exata.

## Ligação no motor (preparação das consultas e pesos do pack)

A consulta do indexer também precisa de RMSNorm por cabeça e RoPE parcial na posição. Isso só existia no `qwen4_exp.py`; agora existe em dois lugares, ambos provados contra a referência:

- `model::qsa_indexer::prepare_queries` (oráculo CPU);
- `k_index_prepare` (GPU, um thread por `(linha, cabeça)`).

Para provar, `engine/scripts/capture_idxa_indexer.py` passou a salvar `q_raw` (saída crua da projeção), `q_norm_weight` e `q_prepared` (saída de `_prepare_queries_plain`). Paridade medida:

| caminho | 513 blocos | 16 blocos |
|---|---:|---:|
| CPU × MLX | 7,2e-6 | 2,8e-7 |
| GPU × MLX | 9,0e-6 | 3,4e-7 |
| GPU × CPU | 5,3e-6 | 2,2e-7 |

Pesos e cadeia no pack real (`tests/idxb_pack.rs`, camada 11, `index_qk_proj` q4/g64 + duas normas bf16): `IndexerWeights::open` lê sem cópia, `project_qk` faz a projeção em lote e o `k_index_split_qk` separa consultas e chaves. Com 64 tokens (16 blocos), contra o oráculo alimentado pela mesma projeção desquantizada na CPU:

- projeção GPU×CPU **4,671e-3** (é o erro da quantização q4, não do kernel);
- consulta preparada **3,481e-7**;
- blocos pooled **0,0** (exato);
- seleção: **0 de 64 linhas diferentes**.

O peso da norma passou a viajar em bf16 até o kernel (`k_index_pool` e `k_index_prepare` leem `ushort`), porque é assim que ele está no pack. Converter para f32 na CPU antes custaria uma cópia por camada e não mudaria nada.

## O que NÃO foi feito (e o que isso custa)

- **Não está ligado ao motor.** Os kernels têm teste, mas nada no decode ou no prefill os chama. O cap efetivo continua 2.048.
- **Pooling e pontuação continuam com soma sequencial por thread.** É o que mantém a paridade exata com o oráculo, e a paralelização já vem do número de threads (uma por bloco). Não medi o custo deles em 16K; o top-k, que era o gargalo, está resolvido.
- **`k_index_topk` tem teto de 512** (`MAX_TOP_K`, o tamanho do array em memória de threadgroup). As duas capturas usam 512 e 16; não testei acima.
- **Sem softmax esparsa:** os ids ainda não são consumidos por nenhuma atenção.

## Armadilhas encontradas (para não repetir)

1. `block`, `half` e `position` são **palavras reservadas** no Metal. Usar essas palavras como variável quebra a compilação com "cannot combine with previous 'type-name' declaration specifier". Renomeei para `blk`, `rot_half` e `block_start`/`query_pos`.
2. Compilar o fonte combinado com `xcrun metal` fora do projeto dá erro em kernels alheios (espaços de endereço) que **não** aparecem no `PipelineCache`. Só o compilador do projeto é referência.
3. `include_str!` do kernel não força recompilação do binário de teste em todos os casos; um `touch` no `.rs` do módulo resolve.

## Próximo passo

1. Ligar no `metal_engine`: alocar o cache de chaves cruas e de blocos (`cap / ratio`) por camada QSA, chamar `project_qk` + `k_index_prepare` + pool + score + topk no passo de decode e guardar a lista por consulta.
2. Atenção esparsa consumindo `block_ids`/`block_valid` (e a cauda incompleta).
3. Gate de 8K/32K contra o MTPLX.
