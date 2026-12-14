# IDXa — SPEC do indexer QSA (T-IDX parte 1)

Status: implementada a parte de CPU (oráculo) e o cap configurável; a GPU fica para a IDXb.
Referência: `qwen4_exp.py` (classe do indexer, ~3380-3600 e ~3739-3830) e `config.json` do pack.

## 1. Por que existe

A atenção do QSA olha todo o KV visível. Isso custa `O(contexto)` por consulta. Com a janela de 65.536 tokens da V1 isso não cabe. O indexer resolve uma parte: para cada consulta, escolhe os `block_topk` **blocos** de chave mais relevantes e a atenção computa só neles.

O bloco é a unidade: `compress_ratio = 4` tokens viram 1 bloco, por média. `budget = 2048` tokens → `block_topk = budget / compress_ratio = 512` blocos.

Regra que protege o que já funciona: se `n_blocks <= block_topk`, todos os blocos visíveis cabem e a seleção não muda nada (**denso == esparso**). Até 2.048 tokens esse é o caso sempre.

## 2. Parâmetros (do `config.json` do pack)

| campo | valor |
|---|---:|
| `indexer_n_heads` | 4 |
| `indexer_kv_heads` | 1 |
| `indexer_head_dim` | 128 |
| `indexer_budget` | 2048 |
| `indexer_compress_ratio` | 4 |
| `block_topk` | 512 |
| RoPE | parcial, 64 dims, θ = 1e7 |
| `rms_norm_eps` | 1e-6 |

## 3. Fluxo

Para cada camada QSA, a cada passo:

1. `index_qk_proj` (Linear sem bias, `hidden_size → (n_heads + kv_heads) * head_dim`) produz as consultas e as chaves do indexer.
2. As chaves entram no cache cru (`raw_keys`), sem norma e sem RoPE.
3. **Pooling** dos blocos que acabaram de fechar: média dos 4 tokens em f32, volta para bf16, RMSNorm com `k_layernorm.weight`, RoPE parcial na posição do **início** do bloco.
4. **Seleção** por consulta:
   - pontuação do bloco = `sum_cabecas( max(q_h · k_bloco, 0) ) / sqrt(head_dim)`, em f32;
   - bloco futuro (`bloco >= (pos+1)/ratio`) recebe `-inf`;
   - desempate por menor índice (`- bloco * 1e-12`);
   - `k_eff = min(block_topk, n_blocos)` maiores;
   - ids em ordem crescente, com `block_valid` por linha para as primeiras posições que não têm blocos suficientes.

## 4. Interface Rust proposta

Já existe a parte de CPU em `engine/crates/model/src/qsa_indexer.rs`:

```rust
pub struct IndexerConfig { n_heads, kv_heads, head_dim, budget, compress_ratio, rms_eps, rope_theta, rotary_dim }
impl IndexerConfig { pub fn block_topk(&self) -> usize; pub fn inv_freq(&self) -> Vec<f32>; }

pub fn prepare_blocks(cfg, raw_keys: &[f32], norm_weight: &[f32], out: &mut Vec<f32>) -> Result<usize>;
pub fn select_blocks(cfg, q: &[f32], pooled: &[f32], n_blocks, pos_start, rows) -> Result<Selection>;
pub fn needs_selection(cfg, visible_blocks: usize) -> bool;

pub struct Selection { rows, top_k, block_ids: Vec<u32>, block_valid: Vec<bool> }
```

Na GPU (IDXb) os mesmos dois passos viram dois kernels:

- `k_qsa_index_pool`: 1 threadgroup por bloco; lê `raw_keys[bloco*ratio .. +ratio]`, escreve `pooled[bloco]` no formato do cache de blocos.
- `k_qsa_index_select`: 1 threadgroup por consulta; pontua até `n_blocks`, faz o top-k de `k_eff` e escreve `block_ids` + `block_valid`.
- Buffers novos no `QsaWorkspace`: `pooled` (`[max_blocks, head_dim]`, bf16), `block_ids` (`[rows, block_topk]`, u32), `block_valid` (`[rows, block_topk]`, u8).
- `max_blocks = cap / compress_ratio`. Para 65.536 tokens: 16.384 blocos × 128 dims × 2 B = 4 MiB por camada. Com 10 camadas QSA: 40 MiB.
- Custo por token no decode: um pooling de 1 bloco a cada 4 tokens + uma seleção de 512 entre `n_blocks` (512 × 128 × 4 cabeças ≈ 262 mil MACs). É barato perto da atenção que evita.

## 5. Fallback e cap

- `contexto <= 2048`: `needs_selection` é falso, o motor usa a máscara causal de hoje. Comportamento bit-exato preservado.
- `LLMH_KV_CAP=<n>` pede o teto. Acima de 2.048 exige `LLMH_QSA_INDEXER=1`; sem a flag o servidor **recusa no arranque** com erro que diz o que ligar.
- Com a flag ligada, o efetivo continua preso a 2.048 (`KERNEL_CONTEXT_LIMIT`) até a IDXb alocar cache além disso. `/health` publica `context_limit`, `kv_cap_requested`, `indexer` e `indexer_block_topk`, então a diferença fica visível e não vira surpresa.

## 6. O que falta para liberar contexto longo (IDXb)

1. Alocar o cache da QSA por `cap / compress_ratio` blocos e levantar `MAX_KV_CAP`.
2. Kernels de pooling e de seleção, com paridade contra este oráculo em T0/T1.
3. Atenção esparsa: consumir `block_ids`/`block_valid` com softmax online, sem materializar a máscara.
4. Gate de 8K e 32K contra o MTPLX, com o piso medido à maneira da E1.
