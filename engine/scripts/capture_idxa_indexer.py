"""Captura de referência do indexer QSA (T-IDX / IDXa).

Roda as funções do próprio `qwen4_exp.py` (pooling `_pool_keys_eager` e seleção
`_select_eager`) com pesos aleatórios determinísticos e grava entradas e saídas
em `.npy`, para o teste de paridade do oráculo em Rust comparar.

Não carrega o pack de 35B: o alvo aqui é a matemática do indexer, não o modelo.
Usa o venv do MTPLX (`$MTPLX_ROOT/.venv`, padrão `~/Projetos/mtplx/.venv`).

Uso:
    ~/Projetos/mtplx/.venv/bin/python \
        engine/scripts/capture_idxa_indexer.py docs/tasks/TASK-003-artifacts
"""

import json
import os
import sys
from types import SimpleNamespace

# Caminho denso (sem flash/gather), para a saída ser a máscara de blocos.
for knob in (
    "MTPLX_QSA_FLASH",
    "MTPLX_QSA_GATHER",
    "MTPLX_QSA_GATHER_DECODE",
    "MTPLX_QSA_LARGE_PREFILL",
):
    os.environ[knob] = "0"

MTPLX_ROOT = os.environ.get("MTPLX_ROOT", os.path.expanduser("~/Projetos/mtplx"))
sys.path.insert(0, MTPLX_ROOT)

import mlx.core as mx
import numpy as np

from mtplx.models.qwen4_exp import QSAIndexer, QSACache

RATIO = 4
HEAD_DIM = 128
N_HEADS = 4
BUDGET = 2048
SEED = 7

# Dois casos: um acima do orçamento (513 blocos > block_topk 512, então a
# seleção precisa descartar um) e o regime denso, sem descarte.
CASES = {"capture_idxa": 2052, "capture_idxa_dense": 64}


def build_args() -> SimpleNamespace:
    return SimpleNamespace(
        hidden_size=2048,
        rms_norm_eps=1e-6,
        rotary_dim=64,
        rope_theta=10_000_000.0,
        rope_parameters={"rope_theta": 10_000_000.0, "rope_type": "default"},
        mrope_section=None,
        mrope_interleaved=False,
        indexer_n_heads=N_HEADS,
        indexer_kv_heads=1,
        indexer_head_dim=HEAD_DIM,
        indexer_budget=BUDGET,
        indexer_compress_ratio=RATIO,
    )


def build_indexer(args: SimpleNamespace) -> QSAIndexer:
    indexer = QSAIndexer(args)
    mx.random.seed(SEED)
    indexer.index_qk_proj.weight = (
        mx.random.normal(indexer.index_qk_proj.weight.shape).astype(mx.bfloat16) * 0.05
    )
    indexer.k_layernorm.weight = mx.random.uniform(
        low=0.5, high=1.5, shape=indexer.k_layernorm.weight.shape
    ).astype(mx.bfloat16)
    return indexer


def to_f32(array) -> np.ndarray:
    """bf16 do MLX não converte direto para numpy: passa por float32 primeiro."""
    return np.array(array.astype(mx.float32), dtype=np.float32)


def save(out_dir: str, name: str, array: np.ndarray) -> None:
    np.save(os.path.join(out_dir, name + ".npy"), array)
    print(f"  {name}.npy {array.shape}")


def run_case(args: SimpleNamespace, tokens: int, out_dir: str) -> None:
    pos_start = tokens - 1  # uma consulta no fim do prompt
    indexer = build_indexer(args)
    mx.random.seed(SEED + tokens)
    nb_total = tokens // RATIO
    # Chaves cruas: saída da projeção de chave do indexer, sem norma e sem RoPE.
    keys = (mx.random.normal((1, nb_total, RATIO, HEAD_DIM)).astype(mx.float32) * 0.1)
    keys = keys.astype(mx.bfloat16)

    pooled = indexer._pool_keys_eager(keys, 0, nb_total)
    mx.eval(pooled)

    cache = QSACache(RATIO)
    cache.pooled = pooled
    cache.pooled_len = nb_total

    # Consulta já preparada (norma + RoPE), como o motor entrega à seleção.
    q = (mx.random.normal((1, 1, N_HEADS, HEAD_DIM)) * 0.1).astype(mx.bfloat16)

    mask = indexer._select_eager(q, pos_start, cache, pooled, tokens)
    mask = np.array(mask, dtype=bool).reshape(1, tokens)

    # O caminho denso devolve [S, total] em tokens; blocos completos visíveis
    # têm um bit por bloco. Reconstruímos os ids para comparar com o oráculo.
    nb_visible = (pos_start + 1) // RATIO
    block_mask = mask[0, : nb_visible * RATIO].reshape(nb_visible, RATIO)
    selected = [i for i in range(nb_visible) if bool(block_mask[i].all())]
    print(f"  pos {pos_start}: {len(selected)} blocos de {nb_visible} (top_k {min(BUDGET // RATIO, nb_total)})")

    save(out_dir, "raw_keys", to_f32(keys).reshape(tokens, HEAD_DIM))
    save(out_dir, "norm_weight", to_f32(indexer.k_layernorm.weight).reshape(-1))
    save(out_dir, "q", to_f32(q).reshape(N_HEADS * HEAD_DIM))
    # Consulta crua (saída de index_qk_proj) e o peso da norma, para provar a
    # preparação (norma + RoPE) contra a referência.
    q_raw = (mx.random.normal((1, 1, N_HEADS, HEAD_DIM)) * 0.1).astype(mx.bfloat16)
    save(out_dir, "q_raw", to_f32(q_raw).reshape(N_HEADS * HEAD_DIM))
    save(out_dir, "q_norm_weight", to_f32(indexer.q_layernorm.weight).reshape(-1))
    prepared = indexer._prepare_queries_plain(q_raw, pos_start)
    mx.eval(prepared)
    save(out_dir, "q_prepared", to_f32(prepared).reshape(N_HEADS * HEAD_DIM))
    save(out_dir, "pooled", to_f32(pooled).reshape(nb_total, HEAD_DIM))
    save(out_dir, "selected_ids", np.array(selected, dtype=np.int64).reshape(-1))

    meta = {
        "source": "qwen4_exp.py: QSAIndexer._pool_keys_eager + _select_eager (caminho denso)",
        "mlx_version": mx.__version__,
        "seed": SEED,
        "n_heads": N_HEADS,
        "head_dim": HEAD_DIM,
        "ratio": RATIO,
        "budget": BUDGET,
        "block_topk": BUDGET // RATIO,
        "tokens": tokens,
        "pos_start": pos_start,
        "blocks": nb_total,
        "selected": len(selected),
    }
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)
    print(f"  meta.json {meta}")


def main() -> int:
    root = sys.argv[1] if len(sys.argv) > 1 else "docs/tasks/TASK-003-artifacts"
    args = build_args()
    for name, tokens in CASES.items():
        out_dir = os.path.join(root, name)
        os.makedirs(out_dir, exist_ok=True)
        print(f"{name} ({tokens} tokens)")
        run_case(args, tokens, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
