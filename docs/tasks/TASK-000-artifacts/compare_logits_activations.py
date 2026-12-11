#!/usr/bin/env python3
"""
Script neutro de comparação de logits/ativações (TASK-000 item 13) — CORRIGIDO.

Métricas:
- KL divergence (logits) — log-softmax estável
- Top-1 accuracy / agreement (logits)
- Top-k agreement (interseção de conjuntos, não posição a posição)
- Erro relativo **por bloco do modelo** (embed+PLE, GDN, QSA, MoE, HC, lm_head)
- Cosine similarity por bloco do modelo

Engine-agnostic: aceita arrays NumPy/MLX/PyTorch/JAX via __array__ protocol.
Suporta bf16 (cast para fp32).

Formato esperado de dump MTPLX (.npz):
  - Obrigatório: 'logits' [B, S, V] ou [S, V]
  - Opcional: 'activations.{nome_da_ativacao}' [B, S, ...] ou [S, ...]
    Exemplo: 'activations.gdn_in_proj', 'activations.qsa_qkv.layer0', etc.
    O prefixo 'activations.' é removido para obter o nome da ativação.
    Nomes com '.layerN' são mapeados para o bloco do modelo correspondente
    com layer_idx=N (ex: 'gdn_in_proj.layer0' -> bloco GDN layer_idx=0).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

ArrayLike = Union[np.ndarray, "mx.array", "torch.Tensor", "jax.Array"]


def to_numpy(x: ArrayLike) -> np.ndarray:
    """Converte qualquer array-like para NumPy fp32 (suporta bf16)."""
    # MLX
    if hasattr(x, "__array__"):
        try:
            import mlx.core as mx
            if isinstance(x, mx.array):
                if x.dtype == mx.bfloat16:
                    return x.astype(mx.float32).__array__()
                return x.__array__().astype(np.float32)
        except ImportError:
            pass
        arr = np.asarray(x)
        return arr.astype(np.float32)
    # PyTorch
    if hasattr(x, "numpy"):
        try:
            import torch
            if isinstance(x, torch.Tensor):
                return x.detach().cpu().to(torch.float32).numpy()
        except ImportError:
            pass
        return np.asarray(x, dtype=np.float32)
    # JAX
    if hasattr(x, "__dlpack__"):
        return np.from_dlpack(x).astype(np.float32)
    # Fallback
    return np.asarray(x, dtype=np.float32)


def log_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Log-softmax numericamente estável."""
    x_max = np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x - x_max)
    sum_exp = np.sum(exp_x, axis=axis, keepdims=True)
    return x - x_max - np.log(sum_exp + 1e-12)


def kl_divergence(p_logits: ArrayLike, q_logits: ArrayLike, axis: int = -1) -> np.ndarray:
    """
    KL(P || Q) onde P=referência, Q=candidato.
    Ambos em logits (não normalizados). Aplica log-softmax internamente.
    Retorna array shape [..., S] (reduzido sobre vocab).
    """
    p = to_numpy(p_logits)
    q = to_numpy(q_logits)

    log_p = log_softmax(p, axis=axis)
    log_q = log_softmax(q, axis=axis)

    p_softmax = np.exp(log_p)
    kl = np.sum(p_softmax * (log_p - log_q), axis=axis)
    return kl


def top1_agreement(ref_logits: ArrayLike, cand_logits: ArrayLike, axis: int = -1) -> np.ndarray:
    """
    Top-1 agreement: 1.0 se argmax igual, 0.0 caso contrário.
    Retorna array shape [...] (reduzido sobre vocab e axis).
    """
    ref = to_numpy(ref_logits)
    cand = to_numpy(cand_logits)

    ref_top1 = np.argmax(ref, axis=axis)
    cand_top1 = np.argmax(cand, axis=axis)

    return (ref_top1 == cand_top1).astype(np.float32)


def topk_agreement(ref_logits: ArrayLike, cand_logits: ArrayLike, k: int = 5, axis: int = -1) -> np.ndarray:
    """
    Top-k overlap: interseção de conjuntos (não posição a posição).
    Retorna array shape [...].
    """
    ref = to_numpy(ref_logits)
    cand = to_numpy(cand_logits)

    # Top-k indices via argsort (descending)
    ref_topk = np.argsort(ref, axis=axis)[..., ::-1][..., :k]
    cand_topk = np.argsort(cand, axis=axis)[..., ::-1][..., :k]

    # Interseção de conjuntos por posição
    overlap = np.zeros(ref.shape[:-1], dtype=np.float32)
    for idx in np.ndindex(ref.shape[:-1]):
        ref_set = set(ref_topk[idx])
        cand_set = set(cand_topk[idx])
        overlap[idx] = len(ref_set & cand_set) / k

    return overlap


def relative_error_per_model_block(
    ref: ArrayLike,
    cand: ArrayLike,
    layer_type: str,
    layer_idx: int = 0,
) -> Dict[str, float]:
    """
    Erro relativo por bloco do modelo.
    
    Blocos do modelo:
    - embed+PLE: embedding + PLE projection
    - GDN: linear_attn (in_proj, conv, delta_update, out_proj)
    - QSA: full_attn (qkv, indexer, attention, o_proj)
    - MoE: gate, gate_up, down, shared_expert
    - HC: read, write (2 por camada)
    - lm_head: final projection
    """
    ref_np = to_numpy(ref)
    cand_np = to_numpy(cand)

    if ref_np.shape != cand_np.shape:
        raise ValueError(f"Shape mismatch: {ref_np.shape} vs {cand_np.shape}")

    # Erro relativo: ||ref - cand|| / ||ref||
    diff = ref_np - cand_np
    ref_norm = np.linalg.norm(ref_np)
    diff_norm = np.linalg.norm(diff)
    
    rel_error = diff_norm / (ref_norm + 1e-12) if ref_norm > 1e-12 else 0.0
    abs_max_error = float(np.max(np.abs(diff)))
    
    # Cosine similarity
    dot = np.sum(ref_np * cand_np)
    cand_norm = np.linalg.norm(cand_np)
    cos_sim = dot / (ref_norm * cand_norm + 1e-12) if (ref_norm > 1e-12 and cand_norm > 1e-12) else 1.0

    return {
        f"{layer_type}_layer{layer_idx}_rel_error": float(rel_error),
        f"{layer_type}_layer{layer_idx}_abs_max_error": abs_max_error,
        f"{layer_type}_layer{layer_idx}_cosine_sim": float(cos_sim),
    }


# Mapeamento de nomes base de ativação para blocos do modelo
# A chave é o nome base (sem .layerN)
ACTIVATION_BASE_TO_BLOCK = {
    "embed": "embed+PLE",
    "ple_proj": "embed+PLE",
    "gdn_in_proj": "GDN",
    "gdn_conv": "GDN",
    "gdn_delta": "GDN",
    "gdn_out_proj": "GDN",
    "qsa_qkv": "QSA",
    "qsa_indexer": "QSA",
    "qsa_attention": "QSA",
    "qsa_o_proj": "QSA",
    "moe_gate": "MoE",
    "moe_gate_up": "MoE",
    "moe_down": "MoE",
    "shared_expert": "MoE",
    "hc_read": "HC",
    "hc_write": "HC",
    "lm_head": "lm_head",
}


def _parse_activation_key(key: str) -> tuple[str, int]:
    """
    Parse activation key like 'activations.gdn_in_proj.layer0' -> ('gdn_in_proj', 0).
    If no .layerN suffix, layer_idx = 0.
    """
    # Remove 'activations.' prefix
    if key.startswith("activations."):
        name = key[len("activations."):]
    else:
        name = key
    
    # Check for .layerN suffix
    layer_idx = 0
    if ".layer" in name:
        parts = name.rsplit(".layer", 1)
        base_name = parts[0]
        try:
            layer_idx = int(parts[1])
        except ValueError:
            base_name = name  # not a valid layer suffix
    else:
        base_name = name
    
    return base_name, layer_idx


@dataclass
class ComparisonResult:
    """Resultado completo de uma comparação."""
    kl_divergence: np.ndarray  # [..., S]
    top1_agreement: np.ndarray  # [..., S]
    top5_agreement: np.ndarray  # [..., S]
    model_block_errors: Dict[str, float]  # erros por bloco do modelo
    summary: Dict[str, float]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kl_divergence": self.kl_divergence.tolist(),
            "top1_agreement": self.top1_agreement.tolist(),
            "top5_agreement": self.top5_agreement.tolist(),
            "model_block_errors": self.model_block_errors,
            "summary": self.summary,
        }

    def save_json(self, path: Path):
        import json
        path.write_text(json.dumps(self.to_dict(), indent=2))


def compare_logits(
    ref_logits: ArrayLike,
    cand_logits: ArrayLike,
    ref_activations: Optional[Dict[str, ArrayLike]] = None,
    cand_activations: Optional[Dict[str, ArrayLike]] = None,
) -> ComparisonResult:
    """
    Compara logits (obrigatório) e ativações por bloco do modelo (opcional).

    Args:
        ref_logits: Logits de referência [B, S, V] ou [S, V]
        cand_logits: Logits do candidato [B, S, V] ou [S, V]
        ref_activations: Dict[name -> array] ativações de referência (nomes base, sem .layerN)
        cand_activations: Dict[name -> array] ativações do candidato (nomes base, sem .layerN)

    Returns:
        ComparisonResult com todas as métricas
    """
    # Logits metrics
    kl = kl_divergence(ref_logits, cand_logits)
    top1 = top1_agreement(ref_logits, cand_logits)
    top5 = topk_agreement(ref_logits, cand_logits, k=5)

    # Activation metrics (por bloco do modelo)
    model_block_errors = {}
    if ref_activations and cand_activations:
        for name in ref_activations:
            if name in cand_activations:
                base_name, layer_idx = _parse_activation_key(name)
                layer_type = ACTIVATION_BASE_TO_BLOCK.get(base_name, "unknown")
                errors = relative_error_per_model_block(
                    ref_activations[name],
                    cand_activations[name],
                    layer_type,
                    layer_idx,
                )
                model_block_errors.update(errors)

    # Summary
    summary = {
        "kl_mean": float(np.mean(kl)),
        "kl_max": float(np.max(kl)),
        "kl_p99": float(np.percentile(kl, 99)),
        "top1_acc_mean": float(np.mean(top1)),
        "top1_acc_min": float(np.min(top1)),
        "top5_overlap_mean": float(np.mean(top5)),
    }

    # Add block errors to summary
    for name, val in model_block_errors.items():
        summary[name] = val

    return ComparisonResult(
        kl_divergence=kl,
        top1_agreement=top1,
        top5_agreement=top5,
        model_block_errors=model_block_errors,
        summary=summary,
    )


# ============================================================
# Loader CLI para dumps MTPLX (teacher-forced)
# ============================================================

def load_mtplx_dump(dump_path: Path) -> Dict[str, np.ndarray]:
    """
    Carrega dump teacher-forced do MTPLX.
    Formato esperado: .npz com chaves 'logits', 'activations.{nome}'
    Retorna dict com 'logits' e 'activations' (dict name->array, sem prefixo 'activations.')
    """
    data = np.load(dump_path)
    result = {"logits": None, "activations": {}}
    
    for key in data.keys():
        arr = data[key].astype(np.float32)
        if key == "logits":
            result["logits"] = arr
        elif key.startswith("activations."):
            # Remove 'activations.' prefix, keep full name including .layerN
            name = key[len("activations."):]
            result["activations"][name] = arr
        else:
            # Unknown key, store as-is (but warn)
            print(f"Aviso: chave desconhecida no dump: {key}", file=sys.stderr)
            result[key] = arr
    
    return result


def compare_from_dumps(ref_dump: Path, cand_dump: Path) -> ComparisonResult:
    """Compara dois dumps MTPLX. Funciona mesmo se só tiverem logits."""
    ref = load_mtplx_dump(ref_dump)
    cand = load_mtplx_dump(cand_dump)
    
    ref_logits = ref["logits"]
    cand_logits = cand["logits"]
    
    if ref_logits is None or cand_logits is None:
        raise ValueError("Dumps devem conter chave 'logits'")
    
    # Activations are optional
    ref_acts = ref["activations"] if ref["activations"] else None
    cand_acts = cand["activations"] if cand["activations"] else None
    
    return compare_logits(ref_logits, cand_logits, ref_acts, cand_acts)


def cli_compare(ref_dump: str, cand_dump: str, out_json: Optional[str] = None) -> int:
    """CLI para comparação de dumps."""
    try:
        result = compare_from_dumps(Path(ref_dump), Path(cand_dump))
        
        # Verificar critérios de aceite da Fase 0
        kl_ok = result.summary["kl_mean"] < 1e-3
        top1_ok = result.summary["top1_acc_mean"] >= 0.995
        rel_err_ok = all(
            v < 1e-2 for k, v in result.summary.items() 
            if k.endswith("_rel_error")
        )
        
        print(f"KL mean: {result.summary['kl_mean']:.6f} {'✓' if kl_ok else '✗'} (< 1e-3)")
        print(f"Top-1 acc: {result.summary['top1_acc_mean']:.4f} {'✓' if top1_ok else '✗'} (≥ 99.5%)")
        rel_err_max = max((v for k, v in result.summary.items() if k.endswith("_rel_error")), default=0.0)
        print(f"Rel error max: {rel_err_max:.6f} {'✓' if rel_err_ok else '✗'} (< 1e-2)")
        
        if out_json:
            result.save_json(Path(out_json))
            print(f"Resultado salvo em {out_json}")
        
        return 0 if (kl_ok and top1_ok and rel_err_ok) else 1
        
    except Exception as e:
        print(f"Erro: {e}", file=sys.stderr)
        return 1


# ============================================================
# Synthetic Unit Tests
# ============================================================

def test_kl_divergence():
    """Teste KL: idêntico -> 0; pequeno ruído -> pequeno KL."""
    np.random.seed(42)
    logits = np.random.randn(2, 10, 1000).astype(np.float32)

    # Identical
    kl = kl_divergence(logits, logits)
    assert np.allclose(kl, 0.0, atol=1e-6), f"KL identical should be 0, got {kl.max()}"

    # Small noise
    noise = np.random.randn(*logits.shape).astype(np.float32) * 0.01
    kl = kl_divergence(logits, logits + noise)
    assert np.mean(kl) < 0.01, f"KL with small noise should be small, got {np.mean(kl)}"

    # Large difference
    kl = kl_divergence(logits, -logits)
    assert np.mean(kl) > 1.0, f"KL with opposite logits should be large, got {np.mean(kl)}"

    print("✓ test_kl_divergence passed")


def test_top1_agreement():
    """Teste top-1: idêntico -> 1.0; permutado -> 0.0."""
    logits = np.array([[[10.0, 1.0, 0.5], [0.1, 8.0, 0.2]]], dtype=np.float32)

    # Identical
    acc = top1_agreement(logits, logits)
    assert np.allclose(acc, 1.0), f"Top-1 identical should be 1.0, got {acc}"

    # Swapped top-1
    swapped = logits.copy()
    swapped[0, 0] = [1.0, 10.0, 0.5]
    acc = top1_agreement(logits, swapped)
    assert acc[0, 0] == 0.0, f"Top-1 swapped should be 0.0, got {acc[0, 0]}"
    assert acc[0, 1] == 1.0, f"Top-1 unchanged should be 1.0, got {acc[0, 1]}"

    print("✓ test_top1_agreement passed")


def test_topk_agreement():
    """Teste top-k overlap (interseção de conjuntos)."""
    # ref top-3 = {0,1,2}, cand top-3 = {1,2,3} -> overlap = 2/3
    logits = np.array([[[10.0, 9.0, 8.0, 1.0, 0.5]]], dtype=np.float32)
    cand = np.array([[[1.0, 10.0, 9.0, 8.0, 0.5]]], dtype=np.float32)

    overlap = topk_agreement(logits, cand, k=3)
    assert np.isclose(overlap[0, 0], 2/3), f"Top-3 partial should be 2/3, got {overlap[0, 0]}"

    # Identical
    overlap = topk_agreement(logits, logits, k=3)
    assert np.allclose(overlap, 1.0), f"Top-3 identical should be 1.0, got {overlap}"

    # No overlap: ref top-3 = {0,1,2}, cand top-3 = {4,3,1} -> overlap only at 1
    logits2 = np.array([[[10.0, 9.0, 8.0, 1.0, 0.5, 0.1]]], dtype=np.float32)
    cand2 = np.array([[[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]]], dtype=np.float32)
    overlap = topk_agreement(logits2, cand2, k=3)
    assert overlap[0, 0] == 0.0, f"Top-3 no overlap should be 0.0, got {overlap[0, 0]}"

    print("✓ test_topk_agreement passed")


def test_relative_error_per_model_block():
    """Teste erro relativo por bloco do modelo."""
    np.random.seed(42)
    ref = np.random.randn(2, 8, 2048).astype(np.float32)
    cand = ref + np.random.randn(*ref.shape).astype(np.float32) * 0.001

    errors = relative_error_per_model_block(ref, cand, "GDN", 0)
    assert "GDN_layer0_rel_error" in errors
    assert "GDN_layer0_abs_max_error" in errors
    assert "GDN_layer0_cosine_sim" in errors
    assert errors["GDN_layer0_rel_error"] < 0.01
    assert errors["GDN_layer0_cosine_sim"] > 0.99

    print("✓ test_relative_error_per_model_block passed")


def test_compare_logits_full():
    """Teste integração completa."""
    np.random.seed(123)
    B, S, V = 2, 16, 1000

    ref_logits = np.random.randn(B, S, V).astype(np.float32)
    cand_logits = ref_logits + np.random.randn(B, S, V).astype(np.float32) * 0.01

    ref_acts = {
        "gdn_in_proj": np.random.randn(B, S, 4096).astype(np.float32),
        "qsa_qkv": np.random.randn(B, S, 6144).astype(np.float32),
        "moe_gate": np.random.randn(B, S, 512).astype(np.float32),
    }
    cand_acts = {
        "gdn_in_proj": ref_acts["gdn_in_proj"] + np.random.randn(B, S, 4096).astype(np.float32) * 0.001,
        "qsa_qkv": ref_acts["qsa_qkv"] + np.random.randn(B, S, 6144).astype(np.float32) * 0.001,
        "moe_gate": ref_acts["moe_gate"] + np.random.randn(B, S, 512).astype(np.float32) * 0.001,
    }

    result = compare_logits(ref_logits, cand_logits, ref_acts, cand_acts)

    assert result.kl_divergence.shape == (B, S)
    assert result.top1_agreement.shape == (B, S)
    assert "GDN_layer0_rel_error" in result.model_block_errors
    assert "QSA_layer0_rel_error" in result.model_block_errors
    assert "MoE_layer0_rel_error" in result.model_block_errors
    assert result.summary["kl_mean"] < 0.1
    assert result.summary["top1_acc_mean"] > 0.95

    print("✓ test_compare_logits_full passed")


def test_compare_logits_only():
    """Teste comparação só com logits (sem ativações)."""
    np.random.seed(123)
    B, S, V = 2, 16, 1000

    ref_logits = np.random.randn(B, S, V).astype(np.float32)
    cand_logits = ref_logits + np.random.randn(B, S, V).astype(np.float32) * 0.01

    result = compare_logits(ref_logits, cand_logits, None, None)

    assert result.kl_divergence.shape == (B, S)
    assert result.top1_agreement.shape == (B, S)
    assert len(result.model_block_errors) == 0
    assert result.summary["kl_mean"] < 0.1
    assert result.summary["top1_acc_mean"] > 0.95

    print("✓ test_compare_logits_only passed")


def test_activation_key_parsing():
    """Teste parsing de chaves de ativação com .layerN."""
    base, idx = _parse_activation_key("activations.gdn_in_proj.layer0")
    assert base == "gdn_in_proj" and idx == 0
    
    base, idx = _parse_activation_key("activations.gdn_in_proj.layer5")
    assert base == "gdn_in_proj" and idx == 5
    
    base, idx = _parse_activation_key("activations.qsa_qkv")
    assert base == "qsa_qkv" and idx == 0
    
    base, idx = _parse_activation_key("gdn_in_proj.layer3")
    assert base == "gdn_in_proj" and idx == 3
    
    print("✓ test_activation_key_parsing passed")


def test_mlx_bf16_support():
    """Teste suporte a bf16 do MLX."""
    try:
        import mlx.core as mx
        np.random.seed(42)
        a_np = np.random.randn(4, 8, 256).astype(np.float32)
        b_np = a_np + np.random.randn(*a_np.shape).astype(np.float32) * 1e-4

        a_mx = mx.array(a_np).astype(mx.bfloat16)
        b_mx = mx.array(b_np).astype(mx.bfloat16)

        kl = kl_divergence(a_mx, b_mx)
        assert isinstance(kl, np.ndarray)
        assert kl.shape == (4, 8)

        errors = relative_error_per_model_block(a_mx, b_mx, "GDN", 0)
        assert "GDN_layer0_rel_error" in errors

        print("✓ test_mlx_bf16_support passed")
    except ImportError:
        print("⊘ test_mlx_bf16_support skipped (MLX not available)")


def test_torch_compatibility():
    """Teste com arrays PyTorch."""
    try:
        import torch
        np.random.seed(42)
        a_np = np.random.randn(4, 8, 256).astype(np.float32)
        b_np = a_np + np.random.randn(*a_np.shape).astype(np.float32) * 1e-4

        a_t = torch.from_numpy(a_np)
        b_t = torch.from_numpy(b_np)

        kl = kl_divergence(a_t, b_t)
        assert isinstance(kl, np.ndarray)
        assert kl.shape == (4, 8)

        print("✓ test_torch_compatibility passed")
    except ImportError:
        print("⊘ test_torch_compatibility skipped (PyTorch not available)")


def run_all_tests():
    """Executa todos os testes sintéticos."""
    print("Running synthetic unit tests for compare_logits_activations.py...\n")

    test_kl_divergence()
    test_top1_agreement()
    test_topk_agreement()
    test_relative_error_per_model_block()
    test_compare_logits_full()
    test_compare_logits_only()
    test_activation_key_parsing()
    test_mlx_bf16_support()
    test_torch_compatibility()

    print("\n✅ All tests passed!")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        run_all_tests()
    elif len(sys.argv) > 2 and sys.argv[1] == "--compare":
        sys.exit(cli_compare(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None))
    else:
        print("Usage: python compare_logits_activations.py --test")
        print("       python compare_logits_activations.py --compare ref.npz cand.npz [out.json]")
        print("       (import and use compare_logits() in your code)")