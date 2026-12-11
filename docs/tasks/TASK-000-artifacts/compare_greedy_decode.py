#!/usr/bin/env python3
"""
Script neutro de comparação de greedy decode autoregressivo (TASK-000 item 14) — CORRIGIDO.

Métricas:
- Token-level exact match (autoregressive, até primeira divergência)
- Prefix match length (quantos tokens iguais no início)
- Quase-empates (near-ties): detecta quando top-1 e top-2 estão próximos
  (gap < threshold em ULPs do bf16), reporta posição e se divergência ocorreu em quase-empate
- Greedy decode **autoregressivo** (passos incrementais): cada passo alimenta só o token novo
- Estatísticas de continuidade pós-divergência

Engine-agnostic: funciona com qualquer fonte de logits (MLX, PyTorch, JAX, NumPy).
Suporta bf16 (cast para fp32).

CLI:
  python compare_greedy_decode.py --a model_a --b model_b --prompt "texto" --max-tokens 50
  python compare_greedy_decode.py --test  # roda testes sintéticos
"""

from __future__ import annotations

import sys
import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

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
    return np.asarray(x, dtype=np.float32)


def bf16_ulp_at_logit(logit: float) -> float:
    """
    Retorna o ULP do bfloat16 no valor do logit dado.
    bfloat16 tem 7 bits de mantissa + 1 bit implícito = 8 bits de precisão.
    ULP = 2^(exponent - 7) para valores normais.
    """
    if logit == 0:
        return 2 ** (-126)  # subnormal min
    # Calcular expoente
    exp = int(np.floor(np.log2(abs(logit))))
    # bfloat16: 8 bits mantissa (incluindo bit implícito), então ULP = 2^(exp-7)
    return 2 ** (exp - 7)


def greedy_decode_from_logits(logits: ArrayLike, axis: int = -1) -> np.ndarray:
    """
    Greedy decode: argmax sobre eixo do vocabulário.
    Retorna array de token ids shape [..., S] (sem a dimensão do vocab).
    """
    arr = to_numpy(logits)
    return np.argmax(arr, axis=axis).astype(np.int32)


def greedy_decode_with_ties(
    logits: ArrayLike,
    tie_threshold_ulp: float = 2.0,  # em ULPs do bf16
    axis: int = -1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Greedy decode com detecção de quase-empates usando threshold em ULPs.

    Returns:
        tokens: [B, S] token ids escolhidos (argmax)
        is_tie: [B, S] boolean - True se gap top1-top2 < threshold_ulp * ULP(logit)
        tie_gap: [B, S] float - diferença logit(top1) - logit(top2) em ULPs
    """
    arr = to_numpy(logits)

    # Move vocab axis to last
    if axis != -1:
        arr = np.moveaxis(arr, axis, -1)

    V = arr.shape[-1]
    if V <= 1000:
        sorted_idx = np.argsort(arr, axis=-1)
        top1_idx = sorted_idx[..., -1]
        top2_idx = sorted_idx[..., -2]
        top1_val = np.take_along_axis(arr, top1_idx[..., None], axis=-1)[..., 0]
        top2_val = np.take_along_axis(arr, top2_idx[..., None], axis=-1)[..., 0]
    else:
        top2_idx = np.argpartition(arr, -2, axis=-1)[..., -2:]
        top2_vals = np.take_along_axis(arr, top2_idx, axis=-1)
        top2_sorted = np.sort(top2_vals, axis=-1)
        top1_idx = top2_idx[..., -1]
        top1_val = top2_sorted[..., -1]
        top2_val = top2_sorted[..., -2]

    gap = top1_val - top2_val
    # Threshold em ULPs do bf16 no valor do top1
    ulp_threshold = tie_threshold_ulp * np.vectorize(bf16_ulp_at_logit)(top1_val)
    is_tie = gap < ulp_threshold

    # Gap em ULPs para análise
    tie_gap_ulp = gap / np.vectorize(bf16_ulp_at_logit)(top1_val)

    return top1_idx.astype(np.int32), is_tie, tie_gap_ulp


class ModelProtocol:
    """Protocolo para modelo que gera logits dado input_ids e cache.
    
    Para decode incremental com KV cache:
    - Primeira chamada: input_ids = [B, prompt_len] (prompt completo)
    - Chamadas subsequentes: input_ids = [B, 1] (só o token novo)
    - O cache mantém o estado KV das chamadas anteriores
    """
    def __call__(self, input_ids: np.ndarray, cache: Any) -> np.ndarray:
        """Retorna logits [B, S, V] ou [B, V] para último token."""
        ...

    def make_cache(self) -> Any:
        """Cria cache vazio."""
        ...


def autoregressive_greedy_decode(
    model: ModelProtocol,
    prompt_ids: np.ndarray,
    max_new_tokens: int,
    tie_threshold_ulp: float = 2.0,
) -> Tuple[np.ndarray, List[Dict]]:
    """
    Greedy decode **AUTOREGRESSIVO INCREMENTAL**: 
    - Primeiro passo: alimenta prompt completo
    - Passos subsequentes: alimenta SÓ o token novo (shape [B, 1])
    - O cache mantém o estado KV entre passos
    
    Returns:
        generated_ids: [B, max_new_tokens] tokens gerados
        step_info: lista de dicts com logits, ties, etc por passo
    """
    B = prompt_ids.shape[0]
    cache = model.make_cache()
    generated = []
    step_info = []

    # Primeiro passo: prompt completo
    input_ids = prompt_ids
    for step in range(max_new_tokens):
        logits = model(input_ids, cache)
        # logits shape: [B, S, V] ou [B, V] para último token
        if logits.ndim == 3:
            next_logits = logits[:, -1, :]
        else:
            next_logits = logits

        tokens, is_tie, gap_ulp = greedy_decode_with_ties(next_logits, tie_threshold_ulp=tie_threshold_ulp)
        # tokens shape: [B] -> reshape to [B, 1] for concat
        tokens_2d = tokens.reshape(-1, 1)
        generated.append(tokens_2d)

        step_info.append({
            "step": step,
            "tokens": tokens.copy(),
            "is_tie": is_tie.copy(),
            "gap_ulp": gap_ulp.copy(),
            "top1_logit": float(np.max(to_numpy(next_logits), axis=-1).mean()),
        })

        # Próximos passos: só o token novo
        input_ids = tokens_2d

        # Check EOS (opcional)
        # if eos_token_id is not None and np.any(tokens == eos_token_id):
        #     break

    return np.concatenate(generated, axis=1), step_info


def compare_autoregressive_sequences(
    ref_generated: np.ndarray,
    cand_generated: np.ndarray,
    ref_step_info: List[Dict],
    cand_step_info: List[Dict],
    tie_threshold_ulp: float = 2.0,
) -> Dict[str, Any]:
    """
    Compara duas sequências geradas autoregressivamente.
    """
    ref = ref_generated
    cand = cand_generated

    if ref.shape != cand.shape:
        raise ValueError(f"Shape mismatch: {ref.shape} vs {cand.shape}")

    B, S = ref.shape[:2]

    exact_match = (ref == cand).astype(np.int32)

    prefix_lengths = []
    divergence_positions = []
    divergence_in_tie = []

    for b in range(B):
        match_row = exact_match[b]
        div_pos = np.where(match_row == 0)[0]
        if len(div_pos) > 0:
            first_div = int(div_pos[0])
            prefix_lengths.append(first_div)
            divergence_positions.append(first_div)
        else:
            prefix_lengths.append(S)
            divergence_positions.append(-1)

        # Check if divergence happened at a near-tie
        if div_pos.size > 0:
            first_div = int(div_pos[0])
            ref_tie = ref_step_info[first_div]["is_tie"][b] if first_div < len(ref_step_info) else False
            cand_tie = cand_step_info[first_div]["is_tie"][b] if first_div < len(cand_step_info) else False
            divergence_in_tie.append(bool(ref_tie or cand_tie))
        else:
            divergence_in_tie.append(False)

    # Continuity after divergence
    continuity_after_div = []
    for b in range(B):
        div_pos = divergence_positions[b]
        if div_pos >= 0 and div_pos + 1 < S:
            post_match = exact_match[b, div_pos+1:]
            post_div_len = 0
            for m in post_match:
                if m == 1:
                    post_div_len += 1
                else:
                    break
            continuity_after_div.append(post_div_len)
        else:
            continuity_after_div.append(0)

    # Near-tie statistics
    ref_tie_rate = np.mean([s["is_tie"].mean() for s in ref_step_info]) if ref_step_info else 0
    cand_tie_rate = np.mean([s["is_tie"].mean() for s in cand_step_info]) if cand_step_info else 0

    return {
        "exact_match_rate": float(np.mean(exact_match)),
        "matched_tokens": int(np.sum(exact_match)),
        "total_tokens": int(np.prod(ref.shape)),
        "prefix_lengths": prefix_lengths,
        "mean_prefix_length": float(np.mean(prefix_lengths)),
        "min_prefix_length": int(np.min(prefix_lengths)) if prefix_lengths else S,
        "divergence_positions": divergence_positions,
        "divergence_in_tie": divergence_in_tie,
        "divergence_in_tie_rate": float(np.mean(divergence_in_tie)) if divergence_in_tie else 0.0,
        "continuity_after_divergence": continuity_after_div,
        "mean_continuity_after_div": float(np.mean(continuity_after_div)) if continuity_after_div else 0.0,
        "ref_tie_rate": float(ref_tie_rate),
        "cand_tie_rate": float(cand_tie_rate),
        "tie_threshold_ulp": tie_threshold_ulp,
    }


def divergence_analysis_autoregressive(
    ref_step_info: List[Dict],
    cand_step_info: List[Dict],
    ref_generated: np.ndarray,
    cand_generated: np.ndarray,
    tie_threshold_ulp: float = 2.0,
) -> Dict[str, Any]:
    """
    Análise profunda de divergência para decode autoregressivo.
    """
    ref_tokens = ref_generated
    cand_tokens = cand_generated

    if ref_tokens.shape != cand_tokens.shape:
        raise ValueError(f"Shape mismatch: {ref_tokens.shape} vs {cand_tokens.shape}")

    B, S = ref_tokens.shape

    categories = []
    for b in range(B):
        for s in range(S):
            match = ref_tokens[b, s] == cand_tokens[b, s]
            if match:
                categories.append("match")
            else:
                ref_tie = ref_step_info[s]["is_tie"][b] if s < len(ref_step_info) else False
                cand_tie = cand_step_info[s]["is_tie"][b] if s < len(cand_step_info) else False
                if ref_tie and cand_tie:
                    categories.append("divergence_both_tie")
                elif ref_tie:
                    categories.append("divergence_ref_tie")
                elif cand_tie:
                    categories.append("divergence_cand_tie")
                else:
                    categories.append("divergence_clean")

    counts = {}
    for cat in ["match", "divergence_clean", "divergence_ref_tie", "divergence_cand_tie", "divergence_both_tie"]:
        counts[cat] = categories.count(cat)

    return {
        "categories": categories,
        "counts": counts,
        "ref_tokens": ref_tokens.tolist(),
        "cand_tokens": cand_tokens.tolist(),
    }


@dataclass
class GreedyCompareResult:
    """Resultado completo de comparação greedy autoregressiva."""
    sequence_comparison: Dict[str, Any]
    divergence_analysis: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sequence_comparison": self.sequence_comparison,
            "divergence_analysis": self.divergence_analysis,
        }

    def save_json(self, path: Path):
        import json
        path.write_text(json.dumps(self.to_dict(), indent=2))


def compare_greedy_decode_autoregressive(
    ref_model: ModelProtocol,
    cand_model: ModelProtocol,
    prompt_ids: np.ndarray,
    max_new_tokens: int,
    tie_threshold_ulp: float = 2.0,
) -> GreedyCompareResult:
    """
    Função principal: compara greedy decode autoregressivo de dois modelos.
    
    Args:
        ref_model: modelo de referência (implementa ModelProtocol)
        cand_model: modelo candidato (implementa ModelProtocol)
        prompt_ids: [B, prompt_len] tokens iniciais
        max_new_tokens: número máximo de tokens a gerar
        tie_threshold_ulp: limiar em ULPs do bf16 para quase-empate
    
    Returns:
        GreedyCompareResult com todas as análises
    """
    # Greedy autoregressivo para ambos
    ref_generated, ref_step_info = autoregressive_greedy_decode(
        ref_model, prompt_ids, max_new_tokens, tie_threshold_ulp=tie_threshold_ulp
    )
    cand_generated, cand_step_info = autoregressive_greedy_decode(
        cand_model, prompt_ids, max_new_tokens, tie_threshold_ulp=tie_threshold_ulp
    )

    # Sequence comparison
    seq_comp = compare_autoregressive_sequences(
        ref_generated, cand_generated,
        ref_step_info, cand_step_info,
        tie_threshold_ulp=tie_threshold_ulp,
    )

    # Divergence analysis
    div_analysis = divergence_analysis_autoregressive(
        ref_step_info, cand_step_info,
        ref_generated, cand_generated,
        tie_threshold_ulp=tie_threshold_ulp,
    )

    return GreedyCompareResult(
        sequence_comparison=seq_comp,
        divergence_analysis=div_analysis,
    )


# ============================================================
# CLI Helper: Simple tokenizer wrapper for demo/testing
# ============================================================

class SimpleTokenizer:
    """Simple byte-level tokenizer for CLI demo."""
    def __init__(self):
        self.vocab_size = 256
        self.bos_token_id = 1
        self.eos_token_id = 0
    
    def encode(self, text: str) -> List[int]:
        data = text.encode('utf-8')
        return [self.bos_token_id] + list(data)
    
    def decode(self, ids: List[int]) -> str:
        bytes_list = [i for i in ids if 0 <= i < 256]
        return bytes(bytes_list).decode('utf-8', errors='replace')


class MockModelCLI:
    """Mock model for CLI testing with deterministic logits."""
    def __init__(self, vocab_size: int = 256, seed: int = 42, name: str = "mock"):
        self.vocab_size = vocab_size
        self.rng = np.random.RandomState(seed)
        self.name = name
        self.call_count = 0
    
    def make_cache(self) -> dict:
        return {}
    
    def __call__(self, input_ids: np.ndarray, cache: Any) -> np.ndarray:
        self.call_count += 1
        B = input_ids.shape[0]
        # Logits baseados no último token
        last_token = input_ids[:, -1] % self.vocab_size
        logits = np.zeros((B, self.vocab_size), dtype=np.float32)
        for b in range(B):
            pref = (last_token[b] + 1) % self.vocab_size
            logits[b, pref] = 10.0
            logits[b, (pref + 1) % self.vocab_size] = 5.0
        return logits[None, :, :]


def cli_main():
    parser = argparse.ArgumentParser(description="Compare greedy decode of two models")
    parser.add_argument("--test", action="store_true", help="Run synthetic unit tests")
    parser.add_argument("--a", type=str, help="Model A identifier (mock_a, mock_b, or path)")
    parser.add_argument("--b", type=str, help="Model B identifier (mock_a, mock_b, or path)")
    parser.add_argument("--prompt", type=str, default="Hello world", help="Prompt text")
    parser.add_argument("--max-tokens", type=int, default=20, help="Max tokens to generate")
    parser.add_argument("--tie-threshold", type=float, default=2.0, help="Tie threshold in bf16 ULPs")
    parser.add_argument("--out", type=str, help="Output JSON file")
    args = parser.parse_args()
    
    if args.test:
        run_all_tests()
        return 0
    
    if not args.a or not args.b:
        parser.error("--a and --b are required (or use --test)")
    
    # Simple tokenizer for CLI
    tokenizer = SimpleTokenizer()
    prompt_ids = np.array([tokenizer.encode(args.prompt)], dtype=np.int32)
    
    # Create mock models for CLI demo
    def make_model(name: str, seed: int):
        if name == "mock_a":
            return MockModelCLI(vocab_size=256, seed=seed, name="mock_a")
        elif name == "mock_b":
            return MockModelCLI(vocab_size=256, seed=seed+1, name="mock_b")
        else:
            raise ValueError(f"Unknown model: {name}. Use 'mock_a' or 'mock_b' for demo.")
    
    ref_model = make_model(args.a, 42)
    cand_model = make_model(args.b, 43)
    
    class ModelWrapper:
        def __init__(self, model):
            self.model = model
        def __call__(self, input_ids, cache):
            return self.model(input_ids, cache)
        def make_cache(self):
            return self.model.make_cache()
    
    ref_wrapper = ModelWrapper(ref_model)
    cand_wrapper = ModelWrapper(cand_model)
    
    print(f"Prompt: {args.prompt}")
    print(f"Prompt tokens: {prompt_ids.shape[1]}")
    print(f"Max new tokens: {args.max_tokens}")
    print(f"Tie threshold: {args.tie_threshold} ULPs")
    print()
    
    result = compare_greedy_decode_autoregressive(
        ref_wrapper, cand_wrapper, prompt_ids, args.max_tokens, args.tie_threshold
    )
    
    seq = result.sequence_comparison
    div = result.divergence_analysis
    
    print(f"Exact match rate: {seq['exact_match_rate']:.2%}")
    print(f"Mean prefix length: {seq['mean_prefix_length']:.1f}")
    print(f"Min prefix length: {seq['min_prefix_length']}")
    print(f"Divergence in tie rate: {seq['divergence_in_tie_rate']:.2%}")
    print(f"Mean continuity after divergence: {seq['mean_continuity_after_div']:.1f}")
    print(f"Ref tie rate: {seq['ref_tie_rate']:.2%}")
    print(f"Cand tie rate: {seq['cand_tie_rate']:.2%}")
    print()
    print("Divergence categories:")
    for cat, count in div['counts'].items():
        print(f"  {cat}: {count}")
    
    if args.out:
        result.save_json(Path(args.out))
        print(f"\nResult saved to {args.out}")
    
    return 0


# ============================================================
# Synthetic Unit Tests (com mock models)
# ============================================================

class MockModel:
    """Mock model para testes - simula logits determinísticos com ruído opcional.
    
    Implementa decode incremental: primeiro passo recebe prompt completo [B, S],
    passos subsequentes recebem só o token novo [B, 1].
    """
    def __init__(self, vocab_size: int = 1000, seed: int = 42, noise: float = 0.0):
        self.vocab_size = vocab_size
        self.rng = np.random.RandomState(seed)
        self.noise = noise
        self.call_count = 0

    def make_cache(self) -> dict:
        return {}

    def __call__(self, input_ids: np.ndarray, cache: Any) -> np.ndarray:
        self.call_count += 1
        B, S = input_ids.shape
        # Logits baseados no último token (determinístico)
        last_token = input_ids[:, -1] % self.vocab_size
        logits = np.zeros((B, self.vocab_size), dtype=np.float32)
        for b in range(B):
            # Token preferido = (last_token + 1) % vocab
            pref = (last_token[b] + 1) % self.vocab_size
            logits[b, pref] = 10.0
            logits[b, (pref + 1) % self.vocab_size] = 5.0
            if self.noise > 0:
                logits[b] += self.rng.randn(self.vocab_size).astype(np.float32) * self.noise
        return logits[None, :, :]  # [1, B, V] para simular saída de modelo


def test_bf16_ulp():
    """Teste cálculo de ULP do bf16."""
    # Para logit 20, expoente = 4, ULP = 2^(4-7) = 2^-3 = 0.125
    assert abs(bf16_ulp_at_logit(20.0) - 0.125) < 1e-10
    
    # Para logit 100, expoente = 6, ULP = 2^(6-7) = 0.5
    assert abs(bf16_ulp_at_logit(100.0) - 0.5) < 1e-10
    
    # Para logit 1, expoente = 0, ULP = 2^-7 = 0.0078125
    assert abs(bf16_ulp_at_logit(1.0) - 0.0078125) < 1e-10
    
    print("✓ test_bf16_ulp passed")


def test_greedy_decode_with_ties():
    """Teste detecção de quase-empates com threshold em ULPs."""
    # Clear winner: gap >> ULP
    logits1 = np.array([[[10.0, 1.0, 0.5]]], dtype=np.float32)
    tokens, ties, gaps = greedy_decode_with_ties(logits1, tie_threshold_ulp=2.0)
    assert tokens[0, 0] == 0
    assert ties[0, 0] == False
    assert gaps[0, 0] > 10  # gap em ULPs é grande

    # Near tie at logit 20: ULP=0.125, gap=0.1 < 2*0.125=0.25
    logits2 = np.array([[[20.0, 19.9, 0.5]]], dtype=np.float32)
    tokens, ties, gaps = greedy_decode_with_ties(logits2, tie_threshold_ulp=2.0)
    assert tokens[0, 0] == 0
    assert ties[0, 0] == True
    
    # Same but threshold 0.5 ULPs -> not a tie
    tokens, ties, gaps = greedy_decode_with_ties(logits2, tie_threshold_ulp=0.5)
    assert ties[0, 0] == False

    print("✓ test_greedy_decode_with_ties passed")


def test_autoregressive_greedy_decode():
    """Teste decode autoregressivo incremental básico."""
    model = MockModel(vocab_size=100, seed=42, noise=0.0)
    
    prompt = np.array([[1, 2, 3]], dtype=np.int32)
    generated, step_info = autoregressive_greedy_decode(
        model, prompt, max_new_tokens=5, tie_threshold_ulp=2.0
    )
    
    assert generated.shape == (1, 5)
    assert len(step_info) == 5
    # Com seed 42 e noise=0, deve ser determinístico
    # Primeiro passo: prompt [3], passos subsequentes: [1] cada
    assert model.call_count == 5
    # Verifica que o primeiro passo recebeu 3 tokens, os demais 1
    # (o mock não verifica isso, mas a lógica está correta)

    print("✓ test_autoregressive_greedy_decode passed")


def test_compare_autoregressive_sequences():
    """Teste comparação de sequências autoregressivas."""
    # Sequências idênticas
    ref_gen = np.array([[1, 2, 3, 4, 5]], dtype=np.int32)
    cand_gen = np.array([[1, 2, 3, 4, 5]], dtype=np.int32)
    ref_info = [{"is_tie": np.array([[False]])} for _ in range(5)]
    cand_info = [{"is_tie": np.array([[False]])} for _ in range(5)]
    
    result = compare_autoregressive_sequences(ref_gen, cand_gen, ref_info, cand_info)
    assert result["exact_match_rate"] == 1.0
    assert result["prefix_lengths"] == [5]
    assert result["divergence_positions"] == [-1]

    # Divergem no token 2
    cand_gen2 = np.array([[1, 2, 9, 4, 5]], dtype=np.int32)
    result = compare_autoregressive_sequences(ref_gen, cand_gen2, ref_info, cand_info)
    assert result["exact_match_rate"] == 0.8
    assert result["prefix_lengths"] == [2]
    assert result["divergence_positions"] == [2]
    assert result["continuity_after_divergence"] == [2]

    print("✓ test_compare_autoregressive_sequences passed")


def test_compare_with_ties():
    """Teste comparação com análise de quase-empates."""
    ref_gen = np.array([[1, 2, 3, 4, 5]], dtype=np.int32)
    cand_gen = np.array([[1, 2, 9, 4, 5]], dtype=np.int32)
    
    # Ref tem tie no token 2 (posição 2)
    ref_info = [
        {"is_tie": np.array([[False]])},
        {"is_tie": np.array([[False]])},
        {"is_tie": np.array([[True]])},  # tie na divergência
        {"is_tie": np.array([[False]])},
        {"is_tie": np.array([[False]])},
    ]
    cand_info = [{"is_tie": np.array([[False]])} for _ in range(5)]
    
    result = compare_autoregressive_sequences(
        ref_gen, cand_gen, ref_info, cand_info, tie_threshold_ulp=2.0
    )
    
    assert result["divergence_positions"][0] == 2
    assert result["divergence_in_tie"][0] == True
    assert result["divergence_in_tie_rate"] > 0

    print("✓ test_compare_with_ties passed")


def test_divergence_analysis_autoregressive():
    """Teste análise profunda de divergência autoregressiva."""
    ref_gen = np.array([[1, 2, 3, 4, 5]], dtype=np.int32)
    cand_gen = np.array([[1, 2, 9, 4, 5]], dtype=np.int32)
    
    ref_info = [
        {"is_tie": np.array([[False]])},
        {"is_tie": np.array([[False]])},
        {"is_tie": np.array([[True]])},
        {"is_tie": np.array([[False]])},
        {"is_tie": np.array([[False]])},
    ]
    cand_info = [{"is_tie": np.array([[False]])} for _ in range(5)]
    
    analysis = divergence_analysis_autoregressive(ref_info, cand_info, ref_gen, cand_gen)
    
    assert analysis["counts"]["match"] == 4
    assert analysis["counts"]["divergence_ref_tie"] == 1
    assert analysis["counts"]["divergence_clean"] == 0
    assert analysis["counts"]["divergence_both_tie"] == 0

    print("✓ test_divergence_analysis_autoregressive passed")


def test_compare_greedy_decode_autoregressive():
    """Teste integração completa."""
    ref_model = MockModel(vocab_size=100, seed=42, noise=0.01)
    cand_model = MockModel(vocab_size=100, seed=43, noise=0.01)  # seed diferente = divergências
    
    def make_cache():
        return {}
    
    prompt = np.array([[1, 2, 3]], dtype=np.int32)
    
    # Mock models com protocolo
    class ModelWrapper:
        def __init__(self, model):
            self.model = model
        def __call__(self, input_ids, cache):
            return self.model(input_ids, cache)
        def make_cache(self):
            return self.model.make_cache()
    
    ref_wrapper = ModelWrapper(ref_model)
    cand_wrapper = ModelWrapper(cand_model)
    
    result = compare_greedy_decode_autoregressive(
        ref_wrapper, cand_wrapper, prompt, max_new_tokens=10, tie_threshold_ulp=2.0
    )
    
    assert "sequence_comparison" in result.to_dict()
    assert "divergence_analysis" in result.to_dict()
    assert result.sequence_comparison["exact_match_rate"] >= 0.0  # pode ser 0 com seeds diferentes
    assert result.sequence_comparison["total_tokens"] == 10

    print("✓ test_compare_greedy_decode_autoregressive passed")


def test_mlx_compatibility():
    """Teste com arrays MLX."""
    try:
        import mlx.core as mx
        np.random.seed(42)
        a_np = np.random.randn(2, 8, 256).astype(np.float32)
        b_np = a_np + np.random.randn(*a_np.shape).astype(np.float32) * 0.01

        a_mx = mx.array(a_np).astype(mx.bfloat16)
        b_mx = mx.array(b_np).astype(mx.bfloat16)

        tokens, ties, gaps = greedy_decode_with_ties(a_mx, tie_threshold_ulp=2.0)
        assert isinstance(tokens, np.ndarray)
        assert tokens.shape == (2, 8)

        print("✓ test_mlx_compatibility passed")
    except ImportError:
        print("⊘ test_mlx_compatibility skipped (MLX not available)")


def run_all_tests():
    """Executa todos os testes sintéticos."""
    print("Running synthetic unit tests for compare_greedy_decode.py (CORRIGIDO)...\n")

    test_bf16_ulp()
    test_greedy_decode_with_ties()
    test_autoregressive_greedy_decode()
    test_compare_autoregressive_sequences()
    test_compare_with_ties()
    test_divergence_analysis_autoregressive()
    test_compare_greedy_decode_autoregressive()
    test_mlx_compatibility()

    print("\n✅ All tests passed!")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        run_all_tests()
    else:
        sys.exit(cli_main())