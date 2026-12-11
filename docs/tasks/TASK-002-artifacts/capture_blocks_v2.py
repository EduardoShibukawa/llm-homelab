#!/usr/bin/env python3
"""Capture Qwen4 block references with provenance (S2).

The model forward is deliberately manual, matching /tmp/capture_layers2.py:
embedding -> tile -> 40 eager decoder layers -> top mixer -> lm_head.  All
instrumentation is process-local monkeypatching; the extracted MTPLX tree and
pack are never modified.

Full gate (the capture command must hold /tmp/llmh-pack.lock):
  python capture_blocks_v2.py --out ~/.cache/llm-homelab/dumps/v2 \
    --prompts P1,P2,P3 --decode-steps 1 --greedy 32
  python -I capture_blocks_v2.py --self-check ~/.cache/llm-homelab/dumps/v2
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import shutil
import struct
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

ARTIFACT_DIR = Path(__file__).resolve().parent
V1_DUMPS = ARTIFACT_DIR / "dumps"
REPO_V2_DIR = ARTIFACT_DIR / "dumps" / "v2"
MTPLX_REPO = Path("/Users/shibuka/Projetos/mtplx")
MTPLX_COMMIT = "3e6782b2"
CLEAN_DIR = Path("/tmp/mtplx-clean-v2")
PACK_DIR = Path(os.path.expanduser(
    "~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed"
))

P1_PROMPT = "Hello"
P2_PROMPT = "The quick brown fox jumps over the lazy dog. In 1492, Columbus sailed the ocean blue."
P3_PROMPT = (
    "Explain entropy in thermodynamics and information theory, highlighting the key differences "
    "and connections between the two definitions. Begin with the physical meaning of entropy in "
    "a closed system, then introduce Shannon entropy for a discrete probability distribution. "
    "Provide one concrete numerical example for each definition and explain what the numerical "
    "value means. Discuss disorder, uncertainty, reversible processes, heat, information content, "
    "and why the popular analogy between thermodynamic and informational disorder is useful but "
    "limited. Include the relevant formulas, define every symbol, and state the units involved. "
    "Finally, describe how statistical mechanics connects the two perspectives through microstates "
    "and probabilities. Organize the response into short sections so that the comparison is clear."
)

P2_FULL_LAYERS = [0, 1, 2, 3, 4, 7, 39]
ALL_LAYERS = list(range(40))
QSA_LAYERS = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39}
GDN_FULL_LAYERS = sorted(set(P2_FULL_LAYERS) - QSA_LAYERS)
QSA_FULL_LAYERS = sorted(set(P2_FULL_LAYERS) & QSA_LAYERS)
EOS_TOKEN_ID = 248044


# ─── Utilities and fail-closed preconditions ────────────────────────────────

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git(*args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(MTPLX_REPO), *args],
        check=True, capture_output=True, text=True,
    )
    return result.stdout.strip()


def _git_blob_sha(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def ensure_clean_extraction() -> Dict[str, str]:
    """Use the coordinator's extraction, re-extracting only when absent."""
    source_root = CLEAN_DIR / "mtplx"
    if not (source_root / "models" / "qwen4_exp.py").is_file():
        if CLEAN_DIR.exists():
            shutil.rmtree(CLEAN_DIR)
        CLEAN_DIR.mkdir(parents=True)
        archive = subprocess.run(
            ["git", "-C", str(MTPLX_REPO), "archive", "--format=tar", MTPLX_COMMIT, "mtplx"],
            check=True, stdout=subprocess.PIPE,
        ).stdout
        subprocess.run(["tar", "-x", "-C", str(CLEAN_DIR)], input=archive, check=True)
    # Prove the files that affect capture are exactly the requested blobs.
    verified: Dict[str, str] = {}
    for relative in (
        "mtplx/models/qwen4_exp.py",
        "mtplx/runtime.py",
        "mtplx/chat_encoding.py",
    ):
        actual = _git_blob_sha(CLEAN_DIR / relative)
        expected = _git("rev-parse", f"{MTPLX_COMMIT}:{relative}")
        if actual != expected:
            raise RuntimeError(
                f"Clean extraction differs for {relative}: {actual} != {expected}; "
                "remove /tmp/mtplx-clean-v2 and retry"
            )
        verified[relative] = actual
    return verified


def check_no_competing_processes() -> None:
    """Abort for competitors; allow only the known idle launchd Ollama app."""
    result = subprocess.run(
        ["pgrep", "-fl", "ollama|llama-server|mtplx serve"],
        capture_output=True, text=True,
    )
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    fatal = [line for line in lines if "llama-server" in line or "mtplx serve" in line]
    if fatal:
        raise RuntimeError("Competing inference process(es): " + "; ".join(fatal))
    ollama = [line for line in lines if "ollama" in line]
    if not ollama:
        return
    ps = subprocess.run(["ollama", "ps"], capture_output=True, text=True)
    loaded = [line for line in ps.stdout.splitlines()[1:] if line.strip()]
    if ps.returncode != 0 or loaded:
        raise RuntimeError(
            "Ollama is active and cannot be proven idle; stop it before capture: "
            + (ps.stdout.strip() or ps.stderr.strip())
        )
    launchd = subprocess.run(
        ["launchctl", "print", f"gui/{os.getuid()}"], capture_output=True, text=True
    )
    if "com.ollama.ollama" not in launchd.stdout:
        raise RuntimeError("Ollama process is not registered with launchd: " + "; ".join(ollama))
    print(
        "WARNING: idle `ollama serve` is managed by launchd (ollama ps is empty); "
        "continuing without a loaded GPU model.",
        file=sys.stderr, flush=True,
    )


def verify_tokenizer_class(tokenizer: Any) -> None:
    inner = tokenizer
    if hasattr(tokenizer, "tokenizer"):
        inner = tokenizer.tokenizer
    elif hasattr(tokenizer, "_tokenizer"):
        inner = tokenizer._tokenizer
    if type(inner).__name__ != "Qwen4Tokenizer":
        raise TypeError(
            f"Tokenizer class is {type(inner).__name__}, expected Qwen4Tokenizer; "
            "refusing silent fallback"
        )


def _pack_resolved_sha() -> str:
    source = PACK_DIR / ".mtplx-source.json"
    if not source.is_file():
        raise FileNotFoundError(source)
    resolved = json.loads(source.read_text()).get("resolved_sha", "")
    if not resolved:
        raise ValueError(f"resolved_sha missing in {source}")
    return resolved


# ─── Capture context and process-local monkeypatches ────────────────────────

def _to_numpy(tensor: Any, *, dtype: Optional[np.dtype] = None,
              squeeze_batch: bool = True) -> np.ndarray:
    """Convert captures to f32 floats while preserving integer indices."""
    import mlx.core as mx

    if isinstance(tensor, np.ndarray):
        arr = tensor.copy()
    elif isinstance(tensor, mx.array):
        integer_types = {
            mx.int8, mx.int16, mx.int32, mx.int64,
            mx.uint8, mx.uint16, mx.uint32,
        }
        if tensor.dtype in integer_types:
            arr = np.asarray(tensor)
        else:
            arr = np.asarray(tensor.astype(mx.float32))
    else:
        arr = np.asarray(tensor)
    if dtype is not None:
        arr = arr.astype(dtype, copy=False)
    elif not np.issubdtype(arr.dtype, np.integer):
        arr = arr.astype(np.float32, copy=False)
    if squeeze_batch and arr.ndim > 1 and arr.shape[0] == 1:
        arr = arr[0]
    return np.ascontiguousarray(arr)


@dataclass
class CaptureContext:
    captures: Dict[str, np.ndarray] = field(default_factory=dict)
    prompt: str = ""
    pass_name: str = "prefill"
    current_layer: Optional[int] = None
    enabled: bool = True
    full_layers: set[int] = field(default_factory=set)
    all_layer_io: bool = False
    selected_outputs: set[int] = field(default_factory=set)

    def begin(self, prompt: str) -> None:
        self.captures.clear()
        self.prompt = prompt
        self.pass_name = "prefill"
        self.current_layer = None
        self.enabled = True

    def wants_internals(self, layer: Optional[int] = None) -> bool:
        layer = self.current_layer if layer is None else layer
        return self.enabled and layer in self.full_layers

    def wants_layer_in(self, layer: int) -> bool:
        return self.enabled and self.all_layer_io

    def wants_layer_out(self, layer: int) -> bool:
        return self.enabled and (self.all_layer_io or layer in self.selected_outputs)

    def capture(self, name: str, tensor: Any, *, dtype: Optional[np.dtype] = None,
                squeeze_batch: bool = True) -> None:
        if not self.enabled:
            return
        if self.current_layer is None:
            raise RuntimeError(f"No current layer for capture {name}")
        key = f"layer_{self.current_layer:02d}_{self.pass_name}_{name}"
        self._store(key, _to_numpy(tensor, dtype=dtype, squeeze_batch=squeeze_batch))

    def capture_global(self, name: str, tensor: Any) -> None:
        if not self.enabled:
            return
        self._store(f"global_{self.pass_name}_{name}", _to_numpy(tensor))

    def _store(self, key: str, value: np.ndarray) -> None:
        if key in self.captures:
            raise RuntimeError(f"Duplicate capture key {key}; refusing silent overwrite")
        self.captures[key] = value


capture_ctx = CaptureContext()
_original_methods: Dict[str, Any] = {}


def install_patches(text_model: Any) -> None:
    import mlx.core as mx
    import mlx_lm.models.gated_delta as gdn_module
    import mtplx.models.qwen4_exp as qwen4_module
    from mtplx.models.qwen4_exp import (
        Attention, DecoderLayer, GatedDeltaNet, GatedResidual,
        NGramEmbedding, PLELayer, SparseMoeBlock,
    )

    if _original_methods:
        raise RuntimeError("Capture patches are already installed")
    for layer in text_model.layers:
        layer.attn_hyper_connection._capture_hc_role = "attn"
        layer.mlp_hyper_connection._capture_hc_role = "mlp"

    _original_methods["gr"] = GatedResidual.__call__
    original_gr = _original_methods["gr"]

    def gr_patched(self: Any, hyper_input: Any, pending: Any = None) -> Any:
        result = original_gr(self, hyper_input, pending)
        role = getattr(self, "_capture_hc_role", None)
        if role and capture_ctx.wants_internals():
            if not isinstance(result, tuple) or len(result) != 3:
                raise RuntimeError(f"Unexpected GatedResidual result for {role}: {type(result)}")
            mixed, written_hyper, inject = result
            # written_hyper includes pending for MLP; this is NOT raw hyper_input.
            capture_ctx.capture(f"hc_{role}_in", written_hyper)
            capture_ctx.capture(f"hc_{role}_mixed", mixed)
            capture_ctx.capture(f"hc_{role}_inject", inject)
        return result

    GatedResidual.__call__ = gr_patched

    _original_methods["decoder"] = DecoderLayer.__call__
    original_decoder = _original_methods["decoder"]

    def decoder_patched(self: Any, hidden: Any, *, input_ids: Any,
                        ssm_mask: Any, cache: Any) -> Any:
        layer = capture_ctx.current_layer
        if not capture_ctx.enabled:
            return original_decoder(
                self, hidden, input_ids=input_ids, ssm_mask=ssm_mask, cache=cache
            )
        if layer is None:
            raise RuntimeError("Decoder capture has no layer index")
        if capture_ctx.wants_layer_in(layer):
            capture_ctx.capture("layer_in", hidden)
        result = original_decoder(
            self, hidden, input_ids=input_ids, ssm_mask=ssm_mask, cache=cache
        )
        if capture_ctx.wants_layer_out(layer):
            capture_ctx.capture("layer_out", result)
        return result

    DecoderLayer.__call__ = decoder_patched

    _original_methods["gdn"] = GatedDeltaNet.__call__
    original_gdn = _original_methods["gdn"]

    def gdn_patched(self: Any, inputs: Any, mask: Any = None, cache: Any = None) -> Any:
        wanted = capture_ctx.wants_internals()
        if wanted:
            capture_ctx.capture("gdn_in", inputs)
        result = original_gdn(self, inputs, mask, cache)
        if wanted:
            capture_ctx.capture("gdn_out", result)
            if cache is None or cache[0] is None or cache[1] is None:
                raise RuntimeError("GDN cache states were not materialized")
            capture_ctx.capture("gdn_conv_state", cache[0], dtype=np.float32)
            capture_ctx.capture("gdn_rec_state", cache[1], dtype=np.float32)
        return result

    GatedDeltaNet.__call__ = gdn_patched

    # Only the one-dispatch step bypasses gated_delta_update.  Disable it while
    # capturing; fused conv/output paths still feed the same eager recurrence.
    _original_methods["gdn_fused_step"] = GatedDeltaNet._fused_step_applies
    original_fused_step = _original_methods["gdn_fused_step"]

    def fused_step_guard(self: Any, B: int, S: int, mask: Any, cache: Any) -> bool:
        if capture_ctx.enabled:
            return False
        return bool(original_fused_step(self, B, S, mask, cache))

    GatedDeltaNet._fused_step_applies = fused_step_guard

    _original_methods["gdu"] = gdn_module.gated_delta_update
    original_gdu = _original_methods["gdu"]

    def gdu_patched(q: Any, k: Any, v: Any, a: Any, b: Any, A_log: Any,
                    dt_bias: Any, state: Any, *args: Any, **kwargs: Any) -> Any:
        wanted = capture_ctx.wants_internals()
        if wanted:
            for name, value in (("gdn_q", q), ("gdn_k", k), ("gdn_v", v),
                                ("gdn_a", a), ("gdn_b", b)):
                capture_ctx.capture(name, value)
        result = original_gdu(q, k, v, a, b, A_log, dt_bias, state, *args, **kwargs)
        if wanted:
            # mlx.fast.metal_kernel returns a list; eager ops return a tuple.
            if not isinstance(result, (tuple, list)) or len(result) != 2:
                raise RuntimeError(f"gated_delta_update returned {type(result).__name__}, expected [y, state]")
            capture_ctx.capture("gdn_y", result[0])
        return result

    gdn_module.gated_delta_update = gdu_patched

    _original_methods["attention"] = Attention.__call__
    original_attention = _original_methods["attention"]

    def attention_patched(self: Any, x: Any, cache: Any) -> Any:
        wanted = capture_ctx.wants_internals()
        if wanted:
            capture_ctx.capture("qsa_in", x)
        result = original_attention(self, x, cache)
        if wanted:
            capture_ctx.capture("qsa_out", result)
        return result

    Attention.__call__ = attention_patched

    _original_methods["sdpa"] = qwen4_module._verify_sdpa
    original_sdpa = _original_methods["sdpa"]

    def sdpa_patched(q: Any, k: Any, v: Any, *, scale: float, mask: Any) -> Any:
        if capture_ctx.wants_internals():
            # QSA tensors intentionally retain [B,H,S/T,D], unlike other dumps.
            capture_ctx.capture("qsa_q_post_rope", q, squeeze_batch=False)
            capture_ctx.capture("qsa_k_post_rope", k, squeeze_batch=False)
            capture_ctx.capture("qsa_v_post_rope", v, squeeze_batch=False)
        return original_sdpa(q, k, v, scale=scale, mask=mask)

    qwen4_module._verify_sdpa = sdpa_patched

    _original_methods["moe"] = SparseMoeBlock.__call__
    original_moe = _original_methods["moe"]

    def moe_patched(self: Any, x: Any) -> Any:
        wanted = capture_ctx.wants_internals()
        if wanted:
            capture_ctx.capture("moe_in", x)
        result = original_moe(self, x)
        if wanted:
            capture_ctx.capture("moe_out", result)
            probabilities = mx.softmax(self.gate(x), axis=-1, precise=True)
            topk = mx.argpartition(probabilities, kth=-self.top_k, axis=-1)[..., -self.top_k:]
            scores = mx.take_along_axis(probabilities, topk, axis=-1)
            if self.norm_topk_prob:
                scores = scores / scores.sum(axis=-1, keepdims=True)
            capture_ctx.capture("moe_router_probs", probabilities, dtype=np.float32)
            capture_ctx.capture("moe_topk_idx", topk, dtype=np.int64)
            capture_ctx.capture("moe_topk_probs", scores, dtype=np.float32)
        return result

    SparseMoeBlock.__call__ = moe_patched

    _original_methods["ple"] = PLELayer.__call__
    original_ple = _original_methods["ple"]

    def ple_patched(self: Any, hidden: Any, input_ids: Any, cache: Any) -> Any:
        wanted = capture_ctx.wants_internals()
        if wanted:
            capture_ctx.capture("ple_in", hidden)
        result = original_ple(self, hidden, input_ids, cache)
        if wanted:
            capture_ctx.capture("ple_out", result)
        return result

    PLELayer.__call__ = ple_patched

    _original_methods["ngram_call"] = NGramEmbedding.__call__
    original_ngram_call = _original_methods["ngram_call"]

    def ngram_call_patched(self: Any, input_ids: Any, cache: Any, state_idx: int) -> Any:
        result = original_ngram_call(self, input_ids, cache, state_idx)
        if capture_ctx.current_layer == 1 and capture_ctx.wants_internals(1):
            capture_ctx.capture("ple_emb", result)
        return result

    NGramEmbedding.__call__ = ngram_call_patched

    _original_methods["ngram_rows"] = NGramEmbedding._rows_np
    original_ngram_rows = _original_methods["ngram_rows"]

    def ngram_rows_patched(self: Any, ids_np: np.ndarray, prev_np: np.ndarray) -> Any:
        result = original_ngram_rows(self, ids_np, prev_np)
        if capture_ctx.current_layer == 1 and capture_ctx.wants_internals(1):
            rows, _new_hist = result
            capture_ctx.capture("ple_rows", rows, dtype=np.int64)
        return result

    NGramEmbedding._rows_np = ngram_rows_patched

    _original_methods["ngram_graph"] = NGramEmbedding._graph_path
    original_ngram_graph = _original_methods["ngram_graph"]

    def ngram_graph_patched(self: Any, input_ids: Any, cache: Any,
                            state_idx: int, prev: Any = None) -> Any:
        if capture_ctx.current_layer == 1 and capture_ctx.wants_internals(1):
            ids_np = np.asarray(input_ids, dtype=np.int64)
            if prev is not None:
                prev_np = np.asarray(prev, dtype=np.int64)
            elif cache is not None and cache[state_idx] is not None:
                prev_np = np.asarray(cache[state_idx], dtype=np.int64)
            else:
                prev_np = np.full(
                    (ids_np.shape[0], self.context_len), self.eos_id, dtype=np.int64
                )
            # _rows_np saves the actual [B,S,16] row IDs, not the token IDs.
            self._rows_np(ids_np, prev_np)
        return original_ngram_graph(self, input_ids, cache, state_idx, prev)

    NGramEmbedding._graph_path = ngram_graph_patched


def remove_patches() -> None:
    import mlx_lm.models.gated_delta as gdn_module
    import mtplx.models.qwen4_exp as qwen4_module
    from mtplx.models.qwen4_exp import (
        Attention, DecoderLayer, GatedDeltaNet, GatedResidual,
        NGramEmbedding, PLELayer, SparseMoeBlock,
    )

    if not _original_methods:
        return
    GatedResidual.__call__ = _original_methods["gr"]
    DecoderLayer.__call__ = _original_methods["decoder"]
    GatedDeltaNet.__call__ = _original_methods["gdn"]
    GatedDeltaNet._fused_step_applies = _original_methods["gdn_fused_step"]
    gdn_module.gated_delta_update = _original_methods["gdu"]
    Attention.__call__ = _original_methods["attention"]
    qwen4_module._verify_sdpa = _original_methods["sdpa"]
    SparseMoeBlock.__call__ = _original_methods["moe"]
    PLELayer.__call__ = _original_methods["ple"]
    NGramEmbedding.__call__ = _original_methods["ngram_call"]
    NGramEmbedding._rows_np = _original_methods["ngram_rows"]
    NGramEmbedding._graph_path = _original_methods["ngram_graph"]
    _original_methods.clear()


# ─── Manual eager forward and prompt drivers ────────────────────────────────

@dataclass
class CaptureResult:
    tensors: Dict[str, np.ndarray]
    prompt_manifest: Dict[str, Any]


def _lm_head(model: Any, mixed: Any) -> Any:
    text = model.language_model
    if text.args.tie_word_embeddings:
        return text.model.embed_tokens.as_linear(mixed)
    return text.lm_head(mixed)


def manual_forward(model: Any, ids: List[int], cache: Any, *, pass_name: str,
                   full_layers: set[int], all_layer_io: bool,
                   selected_outputs: set[int]) -> Any:
    """Reference loop from capture_layers2.py, including per-layer mx.eval."""
    import mlx.core as mx

    text_model = model.language_model.model
    capture_ctx.pass_name = pass_name
    capture_ctx.full_layers = set(full_layers)
    capture_ctx.all_layer_io = all_layer_io
    capture_ctx.selected_outputs = set(selected_outputs)
    inputs = mx.array([ids], dtype=mx.int32)
    h = text_model.embed_tokens(inputs)
    mx.eval(h)
    if capture_ctx.enabled and pass_name == "prefill":
        capture_ctx.capture_global("embed_out", h[0, -1, :] if capture_ctx.prompt == "P1" else h[0])
    h = mx.tile(h, (1, 1, text_model.args.hc_count))
    for index, (layer, layer_cache) in enumerate(zip(text_model.layers, cache)):
        capture_ctx.current_layer = index
        h = layer(h, input_ids=inputs, ssm_mask=None, cache=layer_cache)
        mx.eval(h)
    text_model._last_widened = h
    mixed = text_model.hyper_connection_mixer(h)
    mx.eval(mixed)
    logits = _lm_head(model, mixed)
    mx.eval(logits)
    last_only = capture_ctx.prompt == "P1" or pass_name == "decode"
    capture_ctx.capture_global("final_mixed", mixed[0, -1, :] if last_only else mixed[0])
    capture_ctx.capture_global("logits", logits[0, -1, :] if last_only else logits[0])
    capture_ctx.current_layer = None
    return logits


def run_raw_capture(prompt_name: str, ids: List[int], model: Any,
                    full_layers: set[int], decode_steps: int) -> CaptureResult:
    if prompt_name == "P1" and ids != [9419]:
        raise ValueError(f"P1 must encode to [9419], got {ids}")
    if prompt_name == "P2" and (len(ids) < 16 or EOS_TOKEN_ID in ids):
        raise ValueError("P2 requires at least 16 tokens and no EOS")
    capture_ctx.begin(prompt_name)
    cache = model.make_cache()
    logits = manual_forward(
        model, ids, cache, pass_name="prefill",
        full_layers=full_layers if prompt_name == "P2" else set(),
        all_layer_io=prompt_name == "P2",
        selected_outputs={0, 1, 2, 3, 4, 39} if prompt_name == "P1" else set(),
    )
    decode_ids: List[int] = []
    if prompt_name == "P2":
        if decode_steps != 1:
            raise ValueError("The S2 P2 capture requires exactly --decode-steps 1")
        next_id = int(logits[0, -1, :].argmax())
        decode_ids.append(next_id)
        manual_forward(
            model, [next_id], cache, pass_name="decode", full_layers=full_layers,
            all_layer_io=True, selected_outputs=set(),
        )
    tensors = dict(capture_ctx.captures)
    tensors["ids"] = np.asarray(ids, dtype=np.int64)
    if decode_ids:
        tensors["decode_ids"] = np.asarray(decode_ids, dtype=np.int64)
    metadata: Dict[str, Any] = {
        "prompt_text": P1_PROMPT if prompt_name == "P1" else P2_PROMPT,
        "token_ids": ids,
        "num_tokens": len(ids),
        "raw_prompt": True,
    }
    if decode_ids:
        metadata["decode_token_ids"] = decode_ids
    return CaptureResult(tensors, metadata)


def run_p3_capture(tokenizer: Any, model: Any, greedy_steps: int) -> CaptureResult:
    import mlx.core as mx
    from mtplx.chat_encoding import encode_chat_messages

    if greedy_steps != 32:
        raise ValueError("The S2 P3 capture requires exactly --greedy 32")
    messages = [{"role": "user", "content": P3_PROMPT}]
    ids = list(encode_chat_messages(tokenizer, messages, enable_thinking=False))
    if not 100 <= len(ids) <= 200:
        raise ValueError(f"P3 must contain 100..200 tokens, got {len(ids)}")
    capture_ctx.begin("P3")
    cache = model.make_cache()
    logits = manual_forward(
        model, ids, cache, pass_name="prefill", full_layers=set(),
        all_layer_io=True, selected_outputs=set(),
    )
    tensors = dict(capture_ctx.captures)
    tensors["ids"] = np.asarray(ids, dtype=np.int64)

    # No layer/global hooks during generation: only top1/top2/margin per step.
    capture_ctx.enabled = False
    capture_ctx.full_layers = set()
    capture_ctx.all_layer_io = False
    capture_ctx.selected_outputs = set()
    top1_ids: List[int] = []
    top2_ids: List[int] = []
    top1_values: List[float] = []
    top2_values: List[float] = []
    current_logits = logits
    for step in range(greedy_steps):
        logits_np = np.asarray(current_logits[0, -1, :].astype(mx.float32))
        top1 = int(logits_np.argmax())
        masked = logits_np.copy()
        masked[top1] = -np.inf
        top2 = int(masked.argmax())
        top1_ids.append(top1)
        top2_ids.append(top2)
        top1_values.append(float(logits_np[top1]))
        top2_values.append(float(logits_np[top2]))
        if step + 1 < greedy_steps:
            next_input = mx.array([[top1]], dtype=mx.int32)
            current_logits = model(next_input, cache=cache)
            mx.eval(current_logits)
    top1_logits = np.asarray(top1_values, dtype=np.float32)
    top2_logits = np.asarray(top2_values, dtype=np.float32)
    tensors["greedy_tokens"] = np.asarray(top1_ids, dtype=np.int64)
    tensors["greedy_top1"] = np.asarray(top1_ids, dtype=np.int64)
    tensors["greedy_top2"] = np.asarray(top2_ids, dtype=np.int64)
    tensors["greedy_top1_logits"] = top1_logits
    tensors["greedy_top2_logits"] = top2_logits
    tensors["greedy_margins"] = top1_logits - top2_logits
    metadata = {
        "prompt_text": P3_PROMPT,
        "messages": messages,
        "encoder": "Qwen4Tokenizer.apply_chat_template via mtplx.chat_encoding.encode_chat_messages",
        "enable_thinking": False,
        "token_ids": ids,
        "num_tokens": len(ids),
        "raw_prompt": False,
        "greedy_steps": greedy_steps,
        "temperature": 0,
        "mtp": False,
    }
    return CaptureResult(tensors, metadata)


# ─── Fixed inventory and numpy-only self-check ──────────────────────────────

def _layer_rel(layer: int, pass_name: str, tensor: str) -> str:
    return f"layer_{layer:02d}_{pass_name}_{tensor}.npy"


def _global_rel(pass_name: str, tensor: str) -> str:
    return f"global_{pass_name}_{tensor}.npy"


def _common_internal_names() -> List[str]:
    names = ["layer_in", "layer_out", "moe_in", "moe_out", "moe_router_probs", "moe_topk_idx"]
    for role in ("attn", "mlp"):
        names.extend((f"hc_{role}_in", f"hc_{role}_mixed", f"hc_{role}_inject"))
    return names


def required_capture_files() -> Dict[str, List[str]]:
    required: Dict[str, List[str]] = {
        "P1": ["ids.npy", _global_rel("prefill", "embed_out"),
               _global_rel("prefill", "final_mixed"), _global_rel("prefill", "logits")],
        "P2": ["ids.npy", "decode_ids.npy", _global_rel("prefill", "final_mixed"),
               _global_rel("prefill", "logits"), _global_rel("decode", "final_mixed"),
               _global_rel("decode", "logits")],
        "P3": ["ids.npy", _global_rel("prefill", "final_mixed"),
               _global_rel("prefill", "logits"), "greedy_tokens.npy", "greedy_top1.npy",
               "greedy_top2.npy", "greedy_margins.npy", "greedy_top1_logits.npy",
               "greedy_top2_logits.npy"],
    }
    for layer in (*range(5), 39):
        required["P1"].append(_layer_rel(layer, "prefill", "layer_out"))
    for pass_name in ("prefill", "decode"):
        for layer in ALL_LAYERS:
            required["P2"].extend((_layer_rel(layer, pass_name, "layer_in"),
                                   _layer_rel(layer, pass_name, "layer_out")))
        for layer in P2_FULL_LAYERS:
            for name in _common_internal_names():
                rel = _layer_rel(layer, pass_name, name)
                if rel not in required["P2"]:
                    required["P2"].append(rel)
        for layer in GDN_FULL_LAYERS:
            for name in ("gdn_in", "gdn_out", "gdn_q", "gdn_k", "gdn_v", "gdn_a",
                         "gdn_b", "gdn_y", "gdn_conv_state", "gdn_rec_state"):
                required["P2"].append(_layer_rel(layer, pass_name, name))
        for layer in QSA_FULL_LAYERS:
            for name in ("qsa_in", "qsa_out", "qsa_q_post_rope", "qsa_k_post_rope",
                         "qsa_v_post_rope"):
                required["P2"].append(_layer_rel(layer, pass_name, name))
        for name in ("ple_in", "ple_out", "ple_rows", "ple_emb"):
            required["P2"].append(_layer_rel(1, pass_name, name))
    for layer in ALL_LAYERS:
        required["P3"].extend((_layer_rel(layer, "prefill", "layer_in"),
                               _layer_rel(layer, "prefill", "layer_out")))
    return required


def _metrics(ref: np.ndarray, cand: np.ndarray) -> Dict[str, float]:
    ref64 = np.asarray(ref, dtype=np.float64)
    cand64 = np.asarray(cand, dtype=np.float64)
    delta = ref64 - cand64
    ref_norm = float(np.linalg.norm(ref64))
    cand_norm = float(np.linalg.norm(cand64))
    denom = ref_norm * cand_norm
    return {
        "rel_l2": float(np.linalg.norm(delta) / ref_norm) if ref_norm else float("inf"),
        "max_abs": float(np.max(np.abs(delta))) if delta.size else 0.0,
        "cos": float(np.sum(ref64 * cand64) / denom) if denom else 0.0,
    }


def _kl_from_logits(ref: np.ndarray, cand: np.ndarray) -> float:
    ref64 = np.asarray(ref, dtype=np.float64).reshape(-1)
    cand64 = np.asarray(cand, dtype=np.float64).reshape(-1)
    ref_log = ref64 - np.max(ref64)
    cand_log = cand64 - np.max(cand64)
    ref_log -= np.log(np.sum(np.exp(ref_log)))
    cand_log -= np.log(np.sum(np.exp(cand_log)))
    return float(np.sum(np.exp(ref_log) * (ref_log - cand_log)))


def _round_bf16(values: np.ndarray) -> np.ndarray:
    """Round f32 to bf16 with round-to-nearest-even, returned as f32."""
    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    rounded = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) << 16
    return rounded.view(np.float32)


def _bf16_ulp(values: np.ndarray) -> np.ndarray:
    values32 = np.asarray(values, dtype=np.float32)
    bits = values32.view(np.uint32)
    exponent = ((bits >> 23) & 0xFF).astype(np.int32)
    powers = np.where(exponent == 0, -133, exponent - 127 - 7)
    return np.ldexp(np.ones(values32.shape, dtype=np.float32), powers)


class _SafeTensorReader:
    """Minimal numpy/struct/memmap reader; never imports MLX."""
    def __init__(self, pack: Path):
        self.pack = pack
        self.index = json.loads((pack / "model.safetensors.index.json").read_text())["weight_map"]

    def get(self, name: str) -> np.ndarray:
        path = self.pack / self.index[name]
        with path.open("rb") as handle:
            header_len = struct.unpack("<Q", handle.read(8))[0]
            metadata = json.loads(handle.read(header_len))[name]
        start, end = metadata["data_offsets"]
        raw = np.memmap(
            path, dtype=np.uint8, mode="r", offset=8 + header_len + start,
            shape=(end - start,),
        )
        dtype = metadata["dtype"]
        shape = tuple(metadata["shape"])
        if dtype == "BF16":
            return ((raw.view(np.uint16).astype(np.uint32) << 16)
                    .view(np.float32).reshape(shape))
        if dtype == "U32":
            return raw.view(np.uint32).reshape(shape)
        if dtype == "F32":
            return raw.view(np.float32).reshape(shape)
        raise TypeError(f"Unsupported safetensors dtype {dtype} for {name}")


def _numpy_top_mixer(hyper: np.ndarray, norm_w: np.ndarray, down: np.ndarray,
                     up: np.ndarray) -> np.ndarray:
    x = np.asarray(hyper, dtype=np.float32).reshape(4, 2048)
    grouped = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)
    normed = grouped.reshape(-1) * norm_w
    z = (down @ normed) / 4.0
    low = z / (1.0 + np.exp(-z))
    gates = 1.0 / (1.0 + np.exp(-(up @ low)))
    return np.mean(
        gates.reshape(4, 2048) * normed.reshape(4, 2048), axis=0, dtype=np.float32
    )


def _numpy_lm_head(hidden: np.ndarray, weight: np.ndarray, scales: np.ndarray,
                   biases: np.ndarray) -> np.ndarray:
    """8-bit g64 matvec; each dequantized f32 chunk is only 8 MiB."""
    hidden = np.asarray(hidden, dtype=np.float32).reshape(-1)
    vocab, packed = weight.shape
    if hidden.size != 2048 or packed * 4 != hidden.size or scales.shape != (vocab, 32):
        raise ValueError(f"Unexpected lm_head geometry: {weight.shape} {scales.shape}")
    out = np.empty(vocab, dtype=np.float32)
    chunk_rows = 1024
    for row0 in range(0, vocab, chunk_rows):
        row1 = min(vocab, row0 + chunk_rows)
        q = weight[row0:row1].view(np.uint8).astype(np.float32)
        q = q.reshape(row1 - row0, 32, 64)
        q *= scales[row0:row1, :, None]
        q += biases[row0:row1, :, None]
        out[row0:row1] = q.reshape(row1 - row0, 2048) @ hidden
    return out


class _SelfCheck:
    def __init__(self, dumps_dir: Path):
        self.dumps_dir = dumps_dir.expanduser().resolve()
        self.failures: List[str] = []
        self.results: List[Dict[str, Any]] = []
        self.manifest: Dict[str, Any] = {}

    def check(self, condition: bool, label: str, detail: str = "") -> bool:
        if not condition:
            message = f"{label}{': ' + detail if detail else ''}"
            self.failures.append(message)
            print(f"FAIL {message}")
        return bool(condition)

    def parity(self, test: str, tensor: str, ref: np.ndarray, cand: np.ndarray,
               *, rel_limit: Optional[float] = None, exact: bool = False,
               bf16_ulp: bool = False, kl_limit: Optional[float] = None) -> bool:
        if ref.shape != cand.shape:
            return self.check(False, f"{test}/{tensor}", f"shape {cand.shape} != {ref.shape}")
        if not np.all(np.isfinite(ref)) or not np.all(np.isfinite(cand)):
            return self.check(False, f"{test}/{tensor}", "non-finite values")
        values = _metrics(ref, cand)
        passed = True
        if exact:
            passed = bool(np.array_equal(ref, cand))
        if bf16_ulp and not np.array_equal(ref, cand):
            passed = bool(np.all(
                np.abs(ref.astype(np.float32) - cand.astype(np.float32)) <= _bf16_ulp(ref)
            ))
            values["bf16_ulp_fallback"] = True
        if rel_limit is not None:
            passed = passed and values["rel_l2"] <= rel_limit
        if kl_limit is not None:
            values["kl"] = _kl_from_logits(ref, cand)
            passed = passed and -1e-12 <= values["kl"] <= kl_limit
        values.update({"test": test, "tensor": tensor, "pass": bool(passed)})
        self.results.append(values)
        print(json.dumps(values, sort_keys=True, allow_nan=True))
        if not passed:
            self.failures.append(f"{test}/{tensor}: {values}")
        return bool(passed)

    def load(self, prompt: str, rel: str) -> np.ndarray:
        path = self.dumps_dir / prompt / rel
        if not path.is_file():
            raise FileNotFoundError(path)
        return np.load(path, allow_pickle=False)

    def verify_inventory_and_hashes(self) -> bool:
        manifest_path = self.dumps_dir / "CAPTURE_MANIFEST.json"
        if not self.check(manifest_path.is_file(), "manifest", str(manifest_path)):
            return False
        try:
            self.manifest = json.loads(manifest_path.read_text())
        except Exception as exc:
            return self.check(False, "manifest JSON", repr(exc))
        entries = self.manifest.get("files")
        if not self.check(isinstance(entries, list) and bool(entries), "manifest files"):
            return False
        by_path: Dict[str, Dict[str, Any]] = {}
        for entry in entries:
            rel = entry.get("path", "")
            if not self.check(isinstance(rel, str) and rel and rel not in by_path,
                              "manifest unique path", str(rel)):
                continue
            by_path[rel] = entry
            path = self.dumps_dir / rel
            if not self.check(path.is_file(), "manifest file exists", rel):
                continue
            self.check(sha256_file(path) == entry.get("sha256"), "manifest sha256", rel)
            if rel.endswith(".npy"):
                try:
                    arr = np.load(path, allow_pickle=False)
                    self.check(list(arr.shape) == entry.get("shape"), "manifest shape", rel)
                    self.check(str(arr.dtype) == entry.get("dtype"), "manifest dtype", rel)
                except Exception as exc:
                    self.check(False, "manifest npy readable", f"{rel}: {exc!r}")
        for prompt, relatives in required_capture_files().items():
            for rel in relatives:
                full_rel = f"{prompt}/{rel}"
                self.check(full_rel in by_path, "required file in manifest", full_rel)
                self.check((self.dumps_dir / full_rel).is_file(), "required file on disk", full_rel)
        self.check(self.manifest.get("script_sha256") == sha256_file(Path(__file__).resolve()),
                   "script provenance sha256")
        for key in ("mtplx_commit", "mtplx_tree_sha", "extraction_method", "python_version",
                    "mlx_version", "mlx_lm_version", "numpy_version", "mx_default_device",
                    "env_mtplx", "pack_resolved_sha", "pack_config_sha256", "pack_index_sha256",
                    "timestamp", "duration_seconds", "prompts"):
            self.check(key in self.manifest, "manifest provenance field", key)
        self.check(self.manifest.get("mlx_lm_version") not in (None, "", "pinned"),
                   "real mlx-lm version", str(self.manifest.get("mlx_lm_version")))
        self.check(self.manifest.get("eos_token_id") == EOS_TOKEN_ID, "EOS token id")
        self.check(self.manifest.get("pack_resolved_sha") == _pack_resolved_sha(),
                   "pack resolved_sha")
        self.check(self.manifest.get("pack_config_sha256") == sha256_file(PACK_DIR / "config.json"),
                   "pack config sha256")
        self.check(self.manifest.get("pack_index_sha256") ==
                   sha256_file(PACK_DIR / "model.safetensors.index.json"), "pack index sha256")
        self.check(not any("_greedy_" in rel for rel in by_path), "no per-layer greedy captures")
        return not self.failures

    def verify_prompt_contracts(self) -> None:
        prompts = self.manifest.get("prompts", {})
        for name in ("P1", "P2", "P3"):
            self.check(name in prompts, "prompt manifest", name)
            if name not in prompts:
                continue
            ids = self.load(name, "ids.npy")
            self.check(ids.dtype == np.int64 and ids.ndim == 1, f"{name} ids dtype/shape",
                       f"{ids.dtype} {ids.shape}")
            self.check(ids.tolist() == prompts[name].get("token_ids"), f"{name} ids provenance")
            self.check(len(ids) == prompts[name].get("num_tokens"), f"{name} num_tokens")
        self.check(self.load("P1", "ids.npy").tolist() == [9419], "P1 ids [9419]")
        p2_ids = self.load("P2", "ids.npy")
        self.check(len(p2_ids) >= 16 and EOS_TOKEN_ID not in p2_ids, "P2 >=16 tokens without EOS")
        p3_ids = self.load("P3", "ids.npy")
        self.check(100 <= len(p3_ids) <= 200, "P3 100..200 tokens", str(len(p3_ids)))
        p3 = prompts.get("P3", {})
        messages = p3.get("messages")
        self.check(isinstance(messages, list) and len(messages) == 1 and
                   messages[0].get("role") == "user", "P3 exactly one user message")
        self.check(p3.get("enable_thinking") is False, "P3 enable_thinking=False")
        self.check(p3.get("temperature") == 0 and p3.get("mtp") is False, "P3 greedy mtp/temperature")
        decode_ids = self.load("P2", "decode_ids.npy")
        self.check(decode_ids.dtype == np.int64 and decode_ids.shape == (1,),
                   "P2 one decode id", f"{decode_ids.dtype} {decode_ids.shape}")
        for name in ("greedy_tokens", "greedy_top1", "greedy_top2"):
            arr = self.load("P3", f"{name}.npy")
            self.check(arr.dtype == np.int64 and arr.shape == (32,), f"P3 {name}",
                       f"{arr.dtype} {arr.shape}")
        top1 = self.load("P3", "greedy_top1.npy")
        top2 = self.load("P3", "greedy_top2.npy")
        aliases = self.load("P3", "greedy_tokens.npy")
        self.check(np.array_equal(top1, aliases) and np.all(top1 != top2), "P3 greedy top1/top2")
        top1_logits = self.load("P3", "greedy_top1_logits.npy")
        top2_logits = self.load("P3", "greedy_top2_logits.npy")
        margins = self.load("P3", "greedy_margins.npy")
        self.check(top1_logits.shape == top2_logits.shape == margins.shape == (32,),
                   "P3 greedy logit/margin shapes")
        self.parity("P3", "greedy_margins", top1_logits - top2_logits, margins, exact=True)
        for name in ("P2", "P3"):
            logits = self.load(name, _global_rel("prefill", "logits"))
            expected = (len(self.load(name, "ids.npy")), 248320)
            self.check(logits.shape == expected, f"{name} logits all positions",
                       f"{logits.shape} != {expected}")

    def verify_p1(self) -> None:
        mapping = {f"layer_{i:02d}_out": _layer_rel(i, "prefill", "layer_out")
                   for i in (*range(5), 39)}
        mapping.update({"final_mixed": _global_rel("prefill", "final_mixed"),
                        "logits_last": _global_rel("prefill", "logits"),
                        "embed_out": _global_rel("prefill", "embed_out")})
        for name, rel in mapping.items():
            ref = np.load(V1_DUMPS / f"{name}.npy", allow_pickle=False)
            cand = self.load("P1", rel).reshape(ref.shape)
            self.parity("P1_vs_v1", name, ref, cand, bf16_ulp=True)

    def verify_p2_consistency(self) -> None:
        for pass_name in ("prefill", "decode"):
            for layer in range(1, 40):
                previous = self.load("P2", _layer_rel(layer - 1, pass_name, "layer_out"))
                current = self.load("P2", _layer_rel(layer, pass_name, "layer_in"))
                self.parity(f"P2_{pass_name}", f"layer_chain_{layer - 1:02d}_{layer:02d}",
                            previous, current, exact=True)
            for layer in P2_FULL_LAYERS:
                layer_in = self.load("P2", _layer_rel(layer, pass_name, "layer_in"))
                attn_in = self.load("P2", _layer_rel(layer, pass_name, "hc_attn_in"))
                if layer == 1:
                    ple_out = self.load("P2", _layer_rel(1, pass_name, "ple_out"))
                    # DecoderLayer adds two bf16 streams; emulate its rounding before
                    # comparing with the captured bf16 sum (the unrounded f32 sum
                    # naturally differs by roughly 1.6e-3 in rel_l2).
                    expected_attn = _round_bf16(layer_in + ple_out)
                    self.parity(f"P2_{pass_name}", "layer_01_hc_attn_in", expected_attn,
                                attn_in, rel_limit=1e-4)
                else:
                    self.parity(f"P2_{pass_name}", f"layer_{layer:02d}_hc_attn_in",
                                layer_in, attn_in, exact=True)
                hc_mlp_in = self.load("P2", _layer_rel(layer, pass_name, "hc_mlp_in"))
                moe_out = self.load("P2", _layer_rel(layer, pass_name, "moe_out"))
                inject = self.load("P2", _layer_rel(layer, pass_name, "hc_mlp_inject"))
                layer_out = self.load("P2", _layer_rel(layer, pass_name, "layer_out"))
                expected = hc_mlp_in + (
                    moe_out[..., None, :] * inject[..., :, None]
                ).reshape(hc_mlp_in.shape)
                self.parity(f"P2_{pass_name}", f"layer_{layer:02d}_mlp_write", expected,
                            layer_out, rel_limit=1e-2)

    def verify_shapes(self) -> None:
        for pass_name in ("prefill", "decode"):
            seq = len(self.load("P2", "ids.npy")) if pass_name == "prefill" else 1
            for layer in ALL_LAYERS:
                for name in ("layer_in", "layer_out"):
                    arr = self.load("P2", _layer_rel(layer, pass_name, name))
                    self.check(arr.shape == (seq, 8192), f"P2 {pass_name} {name} shape",
                               f"layer={layer} {arr.shape}")
            for layer in P2_FULL_LAYERS:
                expected = {
                    "hc_attn_in": (seq, 8192), "hc_mlp_in": (seq, 8192),
                    "hc_attn_mixed": (seq, 2048), "hc_mlp_mixed": (seq, 2048),
                    "hc_attn_inject": (seq, 4), "hc_mlp_inject": (seq, 4),
                    "moe_in": (seq, 2048), "moe_out": (seq, 2048),
                    "moe_router_probs": (seq, 256), "moe_topk_idx": (seq, 8),
                }
                for name, shape in expected.items():
                    arr = self.load("P2", _layer_rel(layer, pass_name, name))
                    self.check(arr.shape == shape, f"P2 {pass_name} {name} shape",
                               f"layer={layer} {arr.shape} != {shape}")
                idx = self.load("P2", _layer_rel(layer, pass_name, "moe_topk_idx"))
                self.check(idx.dtype == np.int64, "P2 moe_topk_idx int64", str(idx.dtype))
            for layer in GDN_FULL_LAYERS:
                shapes = {
                    "gdn_in": (seq, 2048), "gdn_out": (seq, 2048),
                    "gdn_q": (seq, 16, 128), "gdn_k": (seq, 16, 128),
                    "gdn_v": (seq, 32, 128), "gdn_y": (seq, 32, 128),
                    "gdn_a": (seq, 32), "gdn_b": (seq, 32),
                    "gdn_conv_state": (3, 8192), "gdn_rec_state": (32, 128, 128),
                }
                for name, shape in shapes.items():
                    arr = self.load("P2", _layer_rel(layer, pass_name, name))
                    self.check(arr.shape == shape and arr.dtype == np.float32,
                               f"P2 {pass_name} {name} shape/dtype",
                               f"layer={layer} {arr.shape} {arr.dtype}; expected {shape} f32")
            for layer in QSA_FULL_LAYERS:
                for name in ("qsa_q_post_rope", "qsa_k_post_rope", "qsa_v_post_rope"):
                    arr = self.load("P2", _layer_rel(layer, pass_name, name))
                    self.check(arr.ndim == 4 and arr.shape[0] == 1 and arr.shape[-1] == 256,
                               f"P2 {pass_name} {name} rank", f"layer={layer} {arr.shape}")
            rows = self.load("P2", _layer_rel(1, pass_name, "ple_rows"))
            emb = self.load("P2", _layer_rel(1, pass_name, "ple_emb"))
            self.check(rows.dtype == np.int64 and rows.shape == (seq, 16),
                       "P2 ple_rows", f"{rows.dtype} {rows.shape}")
            self.check(emb.shape == (seq, 2048), "P2 ple_emb shape", str(emb.shape))
        p3_seq = len(self.load("P3", "ids.npy"))
        for layer in ALL_LAYERS:
            for name in ("layer_in", "layer_out"):
                arr = self.load("P3", _layer_rel(layer, "prefill", name))
                self.check(arr.shape == (p3_seq, 8192), f"P3 {name} shape",
                           f"layer={layer} {arr.shape}")

    def verify_numpy_top(self) -> None:
        reader = _SafeTensorReader(PACK_DIR)
        prefix = "language_model.model.hyper_connection_mixer."
        norm = reader.get(prefix + "hc_norm.weight")
        down = reader.get(prefix + "input_mix_weight_down.weight")
        up = reader.get(prefix + "input_mix_weight_up.weight")
        lm_weight = reader.get("language_model.lm_head.weight")
        lm_scales = reader.get("language_model.lm_head.scales")
        lm_biases = reader.get("language_model.lm_head.biases")
        for prompt in ("P2", "P3"):
            hyper = self.load(prompt, _layer_rel(39, "prefill", "layer_out"))[-1]
            mixed = _numpy_top_mixer(hyper, norm, down, up)
            logits = _numpy_lm_head(mixed, lm_weight, lm_scales, lm_biases)
            captured = self.load(prompt, _global_rel("prefill", "logits"))[-1]
            self.parity("numpy_top_last_position", prompt, captured, logits, kl_limit=1e-3)

    def run(self) -> bool:
        print(f"=== Self-check on {self.dumps_dir} ===")
        inventory_ok = self.verify_inventory_and_hashes()
        if inventory_ok:
            self.verify_prompt_contracts()
            self.verify_p1()
            self.verify_p2_consistency()
            self.verify_shapes()
            self.verify_numpy_top()
        else:
            print("Inventory/provenance failed; numerical checks are fail-closed and were not run.")
        passed = not self.failures
        report = {
            "test": "S2", "pass": passed, "failures": self.failures,
            "results": self.results, "manifest_files": len(self.manifest.get("files", [])),
        }
        REPO_V2_DIR.mkdir(parents=True, exist_ok=True)
        (REPO_V2_DIR / "compare_s2.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=True) + "\n"
        )
        print(f"=== Self-check {'PASSED' if passed else 'FAILED'} ({len(self.failures)} failures) ===")
        return passed


def self_check(dumps_dir: Path) -> bool:
    return _SelfCheck(dumps_dir).run()


# ─── Main ───────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path,
                        default=Path("~/.cache/llm-homelab/dumps/v2").expanduser())
    parser.add_argument("--prompts", default="P1,P2,P3")
    parser.add_argument("--decode-steps", type=int, default=1)
    parser.add_argument("--greedy", type=int, default=32)
    parser.add_argument("--layers", default=",".join(map(str, P2_FULL_LAYERS)))
    parser.add_argument("--self-check", type=Path, metavar="DIR")
    parser.add_argument("--verify-extraction", action="store_true")
    args = parser.parse_args()

    if args.self_check:
        raise SystemExit(0 if self_check(args.self_check) else 1)
    if args.verify_extraction:
        verified = ensure_clean_extraction()
        print(json.dumps({
            "commit": _git("rev-parse", f"{MTPLX_COMMIT}^{{commit}}"),
            "tree": _git("rev-parse", f"{MTPLX_COMMIT}^{{tree}}"),
            "verified_blobs": verified,
        }, indent=2, sort_keys=True))
        return

    started = time.monotonic()
    timestamp = datetime.now(timezone.utc).isoformat()
    env_mtplx = {key: value for key, value in os.environ.items() if key.startswith("MTPLX_")}
    check_no_competing_processes()
    verified_blobs = ensure_clean_extraction()
    tree_sha = _git("rev-parse", f"{MTPLX_COMMIT}^{{tree}}")
    commit_sha = _git("rev-parse", f"{MTPLX_COMMIT}^{{commit}}")
    sys.path.insert(0, str(CLEAN_DIR))

    import mlx.core as mx
    from mtplx.runtime import _load_tokenizer_resilient, load

    prompt_names = [item.strip() for item in args.prompts.split(",") if item.strip()]
    if not prompt_names or len(set(prompt_names)) != len(prompt_names):
        raise ValueError("--prompts must be a non-empty unique list")
    unknown = set(prompt_names) - {"P1", "P2", "P3"}
    if unknown:
        raise ValueError(f"Unknown prompts: {sorted(unknown)}")
    full_layers = {int(item.strip()) for item in args.layers.split(",") if item.strip()}
    if not full_layers <= set(ALL_LAYERS):
        raise ValueError(f"Invalid capture layers: {sorted(full_layers)}")

    config = json.loads((PACK_DIR / "config.json").read_text())
    tokenizer = _load_tokenizer_resilient(PACK_DIR, config)
    verify_tokenizer_class(tokenizer)
    runtime = load(str(PACK_DIR), mtp=False)
    model = runtime.model
    text_model = model.language_model.model
    output = args.out.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)

    manifest: Dict[str, Any] = {
        "timestamp": timestamp,
        "duration_seconds": 0.0,
        "mtplx_commit": commit_sha,
        "mtplx_tree_sha": tree_sha,
        "extraction_method": (
            f"verify existing git archive extraction; if absent: git -C {MTPLX_REPO} archive "
            f"--format=tar {MTPLX_COMMIT} mtplx | tar -x -C {CLEAN_DIR}"
        ),
        "verified_source_blobs": verified_blobs,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "python_version": sys.version.split()[0],
        "mlx_version": mx.__version__,
        "mlx_lm_version": importlib.metadata.version("mlx-lm"),
        "numpy_version": np.__version__,
        "mx_default_device": str(mx.default_device()),
        "env_mtplx": env_mtplx,
        "pack_resolved_sha": _pack_resolved_sha(),
        "pack_config_sha256": sha256_file(PACK_DIR / "config.json"),
        "pack_index_sha256": sha256_file(PACK_DIR / "model.safetensors.index.json"),
        "eos_token_id": EOS_TOKEN_ID,
        "manual_loop": "embed -> tile -> 40 layers(ssm_mask=None) -> mx.eval(h) per layer -> mixer -> lm_head",
        "prompts": {},
        "files": [],
    }

    install_patches(text_model)
    try:
        for prompt_name in prompt_names:
            prompt_started = time.monotonic()
            print(f"\n=== Capturing {prompt_name} ===", flush=True)
            if prompt_name == "P3":
                result = run_p3_capture(tokenizer, model, args.greedy)
            else:
                text = P1_PROMPT if prompt_name == "P1" else P2_PROMPT
                ids = list(tokenizer.encode(text))
                result = run_raw_capture(
                    prompt_name, ids, model, full_layers, args.decode_steps
                )
            prompt_dir = output / prompt_name
            if prompt_dir.exists():
                shutil.rmtree(prompt_dir)
            prompt_dir.mkdir(parents=True)
            for name, array in sorted(result.tensors.items()):
                path = prompt_dir / f"{name}.npy"
                np.save(path, array, allow_pickle=False)
                manifest["files"].append({
                    "path": str(path.relative_to(output)),
                    "shape": list(array.shape),
                    "dtype": str(array.dtype),
                    "sha256": sha256_file(path),
                })
            result.prompt_manifest["capture_seconds"] = time.monotonic() - prompt_started
            manifest["prompts"][prompt_name] = result.prompt_manifest
            print(
                f"Captured {prompt_name}: {len(result.tensors)} files, "
                f"{result.prompt_manifest['num_tokens']} tokens, "
                f"{result.prompt_manifest['capture_seconds']:.2f}s",
                flush=True,
            )
    finally:
        remove_patches()

    manifest["files"].sort(key=lambda entry: entry["path"])
    manifest["duration_seconds"] = time.monotonic() - started
    serialized = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    manifest_path = output / "CAPTURE_MANIFEST.json"
    manifest_path.write_text(serialized)
    REPO_V2_DIR.mkdir(parents=True, exist_ok=True)
    (REPO_V2_DIR / "CAPTURE_MANIFEST.json").write_text(serialized)
    print(f"\nManifest: {manifest_path}")
    print(f"Manifest copy: {REPO_V2_DIR / 'CAPTURE_MANIFEST.json'}")
    print(f"Capture complete: {len(manifest['files'])} files in {manifest['duration_seconds']:.2f}s")


if __name__ == "__main__":
    main()
