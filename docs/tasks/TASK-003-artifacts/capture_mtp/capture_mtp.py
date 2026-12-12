#!/usr/bin/env python3
"""Capture the MTPLX MTP draft-head references for the V13a CPU oracle.

Slice V13a of the V1 plan (`docs/reviews/2026-12-12-plano-v1-fatias.md`,
section "V13a"). The reference is MTPLX at ``3e6782b2`` extracted clean in
``/tmp/mtplx-clean-v2``; the pack is never written and never copied.

What is captured (all of it on the EAGER route, never the compiled/fused
lanes):

1. ``P3`` teacher-forced pass over the v2 P3 prompt (156 tokens): the trunk's
   pre-mixer WIDENED stream per position, ``next_token_ids``, the MTP
   ``_prepare_inputs_eager`` intermediates (``pre_fc_norm_hidden``,
   ``pre_fc_norm_embedding``, ``fc_embedding``, ``fc_hidden``), the prepared
   (fused) input, the MTP layer's pre-mixer output (the recursion state
   returned by ``fuse_and_run``), the head mixer output and the depth-1 and
   depth-2 draft logits, plus the MTP QSA cache keys/values.
2. ``P3_GREEDY`` pass: 32 greedy steps of the deployment draft loop
   (``generation.generate_mtpa``'s cycle: persistent MTP cache, depth 2,
   ``return_hidden`` recursion), recording the same intermediates per step.

The draft head is the trunk's shared ``lm_head`` (untied); the MTP cache
positions come from the cache offset (``mtp_position_mode="cache"``).

Full gate (must hold /tmp/llmh-pack.lock):

  lockf -k /tmp/llmh-pack.lock \\
    /Users/shibuka/Projetos/mtplx/.venv/bin/python -I \\
    docs/tasks/TASK-003-artifacts/capture_mtp/capture_mtp.py \\
    --out "$HOME/.cache/llm-homelab/dumps/v2/MTP"
  python3 -I docs/tasks/TASK-003-artifacts/capture_mtp/capture_mtp.py \\
    --self-check "$HOME/.cache/llm-homelab/dumps/v2/MTP"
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

# ─── Kill switches for every compiled / fused lane ──────────────────────────
#
# They MUST be set before mtplx (and mlx) are imported: the MTPLX load path
# installs the compiled MTP prepare/draft graphs when their flags default on.
# The V13a oracle emulates the eager arithmetic, so anything fused is disabled
# here and recorded in the manifest as provenance.

KILL_SWITCHES = {
    "MTPLX_FUSED_HC": "0",
    "MTPLX_FUSED_HC_V3": "0",
    "MTPLX_FUSED_MOE_DECODE": "0",
    "MTPLX_FUSED_MOE_VERIFY": "0",
    "MTPLX_FUSED_QSA_QKV": "0",
    "MTPLX_QWEN4_HC_PREFILL_READ": "0",
    "MTPLX_QWEN4_COMPILED_MTP_PREPARE": "0",
    "MTPLX_QWEN4_COMPILED_MTP_DRAFT": "0",
    "MTPLX_QWEN4_MTP_HISTORY_CACHE_ONLY": "0",
    "MTPLX_QWEN4EXP_COMPILE": "0",
    "MTPLX_COMPILED_GDN": "0",
    "MTPLX_QSA_DENSE_BAND_SDPA": "0",
    "MTPLX_QWEN4_VERIFY_GLUE": "0",
    "MTPLX_QWEN4_RELAXED_DRAFT_TIES": "0",
    "MTPLX_FRSPEC_LEGACY": "0",
}
for _key, _value in KILL_SWITCHES.items():
    os.environ[_key] = _value

ARTIFACT_DIR = Path(__file__).resolve().parent
MTPLX_REPO = Path("/Users/shibuka/Projetos/mtplx")
MTPLX_COMMIT = "3e6782b2"
CLEAN_DIR = Path("/tmp/mtplx-clean-v2")
PACK_DIR = Path(
    os.path.expanduser("~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed")
)
# Mirrors docs/tasks/TASK-002-artifacts/capture_blocks_v2.py.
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
EOS_TOKEN_ID = 248044
VOCAB = 248_320
HIDDEN = 2048
HC_COUNT = 4
WIDENED = HIDDEN * HC_COUNT
GREEDY_STEPS = 32
DRAFT_DEPTH = 2
NUM_KV_HEADS = 2
HEAD_DIM = 256

TEACHER = "P3"
GREEDY = "P3_GREEDY"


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
    verified: Dict[str, str] = {}
    for relative in (
        "mtplx/models/qwen4_exp.py",
        "mtplx/runtime.py",
        "mtplx/generation.py",
        "mtplx/cache_state.py",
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
            "Ollama is active and cannot be proven idle; stop it before capture"
        )
    print(
        "WARNING: idle `ollama serve` is managed by launchd; continuing.",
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


def _to_numpy(tensor: Any) -> np.ndarray:
    """Convert captures to contiguous f32 (or int64) numpy arrays."""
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
    if not np.issubdtype(arr.dtype, np.integer):
        arr = arr.astype(np.float32, copy=False)
    # Same convention as the v2 captures: drop a singleton batch dimension.
    if arr.ndim > 1 and arr.shape[0] == 1:
        arr = arr[0]
    return np.ascontiguousarray(arr)


class _Recorder:
    """Transparent proxy that records a module's inputs and/or outputs."""

    def __init__(self, module: Any, sink: List[tuple], name: str, *, record_input: bool):
        self._module = module
        self._sink = sink
        self._name = name
        self._record_input = record_input

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if self._record_input and args:
            self._sink.append((f"{self._name}_in", _to_numpy(args[0])))
        result = self._module(*args, **kwargs)
        self._sink.append((f"{self._name}_out", _to_numpy(result)))
        return result

    def __getattr__(self, item: str) -> Any:
        return getattr(self._module, item)


@dataclass
class CaptureResult:
    tensors: Dict[str, np.ndarray]
    prompt_manifest: Dict[str, Any]


# ─── MTP instrumentation ────────────────────────────────────────────────────
#
# The MTP head is patched only with recording proxies around the modules the
# eager route calls (`pre_fc_norm_hidden`, `pre_fc_norm_embedding`,
# `fc_embedding`, `fc_hidden`, `layers[0]`, `hyper_connection_mixer`), so the
# arithmetic executed is the reference's own eager arithmetic. The instance
# attribute `_mtp_prepare_inputs_impl` is re-bound to the (unpatched) eager
# method to prove no compiled prepare graph is installed.

_PATCHED: Dict[str, Any] = {}


def assert_eager_route(mtp: Any) -> None:
    import mlx.core as mx  # noqa: F401  (kept for parity with the probes below)

    impl = getattr(mtp, "_mtp_prepare_inputs_impl", None)
    eager = getattr(type(mtp), "_prepare_inputs_eager", None)
    if impl is None or eager is None:
        raise RuntimeError("MTP head does not expose the eager prepare route")
    if getattr(impl, "__func__", None) is not eager:
        raise RuntimeError(
            "MTP prepare route is not the eager method (a compiled graph is installed)"
        )
    if getattr(mtp, "_mtp_draft_tail_impl", None) is not None:
        raise RuntimeError("MTP compiled draft tail is installed; refusing to capture it")
    if getattr(mtp, "_mtp_draft_tail_failed", False):
        print(
            "WARNING: the MTP draft tail probe failed at load (eager route armed).",
            file=sys.stderr, flush=True,
        )
    layer = mtp.layers[0]
    if getattr(layer.self_attn, "qkv_fused", None) is not None:
        raise RuntimeError("MTP QSA qkv fusion is installed; refusing to capture it")
    if layer.is_linear or "ple" in layer:
        raise RuntimeError("MTP layer is not a full-attention layer without PLE")


def install_patches(mtp: Any) -> List[tuple]:
    sink: List[tuple] = []
    for name in ("pre_fc_norm_hidden", "pre_fc_norm_embedding", "fc_embedding", "fc_hidden"):
        _PATCHED[name] = getattr(mtp, name)
        setattr(mtp, name, _Recorder(getattr(mtp, name), sink, name, record_input=False))
    _PATCHED["layer0"] = mtp.layers[0]
    mtp.layers[0] = _Recorder(mtp.layers[0], sink, "mtp_layer", record_input=True)
    _PATCHED["mixer"] = mtp.hyper_connection_mixer
    mtp.hyper_connection_mixer = _Recorder(
        mtp.hyper_connection_mixer, sink, "head_mixer", record_input=True
    )
    return sink


def remove_patches(mtp: Any) -> None:
    for name in ("pre_fc_norm_hidden", "pre_fc_norm_embedding", "fc_embedding", "fc_hidden"):
        if name in _PATCHED:
            setattr(mtp, name, _PATCHED.pop(name))
    if "layer0" in _PATCHED:
        mtp.layers[0] = _PATCHED.pop("layer0")
    if "mixer" in _PATCHED:
        mtp.hyper_connection_mixer = _PATCHED.pop("mixer")


# Input width of every quantized MTP module, from the head's own geometry
# (`qwen4_exp.py:6983-7032`): the QSA q/k/v projections read the fused
# 2048-wide stream, `o_proj` reads the 16x256 attention output, the MoE
# experts and shared expert read 2048 (their `down_proj` reads 512) and the
# routers read 2048. The contraction of pack shapes below derives each
# module's bit width and group size independently.
MTP_MODULE_INPUTS = {
    "mtp.layers.0.self_attn.q_proj": 2048,
    "mtp.layers.0.self_attn.k_proj": 2048,
    "mtp.layers.0.self_attn.v_proj": 2048,
    "mtp.layers.0.self_attn.o_proj": 4096,
    "mtp.layers.0.mlp.gate": 2048,
    "mtp.layers.0.mlp.shared_expert.gate_proj": 2048,
    "mtp.layers.0.mlp.shared_expert.up_proj": 2048,
    "mtp.layers.0.mlp.shared_expert.down_proj": 512,
    "mtp.layers.0.mlp.shared_expert_gate": 2048,
    "mtp.layers.0.mlp.switch_mlp.gate_proj": 2048,
    "mtp.layers.0.mlp.switch_mlp.up_proj": 2048,
    "mtp.layers.0.mlp.switch_mlp.down_proj": 512,
}


def measure_mtp_group_sizes() -> Dict[str, Dict[str, int]]:
    """Derive bits/group_size from the pack's own shapes (`attach_mtp`)."""
    import mlx.core as mx

    raw = mx.load(str(PACK_DIR / "mtp.safetensors"))
    measured: Dict[str, Dict[str, int]] = {}
    for module, in_features in sorted(MTP_MODULE_INPUTS.items()):
        weight = raw.get(f"{module}.weight")
        scales = raw.get(f"{module}.scales")
        if weight is None or scales is None:
            raise RuntimeError(f"missing MTP tensors for {module}")
        if weight.dtype != mx.uint32 or scales.dtype != mx.bfloat16:
            raise RuntimeError(f"unexpected MTP dtypes for {module}")
        if weight.ndim not in (2, 3):
            raise RuntimeError(f"{module}: weights must be 2-D or 3-D")
        packed_in = int(weight.shape[-1]) * 32
        bits = packed_in // in_features
        if bits not in (4, 8) or packed_in != in_features * bits:
            raise RuntimeError(f"{module}: packed width implies {bits} bits")
        groups = int(scales.shape[-1])
        if in_features % groups:
            raise RuntimeError(f"{module}: {in_features} is not divisible by {groups} groups")
        measured[module] = {
            "bits": bits,
            "group_size": in_features // groups,
            "groups": groups,
            "in_features": in_features,
        }
    group_sizes = {module: data["group_size"] for module, data in measured.items()}
    bits = {module: data["bits"] for module, data in measured.items()}
    if set(group_sizes.values()) != {32, 64}:
        raise RuntimeError(f"unexpected MTP group sizes: {sorted(set(group_sizes.values()))}")
    qsa = [group_sizes[m] for m in group_sizes if m.startswith("mtp.layers.0.self_attn")]
    experts = [group_sizes[m] for m in group_sizes if "switch_mlp" in m]
    dense = [group_sizes[m] for m in group_sizes if "switch_mlp" not in m
             and not m.startswith("mtp.layers.0.self_attn")]
    if set(qsa) != {32} or set(experts) != {32} or set(dense) != {64}:
        raise RuntimeError(
            f"unexpected MTP quantization split: qsa={sorted(set(qsa))}, "
            f"experts={sorted(set(experts))}, dense={sorted(set(dense))}"
        )
    return measured


def mtp_group_size_map(measured: Dict[str, Dict[str, int]]) -> Dict[str, int]:
    return {module: data["group_size"] for module, data in measured.items()}


def _pop_sink(sink: List[tuple]) -> Dict[str, np.ndarray]:
    if not sink:
        raise RuntimeError("no MTP intermediates were recorded")
    recorded = dict(sink)
    sink.clear()
    return recorded


# ─── Manual eager forward of the trunk (same loop as the v2 capture) ────────

def _lm_head_call(model: Any, mixed: Any) -> Any:
    text = model.language_model
    if text.args.tie_word_embeddings:
        return text.model.embed_tokens.as_linear(mixed)
    return text.lm_head(mixed)


def manual_forward(model: Any, ids: List[int], cache: Any) -> Any:
    """embed -> tile(x4) -> 40 eager decoder layers -> mixer -> lm_head."""
    import mlx.core as mx

    text_model = model.language_model.model
    inputs = mx.array([ids], dtype=mx.int32)
    h = text_model.embed_tokens(inputs)
    mx.eval(h)
    h = mx.tile(h, (1, 1, text_model.args.hc_count))
    for layer, layer_cache in zip(text_model.layers, cache):
        h = layer(h, input_ids=inputs, ssm_mask=None, cache=layer_cache)
        mx.eval(h)
    text_model._last_widened = h
    mixed = text_model.hyper_connection_mixer(h)
    mx.eval(mixed)
    logits = _lm_head_call(model, mixed)
    mx.eval(logits)
    return logits


def _top2(logits_row: np.ndarray) -> tuple:
    top1 = int(np.argmax(logits_row))
    masked = logits_row.copy()
    masked[top1] = -np.inf
    top2 = int(np.argmax(masked))
    return top1, top2, float(logits_row[top1] - logits_row[top2])


# ─── Capture passes ─────────────────────────────────────────────────────────

def run_p3_teacher_forced(
    tokenizer: Any, model: Any, ids: List[int], continuation_token: int
) -> CaptureResult:
    """Teacher-forced MTP draft over every v2 P3 position (fresh MTP cache)."""
    import mlx.core as mx
    from mtplx.chat_encoding import encode_chat_messages

    if continuation_token < 0 or continuation_token >= VOCAB:
        raise ValueError(f"continuation token {continuation_token} is outside the vocabulary")
    cache = model.make_cache()
    logits = manual_forward(model, ids, cache)
    del logits
    widened = np.asarray(
        model.language_model.model._last_widened.astype(mx.float32)
    ).reshape(len(ids), WIDENED)

    next_token_ids = list(ids[1:]) + [continuation_token]
    mtp = model.language_model.mtp
    assert_eager_route(mtp)
    mtp_cache = model.make_mtp_cache()
    sink = install_patches(mtp)
    try:
        draft1_logits, draft1_hidden = model.mtp_forward(
            mx.array(widened, dtype=mx.bfloat16).reshape(1, len(ids), WIDENED),
            mx.array([next_token_ids], dtype=mx.int32),
            mtp_cache=mtp_cache,
            return_hidden=True,
        )
        mx.eval(draft1_logits, draft1_hidden)
        prepare = _pop_sink(sink)
        # Depth 2 recurses on the depth-1 pre-mixer output with the depth-1
        # greedy proposal, exactly like the deployment cycle.
        draft1_ids = np.asarray(
            np.argmax(np.asarray(draft1_logits.astype(mx.float32))[0], axis=-1), dtype=np.int64
        )
        offset1 = int(mtp_cache[0].kv.offset)
        if offset1 != len(ids):
            raise RuntimeError(f"MTP cache offset after depth 1 is {offset1}, expected {len(ids)}")
        keys1 = np.asarray(mtp_cache[0].kv.keys[:, :, :offset1, :].astype(mx.float32))
        values1 = np.asarray(mtp_cache[0].kv.values[:, :, :offset1, :].astype(mx.float32))
        draft2_logits, draft2_hidden = model.mtp_forward(
            draft1_hidden,
            mx.array([draft1_ids.tolist()], dtype=mx.int32),
            mtp_cache=mtp_cache,
            return_hidden=True,
        )
        mx.eval(draft2_logits, draft2_hidden)
        prepare2 = _pop_sink(sink)
    finally:
        remove_patches(mtp)

    draft1_logits_np = np.asarray(draft1_logits.astype(mx.float32))[0]
    draft2_logits_np = np.asarray(draft2_logits.astype(mx.float32))[0]
    if draft1_logits_np.shape != (len(ids), VOCAB):
        raise RuntimeError(f"draft1 logits shape {draft1_logits_np.shape}")
    offset2 = int(mtp_cache[0].kv.offset)
    if offset2 != 2 * len(ids):
        raise RuntimeError(f"MTP cache offset after depth 2 is {offset2}, expected {2 * len(ids)}")
    keys2 = np.asarray(mtp_cache[0].kv.keys[:, :, offset1:offset2, :].astype(mx.float32))
    values2 = np.asarray(mtp_cache[0].kv.values[:, :, offset1:offset2, :].astype(mx.float32))

    tensors: Dict[str, np.ndarray] = {
        "ids": np.asarray(ids, dtype=np.int64),
        "widened": widened,
        "next_token_ids": np.asarray(next_token_ids, dtype=np.int64),
        "draft1_token_ids": draft1_ids,
        "prepare_hidden_norm": prepare["pre_fc_norm_hidden_out"],
        "prepare_embedding_norm": prepare["pre_fc_norm_embedding_out"],
        "prepare_embedding_proj": prepare["fc_embedding_out"],
        "prepare_hidden_proj": prepare["fc_hidden_out"],
        "prepared": prepare["mtp_layer_in"],
        "layer_h": prepare["mtp_layer_out"],
        "head_mixed": prepare["head_mixer_out"],
        "draft1_logits": draft1_logits_np,
        "draft2_prepared": prepare2["mtp_layer_in"],
        "draft2_layer_h": prepare2["mtp_layer_out"],
        "draft2_logits": draft2_logits_np,
        "mtp_cache_keys": keys1,
        "mtp_cache_values": values1,
        "mtp_cache_offset": np.asarray([offset1], dtype=np.int64),
        "mtp_cache_keys_depth2": keys2,
        "mtp_cache_values_depth2": values2,
        "mtp_cache_offset_after_depth2": np.asarray([offset2], dtype=np.int64),
    }
    for depth, logits in ((1, draft1_logits_np), (2, draft2_logits_np)):
        tensors[f"draft{depth}_top1"] = np.asarray(
            [_top2(row)[0] for row in logits], dtype=np.int64
        )
        tensors[f"draft{depth}_top2"] = np.asarray(
            [_top2(row)[1] for row in logits], dtype=np.int64
        )
        tensors[f"draft{depth}_margins"] = np.asarray(
            [_top2(row)[2] for row in logits], dtype=np.float32
        )
    manifest = {
        "prompt_text": P3_PROMPT,
        "messages": [{"role": "user", "content": P3_PROMPT}],
        "encoder": "Qwen4Tokenizer.apply_chat_template via mtplx.chat_encoding.encode_chat_messages",
        "enable_thinking": False,
        "token_ids": ids,
        "num_tokens": len(ids),
        "raw_prompt": False,
        "route": "eager",
        "teacher_forced": True,
        "next_token_ids": next_token_ids,
        "continuation_token": continuation_token,
        "draft_depth": DRAFT_DEPTH,
        "mtp_cache_policy": "fresh (teacher-forced pass)",
    }
    return CaptureResult(tensors, manifest)


def run_p3_greedy(
    tokenizer: Any, model: Any, ids: List[int], reference_tokens: List[int]
) -> CaptureResult:
    """32 greedy steps of the deployment draft cycle (persistent MTP cache)."""
    import mlx.core as mx
    from mtplx.chat_encoding import encode_chat_messages

    del tokenizer
    if len(reference_tokens) != GREEDY_STEPS:
        raise ValueError("the greedy reference must contain exactly 32 tokens")
    cache = model.make_cache()
    logits = manual_forward(model, ids, cache)
    hidden = model.language_model.model._last_widened[:, -1:, :]
    mx.eval(hidden)

    mtp = model.language_model.mtp
    assert_eager_route(mtp)
    mtp_cache = model.make_mtp_cache()
    sink = install_patches(mtp)
    try:
        widened_rows: List[np.ndarray] = []
        next_rows: List[int] = []
        prepared_rows: List[np.ndarray] = []
        layer_h_rows: List[np.ndarray] = []
        head_mixed_rows: List[np.ndarray] = []
        draft1_rows: List[np.ndarray] = []
        draft2_rows: List[np.ndarray] = []
        draft1_ids: List[int] = []
        draft2_ids: List[int] = []
        trunk_ids: List[int] = []
        cache_offsets: List[int] = []
        cache_keys: List[np.ndarray] = []
        cache_values: List[np.ndarray] = []
        current_logits = logits
        for step in range(GREEDY_STEPS):
            primary = int(np.argmax(np.asarray(current_logits[0, -1, :].astype(mx.float32))))
            if primary != reference_tokens[step]:
                raise RuntimeError(
                    f"greedy step {step}: trunk argmax {primary} != reference {reference_tokens[step]}"
                )
            trunk_ids.append(primary)
            draft_hidden = hidden
            next_token = primary
            for depth in range(DRAFT_DEPTH):
                # The row this draft call writes is the one at the PRE-call
                # offset: the KV buffers are pre-allocated (step-aligned, 256
                # rows), so the last capacity slot is still zero padding.
                offset_before = int(mtp_cache[0].kv.offset)
                cache_offsets.append(offset_before)
                widened_rows.append(_to_numpy(draft_hidden).reshape(-1))
                draft_logits, draft_hidden = model.mtp_forward(
                    draft_hidden,
                    mx.array([[next_token]], dtype=mx.int32),
                    mtp_cache=mtp_cache,
                    return_hidden=True,
                )
                mx.eval(draft_logits, draft_hidden)
                recorded = _pop_sink(sink)
                draft_row = np.asarray(draft_logits[0, -1, :].astype(mx.float32))
                proposal = int(np.argmax(draft_row))
                cache_keys.append(
                    np.asarray(
                        mtp_cache[0].kv.keys[:, :, offset_before, :].astype(mx.float32)
                    ).reshape(NUM_KV_HEADS, HEAD_DIM)
                )
                cache_values.append(
                    np.asarray(
                        mtp_cache[0].kv.values[:, :, offset_before, :].astype(mx.float32)
                    ).reshape(NUM_KV_HEADS, HEAD_DIM)
                )
                # `recorded` holds the intermediates of THIS draft call.
                prepared_rows.append(_to_numpy(recorded["mtp_layer_in"]).reshape(-1))
                layer_h_rows.append(_to_numpy(recorded["mtp_layer_out"]).reshape(-1))
                head_mixed_rows.append(_to_numpy(recorded["head_mixer_out"]).reshape(-1))
                next_rows.append(next_token)
                if depth == 0:
                    draft1_rows.append(draft_row)
                    draft1_ids.append(proposal)
                else:
                    draft2_rows.append(draft_row)
                    draft2_ids.append(proposal)
                draft_hidden = draft_hidden[:, -1:, :]
                next_token = proposal
            if step + 1 < GREEDY_STEPS:
                current_logits = model(
                    mx.array([[primary]], dtype=mx.int32), cache=cache
                )
                mx.eval(current_logits)
                hidden = model.language_model.model._last_widened[:, -1:, :]
                mx.eval(hidden)
    finally:
        remove_patches(mtp)

    # [kv_heads, calls, head_dim]: one row per draft call, in call order.
    keys = (
        np.stack(cache_keys, axis=1)
        if cache_keys
        else np.zeros((NUM_KV_HEADS, 0, HEAD_DIM), np.float32)
    )
    values = (
        np.stack(cache_values, axis=1)
        if cache_values
        else np.zeros((NUM_KV_HEADS, 0, HEAD_DIM), np.float32)
    )
    tensors: Dict[str, np.ndarray] = {
        "ids": np.asarray(ids, dtype=np.int64),
        "greedy_trunk_tokens": np.asarray(trunk_ids, dtype=np.int64),
        "greedy_widened": _stack_rows(widened_rows, WIDENED),
        "greedy_next_token_ids": np.asarray(next_rows, dtype=np.int64),
        "greedy_prepared": _stack_rows(prepared_rows, WIDENED),
        "greedy_layer_h": _stack_rows(layer_h_rows, WIDENED),
        "greedy_head_mixed": _stack_rows(head_mixed_rows, HIDDEN),
        "greedy_draft1_logits": np.asarray(draft1_rows, dtype=np.float32),
        "greedy_draft2_logits": np.asarray(draft2_rows, dtype=np.float32),
        "greedy_draft1_token_ids": np.asarray(draft1_ids, dtype=np.int64),
        "greedy_draft2_token_ids": np.asarray(draft2_ids, dtype=np.int64),
        "greedy_mtp_cache_offset": np.asarray(cache_offsets, dtype=np.int64),
        "greedy_mtp_cache_keys": keys,
        "greedy_mtp_cache_values": values,
    }
    manifest = {
        "prompt_text": P3_PROMPT,
        "messages": [{"role": "user", "content": P3_PROMPT}],
        "encoder": "Qwen4Tokenizer.apply_chat_template via mtplx.chat_encoding.encode_chat_messages",
        "enable_thinking": False,
        "token_ids": ids,
        "num_tokens": len(ids),
        "raw_prompt": False,
        "route": "eager",
        "teacher_forced": False,
        "greedy_steps": GREEDY_STEPS,
        "draft_depth": DRAFT_DEPTH,
        "draft_calls": len(next_rows),
        "mtp_cache_policy": "persistent (created once, appends one row per draft call)",
        "temperature": 0,
        "reference_tokens": list(reference_tokens),
    }
    return CaptureResult(tensors, manifest)


def _stack_rows(rows: List[np.ndarray], width: int) -> np.ndarray:
    """Stack per-call row vectors into one `[calls, width]` f32 tensor."""
    if not rows:
        return np.zeros((0, width), dtype=np.float32)
    return np.asarray(np.stack(rows, axis=0), dtype=np.float32).reshape(len(rows), width)


# ─── Inventory and numpy-only self-check ───────────────────────────────────

def required_files(prompt: str) -> List[str]:
    if prompt == TEACHER:
        return [
            "ids.npy", "widened.npy", "next_token_ids.npy", "draft1_token_ids.npy",
            "prepare_hidden_norm.npy", "prepare_embedding_norm.npy",
            "prepare_embedding_proj.npy", "prepare_hidden_proj.npy", "prepared.npy",
            "layer_h.npy", "head_mixed.npy", "draft1_logits.npy", "draft2_prepared.npy",
            "draft2_layer_h.npy", "draft2_logits.npy", "mtp_cache_keys.npy",
            "mtp_cache_values.npy", "mtp_cache_keys_depth2.npy",
            "mtp_cache_values_depth2.npy", "mtp_cache_offset.npy",
            "mtp_cache_offset_after_depth2.npy", "draft1_top1.npy", "draft1_top2.npy",
            "draft1_margins.npy", "draft2_top1.npy", "draft2_top2.npy", "draft2_margins.npy",
        ]
    return [
        "ids.npy", "greedy_trunk_tokens.npy", "greedy_widened.npy",
        "greedy_next_token_ids.npy", "greedy_prepared.npy", "greedy_layer_h.npy",
        "greedy_head_mixed.npy", "greedy_draft1_logits.npy", "greedy_draft2_logits.npy",
        "greedy_draft1_token_ids.npy", "greedy_draft2_token_ids.npy",
        "greedy_mtp_cache_offset.npy", "greedy_mtp_cache_keys.npy",
        "greedy_mtp_cache_values.npy",
    ]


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


class _SelfCheck:
    def __init__(self, dumps_dir: Path):
        self.dumps_dir = dumps_dir.expanduser().resolve()
        self.failures: List[str] = []
        self.results: List[Dict[str, Any]] = []

    def check(self, condition: bool, label: str, detail: str = "") -> bool:
        if not condition:
            message = f"{label}{': ' + detail if detail else ''}"
            self.failures.append(message)
            print(f"FAIL {message}")
        return bool(condition)

    def parity(self, test: str, tensor: str, ref: np.ndarray, cand: np.ndarray,
               *, exact: bool = False, rel_limit: Optional[float] = None,
               bf16_ulp: bool = False) -> bool:
        if ref.shape != cand.shape:
            return self.check(False, f"{test}/{tensor}", f"shape {cand.shape} != {ref.shape}")
        if not np.all(np.isfinite(ref)) or not np.all(np.isfinite(cand)):
            return self.check(False, f"{test}/{tensor}", "non-finite values")
        delta = np.asarray(ref, dtype=np.float64) - np.asarray(cand, dtype=np.float64)
        ref_norm = float(np.linalg.norm(np.asarray(ref, dtype=np.float64)))
        rel = float(np.linalg.norm(delta) / ref_norm) if ref_norm else float("inf")
        passed = True
        if exact:
            passed = bool(np.array_equal(ref, cand))
        if bf16_ulp and not np.array_equal(ref, cand):
            passed = bool(np.all(np.abs(delta) <= _bf16_ulp(ref)))
        if rel_limit is not None:
            passed = passed and rel <= rel_limit
        self.results.append({
            "test": test, "tensor": tensor, "rel_l2": rel,
            "max_abs": float(np.max(np.abs(delta))) if delta.size else 0.0,
            "pass": bool(passed),
        })
        print(json.dumps(self.results[-1], sort_keys=True))
        if not passed:
            self.failures.append(f"{test}/{tensor}: rel_l2={rel:.6e}")
        return bool(passed)

    def load(self, prompt: str, rel: str) -> np.ndarray:
        path = self.dumps_dir / prompt / rel
        if not path.is_file():
            raise FileNotFoundError(path)
        return np.load(path, allow_pickle=False)

    def verify_inventory(self) -> bool:
        manifest_path = self.dumps_dir / "CAPTURE_MANIFEST.json"
        if not self.check(manifest_path.is_file(), "manifest", str(manifest_path)):
            return False
        manifest = json.loads(manifest_path.read_text())
        by_path = {entry["path"]: entry for entry in manifest.get("files", [])}
        for prompt in (TEACHER, GREEDY):
            for rel in required_files(prompt):
                full = f"{prompt}/{rel}"
                self.check(full in by_path, "required file in manifest", full)
                self.check((self.dumps_dir / full).is_file(), "required file on disk", full)
        for rel, entry in by_path.items():
            path = self.dumps_dir / rel
            if not path.is_file():
                continue
            self.check(sha256_file(path) == entry.get("sha256"), "manifest sha256", rel)
            if rel.endswith(".npy"):
                arr = np.load(path, allow_pickle=False)
                self.check(list(arr.shape) == entry.get("shape"), "manifest shape", rel)
                self.check(str(arr.dtype) == entry.get("dtype"), "manifest dtype", rel)
        for key in ("mtplx_commit", "mtplx_tree_sha", "script_sha256", "python_version",
                    "mlx_version", "mlx_lm_version", "numpy_version", "mx_default_device",
                    "MTPLX_route", "MTPLX_env_kill_switches", "MTPLX_position_mode",
                    "MTPLX_group_sizes", "MTPLX_draft_head", "pack_resolved_sha",
                    "pack_config_sha256", "pack_mtp_sha256", "timestamp",
                    "duration_seconds", "prompts"):
            self.check(key in manifest, "manifest provenance field", key)
        self.check(manifest.get("MTPLX_route") == "eager", "eager route recorded")
        switches = manifest.get("MTPLX_env_kill_switches", {})
        for key, value in KILL_SWITCHES.items():
            self.check(switches.get(key) == value, "kill switch recorded", key)
        self.check(
            manifest.get("script_sha256") == sha256_file(Path(__file__).resolve()),
            "script provenance sha256",
        )
        return not self.failures

    def verify_contracts(self) -> None:
        prompts = self.manifest.get("prompts", {})
        for prompt in (TEACHER, GREEDY):
            self.check(prompt in prompts, "prompt manifest", prompt)
            if prompt not in prompts:
                continue
            ids = self.load(prompt, "ids.npy")
            self.check(ids.dtype == np.int64 and ids.ndim == 1, f"{prompt} ids", f"{ids.dtype} {ids.shape}")
            self.check(ids.tolist() == prompts[prompt].get("token_ids"), f"{prompt} ids provenance")
            self.check(len(ids) == prompts[prompt].get("num_tokens"), f"{prompt} num_tokens")
        v2 = self.dumps_dir.parent
        v2_ids_path = v2 / "P3" / "ids.npy"
        if v2_ids_path.is_file():
            v2_ids = np.load(v2_ids_path, allow_pickle=False)
            for prompt in (TEACHER, GREEDY):
                self.parity(f"{prompt}_vs_v2", "ids", v2_ids, self.load(prompt, "ids.npy"), exact=True)
            greedy = self.load(GREEDY, "greedy_trunk_tokens.npy")
            self.check(greedy.dtype == np.int64 and greedy.shape == (GREEDY_STEPS,),
                       "greedy trunk tokens", f"{greedy.dtype} {greedy.shape}")
            reference = self.load(self.dumps_dir.parent / "P3", "greedy_tokens.npy")
            self.parity("greedy_vs_v2", "trunk_tokens", reference, greedy, exact=True)

        rows = len(self.load(TEACHER, "ids.npy"))
        shapes = {
            "widened": (rows, WIDENED),
            "prepared": (rows, WIDENED),
            "layer_h": (rows, WIDENED),
            "head_mixed": (rows, HIDDEN),
            "prepare_hidden_norm": (rows, WIDENED),
            # `fc_hidden` runs on the [rows, hc, hidden] view of the normed stream.
            "prepare_hidden_proj": (rows, HC_COUNT, HIDDEN),
            "prepare_embedding_norm": (rows, HIDDEN),
            "prepare_embedding_proj": (rows, HIDDEN),
        }
        for name, expected in shapes.items():
            arr = self.load(TEACHER, f"{name}.npy")
            self.check(arr.shape == expected, f"P3 {name} shape", f"{arr.shape} != {expected}")
            self.check(arr.dtype == np.float32, f"P3 {name} dtype", str(arr.dtype))
        # The prepared input must be the per-substream projection plus the
        # broadcast embedding projection, rounded at the same BF16 boundary.
        projected = self.load(TEACHER, "prepare_hidden_proj.npy").reshape(rows, WIDENED)
        embedding = self.load(TEACHER, "prepare_embedding_proj.npy")
        # Both operands are BF16 tensors in the reference, so the broadcast
        # add rounds once more at the BF16 boundary.
        expected_prepared = _round_bf16(
            projected + np.repeat(embedding[:, None, :], HC_COUNT, axis=1).reshape(rows, WIDENED)
        )
        self.parity("P3_prepare", "broadcast_add", expected_prepared,
                    self.load(TEACHER, "prepared.npy"), exact=True)
        for depth in (1, 2):
            arr = self.load(TEACHER, f"draft{depth}_logits.npy")
            self.check(arr.shape == (rows, VOCAB), f"P3 draft{depth} logits shape", str(arr.shape))
            top1 = np.asarray([int(np.argmax(row)) for row in arr], dtype=np.int64)
            self.parity(
                f"P3_draft{depth}", "argmax_vs_capture",
                self.load(TEACHER, f"draft{depth}_top1.npy"), top1, exact=True,
            )
            margins = self.load(TEACHER, f"draft{depth}_margins.npy")
            expected = np.asarray(
                [float(np.sort(row)[-1] - np.sort(row)[-2]) for row in arr], dtype=np.float32
            )
            self.parity(f"P3_draft{depth}", "margins_vs_capture", expected, margins, exact=True)
        keys = self.load(TEACHER, "mtp_cache_keys.npy")
        self.check(keys.shape == (1, NUM_KV_HEADS, rows, HEAD_DIM),
                   "P3 mtp cache keys", str(keys.shape))
        offset = self.load(TEACHER, "mtp_cache_offset.npy")
        self.check(offset.tolist() == [rows], "P3 mtp cache offset", str(offset.tolist()))

        steps = len(self.load(GREEDY, "greedy_trunk_tokens.npy"))
        calls = GREEDY_STEPS * DRAFT_DEPTH
        for name in ("greedy_widened", "greedy_prepared", "greedy_layer_h"):
            arr = self.load(GREEDY, f"{name}.npy")
            self.check(arr.shape == (calls, WIDENED), f"greedy {name} shape", str(arr.shape))
        arr = self.load(GREEDY, "greedy_head_mixed.npy")
        self.check(arr.shape == (calls, HIDDEN), "greedy head_mixed shape", str(arr.shape))
        for name in ("greedy_draft1_logits", "greedy_draft2_logits"):
            arr = self.load(GREEDY, f"{name}.npy")
            self.check(arr.shape == (GREEDY_STEPS, VOCAB), f"greedy {name} shape", str(arr.shape))
        offsets = self.load(GREEDY, "greedy_mtp_cache_offset.npy")
        self.check(offsets.tolist() == list(range(calls)), "greedy mtp cache offsets",
                   str(offsets.tolist()))
        keys = self.load(GREEDY, "greedy_mtp_cache_keys.npy")
        self.check(keys.shape == (NUM_KV_HEADS, calls, HEAD_DIM), "greedy mtp cache keys",
                   str(keys.shape))
        # The first draft of every step must consume the token the trunk just
        # emitted; the second draft consumes the first draft's own argmax.
        next_ids = self.load(GREEDY, "greedy_next_token_ids.npy")
        trunk = self.load(GREEDY, "greedy_trunk_tokens.npy")
        draft1_ids = self.load(GREEDY, "greedy_draft1_token_ids.npy")
        self.check(next_ids[0::DRAFT_DEPTH].tolist() == trunk.tolist(),
                   "greedy next ids at depth 1", str(next_ids.tolist()))
        self.check(next_ids[1::DRAFT_DEPTH].tolist() == draft1_ids.tolist(),
                   "greedy next ids at depth 2", str(next_ids.tolist()))

    def run(self) -> bool:
        print(f"=== Self-check on {self.dumps_dir} ===")
        self.manifest = json.loads((self.dumps_dir / "CAPTURE_MANIFEST.json").read_text())
        inventory_ok = self.verify_inventory()
        if inventory_ok:
            self.verify_contracts()
        else:
            print("Inventory/provenance failed; numerical checks were not run.")
        passed = not self.failures
        report = {"test": "V13a.capture", "pass": passed, "failures": self.failures,
                  "results": self.results}
        print(f"=== Self-check {'PASSED' if passed else 'FAILED'} ({len(self.failures)} failures) ===")
        print(json.dumps(report["pass"]))
        return passed


# ─── Main ───────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path,
                        default=Path("~/.cache/llm-homelab/dumps/v2/MTP").expanduser())
    parser.add_argument("--greedy", type=int, default=GREEDY_STEPS)
    parser.add_argument("--self-check", type=Path, metavar="DIR")
    args = parser.parse_args()

    if args.self_check:
        raise SystemExit(0 if _SelfCheck(args.self_check).run() else 1)
    if args.greedy != GREEDY_STEPS:
        raise ValueError(f"the V13a capture requires exactly --greedy {GREEDY_STEPS}")

    started = time.monotonic()
    check_no_competing_processes()
    verified_blobs = ensure_clean_extraction()
    tree_sha = _git("rev-parse", f"{MTPLX_COMMIT}^{{tree}}")
    commit_sha = _git("rev-parse", f"{MTPLX_COMMIT}^{{commit}}")
    sys.path.insert(0, str(CLEAN_DIR))

    import mlx.core as mx
    from mtplx.runtime import _load_tokenizer_resilient, load

    config = json.loads((PACK_DIR / "config.json").read_text())
    tokenizer = _load_tokenizer_resilient(PACK_DIR, config)
    verify_tokenizer_class(tokenizer)
    runtime = load(str(PACK_DIR), mtp=True)
    if not runtime.mtp_enabled:
        raise RuntimeError("the runtime did not attach the native MTP head")
    model = runtime.model
    mtp = model.language_model.mtp
    if mtp is None:
        raise RuntimeError("MTP head is absent from the loaded model")
    assert_eager_route(mtp)
    mtp_quantization = measure_mtp_group_sizes()
    mtp_group_sizes = mtp_group_size_map(mtp_quantization)

    output = args.out.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    from mtplx.chat_encoding import encode_chat_messages

    ids = list(encode_chat_messages(tokenizer, [{"role": "user", "content": P3_PROMPT}],
                                   enable_thinking=False))
    if not 100 <= len(ids) <= 200:
        raise ValueError(f"P3 must contain 100..200 tokens, got {len(ids)}")

    v2_dumps = output.parent
    v2_ids_path = v2_dumps / "P3" / "ids.npy"
    v2_greedy_path = v2_dumps / "P3" / "greedy_tokens.npy"
    if not v2_ids_path.is_file() or not v2_greedy_path.is_file():
        raise RuntimeError(
            f"the v2 P3 dumps are required for cross-provenance: {v2_ids_path}"
        )
    v2_ids = np.load(v2_ids_path, allow_pickle=False)
    if ids != v2_ids.tolist():
        raise RuntimeError("P3 encoding differs from the v2 capture")
    reference_tokens = np.load(v2_greedy_path, allow_pickle=False).tolist()
    continuation = reference_tokens[0]

    manifest: Dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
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
        "env_mtplx": {key: value for key, value in os.environ.items() if key.startswith("MTPLX_")},
        "MTPLX_route": "eager",
        "MTPLX_env_kill_switches": dict(KILL_SWITCHES),
        "MTPLX_eager_route_assertions": [
            "_mtp_prepare_inputs_impl is Qwen4ExpMTP._prepare_inputs_eager",
            "_mtp_draft_tail_impl is None",
            "mtp.layers[0].self_attn.qkv_fused is not installed",
            "mtp.layers[0] is a full-attention layer without PLE",
        ],
        "MTPLX_position_mode": "cache",
        "MTPLX_draft_head": "trunk lm_head (untied, shared with the trunk)",
        "MTPLX_group_sizes": mtp_group_sizes,
        "MTPLX_quantization": mtp_quantization,
        "pack_resolved_sha": _pack_resolved_sha(),
        "pack_config_sha256": sha256_file(PACK_DIR / "config.json"),
        "pack_index_sha256": sha256_file(PACK_DIR / "model.safetensors.index.json"),
        "pack_mtp_sha256": sha256_file(PACK_DIR / "mtp.safetensors"),
        "eos_token_id": EOS_TOKEN_ID,
        "vocab": VOCAB,
        "hidden": HIDDEN,
        "hc_count": HC_COUNT,
        "widened": WIDENED,
        "prompts": {},
        "files": [],
    }

    def emit(prompt: str, result: CaptureResult, started_at: float) -> None:
        prompt_dir = output / prompt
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
        result.prompt_manifest["capture_seconds"] = time.monotonic() - started_at
        manifest["prompts"][prompt] = result.prompt_manifest
        print(
            f"Captured {prompt}: {len(result.tensors)} files in "
            f"{result.prompt_manifest['capture_seconds']:.2f}s", flush=True,
        )

    try:
        teacher_started = time.monotonic()
        emit(TEACHER, run_p3_teacher_forced(tokenizer, model, ids, continuation), teacher_started)
        greedy_started = time.monotonic()
        emit(GREEDY, run_p3_greedy(tokenizer, model, ids, reference_tokens), greedy_started)
    finally:
        remove_patches(mtp)

    manifest["files"].sort(key=lambda entry: entry["path"])
    manifest["duration_seconds"] = time.monotonic() - started
    manifest_path = output / "CAPTURE_MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"Manifest: {manifest_path}")
    print(f"Capture complete: {len(manifest['files'])} files in {manifest['duration_seconds']:.2f}s")
    print(f"MTP group sizes: {json.dumps(mtp_group_sizes, sort_keys=True)}")


if __name__ == "__main__":
    main()