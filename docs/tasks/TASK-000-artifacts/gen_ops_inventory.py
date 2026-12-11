#!/usr/bin/env python3
"""
Generate ops inventory from MTPLX source code (qwen4_exp.py) with real line numbers.
Extracts ops from the actual source at commit 3e6782b2.
"""

import ast
import json
import re
import struct
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

MTPLX_REPO = Path("/Users/shibuka/Projetos/mtplx")
MTPLX_COMMIT = "3e6782b2"
SRC_REL = "mtplx/models/qwen4_exp.py"
OPENAI_REL = "mtplx/server/openai.py"
PACK_DIR = Path("/Users/shibuka/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed")
CONFIG_FILE = PACK_DIR / "config.json"


def git_show(rel: str) -> str:
    """Read a file exactly as committed at MTPLX_COMMIT (never the working tree,
    which has local edits; see `git -C mtplx status --short`)."""
    return subprocess.run(
        ["git", "-C", str(MTPLX_REPO), "show", f"{MTPLX_COMMIT}:{rel}"],
        check=True, capture_output=True, text=True,
    ).stdout


def load_config() -> dict:
    with open(CONFIG_FILE) as f:
        return json.load(f)


def get_text_config(config: dict) -> dict:
    return config.get("text_config", {})


class SourceIndex:
    """AST index of qwen4_exp.py@commit.

    Kinds, in resolution priority:
      def     -- top-level function, Class.method (qualified) or bare method name
      import  -- `from x import name` / `import x` inside a function (local import)
      call    -- first call site `name(...)` or `mod.attr(...)`
      modimp  -- module-level import
      assign  -- module-level constant assignment
    Each hit records (line, kind, enclosing qualname).
    """

    def __init__(self, src: str):
        self.src = src
        self.hits: Dict[str, Dict[str, Tuple[int, str]]] = {}
        tree = ast.parse(src)
        self._visit(tree, [])

    def _add(self, kind: str, name: str, line: int, scope: List[str]):
        self.hits.setdefault(kind, {}).setdefault(name, (line, ".".join(scope) or "<module>"))

    def _visit(self, node, scope: List[str]):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                self._visit(child, scope + [child.name])
                continue
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qual = ".".join(scope + [child.name])
                self._add("def", qual, child.lineno, scope)
                self._add("def", child.name, child.lineno, scope)
                self._visit(child, scope + [child.name])
                continue
            if isinstance(child, (ast.ImportFrom, ast.Import)):
                kind = "import" if scope else "modimp"
                for a in child.names:
                    nm = a.asname or a.name
                    self._add(kind, nm, child.lineno, scope)
                    self._add(kind, nm.split(".")[-1], child.lineno, scope)
            if isinstance(child, ast.Call):
                f = child.func
                if isinstance(f, ast.Name):
                    self._add("call", f.id, child.lineno, scope)
                elif isinstance(f, ast.Attribute):
                    if isinstance(f.value, ast.Name):
                        self._add("call", f"{f.value.id}.{f.attr}", child.lineno, scope)
            if not scope and isinstance(child, (ast.Assign, ast.AnnAssign)):
                targets = child.targets if isinstance(child, ast.Assign) else [child.target]
                for t in targets:
                    if isinstance(t, ast.Name):
                        self._add("assign", t.id, child.lineno, scope)
            self._visit(child, scope)

    def resolve(self, name: str) -> Optional[Tuple[int, str, str]]:
        cands = [name]
        if not name.startswith("_"):
            cands.append("_" + name)
        for kind in ("def", "import", "call", "modimp", "assign"):
            for c in cands:
                hit = self.hits.get(kind, {}).get(c)
                if hit:
                    return hit[0], kind, f"{c} @ {hit[1]}"
        return None


UNRESOLVED: List[Dict] = []


def L(index: "SourceIndex", *names: str) -> str:
    """Resolve the first matching symbol to 'qwen4_exp.py:LINE (kind símbolo @ escopo)'.

    Never fabricates: if no candidate is found, returns an explicit
    'NÃO LOCALIZADO' marker listing the names searched."""
    for n in names:
        r = index.resolve(n)
        if r:
            line, kind, where = r
            return f"qwen4_exp.py:{line} ({kind} {where})"
    UNRESOLVED.append({"names": list(names)})
    return f"qwen4_exp.py: NÃO LOCALIZADO (busca AST def/import/call/assign por: {', '.join(names)})"


def line_text(src: str, line: int) -> str:
    return src.splitlines()[line - 1].strip()


def find_class_methods(src: str) -> Dict[str, Dict[str, int]]:
    """Find class methods with line numbers."""
    tree = ast.parse(src)
    methods = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            class_name = node.name
            methods[class_name] = {}
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    methods[class_name][item.name] = item.lineno
    return methods


def extract_ops_from_source(src: str, lookup: "SourceIndex") -> List[Dict]:
    """Extract ops from the source code by analyzing key patterns."""
    ops = []
    text_config = get_text_config(load_config())
    
    # Target geometry from config
    D = text_config.get("hidden_size", 2048)
    num_q_heads = text_config.get("num_attention_heads", 16)
    num_kv_heads = text_config.get("num_key_value_heads", 2)
    head_dim = text_config.get("head_dim", 256)
    rotary_dim = int(head_dim * text_config.get("partial_rotary_factor", 0.25))
    num_layers = text_config.get("num_hidden_layers", 40)
    num_experts = text_config.get("num_experts", 256)
    num_experts_per_tok = text_config.get("num_experts_per_tok", 8)
    moe_inter = text_config.get("moe_intermediate_size", 512)
    num_v_heads = text_config.get("linear_num_value_heads", 32)
    num_k_heads = text_config.get("linear_num_key_heads", 16)
    linear_key_head_dim = text_config.get("linear_key_head_dim", 128)
    linear_value_head_dim = text_config.get("linear_value_head_dim", 128)
    hc_count = text_config.get("hc_count", 4)
    hc_lowrank = text_config.get("hc_lowrank", 256)
    indexer_n_heads = text_config.get("indexer_n_heads", 4)
    indexer_kv_heads = text_config.get("indexer_kv_heads", 1)
    indexer_head_dim = text_config.get("indexer_head_dim", 128)
    indexer_budget = text_config.get("indexer_budget", 2048)
    indexer_compress_ratio = text_config.get("indexer_compress_ratio", 4)
    ngram_vocab_base = text_config.get("ngram_vocab_size_base", 10_000_000)
    rotary_dim = int(head_dim * text_config.get("partial_rotary_factor", 0.25))
    ple_layer_ids = text_config.get("ple_layer_ids", [1])  # 0-indexed internally
    ple_embed_dim = text_config.get("ple_embed_dim", 2048)
    ple_conv_kernel_size = text_config.get("ple_conv_kernel_size", 4)
    ngram_size = text_config.get("ngram_size", 3)
    heads_per_ngram = text_config.get("heads_per_ngram", 8)
    
    # Linear attention layers: full_attention_interval=4 => 30 linear, 10 full
    linear_layers = sum(1 for t in text_config.get("layer_types", []) if t == "linear_attention")
    full_layers = sum(1 for t in text_config.get("layer_types", []) if t == "full_attention")
    
    # Conv dimension for GDN
    conv_dim = 2 * num_k_heads * linear_key_head_dim + num_v_heads * linear_value_head_dim  # 8192
    
    # Now build ops with real line numbers
    ops = []
    
    # RoPE ops
    ops.extend([
        {
            "op": "rope_inv_freq_and_scaling",
            "forma": f"[rotary_dim//2] = [{rotary_dim//2}]",
            "dtype": "float32",
            "kernel_mtplx": "eager (python)",
            "fusao": "MTPLX_QWEN4_OPDIET=rope",
            "componente": "RoPE",
            "arquivo_fonte": f"{L(lookup, 'rope_inv_freq_and_scaling', '_rope_inv_freq_and_scaling', '_rope_inv_freq_and_scaling_for', '_rope_inv_freq_and_scaling_shared')}",
            "observacoes": "Shared across all layers; memoized by TextArgs id; YaRN static supported"
        },
        {
            "op": "rope_cos_sin (full)",
            "forma": f"[S, rotary_dim] = [S, {rotary_dim}]",
            "dtype": "float32",
            "kernel_mtplx": "eager (mx.cos/mx.sin)",
            "fusao": "MTPLX_QWEN4_OPDIET=rope (off)",
            "componente": "RoPE",
            "arquivo_fonte": f"{L(lookup, 'rope_cos_sin', '_rope_cos_sin_for', '_rope_cos_sin')}",
            "observacoes": "Builds full [S, rot] table; duplicated half"
        },
        {
            "op": "rope_cos_sin_half",
            "forma": f"[S, rotary_dim//2] = [S, {rotary_dim//2}]",
            "dtype": "float32",
            "kernel_mtplx": "eager (mx.cos/mx.sin)",
            "fusao": "MTPLX_QWEN4_OPDIET=rope",
            "componente": "RoPE",
            "arquivo_fonte": f"{L(lookup, 'rope_cos_sin_half', '_rope_cos_sin_half_for', '_rope_cos_sin_half')}",
            "observacoes": "Half-width table; memoized per (pos_start, S, inv_freq, scaling)"
        },
        {
            "op": "apply_partial_rope (full)",
            "forma": f"x:[B,S,H,D] + cos/sin:[S,rot] -> [B,S,H,D]",
            "dtype": "bf16/fp16 compute in fp32",
            "kernel_mtplx": "eager (elementwise)",
            "fusao": "MTPLX_QWEN4_OPDIET=rope (off)",
            "componente": "RoPE",
            "arquivo_fonte": f"{L(lookup, 'apply_partial_rope', '_apply_partial_rope', 'apply_rotary_pos_emb')}",
            "observacoes": f"Rotates first rot={rotary_dim} features; pass-through rest"
        },
        {
            "op": "apply_partial_rope_half",
            "forma": f"x:[B,S,H,D] + cos_h/sin_h:[S,rot//2] -> [B,S,H,D]",
            "dtype": "bf16/fp16 compute in fp32",
            "kernel_mtplx": "eager (elementwise fused)",
            "fusao": "MTPLX_QWEN4_OPDIET=rope",
            "componente": "RoPE",
            "arquivo_fonte": f"{L(lookup, 'apply_partial_rope_half', '_apply_partial_rope_half')}",
            "observacoes": "Fused per-half; negate folded into kernel"
        },
        {
            "op": "mrope_cos_sin (vision)",
            "forma": "positions3:[3,S] + axes:[F] -> cos/sin:[S,F*2]",
            "dtype": "float32",
            "kernel_mtplx": "eager",
            "fusao": "MTPLX_QWEN4_VISION_QSA",
            "componente": "RoPE",
            "arquivo_fonte": f"{L(lookup, 'mrope_cos_sin', '_mrope_cos_sin')}",
            "observacoes": "Per-axis frequencies for t/h/w; text-only reduces to plain rope"
        },
    ])
    
    # GatedDeltaNet ops
    ops.extend([
        {
            "op": "gdn_in_proj (qkv/z/b/a separate)",
            "forma": f"x:[B,S,{D}] -> qkv:[B,S,{conv_dim}], z:[B,S,{num_v_heads*linear_value_head_dim}], b:[B,S,{num_v_heads}], a:[B,S,{num_v_heads}]",
            "dtype": "bf16 (quantized matmul: 4-bit g64 default; linear_attn.in_proj_* NÃO está nos overrides 8-bit do config.json)",
            "kernel_mtplx": "mx.quantized_matmul (per projection)",
            "fusao": "MTPLX_FUSED_GDN_INPROJ",
            "componente": "GDN",
            "arquivo_fonte": f"{L(lookup, 'GatedDeltaNet.__call__')}",
            "observacoes": f"4 separate GEMVs at decode; fused into 1 at sanitize when all affine-quantized same packing; b/a são num_v_heads={num_v_heads}. linear_attn.in_proj_qkv/z/b/a usam 4-bit g64 (default) — config.json só tem overrides 8-bit para linear_attn.out_proj, self_attn.k/v/q/o_proj, indexer.index_qk_proj, shared_expert, embed, lm_head"
        },
        {
            "op": "gdn_in_proj_fused",
            "forma": f"x:[B,S,{D}] -> [qkv, z, b, a] concatenated",
            "dtype": "bf16 (quantized matmul: 4-bit g64 default; linear_attn.in_proj_* NÃO está nos overrides 8-bit do config.json)",
            "kernel_mtplx": "mx.quantized_matmul (single) + mx.split",
            "fusao": "MTPLX_FUSED_GDN_INPROJ=1",
            "componente": "GDN",
            "arquivo_fonte": f"{L(lookup, '_FusedGDNInProj.__call__')}",
            "observacoes": "Row-concat of quantized packs; bit-exact per output row. linear_attn.in_proj_* usam 4-bit g64 (default) — config.json só tem overrides 8-bit para linear_attn.out_proj, self_attn.k/v/q/o_proj, indexer.index_qk_proj, shared_expert, embed, lm_head"
        },
        {
            "op": "gdn_conv1d_silu",
            "forma": f"conv_input:[B,S+3,{conv_dim}] -> silu(conv1d) -> [B,S,{conv_dim}]",
            "dtype": "bf16",
            "kernel_mtplx": "mx.conv1d + nn.silu",
            "fusao": "MTPLX_FUSED_GDN_CONVNORM (decode S=1)",
            "componente": "GDN",
            "arquivo_fonte": f"{L(lookup, 'GatedDeltaNet.__call__')}",
            "observacoes": f"conv_kernel_size={text_config.get('linear_conv_kernel_dim')}; conv_dim={conv_dim} (= linhas de in_proj_qkv; conferido no header safetensors); stateful conv_state cache"
        },
        {
            "op": "gdn_fused_conv_norm (decode S=1)",
            "forma": f"qkv:[B,1,{conv_dim}] + conv_state:[3,{conv_dim}] -> q,k,v:[B,1,H,D] + new_state",
            "dtype": "bf16",
            "kernel_mtplx": "mtplx.kernels.gdn_conv_norm.fused_gdn_conv_norm",
            "fusao": "MTPLX_FUSED_GDN_CONVNORM=1",
            "componente": "GDN",
            "arquivo_fonte": f"{L(lookup, 'fused_gdn_conv_norm', '_fused_gdn_conv_norm', 'fused_gdn_conv_norm_rows')}",
            "observacoes": f"Geometria do pack-alvo: conv_dim={conv_dim}, k_heads={num_k_heads}x{linear_key_head_dim}, v_heads={num_v_heads}x{linear_value_head_dim}. Elegibilidade decidida em GatedDeltaNet._fused_conv_norm_applies (ver fonte); não afirmo aqui se dispara no alvo"
        },
        {
            "op": "gdn_fused_conv_norm_rows (verify S=2..6)",
            "forma": f"qkv:[S,{conv_dim}] + conv_state -> q,k,v + new_state",
            "dtype": "bf16",
            "kernel_mtplx": "mtplx.kernels.gdn_conv_norm.fused_gdn_conv_norm_rows",
            "fusao": "MTPLX_FUSED_CONVNORM_VERIFY=1",
            "componente": "GDN",
            "arquivo_fonte": f"{L(lookup, 'fused_gdn_conv_norm_rows', '_fused_gdn_conv_norm_rows')}",
            "observacoes": "Same geometry as S=1; allowed under verify capture"
        },
        {
            "op": "gdn_prefill_prework (prefill S>=32)",
            "forma": f"qkv:[B,S,{conv_dim}] + conv_state -> q,k,v",
            "dtype": "bf16",
            "kernel_mtplx": "mtplx.kernels.gdn_prefill_prework.gdn_prefill_prework",
            "fusao": "MTPLX_QWEN4_GDN_PREFILL_PREWORK=1",
            "componente": "GDN",
            "arquivo_fonte": f"{L(lookup, 'gdn_prefill_prework', '_gdn_prefill_prework')}",
            "observacoes": "Conv+SiLU+q/k l2norm as one kernel; bit-identical to staged chain"
        },
        {
            "op": "gdn_l2norm_qk",
            "forma": f"q:[B,S,{num_k_heads},{linear_key_head_dim}], k:[B,S,{num_k_heads},{linear_key_head_dim}] -> normalized",
            "dtype": "fp32 accumulation -> bf16",
            "kernel_mtplx": "eager (xf * rsqrt(xf*xf + 1e-6))",
            "fusao": "N/A (reference l2norm, not MLX rms_norm)",
            "componente": "GDN",
            "arquivo_fonte": f"{L(lookup, 'GatedDeltaNet.__call__')}",
            "observacoes": "Reference FLA l2norm: d*1e-6 vs MLX d^2*1e-6; critical for parity"
        },
        {
            "op": "gated_delta_update",
            "forma": "q,k,v,a,b + state -> out + new_delta_state",
            "dtype": "bf16 (state fp32)",
            "kernel_mtplx": "mlx_lm.models.gated_delta.gated_delta_update (Metal kernel)",
            "fusao": "MTPLX_FUSED_GDN_STEP (fused entire step)",
            "componente": "GDN",
            "arquivo_fonte": "mlx_lm.models.gated_delta",
            "observacoes": f"Recurrent delta rule; state is [B,{num_v_heads},{linear_value_head_dim},{linear_key_head_dim}]"
        },
        {
            "op": "gdn_fused_step (decode S=1)",
            "forma": "qkv,z,a,b + conv_state + delta_state -> out + new_states",
            "dtype": "bf16 (delta_state fp32)",
            "kernel_mtplx": "mtplx.kernels.gdn_step_fused.fused_gdn_step",
            "fusao": "MTPLX_FUSED_GDN_STEP=1",
            "componente": "GDN",
            "arquivo_fonte": f"{L(lookup, 'fused_gdn_step')}",
            "observacoes": "One dispatch: conv+silu+l2norm+g/beta+delta+gated_norm; ONLY Flash-Next geometry (10240,48); NÃO dispara no alvo (8192,32)"
        },
        {
            "op": "gdn_out_proj",
            "forma": f"out:[B,S,{num_v_heads*linear_value_head_dim}] -> [B,S,{D}]",
            "dtype": "bf16 (quantized 8-bit affine g64 no pack-alvo)",
            "kernel_mtplx": "mx.quantized_matmul / _linear (prefill DQ+GEMM)",
            "fusao": "MTPLX_QWEN4_PREFILL_DQ_GEMM (prefill); MTPLX_FUSED_GDN_OUT (decode)",
            "componente": "GDN",
            "arquivo_fonte": f"{L(lookup, '_linear')}",
            "observacoes": "Pack-alvo usa 8-bit g64 para out_proj; NÃO 4-bit. Prefill: dequantize then dense GEMM on NAX"
        },
        {
            "op": "gdn_fused_out (decode S=1)",
            "forma": "out,z + norm_weight + out_proj -> proj_out",
            "dtype": "bf16",
            "kernel_mtplx": "mtplx.kernels.gdn_out_fused.fused_gdn_out",
            "fusao": "MTPLX_FUSED_GDN_OUT=1",
            "componente": "GDN",
            "arquivo_fonte": f"{L(lookup, 'fused_gdn_out')}",
            "observacoes": "Fused SigmoidRMSNormGated + out_proj; pack-alvo NÃO tem 4-bit affine aqui (usa 8-bit g64)"
        },
        {
            "op": "gdn_gated_norm (SigmoidRMSNormGated)",
            "forma": f"x:[...,{D}] + gate:[...,{D}] -> normed*g",
            "dtype": "bf16 compute fp32",
            "kernel_mtplx": "mtplx.kernels.gdn_gated_norm.sigmoid_gate (prefill S>=32)",
            "fusao": "MTPLX_QWEN4_GDN_GATED_NORM=1",
            "componente": "GDN",
            "arquivo_fonte": f"{L(lookup, 'SigmoidRMSNormGated.__call__')}",
            "observacoes": "Sigmoid gate (not SiLU); verify uses attention_gate for fused sigmoid parity"
        },
    ])
    
    # QSA ops
    q_proj_out = num_q_heads * head_dim * 2  # with gate
    k_proj_out = num_kv_heads * head_dim
    v_proj_out = num_kv_heads * head_dim
    indexer_out = (indexer_n_heads + indexer_kv_heads) * indexer_head_dim
    
    ops.extend([
        {
            "op": "qsa_qkv_proj (separate)",
            "forma": f"x:[B,S,{D}] -> q:[B,S,{q_proj_out}], k:[B,S,{k_proj_out}], v:[B,S,{v_proj_out}]",
            "dtype": "bf16 (quantized: q 8-bit g64, k/v 8-bit g64 no pack-alvo via 282 overrides)",
            "kernel_mtplx": "mx.quantized_matmul (3x)",
            "fusao": "MTPLX_FUSED_QSA_QKV",
            "componente": "QSA",
            "arquivo_fonte": f"{L(lookup, 'Attention.__call__')}",
            "observacoes": f"Plus indexer.index_qk_proj when pack geometry matches; {num_q_heads} q heads, {num_kv_heads} kv heads; k/v/index_qk_proj são 8-bit g64 no pack (282 overrides no config.json)"
        },
        {
            "op": "qsa_qkv_fused",
            "forma": f"x:[B,S,{D}] -> [q,k,v,(index_qk)] concatenated",
            "dtype": "bf16 (quantized: k/v/index_qk 8-bit g64 no pack-alvo)",
            "kernel_mtplx": "mx.quantized_matmul (1x) + mx.split",
            "fusao": "MTPLX_FUSED_QSA_QKV=1",
            "componente": "QSA",
            "arquivo_fonte": f"{L(lookup, 'Attention.__call__')}",
            "observacoes": "Row-concat; indexer joins only when pack bits/group match q/k/v; k/v/index_qk_proj 8-bit g64 no pack-alvo"
        },
        {
            "op": "qsa_q_norm / k_norm",
            "forma": f"q:[B,S,{num_q_heads},{head_dim}] -> RMSNorm per head",
            "dtype": "bf16",
            "kernel_mtplx": "nn.RMSNorm (mlx.fast.rms_norm)",
            "fusao": "N/A",
            "componente": "QSA",
            "arquivo_fonte": f"{L(lookup, 'Attention.__call__')}",
            "observacoes": "Per-head RMSNorm before RoPE"
        },
        {
            "op": "qsa_rope (queries + keys)",
            "forma": f"q:[B,S,{num_q_heads},{head_dim}], k:[B,S,{num_kv_heads},{head_dim}] -> rotated",
            "dtype": "bf16 compute fp32",
            "kernel_mtplx": "apply_partial_rope / apply_partial_rope_half / rope_qk (fused)",
            "fusao": "MTPLX_QWEN4_OPDIET=rope; MTPLX_QWEN4_VERIFY_GLUE=qsa_rope",
            "componente": "QSA",
            "arquivo_fonte": f"{L(lookup, 'Attention.__call__')}",
            "observacoes": "verify_glue fuses RMSNorm+RoPE for q/k in one dispatch (decode/verify)"
        },
        {
            "op": "qsa_indexer_projection",
            "forma": f"x:[B,S,{D}] -> qk_idx:[B,S,{indexer_out}]",
            "dtype": "bf16 (quantized 8-bit g64 no pack-alvo via 282 overrides)",
            "kernel_mtplx": "nn.Linear / _projection (quantized matmul)",
            "fusao": "MTPLX_FUSED_QSA_QKV (shares with qkv_fused)",
            "componente": "QSA",
            "arquivo_fonte": f"{L(lookup, 'QSAIndexer.__call__')}",
            "observacoes": f"Shared input row with q/k/v when fused; ({indexer_n_heads}+{indexer_kv_heads})*{indexer_head_dim}={indexer_out}; index_qk_proj é 8-bit g64 no pack (282 overrides)"
        },
        {
            "op": "qsa_indexer_prepare_queries (RMSNorm + RoPE)",
            "forma": f"q_idx:[B,S,{indexer_n_heads},{indexer_head_dim}] -> prepared_q",
            "dtype": "bf16",
            "kernel_mtplx": "mtplx.kernels.qsa_indexer_prepare.qsa_indexer_prepare_queries_metal (fused)",
            "fusao": "MTPLX_FUSED_QSA_INDEXER=1; MTPLX_QWEN4_VERIFY_GLUE=qsa_rope_idx",
            "componente": "QSA",
            "arquivo_fonte": f"{L(lookup, 'qsa_indexer_prepare_queries_metal')}",
            "observacoes": "Fused RMSNorm+partial RoPE; 10 dispatches -> 1"
        },
        {
            "op": "qsa_pool_keys (mean + norm + RoPE)",
            "forma": f"raw_keys:[1,nb*{indexer_compress_ratio},{indexer_head_dim}] -> pooled:[1,nb,{indexer_head_dim}]",
            "dtype": "fp32 mean -> bf16 norm -> bf16 RoPE",
            "kernel_mtplx": "mtplx.kernels.qsa_indexer_prepare.qsa_indexer_pool_keys_metal (fused)",
            "fusao": "MTPLX_FUSED_QSA_INDEXER=1",
            "componente": "QSA",
            "arquivo_fonte": f"{L(lookup, 'qsa_indexer_pool_keys_metal')}",
            "observacoes": "Incremental per completed block; maintains pooled_f32_t mirror"
        },
        {
            "op": "qsa_score (q @ pooled_f32_t)",
            "forma": f"q:[1,S,{indexer_n_heads},{indexer_head_dim}] @ pooled_t:[1,1,{indexer_head_dim},nb] -> scores:[1,S,{indexer_n_heads},nb]",
            "dtype": "fp32 GEMM",
            "kernel_mtplx": "mx.matmul (fp32)",
            "fusao": "MTPLX_QSA_SCORE_TILE_ROWS (tiling); MTPLX_COMPILED_QSA_INDEXER",
            "componente": "QSA",
            "arquivo_fonte": f"{L(lookup, 'QSAIndexer._select_eager')}",
            "observacoes": f"Relu + sum over heads + divide by sqrt({indexer_head_dim}); top-k selection; budget={indexer_budget}, ratio={indexer_compress_ratio} -> {indexer_budget//indexer_compress_ratio} blocks"
        },
        {
            "op": "qsa_selector_eager",
            "forma": "scores:[S,nb] -> topk indices/block_mask",
            "dtype": "fp32",
            "kernel_mtplx": "mx.argpartition + mx.where + mx.put_along_axis",
            "fusao": "N/A (oracle)",
            "componente": "QSA",
            "arquivo_fonte": f"{L(lookup, 'QSAIndexer._select_eager')}",
            "observacoes": "Tie-break: -blk_id * 1e-12; multiple lanes: flash, gather, dense"
        },
        {
            "op": "qsa_fused_selector (blocks)",
            "forma": "q, pooled_backing -> block_ids, block_valid",
            "dtype": "bf16/fp16/fp32",
            "kernel_mtplx": "mtplx.kernels.qsa_indexer_select.qsa_indexer_select_blocks_metal",
            "fusao": "MTPLX_FUSED_QSA_INDEXER=1; MTPLX_COMPILED_QSA_INDEXER=1",
            "componente": "QSA",
            "arquivo_fonte": f"{L(lookup, 'qsa_indexer_select_blocks_metal')}",
            "observacoes": "Chunked query rows; fixed-shape outputs for graph capture"
        },
        {
            "op": "qsa_fused_selector (row_tokens)",
            "forma": "q, pooled_backing -> token_idx, token_ok",
            "dtype": "bf16/fp16/fp32",
            "kernel_mtplx": "mtplx.kernels.qsa_indexer_select.qsa_indexer_select_row_tokens_metal",
            "fusao": "MTPLX_FUSED_QSA_INDEXER=1; MTPLX_QSA_GATHER=1",
            "componente": "QSA",
            "arquivo_fonte": f"{L(lookup, 'qsa_indexer_select_row_tokens_metal')}",
            "observacoes": "Rows-gather lane (S>1): per-row token lists for gathered attention"
        },
        {
            "op": "qsa_fused_selector (dense_mask)",
            "forma": "q, pooled_backing -> bool_mask:[1,1,S,T]",
            "dtype": "bf16/fp16/fp32",
            "kernel_mtplx": "mtplx.kernels.qsa_indexer_select.qsa_indexer_select_dense_mask_metal",
            "fusao": "MTPLX_FUSED_QSA_INDEXER=1",
            "componente": "QSA",
            "arquivo_fonte": f"{L(lookup, 'qsa_indexer_select_dense_mask_metal')}",
            "observacoes": "Reconstructs dense causal mask from block selection"
        },
        {
            "op": "qsa_prefill_selector (metal)",
            "forma": "q, pooled -> block_ids, block_valid",
            "dtype": "bf16/fp16",
            "kernel_mtplx": "mtplx.kernels.qsa_indexer_prefill.qsa_indexer_prefill_blocks_metal",
            "fusao": "MTPLX_QSA_PREFILL=1 (auto on NAX/Steel)",
            "componente": "QSA",
            "arquivo_fonte": f"{L(lookup, 'qsa_indexer_prefill_blocks_metal')}",
            "observacoes": "Vectorized large-S selector; tiled scoring bounds fp32 transient"
        },
        {
            "op": "qsa_verify_selector (fused)",
            "forma": "q, pos_start, cache -> block_ids/token_idx/dense_mask",
            "dtype": "bf16/fp16/fp32",
            "kernel_mtplx": "mtplx.kernels.qsa_verify_select (block_scores + token_lists/dense_mask)",
            "fusao": "MTPLX_COMPILED_QSA_INDEXER=1 (inside compiled step)",
            "componente": "QSA",
            "arquivo_fonte": f"{L(lookup, 'qsa_verify_select')}",
            "observacoes": "Bit-identical to eager; serves fixed-capacity verify bank"
        },
        {
            "op": "qsa_attention_dense (SDPA)",
            "forma": f"q:[1,{num_q_heads},S,{head_dim}], k/v:[1,{num_kv_heads},T,{head_dim}] -> out:[1,{num_q_heads},S,{head_dim}]",
            "dtype": "bf16 compute fp32",
            "kernel_mtplx": "mx.fast.scaled_dot_product_attention (fused vector / flash / unfused)",
            "fusao": "MTPLX_QWEN4_VERIFY_SDPA_HEAD_CHUNK=1 (verify head-chunking)",
            "componente": "QSA",
            "arquivo_fonte": f"{L(lookup, 'Attention.__call__')}",
            "observacoes": f"Head-chunking keeps q_len*GQA <= 32 on fused kernel; GQA={num_q_heads//num_kv_heads}"
        },
        {
            "op": "qsa_attention_dense_band",
            "forma": "q,k,v + bool_mask -> out",
            "dtype": "bf16",
            "kernel_mtplx": "mtplx.kernels.qsa_dense_band_sdpa.dense_band_sdpa",
            "fusao": "MTPLX_QSA_DENSE_BAND_SDPA=1",
            "componente": "QSA",
            "arquivo_fonte": f"{L(lookup, 'dense_band_sdpa')}",
            "observacoes": "Mask applied inside score GEMM; prefill S>=32 below sparse crossover"
        },
        {
            "op": "qsa_flash_skip (decode)",
            "forma": f"q:[{num_q_heads},{head_dim}], kv_cache + block_idx + tail_start -> out",
            "dtype": "bf16",
            "kernel_mtplx": "mtplx.kernels.qsa_flash_skip.qsa_flash_skip",
            "fusao": "MTPLX_QSA_FLASH=1",
            "componente": "QSA",
            "arquivo_fonte": f"{L(lookup, 'qsa_flash_skip')}",
            "observacoes": "Block-sparse flash kernel; reads KV backing in place"
        },
        {
            "op": "qsa_prefill_flash",
            "forma": f"q:[1,{num_q_heads},S,{head_dim}], kv_backing + block_ids/valid -> out",
            "dtype": "bf16",
            "kernel_mtplx": "mtplx.kernels.qsa_prefill_flash.qsa_prefill_flash",
            "fusao": "MTPLX_QSA_PREFILL=1 + NAX (GPU gen 17+)",
            "componente": "QSA",
            "arquivo_fonte": f"{L(lookup, 'qsa_prefill_flash')}",
            "observacoes": "MPP pipeline; consumes compact per-row block selections directly"
        },
        {
            "op": "qsa_prefill_direct (Steel)",
            "forma": "q,k,v + block_ids/valid -> out",
            "dtype": "bf16",
            "kernel_mtplx": "mtplx.kernels.qsa_prefill_direct.qsa_prefill_direct",
            "fusao": "MTPLX_QSA_PREFILL=1 + Steel extension (M1-M4)",
            "componente": "QSA",
            "arquivo_fonte": f"{L(lookup, 'qsa_prefill_direct')}",
            "observacoes": "Vendored sparse-GQA kernel; same block contract as flash"
        },
        {
            "op": "qsa_prefill_gather (portable)",
            "forma": "q, kv_backing + block_ids/valid -> out (tiled)",
            "dtype": "bf16",
            "kernel_mtplx": "_qsa_prefill_gather_attention (Python loop + _qsa_rows_gather_attention)",
            "fusao": "MTPLX_QSA_PREFILL_GATHER=1",
            "componente": "QSA",
            "arquivo_fonte": f"{L(lookup, 'qsa_prefill_gather_attention')}",
            "observacoes": "Gathers bounded visible set per row; tiles query rows to bound memory"
        },
        {
            "op": "qsa_rows_gather_attention (verify S>1)",
            "forma": "q + k/v + token_idx/token_ok -> out",
            "dtype": "bf16 compute fp32",
            "kernel_mtplx": "_qsa_rows_gather_attention (broadcast GEMM + softmax)",
            "fusao": "MTPLX_QSA_GATHER=1 + context>=16384",
            "componente": "QSA",
            "arquivo_fonte": f"{L(lookup, 'qsa_rows_gather_attention')}",
            "observacoes": "Per-row gathered K/V; GQA broadcast; invalid slots = -inf"
        },
        {
            "op": "qsa_gather_decode (S=1)",
            "forma": "q + k/v + token_indices -> out",
            "dtype": "bf16",
            "kernel_mtplx": "mx.take + mx.fast.scaled_dot_product_attention (no mask)",
            "fusao": "MTPLX_QSA_GATHER_DECODE=1 (FALSIFIED -5.25%)",
            "componente": "QSA",
            "arquivo_fonte": f"{L(lookup, 'Attention.__call__')}",
            "observacoes": "Gather budget+tail tokens; all visible so no mask needed"
        },
        {
            "op": "qsa_o_proj",
            "forma": f"out:[B,S,{num_q_heads*head_dim}] -> [B,S,{D}]",
            "dtype": "bf16 (quantized 8-bit affine g64 no pack-alvo)",
            "kernel_mtplx": "_linear (prefill DQ+GEMM) / mx.quantized_matmul",
            "fusao": "MTPLX_QWEN4_PREFILL_DQ_GEMM (prefill)",
            "componente": "QSA",
            "arquivo_fonte": f"{L(lookup, '_linear')}",
            "observacoes": "Output projection after attention_gate; 8-bit g64 no pack-alvo"
        },
    ])
    
    # MoE ops
    ops.extend([
        {
            "op": "moe_gate (router)",
            "forma": f"x:[B,S,{D}] -> gates:[B,S,{num_experts}]",
            "dtype": "bf16 (quantized 8-bit g64 no pack-alvo)",
            "kernel_mtplx": "mx.quantized_matmul (gate projection)",
            "fusao": "N/A",
            "componente": "MoE",
            "arquivo_fonte": f"{L(lookup, 'SparseMoeBlock.__call__')}",
            "observacoes": f"Softmax over ALL experts; top-k by argpartition; {num_experts} experts top-{num_experts_per_tok}"
        },
        {
            "op": "moe_gate_up (separate)",
            "forma": f"x:[B,S,{D}] -> gate:[B,S,{moe_inter}], up:[B,S,{moe_inter}]",
            "dtype": "bf16 (quantized 4-bit g64 experts roteados; 8-bit g64 shared)",
            "kernel_mtplx": "mx.quantized_matmul (2x per expert)",
            "fusao": "MTPLX_FUSED_GATE_UP",
            "componente": "MoE",
            "arquivo_fonte": f"{L(lookup, 'SparseMoeBlock.__call__')}",
            "observacoes": "gate_proj + up_proj separate; gathered per expert; routed experts 4-bit, shared 8-bit"
        },
        {
            "op": "moe_gate_up_fused (sanitize)",
            "forma": f"x:[B,S,{D}] -> gu:[B,S,{2*moe_inter}]",
            "dtype": "bf16 (quantized: routed 4-bit g64, shared 8-bit g64)",
            "kernel_mtplx": "mx.gather_qmm (single, N=2*inter)",
            "fusao": "MTPLX_FUSED_GATE_UP=1",
            "componente": "MoE",
            "arquivo_fonte": f"{L(lookup, '_FusedGateUpSwitchGLU.__call__')}",
            "observacoes": "Row-concat of gate+up packs; halves large dispatches at decode; routed 4-bit, shared 8-bit"
        },
        {
            "op": "moe_swiglu",
            "forma": "gate, up -> silu(gate) * up",
            "dtype": "bf16",
            "kernel_mtplx": "nn.silu + elementwise multiply",
            "fusao": "mtplx.moe_sorted_gather.swiglu_rows (prefill sorted)",
            "componente": "MoE",
            "arquivo_fonte": f"{L(lookup, 'moe_sorted_gather.swiglu_rows')}",
            "observacoes": "Expert-sorted prefill uses custom swiglu_rows kernel"
        },
        {
            "op": "moe_down_proj",
            "forma": f"expert_out:[B,S,{moe_inter}] -> [B,S,{D}]",
            "dtype": "bf16 (quantized 4-bit g64 routed; 8-bit g64 shared)",
            "kernel_mtplx": "mx.gather_qmm / _linear (prefill DQ+GEMM)",
            "fusao": "MTPLX_QWEN4_PREFILL_DQ_GEMM (prefill)",
            "componente": "MoE",
            "arquivo_fonte": f"{L(lookup, '_linear')}",
            "observacoes": "Scatter/unsort for prefill; direct for decode"
        },
        {
            "op": "moe_fused_decode (M=1)",
            "forma": f"x:[1,1,{D}] -> out:[1,1,{D}]",
            "dtype": "bf16",
            "kernel_mtplx": "mtplx.kernels.moe_glu_decode.moe_glu_decode",
            "fusao": "MTPLX_FUSED_MOE_DECODE=1",
            "componente": "MoE",
            "arquivo_fonte": f"{L(lookup, 'moe_glu_decode')}",
            "observacoes": "Collapses gate_up -> GLU -> down -> weighted-sum into 2 dispatches; routed 4-bit g64, shared 8-bit g64"
        },
        {
            "op": "moe_fused_verify (M=2..4)",
            "forma": f"x:[1,M,{D}] -> out:[1,M,{D}]",
            "dtype": "bf16",
            "kernel_mtplx": "mtplx.kernels.moe_glu_decode.moe_glu_verify",
            "fusao": "MTPLX_FUSED_MOE_VERIFY=1",
            "componente": "MoE",
            "arquivo_fonte": f"{L(lookup, 'moe_glu_verify')}",
            "observacoes": "M-batched grid; per-row bit-identical to M=1 kernel"
        },
        {
            "op": "moe_prefill_combine",
            "forma": "y_sorted:[rows*top_k,{D}], inv_order, scores, shared -> out",
            "dtype": "bf16",
            "kernel_mtplx": "mtplx.kernels.qwen4_moe_prefill_combine.moe_prefill_combine",
            "fusao": "MTPLX_QWEN4_MOE_PREFILL_COMBINE=1",
            "componente": "MoE",
            "arquivo_fonte": f"{L(lookup, 'moe_prefill_combine')}",
            "observacoes": "Fused unsort+weight+sum+shared tail; rows>=32, rows*top_k>=64"
        },
        {
            "op": "shared_expert",
            "forma": f"x:[B,S,{D}] -> gate*silu(up)*down",
            "dtype": "bf16 (quantized 8-bit g64 no pack-alvo)",
            "kernel_mtplx": "_FusedGateUpMLP (fused gate+up) -> _linear (down)",
            "fusao": "MTPLX_FUSED_GATE_UP=1 (shared_expert too)",
            "componente": "MoE",
            "arquivo_fonte": f"{L(lookup, '_FusedGateUpMLP.__call__')}",
            "observacoes": "Sigmoid gate * SwiGLU; attention_gate for verify parity; 8-bit g64"
        },
        {
            "op": "moe_attention_gate (verify)",
            "forma": "shared_out * sigmoid(shared_gate)",
            "dtype": "bf16",
            "kernel_mtplx": "mtplx.attention_math.attention_gate",
            "fusao": "MTPLX_QWEN4_VERIFY_GLUE (implicit)",
            "componente": "MoE",
            "arquivo_fonte": f"{L(lookup, 'attention_gate')}",
            "observacoes": "Matches compiled verifier's fused sigmoid lowering"
        },
    ])
    
    # Hyper-connections ops
    ops.extend([
        {
            "op": "hc_norm (GroupedRMSNorm)",
            "forma": f"hyper:[...,{hc_count}*{D}] -> grouped:[...,{hc_count},{D}] -> normed",
            "dtype": "bf16",
            "kernel_mtplx": "mx.fast.rms_norm (per group) * weight",
            "fusao": "N/A",
            "componente": "HC",
            "arquivo_fonte": f"{L(lookup, 'GroupedRMSNorm.__call__')}",
            "observacoes": f"Group size = hidden_size ({D}); weight is full-width [{hc_count*D}]"
        },
        {
            "op": "hc_input_mix_down",
            "forma": f"normed:[...,{hc_count*D}] -> lowrank:[...,{hc_lowrank}]",
            "dtype": "bf16 (quantized 4-bit g64 ou 8-bit g64)",
            "kernel_mtplx": "nn.Linear / _linear (quantized)",
            "fusao": "N/A",
            "componente": "HC",
            "arquivo_fonte": f"{L(lookup, 'GatedResidual.__call__')}",
            "observacoes": f"hc_lowrank={hc_lowrank} (qwen4_moe)"
        },
        {
            "op": "hc_silu",
            "forma": "lowrank -> silu(lowrank / 4)",
            "dtype": "bf16",
            "kernel_mtplx": "nn.silu (elementwise)",
            "fusao": "N/A",
            "componente": "HC",
            "arquivo_fonte": f"{L(lookup, 'GatedResidual.__call__')}",
            "observacoes": "Division by hc_count before SiLU"
        },
        {
            "op": "hc_input_mix_up",
            "forma": f"lowrank:[...,{hc_lowrank}] -> mix:[...,{hc_count*D}]",
            "dtype": "bf16 (quantized 4-bit g64 ou 8-bit g64)",
            "kernel_mtplx": "nn.Linear / _linear (quantized)",
            "fusao": "N/A",
            "componente": "HC",
            "arquivo_fonte": f"{L(lookup, 'GatedResidual.__call__')}",
            "observacoes": "Then sigmoid -> reshape [...,4,2048]"
        },
        {
            "op": "hc_read_eager (mix * grouped + mean)",
            "forma": f"mix:[...,{hc_count},{D}] * grouped:[...,{hc_count},{D}] -> mean over hc -> mixed_input",
            "dtype": "bf16 compute fp32",
            "kernel_mtplx": "elementwise (mul + mean)",
            "fusao": "N/A (prefill S>=32 uses hc_prefill_read)",
            "componente": "HC",
            "arquivo_fonte": f"{L(lookup, 'GatedResidual.__call__')}",
            "observacoes": "Eager chain: norm -> down -> silu -> up -> sigmoid -> mix -> mean"
        },
        {
            "op": "hc_block_inject_logits",
            "forma": f"normed:[...,{hc_count*D}] -> logits:[...,{hc_count}]",
            "dtype": "bf16",
            "kernel_mtplx": "nn.Linear (block_inject_weight)",
            "fusao": "N/A",
            "componente": "HC",
            "arquivo_fonte": f"{L(lookup, 'GatedResidual.__call__')}",
            "observacoes": "Only on combine variant (attn_hyper_connection)"
        },
        {
            "op": "hc_inject_gate (verify)",
            "forma": "logits -> 2*sigmoid(logits/4)",
            "dtype": "bf16 compute fp32",
            "kernel_mtplx": "qwen4_exp._verify_inject (@mx.compile, função local do modelo; não é kernel exportado)",
            "fusao": "MTPLX_QWEN4_VERIFY_GLUE (implicit)",
            "componente": "HC",
            "arquivo_fonte": f"{L(lookup, '_verify_inject')}",
            "observacoes": "Compiled verifier fuses divide+sigmoid+mul; differs from standalone at bf16 -6.84375; DEFINIDO EM qwen4_exp.py NÃO em kernels/hc_verify"
        },
        {
            "op": "hc_inject_gate (normal)",
            "forma": "logits -> 2*sigmoid(logits/4)",
            "dtype": "bf16 compute fp32",
            "kernel_mtplx": "mx.sigmoid (elementwise)",
            "fusao": "N/A",
            "componente": "HC",
            "arquivo_fonte": f"{L(lookup, 'GatedResidual.__call__')}",
            "observacoes": "Standard path"
        },
        {
            "op": "hc_fused_read (decode S=1, combine)",
            "forma": f"hyper:[1,1,{hc_count*D}] -> mixed, inject",
            "dtype": "bf16",
            "kernel_mtplx": "mtplx.kernels.hyper_connection.fused_hyper_read",
            "fusao": "MTPLX_FUSED_HC=1",
            "componente": "HC",
            "arquivo_fonte": f"{L(lookup, 'fused_hyper_read')}",
            "observacoes": "Fuses norm+down+silu+up+sigmoid+mix+mean+inject; rows 1..8"
        },
        {
            "op": "hc_fused_read_v3 (decode S=1, combine, 8-bit pack)",
            "forma": "hyper -> mixed, inject",
            "dtype": "bf16 (weights 8-bit packed)",
            "kernel_mtplx": "mtplx.kernels.hyper_connection_v3.fused_hyper_read_v3",
            "fusao": "MTPLX_FUSED_HC_V3=1",
            "componente": "HC",
            "arquivo_fonte": f"{L(lookup, 'fused_hyper_read_v3')}",
            "observacoes": "Kernel-private 8-bit pack; G14 device gate; single-row decode only"
        },
        {
            "op": "hc_verify_read (verify S=2..8)",
            "forma": "hyper + pending(block_out,inject) -> mixed[, written, inject]",
            "dtype": "bf16",
            "kernel_mtplx": "mtplx.kernels.hc_verify_read.read_rows",
            "fusao": "Inside compiled step body only",
            "componente": "HC",
            "arquivo_fonte": f"{L(lookup, 'hc_verify_read')}",
            "observacoes": "Folds pending write into norm pass; bit-identical to compiled lowering"
        },
        {
            "op": "hc_prefill_read (prefill S>=32)",
            "forma": f"hyper:[B,S,{hc_count*D}] -> mixed_input",
            "dtype": "bf16",
            "kernel_mtplx": "mtplx.kernels.hc_prefill.hc_prefill_read",
            "fusao": "MTPLX_QWEN4_HC_PREFILL_READ=1",
            "componente": "HC",
            "arquivo_fonte": f"{L(lookup, 'hc_prefill_read')}",
            "observacoes": "Family geometry only (4/2048/256); bf16 weights"
        },
        {
            "op": "hc_write_eager",
            "forma": "hyper + block_out*inject -> hyper",
            "dtype": "bf16",
            "kernel_mtplx": "elementwise (mul + add on view)",
            "fusao": "MTPLX_QWEN4_OPDIET=resid",
            "componente": "HC",
            "arquivo_fonte": f"{L(lookup, '_hyper_residual_write')}",
            "observacoes": "View-based write avoids materializing broadcast product"
        },
        {
            "op": "hc_compiled_write (prefill S>=32)",
            "forma": "hyper + block_out*inject -> hyper",
            "dtype": "bf16/fp16",
            "kernel_mtplx": "qwen4_exp._hc_compiled_write (mx.compile; função local do modelo)",
            "fusao": "MTPLX_QWEN4_HC_PREFILL_COMPILE=1",
            "componente": "HC",
            "arquivo_fonte": f"{L(lookup, '_hc_compiled_write')}",
            "observacoes": "Fused multiply+add on unflatten/flatten views; rows>=32; half-width dtypes only; DEFINIDO EM qwen4_exp.py NÃO em kernels/hc_prefill"
        },
    ])
    
    # PLE ops
    ops.extend([
        {
            "op": "ple_ngram_hash (host)",
            "forma": f"ids:[B,S] + prev:[B,2] -> ngram_ids:[B,S,{heads_per_ngram*(ngram_size-1)}]",
            "dtype": "int64",
            "kernel_mtplx": "NumPy (host) / MX (graph path)",
            "fusao": "MTPLX_NGRAM_STAGE=1",
            "componente": "PLE",
            "arquivo_fonte": f"{L(lookup, 'NGramEmbedding._stage_body')}",
            "observacoes": f"XOR-mix with layer_multipliers; modulo prime vocab sizes; EOS-aware shift; heads_per_ngram={heads_per_ngram}, ngram_size={ngram_size} -> {heads_per_ngram*(ngram_size-1)} heads; ngram_vocab_base={ngram_vocab_base}"
        },
        {
            "op": "ple_ngram_gather (sidecar)",
            "forma": "ngram_ids -> emb:[B,S,2048]",
            "dtype": "bf16 (dequantized from 4-bit sidecar)",
            "kernel_mtplx": "mtplx.ple_row_gather.gather_matrices + mx.dequantize",
            "fusao": "MTPLX_NGRAM_PREFETCH=1 (pread pool); MTPLX_QWEN4_PLE_FIRST_GATHER_EARLY",
            "componente": "PLE",
            "arquivo_fonte": f"{L(lookup, 'NGramEmbedding.__call__')}",
            "observacoes": "SSD-resident ngram-table.safetensors; memmap + pread warmup; hot-row LRU; ngram base = 10M"
        },
        {
            "op": "ple_ngram_gather (materialized)",
            "forma": "ngram_ids -> emb:[B,S,2048]",
            "dtype": "bf16",
            "kernel_mtplx": "mx.take (QuantizedEmbedding or plain weight)",
            "fusao": "N/A (tiny/test configs)",
            "componente": "PLE",
            "arquivo_fonte": f"{L(lookup, 'NGramEmbedding.__call__')}",
            "observacoes": "Only when sidecar not attached"
        },
        {
            "op": "ple_key_proj",
            "forma": f"emb:[B,S,2048] -> key:[B,S,{hc_count*D}]",
            "dtype": "bf16 (quantized 4-bit g64)",
            "kernel_mtplx": "nn.Linear / _linear",
            "fusao": "N/A",
            "componente": "PLE",
            "arquivo_fonte": f"{L(lookup, 'PLELayer.__call__')}",
            "observacoes": "Then GroupedRMSNorm (norm_key)"
        },
        {
            "op": "ple_value_proj",
            "forma": f"emb:[B,S,2048] -> value:[B,S,{D}]",
            "dtype": "bf16 (quantized 4-bit g64)",
            "kernel_mtplx": "nn.Linear / _linear",
            "fusao": "N/A",
            "componente": "PLE",
            "arquivo_fonte": f"{L(lookup, 'PLELayer.__call__')}",
            "observacoes": "No norm on value"
        },
        {
            "op": "ple_query_norm",
            "forma": f"hidden:[B,S,{D}] -> query:[B,S,{hc_count},{D}]",
            "dtype": "bf16",
            "kernel_mtplx": "GroupedRMSNorm (norm_query) + reshape",
            "fusao": "N/A",
            "componente": "PLE",
            "arquivo_fonte": f"{L(lookup, 'PLELayer.__call__')}",
            "observacoes": "Reshape to [...,4,2048] for head-wise dot"
        },
        {
            "op": "ple_gate (key*query)",
            "forma": f"key:[...,{hc_count},{D}] * query:[...,{hc_count},{D}] -> gate:[...,{hc_count},1]",
            "dtype": "bf16 compute fp32",
            "kernel_mtplx": "elementwise (mul + sum + sqrt(abs) * sign)",
            "fusao": "N/A",
            "componente": "PLE",
            "arquivo_fonte": f"{L(lookup, 'PLELayer.__call__')}",
            "observacoes": "Div by sqrt(2048); sqrt(|x|)*sign(x) = x/|x|*sqrt(|x|)"
        },
        {
            "op": "ple_gated_value",
            "forma": f"value:[...,1,{D}] * sigmoid(gate:[...,{hc_count},1]) -> gated:[...,{hc_count},{D}]",
            "dtype": "bf16 compute fp32",
            "kernel_mtplx": "mtplx.attention_math.attention_gate (verify) / eager sigmoid*mul",
            "fusao": "MTPLX_QWEN4_VERIFY_GLUE (implicit for verify)",
            "componente": "PLE",
            "arquivo_fonte": f"{L(lookup, 'PLELayer.__call__')}",
            "observacoes": "Verify uses attention_gate for fused sigmoid parity"
        },
        {
            "op": "ple_conv1d_dilated",
            "forma": f"gated:[B,S,{hc_count*D}] -> silu(conv1d) -> [B,S,{hc_count*D}]",
            "dtype": "bf16",
            "kernel_mtplx": f"mx.conv1d (depthwise, dilation={ngram_size}, groups={hc_count*D}) + nn.silu",
            "fusao": "N/A",
            "componente": "PLE",
            "arquivo_fonte": f"{L(lookup, 'PLELayer._short_conv')}",
            "observacoes": f"conv_kernel_size={ple_conv_kernel_size}; dilation=ngram_size={ngram_size}; stateful conv_state cache (slots 2,3)"
        },
        {
            "op": "ple_norm_conv",
            "forma": "gated -> GroupedRMSNorm -> conv -> silu",
            "dtype": "bf16",
            "kernel_mtplx": "GroupedRMSNorm (norm_conv) + _short_conv",
            "fusao": "N/A",
            "componente": "PLE",
            "arquivo_fonte": f"{L(lookup, 'PLELayer.__call__')}",
            "observacoes": "Norm before conv; output added to hidden"
        },
    ])
    
    # MTP Head ops
    ops.extend([
        {
            "op": "mtp_pre_fc_norm_embedding",
            "forma": f"tok_emb:[B,S,{D}] -> normed",
            "dtype": "bf16",
            "kernel_mtplx": "nn.RMSNorm",
            "fusao": "N/A",
            "componente": "MTP",
            "arquivo_fonte": f"{L(lookup, 'Qwen4ExpMTP.__init__')}",
            "observacoes": "Zero-centered (no +1 shift)"
        },
        {
            "op": "mtp_pre_fc_norm_hidden",
            "forma": f"widened:[B,S,{hc_count*D}] -> normed",
            "dtype": "bf16",
            "kernel_mtplx": "nn.RMSNorm",
            "fusao": "N/A",
            "componente": "MTP",
            "arquivo_fonte": f"{L(lookup, 'Qwen4ExpMTP.__init__')}",
            "observacoes": "Zero-centered (no +1 shift)"
        },
        {
            "op": "mtp_fc_embedding",
            "forma": f"normed_emb:[B,S,{D}] -> proj:[B,S,{D}]",
            "dtype": "bf16 (quantized 4-bit g64)",
            "kernel_mtplx": "nn.Linear / _linear",
            "fusao": "N/A",
            "componente": "MTP",
            "arquivo_fonte": f"{L(lookup, 'Qwen4ExpMTP._prepare_inputs_eager')}",
            "observacoes": "Broadcast-added to each substream"
        },
        {
            "op": "mtp_fc_hidden",
            "forma": f"normed_hid:[B,S,{hc_count*D}] -> [B,S,{hc_count},{D}] -> proj each -> [B,S,{hc_count*D}]",
            "dtype": "bf16 (quantized 4-bit g64)",
            "kernel_mtplx": "nn.Linear (shared across hc streams) + reshape",
            "fusao": "N/A",
            "componente": "MTP",
            "arquivo_fonte": f"{L(lookup, 'Qwen4ExpMTP._prepare_inputs_eager')}",
            "observacoes": f"Shared fc_hidden [{D},{D}] applied per substream"
        },
        {
            "op": "mtp_fuse (widened + token_emb)",
            "forma": "fc_hidden(hn) + fc_embedding(en) -> fused_widened",
            "dtype": "bf16",
            "kernel_mtplx": "elementwise add (broadcast)",
            "fusao": "MTPLX_QWEN4_COMPILED_MTP_DRAFT (compiled prepare)",
            "componente": "MTP",
            "arquivo_fonte": f"{L(lookup, 'Qwen4ExpMTP._prepare_inputs_eager')}",
            "observacoes": "Compiled fixed B=1,S=1 graph for draft preparation"
        },
        {
            "op": "mtp_attention (full QSA layer)",
            "forma": "fused_widened -> QSA + MoE + HC -> out",
            "dtype": "bf16",
            "kernel_mtplx": "DecoderLayer (fa_idx, no PLE)",
            "fusao": "MTPLX_QWEN4_COMPILED_MTP_DRAFT (compiled tail)",
            "componente": "MTP",
            "arquivo_fonte": f"{L(lookup, 'Qwen4ExpMTP.__call__')}",
            "observacoes": "Single full-attention layer with own tensors"
        },
        {
            "op": "mtp_hyper_connection_mixer",
            "forma": "widened -> mixed (no combine)",
            "dtype": "bf16",
            "kernel_mtplx": "GatedResidual (use_combine=False)",
            "fusao": "N/A",
            "componente": "MTP",
            "arquivo_fonte": f"{L(lookup, 'GatedResidual.__call__')}",
            "observacoes": "Read-only mixer; collapses hc*D -> D for trunk lm_head"
        },
        {
            "op": "mtp_compiled_draft_tail (S=1)",
            "forma": "hyper, inject, block_out -> h, mixed",
            "dtype": "bf16",
            "kernel_mtplx": "mx.compile(_draft_tail_eager) -> single graph",
            "fusao": "MTPLX_QWEN4_COMPILED_MTP_DRAFT=1",
            "componente": "MTP",
            "arquivo_fonte": f"{L(lookup, 'Qwen4ExpMTP.install_compiled_mtp_draft')}",
            "observacoes": "Stateless post-QSA: MLP HC read + MoE + HC write + mixer"
        },
        {
            "op": "mtp_history_cache_only (prefill)",
            "forma": "attention only (writes QSA cache) -> cache arrays",
            "dtype": "bf16",
            "kernel_mtplx": "QSACache._qsa_cache_arrays (keys, values, raw_keys, pooled, pooled_f32_t)",
            "fusao": "MTPLX_QWEN4_MTP_HISTORY_CACHE_ONLY=1",
            "componente": "MTP",
            "arquivo_fonte": f"{L(lookup, '_qsa_cache_arrays')}",
            "observacoes": "Skips MLP/HC for draft-head history append; only cache writes"
        },
    ])
    
    # Cross-cutting / Infrastructure
    ops.extend([
        {
            "op": "quantized_matmul (4-bit affine g64 / 8-bit affine g64)",
            "forma": "x @ W.T (W: uint32 packed + scales + biases)",
            "dtype": "bf16 input -> fp32 accum -> bf16 output",
            "kernel_mtplx": "mx.quantized_matmul (Metal kernel)",
            "fusao": "MTPLX_QWEN4_PREFILL_DQ_GEMM (prefill: dequantize then dense GEMM)",
            "componente": "Infra",
            "arquivo_fonte": "mlx.core",
            "observacoes": "Group size 64; mode=affine; prefill DQ+GEMM on NAX (GPU gen 17+); pack-alvo: routed experts 4-bit, shared/qkv/out 8-bit"
        },
        {
            "op": "dequantize (4/8-bit affine)",
            "forma": "uint32 weight + scales + biases -> bf16 dense",
            "dtype": "bf16",
            "kernel_mtplx": "mx.dequantize",
            "fusao": "MTPLX_QWEN4_PREFILL_DQ_GEMM=1",
            "componente": "Infra",
            "arquivo_fonte": "mlx.core",
            "observacoes": "One-off dequantize scheduled apart from matmul on prefill"
        },
        {
            "op": "gather_qmm (MoE expert gather)",
            "forma": "x:[*,2048] + indices -> gathered",
            "dtype": "bf16 (quantized)",
            "kernel_mtplx": "mx.gather_qmm (Metal kernel)",
            "fusao": "moe_sorted_gather.gather_qmm (prefill sorted)",
            "componente": "Infra",
            "arquivo_fonte": "mlx.core",
            "observacoes": "Expert-sorted prefill uses sort_rows + swiglu_rows + switch_linear"
        },
        {
            "op": "rms_norm (GroupedRMSNorm)",
            "forma": f"x:[...,G*{D}] -> grouped:[...,G,{D}] -> normed * weight",
            "dtype": "bf16",
            "kernel_mtplx": "mx.fast.rms_norm (per group)",
            "fusao": "N/A",
            "componente": "Infra",
            "arquivo_fonte": "mlx.core",
            "observacoes": "Used by HC norms, PLE norms, GDN output norm"
        },
        {
            "op": "sigmoid (gate)",
            "forma": "x -> sigmoid(x)",
            "dtype": "bf16 compute fp32",
            "kernel_mtplx": "mx.sigmoid (standalone) / fused in attention_gate (verify) / fused in kernels",
            "fusao": "MTPLX_QWEN4_VERIFY_GLUE (verify parity)",
            "componente": "Infra",
            "arquivo_fonte": "mlx.core",
            "observacoes": "MLX 0.32.2 fused vs standalone differs at bf16 -6.84375; verify_gate ensures parity"
        },
        {
            "op": "attention_gate (out * sigmoid(gate))",
            "forma": "out:[...,D] * sigmoid(gate:[...,D])",
            "dtype": "bf16 compute fp32",
            "kernel_mtplx": "mtplx.attention_math.attention_gate",
            "fusao": "N/A (verify contract)",
            "componente": "Infra",
            "arquivo_fonte": f"{L(lookup, 'attention_gate')}",
            "observacoes": "Ensures verify forward matches compiled verifier's fused sigmoid lowering"
        },
        {
            "op": "float32_operand (constants)",
            "forma": "python float -> mx.array(fp32)",
            "dtype": "float32",
            "kernel_mtplx": "mtplx.float32_operand.float32_operand",
            "fusao": "N/A",
            "componente": "Infra",
            "arquivo_fonte": f"{L(lookup, 'float32_operand')}",
            "observacoes": "Prevents 7-digit constant folding in fused kernels (e.g. 1/sqrt(D), YaRN scale)"
        },
    ])
    
    return ops


_TRIVIAL_GUARD = re.compile(r"^os\.environ\.get\([^)]*\) is None$")
# Every server-side setdefault in openai.py@3e6782b2 sits under this gate
# (openai.py:1011); the inventory target *is* qwen4_exp, so it is stripped
# from the per-flag condition and stated once in the MD header.
_TARGET_GATE = "_served_model_type_is_qwen4_exp(args)"


def _str_consts(node) -> List[str]:
    if isinstance(node, (ast.Tuple, ast.List)):
        return [e.value for e in node.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]
    return []


def get_flag_defaults_from_openai() -> Dict[str, Tuple[str, str, List[str], str]]:
    """Server-side defaults from openai.py@3e6782b2, via AST (not regex).

    Returns {KEY: (value, "openai.py:LINE", [enclosing if-conditions], how)}.
    Resolves every pattern used in the file:
      - overrides.setdefault("K", "V")              (single- or multi-line)
      - for key in ("A", "B", ...): ...setdefault(key, "V")
      - for key in lane_defaults: ...setdefault(key, "V"), with
        `lane_defaults = [...]` and conditional `lane_defaults.append("K")`
      - for key, value in (("K", "V"), ...): ...setdefault(key, value)
    The regex parser it replaces stopped the `for key in (` block at the first
    ')' — a comment inside the openai.py:1061-1080 tuple has one — so 7 of the
    8 keys of that loop (and every lane_defaults key) were reported "not found".
    """
    tree = ast.parse(git_show(OPENAI_REL))
    parent = {}
    for p in ast.walk(tree):
        for c in ast.iter_child_nodes(p):
            parent[c] = p

    def enclosing(node, kind):
        n = parent.get(node)
        while n is not None and not isinstance(n, kind):
            n = parent.get(n)
        return n

    def gates(node) -> List[str]:
        conds, child, n = [], node, parent.get(node)
        while n is not None and not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if isinstance(n, ast.If):
                c = re.sub(r"\s+", " ", ast.unparse(n.test))
                if child in n.orelse:
                    c = f"not ({c})"
                if not _TRIVIAL_GUARD.match(c):
                    conds.append(c)
            child, n = n, parent.get(n)
        return list(reversed(conds))

    def list_var_keys(func, name):
        keys = []
        for n in ast.walk(func):
            if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets):
                keys += [(k, None, []) for k in _str_consts(n.value)]
            if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "append"
                    and isinstance(n.func.value, ast.Name) and n.func.value.id == name and n.args
                    and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str)):
                keys.append((n.args[0].value, n.lineno, gates(n)))
        return keys

    out: Dict[str, Tuple[str, str, List[str], str]] = {}

    def put(key, val, line, gate, how):
        gate = [g for i, g in enumerate(gate) if g not in gate[:i] and g != _TARGET_GATE]
        out.setdefault(key, (val, f"openai.py:{line}", gate, how))

    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "setdefault" and len(node.args) == 2):
            continue
        k, v = node.args
        g = gates(node)
        if isinstance(k, ast.Constant) and isinstance(k.value, str) and isinstance(v, ast.Constant):
            put(k.value, str(v.value), node.lineno, g, "setdefault literal")
            continue
        loop = enclosing(node, ast.For) if isinstance(k, ast.Name) else None
        if loop is None:
            continue
        func = enclosing(loop, (ast.FunctionDef, ast.AsyncFunctionDef))
        if isinstance(loop.target, ast.Name) and loop.target.id == k.id and isinstance(v, ast.Constant):
            if isinstance(loop.iter, (ast.Tuple, ast.List)):
                for key in _str_consts(loop.iter):
                    put(key, str(v.value), node.lineno, g, f"loop `for key in (...)` l.{loop.lineno}")
            elif isinstance(loop.iter, ast.Name) and func is not None:
                for key, aline, agate in list_var_keys(func, loop.iter.id):
                    how = (f"`{loop.iter.id}.append` l.{aline} -> loop l.{loop.lineno}" if aline
                           else f"lista `{loop.iter.id}` -> loop l.{loop.lineno}")
                    put(key, str(v.value), node.lineno, agate + g, how)
        elif isinstance(loop.target, ast.Tuple) and isinstance(loop.iter, (ast.Tuple, ast.List)):
            for pair in loop.iter.elts:
                pk = _str_consts(pair)
                if len(pk) == 2:
                    put(pk[0], pk[1], node.lineno, g, f"loop `for key, value in (...)` l.{loop.lineno}")
    return out


_MOD_PATTERNS = [
    (r'os\.environ\.get\(\s*{k}\s*\)\s*or\s*"([^"]*)"', lambda m: f'"{m.group(1)}"'),
    (r'os\.environ\.get\(\s*{k}\s*\)\s*or\s*(\d+)', lambda m: m.group(1)),
    (r'os\.environ\.get\(\s*{k}\s*,\s*"([^"]*)"\s*\)', lambda m: f'"{m.group(1)}"'),
    (r'(?:env_bool|_env_flag)\(\s*{k}\s*,\s*default\s*=\s*(\w+)', lambda m: m.group(1)),
]


def get_module_default(key: str) -> Optional[Tuple[str, str]]:
    """Module-level default of KEY in mtplx/**.py@commit (what a process gets
    with the env var unset and no server setdefault). Follows one level of
    `ENV = "KEY"` aliasing (kernels/*.py). models/qwen4_exp.py preferred."""
    grep = subprocess.run(
        ["git", "-C", str(MTPLX_REPO), "grep", "-n", "-F", f'"{key}"', MTPLX_COMMIT, "--", "mtplx"],
        capture_output=True, text=True,
    ).stdout
    hits = []
    for row in grep.splitlines():
        _, path, ln, text = row.split(":", 3)
        if not path.endswith(".py"):
            continue
        refs = [(f'"{re.escape(key)}"', text, int(ln))]
        alias = re.match(r'\s*([A-Z_]+)\s*=\s*"' + re.escape(key) + r'"\s*$', text)
        if alias:
            body = git_show(path).splitlines()
            refs = [(r"\b" + alias.group(1) + r"\b", t, i + 1) for i, t in enumerate(body)]
        for pat_k, t, line_no in refs:
            for pat, fmt in _MOD_PATTERNS:
                m = re.search(pat.format(k=pat_k), t)
                if m:
                    hits.append((0 if path.endswith("models/qwen4_exp.py") else 1, path, line_no, fmt(m)))
                    break
    if not hits:
        return None
    hits.sort()
    _, path, line_no, val = hits[0]
    return val, f"{path.split('/', 1)[1]}:{line_no}"


def extract_flags_and_thresholds(src: str, lookup: "SourceIndex", openai_defaults: Dict) -> Tuple[List[Dict], List[Dict]]:
    """Extract flags and thresholds from qwen4_exp.py and openai.py."""
    flags = []
    thresholds = []
    
    # Known flags from the codebase (referenced in qwen4_exp.py)
    known_flags = {
        "MTPLX_NATIVE_ENGINE": ("native engine (compiled verify replay)", "MTPLX_NATIVE_ENGINE"),
        "MTPLX_FAMILY_CAPTURE_COMMIT": ("família capture-commit (verify rollback)", "MTPLX_FAMILY_CAPTURE_COMMIT"),
        "MTPLX_FUSED_HC_V3": ("fused hyper read v3 (8-bit pack)", "MTPLX_FUSED_HC_V3"),
        "MTPLX_FUSED_GDN_INPROJ": ("fused GDN in_proj (4 GEMVs -> 1)", "MTPLX_FUSED_GDN_INPROJ"),
        "MTPLX_FUSED_GATE_UP": ("fused MoE gate+up (sanitize)", "MTPLX_FUSED_GATE_UP"),
        "MTPLX_FUSED_GDN_CONVNORM": ("fused GDN conv+SiLU+l2norm (decode S=1)", "MTPLX_FUSED_GDN_CONVNORM"),
        "MTPLX_FUSED_GDN_STEP": ("fused GDN step (decode S=1, ONLY Flash-Next)", "MTPLX_FUSED_GDN_STEP"),
        "MTPLX_FUSED_CONVNORM_VERIFY": ("fused conv+SiLU+l2norm rows (verify S=2..6)", "MTPLX_FUSED_CONVNORM_VERIFY"),
        "MTPLX_FUSED_GDN_OUT": ("fused GDN out (SigmoidRMSNormGated + out_proj)", "MTPLX_FUSED_GDN_OUT"),
        "MTPLX_FUSED_HC": ("fused HC read (decode S=1, combine)", "MTPLX_FUSED_HC"),
        "MTPLX_QSA_GATHER": ("QSA rows-gather lane (S 2..8, KV>=16384)", "MTPLX_QSA_GATHER"),
        "MTPLX_QSA_GATHER_DECODE": ("QSA gather decode (S=1, FALSIFIED)", "MTPLX_QSA_GATHER_DECODE"),
        "MTPLX_COMPILED_GDN": ("compiled GDN runs (mx.compile)", "MTPLX_COMPILED_GDN"),
        "MTPLX_QWEN4EXP_COMPILE": ("qwen4_exp compile (mx.compile)", "MTPLX_QWEN4EXP_COMPILE"),
        "MTPLX_QWEN4_OPDIET": ("op diet (rope, resid)", "MTPLX_QWEN4_OPDIET"),
        "MTPLX_QWEN4_VERIFY_GLUE": ("verify glue (RMSNorm+RoPE, attention_gate)", "MTPLX_QWEN4_VERIFY_GLUE"),
        "MTPLX_QWEN4_FIXED_M4_VERIFY": ("fixed-M4 verify (Flash-Next)", "MTPLX_QWEN4_FIXED_M4_VERIFY"),
        "MTPLX_QWEN4_PLE_PREFILL_LOOKAHEAD": ("PLE prefill lookahead (SSD overlap)", "MTPLX_QWEN4_PLE_PREFILL_LOOKAHEAD"),
        "MTPLX_QWEN4_PLE_FIRST_GATHER_EARLY": ("PLE first gather early", "MTPLX_QWEN4_PLE_FIRST_GATHER_EARLY"),
        "MTPLX_NGRAM_PREWARM": ("ngram prewarm (auto)", "MTPLX_NGRAM_PREWARM"),
        "MTPLX_QWEN4_COMPILED_MTP_PREPARE": ("compiled MTP prepare", "MTPLX_QWEN4_COMPILED_MTP_PREPARE"),
        "MTPLX_QWEN4_COMPILED_MTP_DRAFT": ("compiled MTP draft", "MTPLX_QWEN4_COMPILED_MTP_DRAFT"),
        "MTPLX_QWEN4_MTP_HISTORY_CACHE_ONLY": ("MTP history cache only", "MTPLX_QWEN4_MTP_HISTORY_CACHE_ONLY"),
        "MTPLX_QWEN4_GDN_PREFILL_PREWORK": ("GDN prefill prework", "MTPLX_QWEN4_GDN_PREFILL_PREWORK"),
        "MTPLX_QWEN4_GDN_GATED_NORM": ("GDN gated norm", "MTPLX_QWEN4_GDN_GATED_NORM"),
        "MTPLX_QWEN4_HC_PREFILL_READ": ("HC prefill read", "MTPLX_QWEN4_HC_PREFILL_READ"),
        "MTPLX_QWEN4_HC_PREFILL_COMPILE": ("HC prefill compile", "MTPLX_QWEN4_HC_PREFILL_COMPILE"),
        "MTPLX_QWEN4_MOE_PREFILL_COMBINE": ("MoE prefill combine", "MTPLX_QWEN4_MOE_PREFILL_COMBINE"),
        "MTPLX_QSA_PREFILL": ("QSA prefill (flash/direct/gather)", "MTPLX_QSA_PREFILL"),
        "MTPLX_QSA_PREFILL_DIRECT": ("QSA prefill direct (Steel, kernel-gated)", "MTPLX_QSA_PREFILL_DIRECT"),
        "MTPLX_QSA_PREFILL_GATHER": ("QSA prefill gather", "MTPLX_QSA_PREFILL_GATHER"),
        "MTPLX_QSA_FLASH": ("QSA flash skip", "MTPLX_QSA_FLASH"),
        "MTPLX_QSA_DENSE_BAND_SDPA": ("QSA dense band SDPA", "MTPLX_QSA_DENSE_BAND_SDPA"),
        "MTPLX_FUSED_MOE_DECODE": ("fused MoE decode", "MTPLX_FUSED_MOE_DECODE"),
        "MTPLX_FUSED_MOE_VERIFY": ("fused MoE verify", "MTPLX_FUSED_MOE_VERIFY"),
        "MTPLX_FUSED_QSA_QKV": ("fused QSA qkv", "MTPLX_FUSED_QSA_QKV"),
        "MTPLX_FUSED_QSA_INDEXER": ("fused QSA indexer", "MTPLX_FUSED_QSA_INDEXER"),
        "MTPLX_COMPILED_QSA_INDEXER": ("compiled QSA indexer", "MTPLX_COMPILED_QSA_INDEXER"),
        "MTPLX_SESSION_BANK_SHED_BOUNDARIES": ("session bank shed boundaries", "MTPLX_SESSION_BANK_SHED_BOUNDARIES"),
        "MTPLX_SESSION_BANK_PROTECTED_TERMINAL": ("session bank protected terminal", "MTPLX_SESSION_BANK_PROTECTED_TERMINAL"),
        "MTPLX_QWEN4_BATCHED_TARGET_DISTRIBUTIONS": ("batched target distributions", "MTPLX_QWEN4_BATCHED_TARGET_DISTRIBUTIONS"),
        "MTPLX_QWEN4_RELAXED_DRAFT_TIES": ("relaxed draft ties", "MTPLX_QWEN4_RELAXED_DRAFT_TIES"),
        "MTPLX_QWEN4_M4_STAGE3": ("M4 stage 3", "MTPLX_QWEN4_M4_STAGE3"),
        "MTPLX_QWEN4_M4_ROUTED_DOWN_REDUCE": ("M4 routed down reduce", "MTPLX_QWEN4_M4_ROUTED_DOWN_REDUCE"),
        "MTPLX_QWEN4_M4_ROUTED_DOWN_RESIDUAL_TAIL": ("M4 routed down residual tail", "MTPLX_QWEN4_M4_ROUTED_DOWN_RESIDUAL_TAIL"),
        "MTPLX_QWEN4_M4_ROUTED_GLU": ("M4 routed GLU", "MTPLX_QWEN4_M4_ROUTED_GLU"),
        "MTPLX_QWEN4_ROUTE_KERNEL": ("route kernel", "MTPLX_QWEN4_ROUTE_KERNEL"),
        "MTPLX_QWEN4_VERIFY_GLUE_ITEMS": ("verify glue items", "MTPLX_QWEN4_VERIFY_GLUE_ITEMS"),
        "MTPLX_QSA_M4_FUSED_KV_GATHER": ("QSA M4 fused KV gather", "MTPLX_QSA_M4_FUSED_KV_GATHER"),
        "MTPLX_FRSPEC_DRAFT": ("FR-Spec draft", "MTPLX_FRSPEC_DRAFT"),
        "MTPLX_FRSPEC_VOCAB": ("FR-Spec vocab", "MTPLX_FRSPEC_VOCAB"),
        "MTPLX_QWEN4_DRAFT_K20_PRESCATTER": ("draft K20 prescatter", "MTPLX_QWEN4_DRAFT_K20_PRESCATTER"),
        "MTPLX_SKIP_VERIFY_SNAPSHOT": ("skip verify snapshot", "MTPLX_SKIP_VERIFY_SNAPSHOT"),
    }
    
    # explicit overrides for cases not captured by literal/loop parsing or where semantics matter
    explicit = {
        "MTPLX_FUSED_GDN_OUT": ("0", "qwen4_exp.py:1985 (env or \"0\")"),
        "MTPLX_FUSED_HC": ("0", "qwen4_exp.py:2649 (env or \"0\")"),
        "MTPLX_QSA_FLASH": ("0", "qwen4_exp.py:2038 (env or \"0\")"),
        "MTPLX_FUSED_MOE_DECODE": ("0", "qwen4_exp.py:2659 (env or \"0\")"),
        "MTPLX_QSA_DENSE_BAND_SDPA": ("0", "qwen4_exp.py:2198 (env or \"0\")"),
        "MTPLX_QSA_PREFILL": ("", "qwen4_exp.py:2315 (env or \"\"; vazio)"),
        "MTPLX_QSA_GATHER_DECODE": ("0", "qwen4_exp.py:2010 (env or \"0\")"),
        "MTPLX_NATIVE_ENGINE": ("0", "comment qwen4_exp.py:76; default 0 per qwen4_engine_site (não em setdefault do openai.py)"),
        "MTPLX_FUSED_QSA_INDEXER": ("0", "módulo default \"0\" (qwen4_exp.py:2059, não está na lista de setdefault do openai.py)"),
        "MTPLX_COMPILED_QSA_INDEXER": ("0", "módulo default \"0\" (não está na lista de setdefault do openai.py)"),
        "MTPLX_QSA_PREFILL_DIRECT": ("1 (on)", "qsa_prefill_direct.py:310 _env_flag default=True (docstring qwen4_exp.py:2281 menciona desligar com =0, mas default do código é on)"),
        "MTPLX_SKIP_VERIFY_SNAPSHOT": ("perfil-dependente", "generation.py:1539 default False (env_bool); profiles.py:237 define \"1\" no perfil qwen4_moe — valor efetivo depende do perfil"),
        "MTPLX_FAMILY_CAPTURE_COMMIT": ("1", "openai.py:1082 (loop setdefault key,\"1\" para qwen4_moe/qwen4_exp)"),
        "MTPLX_QSA_GATHER_MAX_ROWS": ("32", "openai.py:1181 (setdefault \"32\")"),
    }

    # Server setdefaults (AST, openai.py) and module defaults (get_module_default)
    # take precedence over the hand-written entries above, which are kept only
    # as a fallback; these two encode semantics no literal default expresses.
    explicit.update({
        "MTPLX_NATIVE_ENGINE": (
            "auto",
            "engine/runtime.py:56-61 (unset -> mode() 'auto': on wherever the compiled module loads; "
            "'0' off; 'shadow'); engine/switches.py:38",
        ),
        "MTPLX_SKIP_VERIFY_SNAPSHOT": (
            "perfil-dependente",
            "generation.py:1539 env_bool(default=False); profiles.py:237 define \"1\" no dict "
            "NATIVE_MTP_60_FAST_PATH_ENV (profiles.py:219), reusado como FAST_PATH_ENV em openai.py:407",
        ),
    })
    semantic = {"MTPLX_NATIVE_ENGINE", "MTPLX_SKIP_VERIFY_SNAPSHOT"}

    for flag_name, (desc, env_name) in known_flags.items():
        server = openai_defaults.get(env_name)
        module = get_module_default(env_name)
        modulo_txt = f"{module[0]} @ {module[1]}" if module else "sem default literal no módulo"
        condicao = " ∧ ".join(server[2]) if server and server[2] else ""
        if env_name in semantic:
            default_val, default_source = explicit[env_name]
        elif server:
            default_val = server[0]
            default_source = f"{server[1]} ({server[3]})"
        elif module:
            default_val = module[0].strip('"') or '"" (vazio)'
            default_source = f"{module[1]} (default do módulo; sem setdefault no openai.py)"
        elif env_name in explicit:
            default_val, default_source = explicit[env_name]
        else:
            default_val = "desconhecido"
            default_source = "sem setdefault no openai.py e sem default literal no módulo @3e6782b2"
        if server and condicao:
            obs = f"Default servidor: {default_val} se {condicao}; senão módulo: {modulo_txt}"
        elif server:
            obs = f"Default servidor: {default_val} (lane qwen4_exp); sem servidor: {modulo_txt}"
        else:
            obs = f"Default: {default_val}"
        flags.append({
            "op": f"FLAG: {flag_name}",
            "forma": "",
            "dtype": "env var (string)",
            "kernel_mtplx": "N/A",
            "fusao": desc,
            "componente": "Flag",
            "arquivo_fonte": default_source,
            "observacoes": obs,
            "default": default_val,
            "default_source": default_source,
            "default_condicao": condicao or None,
            "default_modulo": modulo_txt,
        })
    
    # Thresholds
    known_thresholds = {
        "MTPLX_QSA_GATHER_MAX_ROWS": ("max rows for QSA gather lane", "32", "openai.py:1181 (setdefault \"32\")"),
        "MTPLX_QSA_GATHER_MIN_CONTEXT": ("min context for QSA gather (16384 tokens)", "16384", "qwen4_exp.py:2022 (max(0, int(env or 16384)) em _qsa_gather_min_context, l.2014)"),
        "MTPLX_QSA_PREFILL_DIRECT_MIN_CONTEXT": ("min context for QSA prefill direct (Steel)", "32768", "qwen4_exp.py:2406 (retorna max(2049, int(env or 32768)))"),
    }
    
    for thresh_name, (desc, default_val, source) in known_thresholds.items():
        thresholds.append({
            "op": f"THRESHOLD: {thresh_name}",
            "forma": "",
            "dtype": "int",
            "kernel_mtplx": "N/A",
            "fusao": desc,
            "componente": "Threshold",
            "arquivo_fonte": source,
            "observacoes": f"Default: {default_val}",
            "default": default_val,
            "default_source": source
        })
    
    return flags, thresholds


def main():
    # Read source
    src = git_show(SRC_REL)
    
    # Build index
    index = SourceIndex(src)
    
    # Get flag defaults from openai.py
    openai_defaults = get_flag_defaults_from_openai()
    
    # Extract ops
    ops = extract_ops_from_source(src, index)
    
    # Extract flags and thresholds
    flags, thresholds = extract_flags_and_thresholds(src, index, openai_defaults)
    
    # Combine all entries
    all_entries = ops + flags + thresholds
    
    # Write JSON
    output_dir = Path("/Users/shibuka/Projetos/llm-homelab/docs/tasks/TASK-000-artifacts")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    data = {
        "model": "qwen4_exp (Qwen4-35B-A3B-MTPLX-Bare-Speed)",
        "source": "mtplx/models/qwen4_exp.py @ commit 3e6782b2",
        "target_pack": "Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed",
        "target_config": {
            "layers": 40,
            "linear_attention": 30,
            "full_attention": 10,
            "hidden_size": 2048,
            "hc_count": 4,
            "hc_lowrank": 256,
            "linear_value_heads": 32,
            "quantization": "4-bit g64 default, 282 overrides 8-bit g64 (incl. self_attn.k/v/q/o_proj, indexer.index_qk_proj, linear_attn.out_proj, shared_expert, embed, lm_head; linear_attn.in_proj_* NÃO está nos overrides, usa 4-bit g64 default)"
        },
        "total_ops": len(ops),
        "total_flags": len(flags),
        "total_thresholds": len(thresholds),
        "flags": flags,
        "thresholds": thresholds,
        "ops": ops
    }
    
    (output_dir / "op_inventory_qwen4_exp.json").write_text(json.dumps(data, indent=2, ensure_ascii=False))
    
    # Write Markdown
    lines = [
        "# Inventário de Ops — qwen4_exp.py (TASK-000 item 19) — CORRIGIDO",
        "",
        f"**Total de ops:** {data['total_ops']}",
        f"**Total de flags:** {data['total_flags']}",
        f"**Total de thresholds:** {data['total_thresholds']}",
        "",
        "## Pack-Alvo",
        "",
        "- **Modelo:** Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed",
        "- **Camadas:** 40 (30 linear_attention, 10 full_attention)",
        "- **Hidden size:** 2048, **HC:** 4, **HC lowrank:** 256",
        "- **GDN value heads:** 32, **Quantização:** 4-bit g64 default, 282 overrides 8-bit g64 (incl. k_proj, v_proj, index_qk_proj)",
        "",
        "## Resumo por Componente",
        "",
    ]
    
    comp_counts = {}
    for op in ops:
        comp_counts[op["componente"]] = comp_counts.get(op["componente"], 0) + 1
    for comp, count in sorted(comp_counts.items(), key=lambda x: -x[1]):
        lines.append(f"- **{comp}**: {count} ops")
    
    lines.extend(["", "## Resumo por Tipo de Kernel", ""])
    kernel_types = {}
    for op in ops:
        kt = "mtplx.kernels (fundido)" if op["kernel_mtplx"].startswith("mtplx.kernels") else \
             "mlx" if "mx." in op["kernel_mtplx"] or "nn." in op["kernel_mtplx"] else \
             "eager" if "eager" in op["kernel_mtplx"] else \
             "host" if "NumPy" in op["kernel_mtplx"] or "Python" in op["kernel_mtplx"] else \
             "compiled" if "mx.compile" in op["kernel_mtplx"] else \
             "other"
        kernel_types[kt] = kernel_types.get(kt, 0) + 1
    for kt, count in sorted(kernel_types.items(), key=lambda x: -x[1]):
        lines.append(f"- **{kt}**: {count}")
    
    lines.extend(["", "## Flags", ""])
    lines.append(
        "Default = valor efetivo na lane qwen4_exp do servidor. Todo `setdefault` do `openai.py` "
        "fica sob `_served_model_type_is_qwen4_exp(args)` (openai.py:1011); condições adicionais "
        "aparecem na coluna *condição*. *sem servidor* = default do módulo com a env var ausente."
    )
    lines.append("")
    lines.append("| flag | default | fonte do default | condição | sem servidor (módulo) | descrição |")
    lines.append("|------|---------|------------------|----------|-----------------------|-----------|")
    for flag in flags:
        esc = lambda t: (t or "—").replace("|", "\\|")
        lines.append(
            f"| {flag['op'].replace('FLAG: ', '')} | {esc(flag['default'])} | {esc(flag['default_source'])} "
            f"| {esc(flag['default_condicao'])} | {esc(flag['default_modulo'])} | {esc(flag['fusao'])} |"
        )
    
    lines.extend(["", "## Thresholds", ""])
    lines.append("| threshold | default | fonte | descrição |")
    lines.append("|-----------|---------|-------|-----------|")
    for thresh in thresholds:
        obs = thresh["observacoes"].replace("|", "\\|")
        src = thresh["arquivo_fonte"].replace("|", "\\|")
        lines.append(f"| {thresh['op'].replace('THRESHOLD: ', '')} | {thresh['default']} | {src} | {obs} |")
    
    lines.extend(["", "## Tabela Detalhada de Ops", ""])
    lines.append("| op | forma | dtype | kernel MTPLX | fusão | componente | arquivo_fonte | observações |")
    lines.append("|----|-------|-------|--------------|-------|------------|---------------|-------------|")
    
    for op in ops:
        obs = op["observacoes"].replace("|", "\\|").replace("\n", " ")
        fusao = op["fusao"].replace("|", "\\|")
        lines.append(f"| {op['op']} | {op['forma']} | {op['dtype']} | {op['kernel_mtplx']} | {fusao} | {op['componente']} | {op['arquivo_fonte']} | {obs} |")
    
    (output_dir / "op_inventory_qwen4_exp.md").write_text("\n".join(lines))
    
    # Report unresolved
    print(f"✅ Inventário gerado: {len(all_entries)} entradas ({data['total_ops']} ops, {data['total_flags']} flags, {data['total_thresholds']} thresholds)")
    print(f"Artefatos em: {output_dir}")
    if UNRESOLVED:
        print(f"\n⚠️  {len(UNRESOLVED)} símbolos NÃO LOCALIZADOS:")
        for u in UNRESOLVED:
            print(f"   - Busca: {u['names']}")
    else:
        print("\n✅ Todos os símbolos resolvidos (zero '?')")


if __name__ == "__main__":
    main()