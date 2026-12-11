#!/usr/bin/env python3
"""Generate weight manifest from MTPLX pack (headers + config.quantization).

Reads only safetensors headers (no tensor payload). Produces manifest.json.
"""
from __future__ import annotations
import json, os, hashlib
from pathlib import Path

PACK = Path(os.path.expanduser('~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed'))
OUT = Path('docs/tasks/TASK-002-artifacts/manifest/manifest.json')

def read_header(path: Path):
    with path.open('rb') as f:
        n = int.from_bytes(f.read(8), 'little')
        hdr = json.loads(f.read(n))
    meta = hdr.pop('__metadata__', {})
    return meta, hdr

def sha256_file(path: Path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()

def main():
    config = json.loads((PACK/'config.json').read_text())
    quant = config.get('quantization', {})
    default_q = {'bits': quant.get('bits'), 'group_size': quant.get('group_size')}
    overrides = quant.get('overrides', {})

    files = []
    # trunk shards (index includes vision shard too)
    idx = json.loads((PACK/'model.safetensors.index.json').read_text())
    shard_names = sorted(set(idx['weight_map'].values()))
    for name in shard_names:
        files.append(('index', name))
    # extras not in index
    for name, kind in [('mtp.safetensors','mtp'), ('ngram-table.safetensors','ngram')]:
        if (PACK/name).exists():
            files.append((kind, name))

    entries = []
    def classify(name: str, file_kind: str) -> str:
        if name.startswith('vision_tower.') or name.startswith('model.visual.') or file_kind == 'vision':
            return 'vision'
        if name.startswith('mtp.') or file_kind == 'mtp':
            return 'mtp'
        if file_kind == 'ngram':
            return 'ngram'
        return 'trunk_text'

    def parse_layer(name: str):
        # language_model.model.layers.N....
        parts = name.split('.')
        if len(parts) >= 5 and parts[0]=='language_model' and parts[1]=='model' and parts[2]=='layers':
            try:
                return int(parts[3])
            except ValueError:
                return None
        return None

    def block_role(name: str, kind: str):
        if kind == 'vision': return 'vision'
        if kind == 'ngram': return 'ngram_sidecar'
        if kind == 'mtp':
            if '.pre_fc_norm_embedding.' in name: return 'mtp_pre_fc_norm_embedding'
            if '.pre_fc_norm_hidden.' in name: return 'mtp_pre_fc_norm_hidden'
            if '.fc.' in name: return 'mtp_fc'
            if '.norm.' in name: return 'mtp_norm'
            return 'mtp'
        layer = parse_layer(name)
        if layer is None:
            if name.startswith('language_model.model.embed_tokens'): return 'embed_tokens'
            if name.startswith('language_model.model.hyper_connection_mixer'): return 'hc_mixer_top'
            if name.startswith('language_model.model.norm'): return 'top_norm'
            if name.startswith('language_model.lm_head'): return 'lm_head'
            return 'top_level'
        # layer-specific
        if '.self_attn.' in name:
            if '.indexer.' in name: return 'qsa_indexer'
            return 'qsa_attn'
        if '.linear_attn.' in name: return 'gdn_linear_attn'
        if '.input_layernorm.' in name: return 'input_layernorm'
        if '.post_attention_layernorm.' in name: return 'post_attention_layernorm'
        if '.mlp.' in name:
            if '.shared_expert.' in name: return 'moe_shared_expert'
            if '.experts.' in name or '.switch_mlp.' in name: return 'moe_experts'
            if '.gate.' in name: return 'moe_router'
            return 'moe'
        if '.attn_hyper_connection.' in name: return 'hc_attn'
        if '.mlp_hyper_connection.' in name: return 'hc_mlp'
        if '.ple.' in name: return 'ple'
        if '.mtp.' in name: return 'mtp_in_layer'
        return 'layer_other'

    def load_transform(name: str, kind: str, role: str):
        # Conservative rules derived from qwen4_exp.py sanitize notes (review §2.3).
        if kind == 'vision' or kind == 'ngram':
            return 'none'
        if kind == 'mtp':
            if role in ('mtp_pre_fc_norm_embedding','mtp_pre_fc_norm_hidden'):
                return 'mtp_pre_fc_norm_plus1'
            return 'none'
        # trunk text
        if role == 'gdn_linear_attn':
            if any(x in name for x in ['in_proj_qkv.', 'in_proj_z.', 'in_proj_a.', 'in_proj_b.']):
                return 'fuse_gdn_in_proj_sanitize(candidate)'
            if 'conv1d.weight' in name:
                return 'gdn_conv_weight_layout_check'
            return 'none'
        if role == 'qsa_attn':
            if any(x in name for x in ['q_proj.', 'k_proj.', 'v_proj.']):
                return 'fuse_qsa_qkv_sanitize(candidate)'
            return 'none'
        if role == 'moe_experts' or role == 'moe_shared_expert':
            if name.endswith('.gate_proj.weight') or name.endswith('.up_proj.weight') or '.gate_proj.' in name or '.up_proj.' in name:
                return 'fuse_gate_up_sanitize(candidate)'
            return 'none'
        if role in ('input_layernorm','post_attention_layernorm','top_norm'):
            return 'rmsnorm_plus1_already_applied_in_pack'
        if role in ('hc_attn','hc_mlp','hc_mixer_top'):
            if name.endswith('.hc_norm.weight') or '.hc_norm.' in name:
                return 'hc_norm(one_centered_no_plus1_shift)'
            return 'none'
        return 'none'

    for kind, name in files:
        meta, hdr = read_header(PACK/name)
        # collect scale shapes for quant inference
        scale_shapes = {}
        for tname, tmeta in hdr.items():
            if tname.endswith('.scales'):
                base = tname[:-len('.scales')]
                scale_shapes[base] = tmeta.get('shape')
        for tname, tmeta in hdr.items():
            q = dict(overrides.get(tname, default_q) or default_q)
            actual_kind = classify(tname, kind)
            role = block_role(tname, actual_kind)
            layer = parse_layer(tname)
            shape = tmeta.get('shape')
            dtype = tmeta.get('dtype')
            bits = q.get('bits')
            group_size = q.get('group_size')
            # infer bits from shape + scale when possible (pack truth > config default)
            if dtype == 'U32' and isinstance(shape, list) and len(shape) == 2 and tname.endswith('.weight'):
                n_rows, k_packed_u32 = shape
                base_name = tname[:-len('.weight')] if tname.endswith('.weight') else tname
                sc = scale_shapes.get(base_name)
                if sc and isinstance(sc, list) and len(sc) == 2:
                    n_groups = sc[1]
                    total_bits = k_packed_u32 * 32
                    if n_groups > 0 and total_bits % n_groups == 0:
                        inferred_k = None
                        # K = n_groups * group_size
                        if group_size and (n_groups * group_size * (bits or 4)) == total_bits:
                            inferred_k = n_groups * group_size
                        else:
                            # try to infer bits given group_size
                            if group_size:
                                candidate_k = n_groups * group_size
                                if candidate_k > 0 and total_bits % candidate_k == 0:
                                    inferred_bits = total_bits // candidate_k
                                    if inferred_bits in (2,4,8):
                                        bits = inferred_bits
                                        inferred_k = candidate_k
            entry = {
                'name': tname,
                'file': name,
                'kind': actual_kind,
                'role': role,
                'layer': layer,
                'dtype': dtype,
                'shape': shape,
                'data_offsets': tmeta.get('data_offsets'),
                'bits': bits,
                'group_size': group_size,
                'load_transform': load_transform(tname, actual_kind, role),
                'source_container': kind,
            }
            entries.append(entry)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    # role counts
    by_role = {}
    for e in entries:
        by_role[e['role']] = by_role.get(e['role'], 0) + 1
    text_cfg = config.get('text_config', config)
    ple_ids = text_cfg.get('ple_layer_ids')
    manifest = {
        'pack': str(PACK),
        'resolved_sha': json.loads((PACK/'.mtplx-source.json').read_text()).get('resolved_sha'),
        'total_tensors': len(entries),
        'by_kind': {},
        'by_role': dict(sorted(by_role.items())),
        'ple_mapping_note': {
            'config_ple_layer_ids': ple_ids,
            'internal_layer_index_0_based': [i-1 for i in (ple_ids or [])],
            'weights_prefix_example': 'language_model.model.layers.1.ple.*',
            'note': 'config is 1-indexed; internal/runtime layer is 0-based (ple_layer_ids [2] -> layers.1).'
        },
        'layer_types': text_cfg.get('layer_types'),
        'quantization': {
            'default': default_q,
            'overrides_count': len(overrides),
            'mtp_bits': 4,
            'mtp_group_size': 32,
            'ngram_bits': 4,
            'ngram_group_size': 32,
            'note': 'per-tensor bits/group_size resolved in entries; mtp/ngram q4 g32 per review'
        },
        'entries': entries,
    }
    for e in entries:
        manifest['by_kind'][e['kind']] = manifest['by_kind'].get(e['kind'], 0) + 1
    OUT.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(manifest['by_kind'], indent=2))
    print('roles', len(manifest['by_role']))
    print('total', manifest['total_tensors'])

if __name__ == '__main__':
    main()
