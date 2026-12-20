#!/usr/bin/env python3
"""Byte-budget por token (Nibbler §3.1) para Qwen4-35B-A3B.

Uso:
  python3 scripts/byte_budget.py --config /path/to/config.json [--pack-bytes N]
  python3 scripts/byte_budget.py --config ... --kv-dtype bf16 --ctx 8192
"""
import argparse, json, os


def _get(d, *keys, default=None):
    for k in keys:
        if isinstance(d, dict) and k in d:
            return d[k]
    return default


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--pack-bytes", type=int, default=None)
    ap.add_argument("--bw-gbs", type=float, default=280.0)
    ap.add_argument("--kv-dtype", choices=["bf16", "fp16", "int8", "q4"], default="bf16")
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    cfg = json.load(open(args.config))
    tc = cfg.get("text_config", cfg)
    H = int(_get(tc, "hidden_size", default=2048))
    L = int(_get(tc, "num_hidden_layers", default=40))
    n_kv = int(_get(tc, "num_key_value_heads", default=2))
    head_dim = int(_get(tc, "head_dim", default=256))
    n_exp = int(_get(tc, "num_experts", default=256))
    top_k = int(_get(tc, "num_experts_per_tok", "moe_top_k", default=8))
    moe_inter = int(_get(tc, "moe_intermediate_size", "expert_intermediate_size", default=512))
    full_every = int(_get(tc, "full_attention_interval", default=4))
    linear = sum(1 for i in range(L) if (i + 1) % full_every != 0)
    full = L - linear
    bytes_per = {"bf16": 2, "fp16": 2, "int8": 1, "q4": 0.5}[args.kv_dtype]
    kv_per_token_full = 2 * n_kv * head_dim * bytes_per
    kv_resident_ctx = kv_per_token_full * full * args.ctx
    q4_bpp = 0.5625
    expert_params = 3 * H * moe_inter
    expert_bytes_per_expert = expert_params * q4_bpp
    active_expert_bytes_total = top_k * expert_bytes_per_expert * L
    pack_bytes = args.pack_bytes
    if pack_bytes is None:
        for name in ("model.pack", "weights.pack"):
            cand = os.path.join(os.path.dirname(args.config), name)
            if os.path.exists(cand):
                pack_bytes = os.path.getsize(cand); break
    dense_bytes = (pack_bytes - n_exp * expert_bytes_per_expert * L) if pack_bytes else None
    kv_read_per_token = kv_per_token_full * full * args.ctx
    total_read = None
    if pack_bytes:
        dense_approx = max(pack_bytes - n_exp * expert_bytes_per_expert * L, 0)
        total_read = dense_approx + active_expert_bytes_total + kv_read_per_token
    bw = args.bw_gbs * 1e9
    def ms(b): return (b / bw * 1000.0) if b is not None else None
    out = {
        "model": {"H": H, "L": L, "linear_layers": linear, "full_attn_layers": full,
                  "n_kv": n_kv, "head_dim": head_dim, "n_experts": n_exp, "top_k": top_k,
                  "moe_intermediate": moe_inter},
        "kv": {"dtype": args.kv_dtype, "bytes_per_elem": bytes_per,
               "kv_bytes_per_token_per_full_layer": kv_per_token_full,
               "kv_resident_ctx_bytes": kv_resident_ctx, "kv_resident_ctx_gib": kv_resident_ctx / (1024**3)},
        "experts": {"active_expert_bytes_per_token_total": int(active_expert_bytes_total),
                    "active_expert_mib": active_expert_bytes_total / (1024**2)},
        "pack_bytes": pack_bytes,
        "decode_read_bytes_per_token_est": int(total_read) if total_read is not None else None,
        "t_round_ms_est": ms(total_read),
        "bw_gbs": args.bw_gbs, "ctx": args.ctx,
    }
    if args.json:
        print(json.dumps(out, indent=2))
    else:
        print(f"Qwen4-35B-A3B byte budget (ctx={args.ctx}, kv={args.kv_dtype}, bw={args.bw_gbs} GB/s)")
        print(f"  layers: {L} (full={full}, linear={linear}), kv_heads={n_kv}, head_dim={head_dim}")
        print(f"  active expert read/token: {active_expert_bytes_total/(1024**2):.1f} MiB ({ms(active_expert_bytes_total):.2f} ms)")
        print(f"  KV resident ({args.ctx} ctx): {kv_resident_ctx/(1024**3):.2f} GiB ({kv_per_token_full} B/tok/layer)")
        print(f"  KV read/token @ctx: {kv_read_per_token/(1024**2):.1f} MiB ({ms(kv_read_per_token):.2f} ms)")
        if pack_bytes:
            dense_approx = max(pack_bytes - n_exp * expert_bytes_per_expert * L, 0)
            print(f"  pack: {pack_bytes/(1024**3):.2f} GiB, dense~{dense_approx/(1024**3):.2f} GiB")
            print(f"  total read/token est: {total_read/(1024**3):.3f} GiB => T_round ~{ms(total_read):.2f} ms ({1000/ms(total_read):.1f} tok/s roofline)")
        else:
            print("  (pack size unknown; pass --pack-bytes for total)")

if __name__ == "__main__":
    main()
