#!/usr/bin/env python3
"""Byte-budget por token (Nibbler §3.1) para Qwen4-35B-A3B.

Uso:
  python3 scripts/byte_budget.py --config /path/to/config.json [--pack-bytes N]
  python3 scripts/byte_budget.py --config ... --kv-dtype bf16 --ctx 8192

Fit report for a discrete GPU (LH-I002-S01, scope item 6): pass --vram-gb and the
measured device numbers, and the JSON gains a "fit" block with the parameter
breakdown from config.json, bytes and FLOPs per decode token at the chosen bit
widths, the decode and prefill ceilings, and options F1/F2/F3:

  python3 scripts/byte_budget.py --config config.json --json --vram-gb 14.5 \
      --host-ram-gb 11.6 --bw-gbs 238 --tflops 47 --pcie-gbs 12.3 \
      --expert-bits 2.5 --trunk-bits 4.5
"""
import argparse, json, os

GB = 1e9


def param_breakdown(tc):
    """Parameter counts of the Qwen4 text model, from its config.json fields.

    Matrices only (norms and biases are below 0.1%). Attention shapes follow the
    Qwen3-Next family the engine implements: Gated DeltaNet projections on linear
    layers, a sigmoid-gated q_proj (2x width) on full layers.
    """
    H = int(tc["hidden_size"])
    L = int(tc["num_hidden_layers"])
    every = int(tc.get("full_attention_interval") or 4)
    layer_types = tc.get("layer_types") or [
        "full_attention" if (i + 1) % every == 0 else "linear_attention" for i in range(L)
    ]
    full = sum(1 for t in layer_types if t == "full_attention")
    linear = L - full
    n_exp, top_k = int(tc["num_experts"]), int(tc["num_experts_per_tok"])
    expert = 3 * H * int(tc["moe_intermediate_size"])
    shared = 3 * H * int(tc.get("shared_expert_intermediate_size") or 0)
    router = H * n_exp
    # Gated DeltaNet: qkv + z + b/a in, out proj
    lk, lv = int(tc["linear_key_head_dim"]), int(tc["linear_value_head_dim"])
    nk, nv = int(tc["linear_num_key_heads"]), int(tc["linear_num_value_heads"])
    gdn = H * (2 * nk * lk + nv * lv) + H * nv * lv + 2 * H * nv + nv * lv * H
    # full attention: gated q (2x), k, v, o
    hd, nq, nkv = int(tc["head_dim"]), int(tc["num_attention_heads"]), int(tc["num_key_value_heads"])
    qsa = H * 2 * nq * hd + 2 * H * nkv * hd + nq * hd * H
    attn = linear * gdn + full * qsa
    vocab = int(tc["vocab_size"])
    mtp_layers = int(tc.get("mtp_num_hidden_layers") or 0)
    return {
        "hidden": H, "layers": L, "full_attn_layers": full, "linear_layers": linear,
        "experts_total": n_exp * expert * L,
        "experts_active": top_k * expert * L,
        "expert_one": expert,
        "trunk": attn + (shared + router) * L,
        "embed": vocab * H,
        "lm_head": 0 if tc.get("tie_word_embeddings") else vocab * H,
        "mtp": mtp_layers * (qsa + n_exp * expert + shared + router + 2 * H * H),
        "kv_bytes_per_token_bf16": 2 * nkv * hd * 2 * full,
        "attn_flops_per_ctx_token": 4 * nq * hd * full,
    }


def fit_report(tc, vram_gb, host_ram_gb, bw_gbs, tflops, pcie_gbs, expert_bits, trunk_bits,
               embed_bits=8.5, host_expert_bits=None, ctx=8192, scratch_gb=1.0):
    """Bytes, FLOPs, ceilings and the F1/F2/F3 fit options. Bits are effective (scales included)."""
    p = param_breakdown(tc)
    host_expert_bits = host_expert_bits or expert_bits
    b = lambda params, bits: params * bits / 8
    kv = p["kv_bytes_per_token_bf16"] * ctx
    trunk_vram = b(p["trunk"] + p["lm_head"], trunk_bits) + b(p["mtp"], trunk_bits)
    # the embedding is a row gather: kept in host RAM, one row per token crosses PCIe
    read_dense = b(p["trunk"] + p["lm_head"], trunk_bits)
    read_experts = b(p["experts_active"], expert_bits)
    read_kv = kv
    per_token = read_dense + read_experts + read_kv
    flops = 2 * (p["trunk"] + p["experts_active"] + p["lm_head"]) + p["attn_flops_per_ctx_token"] * ctx
    ceiling_decode = bw_gbs * GB / per_token
    ceiling_prefill = tflops * 1e12 / flops
    vram_avail = vram_gb * GB - kv - scratch_gb * GB

    f1_vram = trunk_vram + b(p["experts_total"], expert_bits)
    f1 = {"vram_gb": round((f1_vram + kv + scratch_gb * GB) / GB, 2),
          "host_ram_gb": round(b(p["embed"], embed_bits) / GB, 2),
          "fits": f1_vram <= vram_avail,
          "decode_bytes_per_token": int(per_token),
          "decode_ceiling_tok_s": round(ceiling_decode, 1)}

    def cache_option(cache_bits, miss_bits):
        cache_bytes = max(vram_avail - trunk_vram, 0)
        cached_fraction = min(cache_bytes / b(p["experts_total"], cache_bits), 1.0)
        host = b(p["experts_total"], miss_bits) + b(p["embed"], embed_bits)
        rows = {}
        for hit in (0.5, 0.8, 0.95):
            miss = (1 - hit) * b(p["experts_active"], miss_bits)
            vram_read = read_dense + hit * b(p["experts_active"], cache_bits) + read_kv
            seconds = vram_read / (bw_gbs * GB) + miss / (pcie_gbs * GB)
            rows[f"hit_{int(hit * 100)}"] = round(1 / seconds, 1)
        return {"vram_gb": round(vram_gb, 2), "host_ram_gb": round(host / GB, 2),
                "fits": host <= host_ram_gb * GB, "cache_gb": round(cache_bytes / GB, 2),
                "cached_expert_fraction": round(cached_fraction, 3),
                "decode_ceiling_tok_s_by_hit_rate": rows}

    f2 = cache_option(host_expert_bits, host_expert_bits)
    f3 = cache_option(max(host_expert_bits, 4.5), expert_bits)
    return {
        "params": p,
        "bits": {"expert": expert_bits, "trunk": trunk_bits, "embed": embed_bits, "host_expert": host_expert_bits},
        "per_token": {"dense_bytes": int(read_dense), "expert_bytes": int(read_experts), "kv_bytes": int(read_kv),
                      "total_bytes": int(per_token), "flops": int(flops)},
        "ceiling": {"decode_tok_s": round(ceiling_decode, 1), "prefill_tok_s": round(ceiling_prefill, 1),
                    "bw_gbs": bw_gbs, "tflops": tflops, "ctx": ctx},
        "options": {
            "F1_all_in_vram": f1,
            "F2_gpu_expert_cache": dict(f2, note="experts in pinned host RAM, hot ones cached in VRAM"),
            "F3_mixed_precision": dict(f3, note="hot experts at >= 4.5 bits in VRAM, low-bit copies for misses"),
        },
    }


def _get(d, *keys, default=None):
    for k in keys:
        if isinstance(d, dict) and k in d:
            return d[k]
    return default


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--pack-bytes", type=int, default=None)
    ap.add_argument("--bw-gbs", type=float, default=280.0)
    ap.add_argument("--kv-dtype", choices=["bf16", "fp16", "int8", "q4"], default="bf16")
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--vram-gb", type=float, default=None, help="discrete GPU: print the fit report")
    ap.add_argument("--host-ram-gb", type=float, default=11.6)
    ap.add_argument("--tflops", type=float, default=47.0, help="measured FP16 tensor-core TFLOPS")
    ap.add_argument("--pcie-gbs", type=float, default=12.3, help="measured pinned host-to-device GB/s")
    ap.add_argument("--expert-bits", type=float, default=2.5)
    ap.add_argument("--trunk-bits", type=float, default=4.5)
    ap.add_argument("--host-expert-bits", type=float, default=None)
    args = ap.parse_args(argv)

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
    if args.vram_gb is not None:
        out["fit"] = fit_report(tc, args.vram_gb, args.host_ram_gb, args.bw_gbs, args.tflops, args.pcie_gbs,
                                args.expert_bits, args.trunk_bits, host_expert_bits=args.host_expert_bits,
                                ctx=args.ctx)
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
