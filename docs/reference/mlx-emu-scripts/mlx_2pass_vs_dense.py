"""P-2 (judge V7): deviation of MLX 0.32.2 itself (mx.fast.scaled_dot_product_attention,
sdpa_vector_2pass regime: q_len<=4, kL=1100>=1024, device 's') against
dense_attention_head (dense reference exported by the v7_qsa test).
Usage: python mlx_2pass_vs_dense.py <dir_export> [out.json]"""
import json, math, sys, pathlib
import numpy as np
import mlx.core as mx

def bf16_bits(x):
    u = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    lsb = (u >> 16) & 1
    return (((u + 0x7FFF + lsb) & 0xFFFF0000) >> 16).astype(np.int64)

def bf16_ulp(m):
    if m == 0: return 0.0
    e = math.floor(math.log2(m))
    return 2.0 ** (e - 7)

def ulp_dist(a, b):
    a = np.asarray(a, np.float32).ravel(); b = np.asarray(b, np.float32).ravel()
    la, lb = bf16_bits(a), bf16_bits(b)
    out = np.zeros(a.size, np.int64)
    same_sign = (la & 0x8000) == (lb & 0x8000)
    out[same_sign] = np.abs(la[same_sign] - lb[same_sign])
    for i in np.nonzero(~same_sign & (la != lb))[0]:
        m = max(abs(a[i]), abs(b[i]))
        out[i] = 0 if m == 0 else max(1, int(abs(float(a[i]) - float(b[i])) / bf16_ulp(m)))
    out[a == b] = 0
    return out

def metrics(ref, cand):
    ref = np.asarray(ref, np.float64).ravel(); cand = np.asarray(cand, np.float64).ravel()
    u = ulp_dist(ref, cand)
    mism = float(np.mean(bf16_bits(ref) != bf16_bits(cand)))
    rel = float(np.linalg.norm(ref - cand) / max(np.linalg.norm(ref), 1e-300))
    # cancellation class (same diagnostic definition as the test): |ref| <= 1e-3 * L2 norm of the row
    r = ref.reshape(-1, 256); uu = u.reshape(-1, 256)
    norms = np.linalg.norm(r, axis=1, keepdims=True)
    cancel = (np.abs(r) <= 1e-3 * norms)
    out_max = int(uu[~cancel].max()) if (~cancel).any() else 0
    return {"max_ulp_bf16": int(u.max()), "mismatch_frac": mism, "rel_l2": rel,
            "elements_ulp_gt1": int((u > 1).sum()), "max_ulp_outside_cancellation": out_max,
            "elements": int(u.size)}

root = pathlib.Path(sys.argv[1])
report = {"mlx_version": mx.__version__, "device": str(mx.default_device()),
          "device_info": {k: str(v) for k, v in mx.device_info().items() if k in ("architecture", "device_name")},
          "cases": []}
for case in sorted(root.glob("kL*_rows*")):
    q = np.load(case / "q.npy"); k = np.load(case / "keys.npy"); v = np.load(case / "values.npy")
    dense = np.load(case / "dense.npy"); gpu = np.load(case / "gpu.npy"); struct = np.load(case / "structure.npy")
    rows, heads, d = q.shape; kl, kvh, _ = k.shape
    qm = mx.array(q.transpose(1, 0, 2)[None]).astype(mx.bfloat16)          # [1,16,rows,256]
    km = mx.array(k.transpose(1, 0, 2)[None]).astype(mx.bfloat16)          # [1,2,kL,256]
    vm = mx.array(v.transpose(1, 0, 2)[None]).astype(mx.bfloat16)
    mask = "causal" if rows > 1 else None
    out = mx.fast.scaled_dot_product_attention(qm, km, vm, scale=1.0 / 16.0, mask=mask)
    mx.eval(out)
    mlx_out = np.array(out.astype(mx.float32))[0].transpose(1, 0, 2)       # [rows,16,256]
    entry = {"case": case.name, "rows": int(rows), "kL": int(kl), "mask": mask,
             "mlx_vs_dense": metrics(dense, mlx_out),
             "gpu_vs_dense": metrics(dense, gpu),
             "gpu_vs_mlx": metrics(mlx_out, gpu),
             "structure_oracle_vs_mlx": metrics(mlx_out, struct),
             "gpu_vs_structure_oracle": metrics(struct, gpu)}
    report["cases"].append(entry)
    print(case.name)
    for key in ("mlx_vs_dense", "gpu_vs_dense", "gpu_vs_mlx", "structure_oracle_vs_mlx", "gpu_vs_structure_oracle"):
        m = entry[key]
        print(f"  {key:<24} ulp_max={m['max_ulp_bf16']:<5} (outside cancel. {m['max_ulp_outside_cancellation']:<4}) "
              f"ulp>1={m['elements_ulp_gt1']:<5} mismatch={m['mismatch_frac']:.3e} rel_l2={m['rel_l2']:.3e}")
if len(sys.argv) > 2:
    pathlib.Path(sys.argv[2]).write_text(json.dumps(report, indent=2))
