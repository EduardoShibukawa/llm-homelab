import sys; sys.path.insert(0, sys.argv[1])
import mlx.core as mx, numpy as np
import emu; from emu import *
rng = np.random.default_rng(1)
dt = sys.argv[2]; emu.MODE['T'] = dt
mdt = mx.bfloat16 if dt == 'bf16' else mx.float32
def mk(N, K, bits):
    W = mx.array(rng.standard_normal((N, K)).astype(np.float32)*0.05).astype(mx.bfloat16)
    w, s, b = mx.quantize(W, group_size=64, bits=bits)
    s = s.astype(mx.bfloat16); b = b.astype(mx.bfloat16)
    q = unpack(np.array(w), bits, K)
    return w, s, b, q, np.array(s.astype(mx.float32)), np.array(b.astype(mx.float32))
def run(M, N, K, bits, fns):
    w, s, b, q, sf, bf_ = mk(N, K, bits)
    X = mx.array(rng.standard_normal((M, K)).astype(np.float32)).astype(mx.bfloat16).astype(mdt)
    y = np.array(mx.quantized_matmul(X, w, s, b, transpose=True, group_size=64, bits=bits).astype(mx.float32))
    xf = np.array(X.astype(mx.float32))
    for name, fn in fns:
        e = fn(xf, q, sf, bf_, bits)
        print(f"  [{dt}] M={M} N={N} K={K} b={bits} {name}: exact={np.mean(e==y):.5f} maxdiff={np.abs(e-y).max():.3g}", flush=True)
exec(sys.argv[3])
