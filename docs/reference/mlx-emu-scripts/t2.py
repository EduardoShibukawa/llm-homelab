import sys; sys.path.insert(0, sys.argv[1])
import mlx.core as mx, numpy as np
from emu import *
rng = np.random.default_rng(0)
def mk(N, K, bits):
    W = mx.array(rng.standard_normal((N, K)).astype(np.float32)*0.05).astype(mx.bfloat16)
    w, s, b = mx.quantize(W, group_size=64, bits=bits)
    q = unpack(np.array(w), bits, K)
    return w, s, b, q, np.array(s.astype(mx.float32)), np.array(b.astype(mx.float32))
def run(M, N, K, bits, fns):
    w, s, b, q, sf, bf_ = mk(N, K, bits)
    X = mx.array(rng.standard_normal((M, K)).astype(np.float32)).astype(mx.bfloat16)
    y = np.array(mx.quantized_matmul(X, w, s, b, transpose=True, group_size=64, bits=bits).astype(mx.float32))
    xf = np.array(X.astype(mx.float32))
    for name, fn in fns:
        e = fn(xf, q, sf, bf_, bits)
        print(f"  M={M} N={N} K={K} b={bits} {name}: exact={np.mean(e==y):.5f} maxdiff={np.abs(e-y).max():.3g}")
for bits in (4, 8):
    run(1, 512, 2048, bits, [("qmv_fast plain", lambda *a: qmv_fast(*a)), ("qmv_fast fmaA", lambda *a: qmv_fast(*a, final_fma='a')), ("qmv_fast fmaB", lambda *a: qmv_fast(*a, final_fma='b'))])
    run(5, 512, 2048, bits, [("qmv_wide nofma", lambda *a: qmv_wide(*a)), ("qmv_wide fma", lambda *a: qmv_wide(*a, use_fma=True))])
