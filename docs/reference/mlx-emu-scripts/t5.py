import sys; sys.path.insert(0, sys.argv[1])
import mlx.core as mx, numpy as np
import emu; from emu import *
rng = np.random.default_rng(3)
emu.MODE['T'] = sys.argv[2]; mdt = mx.bfloat16 if sys.argv[2]=='bf16' else mx.float32
for bits in (4,8):
  for (N,K) in [(1000,2048),(512,2112),(4,2048)]:
    W = mx.array(rng.standard_normal((N, K)).astype(np.float32)*0.05).astype(mx.bfloat16)
    w, s, b = mx.quantize(W, group_size=64, bits=bits); s=s.astype(mx.bfloat16); b=b.astype(mx.bfloat16)
    q = unpack(np.array(w), bits, K); sf=np.array(s.astype(mx.float32)); bf_=np.array(b.astype(mx.float32))
    X = mx.array(rng.standard_normal((1, K)).astype(np.float32)).astype(mx.bfloat16).astype(mdt); xf=np.array(X.astype(mx.float32))
    y = np.array(mx.quantized_matmul(X, w, s, b, transpose=True, group_size=64, bits=bits).astype(mx.float32))
    fast = (N % 8 == 0) and (K % (512 if bits==4 else 256) == 0)
    e = qmv_fast(xf, q, sf, bf_, bits, final_fma='a', red=red_rev_butterfly, fast=fast)
    print(f"[{sys.argv[2]}] qmv M=1 N={N} K={K} b={bits} fast={fast}: exact={np.mean(e==y):.5f}")
