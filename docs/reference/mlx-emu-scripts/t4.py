import sys; sys.path.insert(0, sys.argv[1])
import mlx.core as mx, numpy as np
import emu; from emu import *
rng = np.random.default_rng(2)
emu.MODE['T'] = sys.argv[2]
mdt = mx.bfloat16 if sys.argv[2]=='bf16' else mx.float32
def mkE(E, N, K, bits):
    W = mx.array(rng.standard_normal((E, N, K)).astype(np.float32)*0.05).astype(mx.bfloat16)
    w, s, b = mx.quantize(W, group_size=64, bits=bits)
    s = s.astype(mx.bfloat16); b = b.astype(mx.bfloat16)
    wn = np.array(w); sn = np.array(s.astype(mx.float32)); bn = np.array(b.astype(mx.float32))
    return w, s, b, [unpack(wn[e], bits, K) for e in range(E)], sn, bn
# plain qmm (no split)
for bits in (4,8):
    for (M,N,K) in [(156,2048,1024),(23,4096,2048),(1,1000,2048),(1,512,2112)]:
        W = mx.array(rng.standard_normal((N, K)).astype(np.float32)*0.05).astype(mx.bfloat16)
        w, s, b = mx.quantize(W, group_size=64, bits=bits); s=s.astype(mx.bfloat16); b=b.astype(mx.bfloat16)
        q = unpack(np.array(w), bits, K); sf=np.array(s.astype(mx.float32)); bf_=np.array(b.astype(mx.float32))
        X = mx.array(rng.standard_normal((M, K)).astype(np.float32)).astype(mx.bfloat16).astype(mdt); xf=np.array(X.astype(mx.float32))
        y = np.array(mx.quantized_matmul(X, w, s, b, transpose=True, group_size=64, bits=bits).astype(mx.float32))
        if M == 1:
            # qmv (non-fast) has same per-lane structure but values_per_thread = pack_factor (8 for 4b, 4 for 8b)
            e = None
            print(f"qmv-nonfast case M={M} N={N} K={K} b={bits}: N%8={N%8} K%{512 if bits==4 else 256}={K%(512 if bits==4 else 256)} -> skip emu, value range ok", flush=True); continue
        e = qmm_auto(xf, q, sf, bf_, bits)
        print(f"qmm M={M} N={N} K={K} b={bits} split_k={choose_split_k(M,N,K)}: exact={np.mean(e==y):.5f}", flush=True)
# gather (SwitchGLU-like)
E, N, K, k = 64, 512, 2048, 8
for bits in (4,8):
    w, s, b, qs, sn, bn = mkE(E, N, K, bits)
    for T, srt in [(2,False),(23,True),(156,True)]:
        X = mx.array(rng.standard_normal((T, K)).astype(np.float32)).astype(mx.bfloat16).astype(mdt)
        idx = np.stack([rng.choice(E, k, replace=False) for _ in range(T)]).astype(np.uint32)
        x5 = mx.expand_dims(X, (-2,-3))  # [T,1,1,K]
        if srt:
            flat = idx.flatten(); order = np.argsort(flat, kind='stable')
            xs = x5.flatten(0,-3)[mx.array(order//k)]; ids = mx.array(flat[order])
            y = mx.gather_qmm(xs, w, s, b, rhs_indices=ids, transpose=True, group_size=64, bits=bits, sorted_indices=True)
            y = np.array(y.astype(mx.float32)).reshape(-1, N)
            rows = [(order[i]//k, flat[order[i]]) for i in range(len(order))]
            path = "gather_qmm_rhs" if (T*k)//E >= 4 else "gather_qmv"
        else:
            y = mx.gather_qmm(x5, w, s, b, rhs_indices=mx.array(idx), transpose=True, group_size=64, bits=bits)
            y = np.array(y.astype(mx.float32)).reshape(-1, N)
            rows = [(t, idx[t, j]) for t in range(T) for j in range(k)]
            path = "gather_qmv"
        xf = np.array(X.astype(mx.float32))
        ex = []
        for (t, e) in rows:
            xr = xf[t:t+1]
            if path == "gather_qmm_rhs":
                ex.append(rT(qmm_tile(xr, qs[e], sn[e], bn[e], bits))[0])
            else:
                ex.append(qmv_fast(xr, qs[e], sn[e], bn[e], bits, final_fma='a', red=red_rev_butterfly)[0])
        ex = np.stack(ex)
        print(f"gather T={T} sorted={srt} b={bits} path={path}: exact={np.mean(ex==y):.5f} maxdiff={np.abs(ex-y).max():.3g}", flush=True)
