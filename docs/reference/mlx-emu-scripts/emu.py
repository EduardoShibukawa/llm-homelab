import numpy as np
f32 = np.float32
MODE = {'T': 'bf16'}
def rT(a):
    return bf(a) if MODE['T']=='bf16' else np.asarray(a, f32)
def bf(a):
    a = np.ascontiguousarray(a, dtype=f32)
    u = a.view(np.uint32).astype(np.uint64)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000).astype(np.uint32)
    return r.view(f32)

def fma(a, b, c):
    return (np.float64(a)*np.float64(b)+np.float64(c)).astype(f32)  # exact product of f32 fits in f64, single rounding approx

def unpack(wq, bits, K):
    # wq: uint32 [N, K*bits/32] -> int q [N, K]
    N = wq.shape[0]
    b = wq.view(np.uint8).reshape(N, -1)
    if bits == 4:
        q = np.empty((N, K), np.int32); q[:, 0::2] = b & 0xF; q[:, 1::2] = b >> 4
    else:
        q = b.astype(np.int32)
    return q

def simd_sum_tree(v):  # v [..., 32] -> lane0 result of xor butterfly
    v = v.copy()
    for off in (16, 8, 4, 2, 1):
        idx = np.arange(v.shape[-1]) ^ off
        v = (v + v[..., idx]).astype(f32)
    return v[..., 0]

def qmv_fast(x, q, s, b, bits, gs=64, final_fma=None, red=None, fast=True):
    # x [M,K] f32(bf16 values); q [N,K]; s,b [N,K/gs] f32(bf16 values)
    M, K = x.shape; N = q.shape[0]
    vpt = (16 if bits == 4 else 8) if fast else (8 if bits == 4 else 4)
    bs = vpt * 32
    res = np.zeros((M, N, 32), f32)
    for kb in range(0, K, bs):
        for l in range(32):
            k0 = kb + l*vpt
            if k0 >= K: continue
            xc = x[:, k0:k0+vpt]  # [M,vpt]
            ssum = np.zeros(M, f32)
            if bits == 4:
                for i in range(0, vpt, 4):
                    t = rT(xc[:, i] + xc[:, i+1]); t = rT(t + xc[:, i+2]); t = rT(t + xc[:, i+3])
                    ssum = (ssum + t).astype(f32)
            else:
                for i in range(vpt):
                    ssum = (ssum + xc[:, i]).astype(f32)
            qc = q[:, k0:k0+vpt].astype(f32)  # [N,vpt]
            acc = np.zeros((M, N), f32)
            if bits == 4:
                for i in range(0, vpt, 4):
                    t = (xc[:, None, i]*qc[None, :, i]).astype(f32)
                    for j in (1, 2, 3):
                        t = (t + xc[:, None, i+j]*qc[None, :, i+j]).astype(f32)
                    acc = (acc + t).astype(f32)
            else:
                for i in range(vpt):
                    acc = (acc + xc[:, None, i]*qc[None, :, i]).astype(f32)
            g = k0 // gs
            sc = s[None, :, g]; bi = b[None, :, g]
            if final_fma == 'a':   # fma(scale, accum, sum*bias)
                r = fma(sc, acc, (ssum[:, None]*bi).astype(f32))
            elif final_fma == 'b': # fma(sum, bias, scale*accum)
                r = fma(ssum[:, None], bi, (sc*acc).astype(f32))
            else:
                r = ((sc*acc).astype(f32) + (ssum[:, None]*bi).astype(f32)).astype(f32)
            res[:, :, l] = (res[:, :, l] + r).astype(f32)
    if red is not None:
        return rT(red(res))
    return rT(simd_sum_tree(res))

def qmv_wide(x, q, s, b, bits, gs=64, use_fma=False):
    M, K = x.shape; N = q.shape[0]
    G = K // gs; kl = 8
    res = np.zeros((M, N, kl), f32)
    for g in range(G):
        lane = g % kl
        for sc in range(gs // 8):
            k0 = g*gs + sc*8
            wdq = (s[:, g:g+1]*q[:, k0:k0+8].astype(f32) + b[:, g:g+1]).astype(f32)  # s*q exact
            acc = np.zeros((M, N), f32)
            for i in range(8):
                if use_fma:
                    acc = fma(x[:, None, k0+i], wdq[None, :, i], acc)
                else:
                    acc = (acc + (x[:, None, k0+i]*wdq[None, :, i]).astype(f32)).astype(f32)
            res[:, :, lane] = (res[:, :, lane] + acc).astype(f32)
    r = res
    r = (r[..., :4] + r[..., 4:8]).astype(f32)
    r = (r[..., :2] + r[..., 2:4]).astype(f32)
    r = (r[..., 0] + r[..., 1]).astype(f32)
    return rT(r)

def qmm_tile(x, q, s, b, bits, gs=64, k_range=None, mma='seq'):
    # returns float32 accumulators (before output rounding)
    M, K = x.shape; N = q.shape[0]
    k0, k1 = k_range if k_range else (0, K)
    G = np.repeat(np.arange(K)//gs, 1)
    Wd = rT((s[:, G]*q.astype(f32) + b[:, G]).astype(f32))  # [N,K]
    C = np.zeros((M, N), f32)
    for kk in range(k0, k1, 8):
        P = (x[:, None, kk:kk+8]*Wd[None, :, kk:kk+8]).astype(f32)  # exact products
        if mma == 'seq':
            for i in range(8):
                C = (C + P[..., i]).astype(f32)
        elif mma == 'tree':
            t = P
            while t.shape[-1] > 1:
                t = (t[..., 0::2] + t[..., 1::2]).astype(f32)
            C = (C + t[..., 0]).astype(f32)
        elif mma == 'exact':  # exact sum of 8 products + C, single rounding
            C = (C.astype(np.float64) + P.astype(np.float64).sum(-1)).astype(f32)
    return C

def qmm(x, q, s, b, bits, gs=64, mma='seq'):
    return rT(qmm_tile(x, q, s, b, bits, gs, mma=mma))

def qmm_splitk(x, q, s, b, bits, split_k, gs=64, mma='seq'):
    K = x.shape[1]; P = K // split_k
    parts = [rT(qmm_tile(x, q, s, b, bits, gs, (i*P, (i+1)*P), mma)) for i in range(split_k)]
    # col_reduce_small: lid.y=j holds rows j, j+8, ...; for split_k<=8 each holds one
    ty = min(8, split_k)
    tot = []
    for j in range(ty):
        t = np.zeros_like(parts[0])
        for r in range(j, split_k, ty):
            t = rT(parts[r] + t)
        tot.append(t)
    out = tot[0]
    for j in range(1, ty):
        out = rT(tot[j] + out)
    return out

def red_seq(v):
    t = np.zeros(v.shape[:-1], f32)
    for i in range(v.shape[-1]):
        t = (t + v[..., i]).astype(f32)
    return t
def red_rev_butterfly(v):
    v = v.copy()
    for off in (1, 2, 4, 8, 16):
        idx = np.arange(v.shape[-1]) ^ off
        v = (v + v[..., idx]).astype(f32)
    return v[..., 0]
def red_f64(v):
    return v.astype(np.float64).sum(-1).astype(f32)

def splitk_reduce(parts):
    sk = len(parts)
    if sk < 32:
        ty = min(8, sk)
        tot = []
        for j in range(ty):
            t = np.zeros_like(parts[0])
            for r in range(j, sk, ty):
                t = rT(parts[r] + t)
            tot.append(t)
        out = tot[0]
        for j in range(1, ty):
            out = rT(tot[j] + out)
        return out
    # col_reduce_looped BM=32 (valid when sk<=256 or out.size/32>=1024)
    lanes = []
    for y in range(32):
        t = np.zeros_like(parts[0])
        for r in range(y, sk, 32):
            t = rT(parts[r] + t)
        lanes.append(t)
    v = np.stack(lanes, -1)
    return rT(red_rev_butterfly(v))

def choose_split_k(M, N, K, gs=64):
    n_tiles = -(-N // 32); m_tiles = -(-M // 32)
    sk = max(1, 512 // (n_tiles*m_tiles))
    ka = max(gs, 32)
    sk = min(sk, K // ka)
    while sk > 1 and K % (sk*ka) != 0:
        sk -= 1
    return sk

def qmm_auto(x, q, s, b, bits, gs=64, mma='seq'):
    M, K = x.shape; N = q.shape[0]
    sk = choose_split_k(M, N, K, gs)
    if sk <= 1:
        return rT(qmm_tile(x, q, s, b, bits, gs, mma=mma))
    P = K // sk
    parts = [rT(qmm_tile(x, q, s, b, bits, gs, (i*P, (i+1)*P), mma)) for i in range(sk)]
    return splitk_reduce(parts)
