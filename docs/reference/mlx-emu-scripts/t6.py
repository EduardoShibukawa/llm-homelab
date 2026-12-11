import mlx.core as mx, numpy as np
rng = np.random.default_rng(4)
def bf(a):
    a = np.ascontiguousarray(a, np.float32); u = a.view(np.uint32).astype(np.uint64)
    return (((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000).astype(np.uint32)).view(np.float32)
# SDPA: fused vs explicit fallback composition
for L, kL in [(23, 23), (156, 156), (5, 40), (1, 40), (3, 40)]:
    q = mx.array(rng.standard_normal((1,16,L,256)).astype(np.float32)).astype(mx.bfloat16)
    k = mx.array(rng.standard_normal((1,2,kL,256)).astype(np.float32)).astype(mx.bfloat16)
    v = mx.array(rng.standard_normal((1,2,kL,256)).astype(np.float32)).astype(mx.bfloat16)
    sc = 256**-0.5
    o = mx.fast.scaled_dot_product_attention(q, k, v, scale=sc, mask="causal" if L>1 else None)
    qq = (mx.array(sc, mx.bfloat16) * q).reshape(1,2,8,L,256)
    s = qq @ mx.expand_dims(k,2).swapaxes(-1,-2)
    if L > 1:
        off = kL - L
        m = mx.arange(off, off+L)[:,None] >= mx.arange(kL)[None]
        s = mx.where(m, s, mx.array(mx.finfo(mx.bfloat16).min, mx.bfloat16))
    p = mx.softmax(s, axis=-1, precise=True)
    o2 = (p @ mx.expand_dims(v,2)).reshape(1,16,L,256)
    print(f"SDPA L={L} kL={kL}: fused==composition {np.mean(np.array((o==o2)))}")
# softmax precise: dtype and match vs exact-exp emulation
x = mx.array(rng.standard_normal((64, 512)).astype(np.float32)*3).astype(mx.bfloat16)
y = mx.softmax(x, axis=-1, precise=True)
xf = np.array(x.astype(mx.float32)); m = xf.max(-1, keepdims=True); e = np.exp(xf - m).astype(np.float32)
ref = bf(e * (np.float32(1)/e.sum(-1, keepdims=True, dtype=np.float32)))
print("softmax dtype", y.dtype, "match vs exp-exato emu:", np.mean(np.array(y.astype(mx.float32)) == ref))
# argpartition ties
g = mx.array(np.array([[0.1,0.5,0.3,0.5,0.5,0.2,0.0,0.4]], np.float32)).astype(mx.bfloat16)
print("argpartition kth=-2 ->", np.array(mx.argpartition(g, kth=-2, axis=-1)), " argsort ->", np.array(mx.argsort(g, axis=-1)))
