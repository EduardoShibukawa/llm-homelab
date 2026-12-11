import numpy as np, mlx.core as mx, mlx.nn as nn
u=np.arange(65536,dtype=np.uint32)<<16
x32=u.view(np.float32)
fin=np.isfinite(x32)
x32=x32[fin]
x=mx.array(x32).astype(mx.bfloat16)
def f(a): return np.array(a.astype(mx.float32))
comp=f(nn.silu(x))
eag=f(x*mx.sigmoid(x))
sig=f(mx.sigmoid(x))
sigc=f(mx.compile(lambda t: mx.sigmoid(t))(x))
print("compiled silu != eager silu:", np.sum(comp!=eag))
print("compiled sigmoid != eager sigmoid:", np.sum(sig!=sigc))
bad=np.nonzero(comp!=eag)[0]
print(x32[bad][:40])
print("comp",comp[bad][:10],"eag",eag[bad][:10])
def bf(a):
    a=np.ascontiguousarray(a,dtype=np.float32); u=a.view(np.uint32).astype(np.uint64)
    return ((u+0x7FFF+((u>>16)&1))&0xFFFFFFFF0000).astype(np.uint32).view(np.float32)
# emulate eager sigmoid
e=bf(np.exp(np.abs(x32.astype(np.float64))).astype(np.float32))
den=bf(1+e); r=bf(1/den); s=np.where(x32<0,r,bf(1-r))
print("eager sigmoid emu mismatches:", np.sum((s!=sig)&~(np.isnan(s)&np.isnan(sig))))
np.save("/private/tmp/claude-501/-Users-shibuka-Projetos-llm-homelab/0c176275-fbc1-4d93-aa08-958655c009e5/scratchpad/silu_tab.npy", np.stack([x32,comp,eag,sig,sigc]))
# compiled: maybe sigmoid in float without intermediate rounding?
sf=(1/(1+np.exp(-x32.astype(np.float64)))).astype(np.float32)
for name,cand in [("bf(x*bf(sf))",bf(x32*bf(sf))),("bf(x*sf)",bf(x32*sf)),("bf(x*s_eager)",bf(x32*s))]:
    print(name, np.sum(cand!=comp))
