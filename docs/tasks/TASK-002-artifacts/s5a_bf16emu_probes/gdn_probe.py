import os, sys
sys.argv=[sys.argv[0]]
sys.path.insert(0,"/tmp/mtplx-clean-v2")
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from mtplx.runtime import load
from mlx_lm.models.gated_delta import compute_g, gated_delta_kernel
PACK=os.path.expanduser("~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed")
OUT="/private/tmp/claude-501/-Users-shibuka-Projetos-llm-homelab/0c176275-fbc1-4d93-aa08-958655c009e5/scratchpad/gdn"
os.makedirs(OUT, exist_ok=True)
rt=load(PACK, mtp=False); m=rt.model
L=m.language_model.model.layers
def f32(a): return np.array(a.astype(mx.float32))
for tag, ref in (("P2","/tmp/s5a-ref-all"),("P3","/tmp/s5a-ref-p3")):
  for li in [0,12]:
    g=L[li].linear_attn
    x=mx.array(np.load(f"{ref}/layer_{li:02}_prefill_gdn_in.npy")).astype(mx.bfloat16)
    if x.ndim==2: x=x[None]
    B,S,_=x.shape
    d={'x':x}
    qkv=g.in_proj_qkv(x); d['qkv']=qkv
    z=g.in_proj_z(x).reshape(B,S,32,128); d["z"]=z
    b=g.in_proj_b(x); d['b']=b
    a=g.in_proj_a(x); d['a']=a
    conv_state=mx.zeros((B,g.conv_kernel_size-1,g.conv_dim),dtype=x.dtype)
    ci=mx.concatenate([conv_state,qkv],axis=1)
    co=g.conv1d(ci); d['conv']=co
    cs=nn.silu(co); d['conv_silu']=cs
    q,k,v=[t.reshape(B,S,h,dd) for t,h,dd in zip(mx.split(cs,[g.key_dim,2*g.key_dim],-1),[g.num_k_heads,g.num_k_heads,g.num_v_heads],[g.head_k_dim]*3)]
    def l2(t):
        tf=t.astype(mx.float32)
        return (tf*mx.rsqrt((tf*tf).sum(-1,keepdims=True)+1e-6)).astype(t.dtype)
    ql=l2(q); d['q_l2']=ql
    qs=(k.shape[-1]**-0.5)*ql; d['q']=qs
    kl=l2(k); d['k']=kl; d['v']=v
    beta=mx.sigmoid(b); d['beta']=beta
    gg=compute_g(g.A_log,a,g.dt_bias); d['g']=gg
    sp=nn.softplus(a+g.dt_bias); d['softplus']=sp
    d['a_plus_dt']=a+g.dt_bias
    state=mx.zeros((B,32,128,128),dtype=mx.float32)
    y,st=gated_delta_kernel(qs,kl,v,gg,beta,state); d['y']=y; d['state']=st
    nx=mx.fast.rms_norm(y,g.norm.weight,g.norm.eps); d['normed']=nx
    gt=(mx.sigmoid(z.astype(mx.float32))*nx.astype(mx.float32)).astype(y.dtype); d['gated']=gt
    gm=g.norm(y,z); d['gated_module']=gm
    out=g.out_proj(gt.reshape(B,S,-1)); d['out']=out
    full=g(x,None,None)
    mx.eval(list(d.values())+[full])
    refo=np.load(f"{ref}/layer_{li:02}_prefill_gdn_out.npy")
    print(tag,li,"stock==ref",np.array_equal(f32(out).reshape(refo.shape),refo),"module==ref",np.array_equal(f32(full).reshape(refo.shape),refo),"gated mod==stock",np.array_equal(f32(gm),f32(gt)),
       "dtypes", a.dtype, g.dt_bias.dtype, g.A_log.dtype, gg.dtype, sp.dtype, g.conv1d.weight.dtype, g.norm.weight.dtype, flush=True)
    for kk,vv in d.items(): np.save(f"{OUT}/{tag}_L{li:02}_{kk}.npy", f32(vv).squeeze(0))
    np.save(f"{OUT}/{tag}_L{li:02}_A_log.npy", f32(g.A_log)); np.save(f"{OUT}/{tag}_L{li:02}_dt_bias.npy", f32(g.dt_bias))
print("OK")
