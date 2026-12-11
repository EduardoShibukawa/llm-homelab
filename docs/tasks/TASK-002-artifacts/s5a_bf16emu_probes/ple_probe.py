import os, sys, math
sys.argv=[sys.argv[0]]
sys.path.insert(0,"/tmp/mtplx-clean-v2")
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from mtplx.runtime import load
PACK=os.path.expanduser("~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed")
OUT="/private/tmp/claude-501/-Users-shibuka-Projetos-llm-homelab/0c176275-fbc1-4d93-aa08-958655c009e5/scratchpad/ple"
os.makedirs(OUT, exist_ok=True)
rt=load(PACK, mtp=False); m=rt.model
L=m.language_model.model.layers
def f32(a): return np.array(a.astype(mx.float32))
p=L[1].ple
for tag, ref in (("P2","/tmp/s5a-ref-all"),("P3","/tmp/s5a-ref-p3")):
    hidden=mx.array(np.load(f"{ref}/layer_01_prefill_ple_in.npy")).astype(mx.bfloat16)
    emb=mx.array(np.load(f"{ref}/layer_01_prefill_ple_emb.npy")).astype(mx.bfloat16)
    if hidden.ndim==2: hidden=hidden[None]; 
    if emb.ndim==2: emb=emb[None]
    d={'hidden':hidden,'emb':emb}
    kp=p.key_proj(emb); d['key_proj']=kp
    key=p.norm_key(kp); d['key']=key
    key=key.reshape(*key.shape[:-1],4,2048)
    value=p.value_proj(emb); d['value']=value
    query=p.norm_query(hidden); d['query']=query
    query=query.reshape(*query.shape[:-1],4,2048)
    kq=key*query; d['kq']=kq.reshape(*kq.shape[:-2],-1)
    s=kq.sum(axis=-1,keepdims=True); d['kq_sum']=s
    gate=s/math.sqrt(2048); d['gate_div']=gate
    gate=mx.sqrt(mx.maximum(mx.abs(gate),1e-6))*mx.sign(gate); d['gate']=gate
    sg=mx.sigmoid(gate); d['gate_sig']=sg
    gated=(value[...,None,:]*sg).reshape(*hidden.shape); d['gated']=gated
    nc=p.norm_conv(gated); d['norm_conv']=nc
    B,S,C=nc.shape
    window=mx.concatenate([mx.zeros((B,9,C),dtype=nc.dtype),nc],axis=1)
    conv=mx.conv1d(window,p.conv_weight,stride=1,padding=0,dilation=3,groups=C); d['conv']=conv[:,-S:,:]
    cs=nn.silu(conv[:,-S:,:]); d['conv_silu']=cs
    out=gated+cs; d['out']=out
    mx.eval(list(d.values()))
    refo=np.load(f"{ref}/layer_01_prefill_ple_out.npy")
    print(tag,"out==ref",np.array_equal(f32(out).reshape(refo.shape),refo), "conv_w dtype", p.conv_weight.dtype, flush=True)
    for kk,vv in d.items(): np.save(f"{OUT}/{tag}_{kk}.npy", f32(vv).squeeze(0))
print("OK")
