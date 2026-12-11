import os, sys, math
sys.argv=[sys.argv[0]]
sys.path.insert(0,"/tmp/mtplx-clean-v2")
import numpy as np
import mlx.core as mx
from mtplx.runtime import load
PACK=os.path.expanduser("~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed")
OUT="/private/tmp/claude-501/-Users-shibuka-Projetos-llm-homelab/0c176275-fbc1-4d93-aa08-958655c009e5/scratchpad/qsa"
os.makedirs(OUT, exist_ok=True)
rt=load(PACK, mtp=False); m=rt.model
L=m.language_model.model.layers
def f32(a): return np.array(a.astype(mx.float32))
for tag, ref in (("P2","/tmp/s5a-ref-all"),("P3","/tmp/s5a-ref-p3")):
  for li in [3]:
    at=L[li].self_attn
    x=mx.array(np.load(f"{ref}/layer_{li:02}_prefill_qsa_in.npy")).astype(mx.bfloat16)
    if x.ndim==2: x=x[None]
    B,S,_=x.shape
    d={'x':x}
    qp=at.q_proj(x); d['q_proj']=qp
    k=at.k_proj(x); d['k_proj']=k; v=at.v_proj(x); d['v_proj']=v
    q,gate=mx.split(qp.reshape(B,S,16,-1),2,axis=-1); gate=gate.reshape(B,S,-1)
    q=at.q_norm(q); d['q_norm']=q
    k=at.k_norm(k.reshape(B,S,2,-1)); d['k_norm']=k
    qr=mx.array(np.load(f"{ref}/layer_{li:02}_prefill_qsa_q_post_rope.npy")).astype(mx.bfloat16)
    kr=mx.array(np.load(f"{ref}/layer_{li:02}_prefill_qsa_k_post_rope.npy")).astype(mx.bfloat16)
    vr=mx.array(np.load(f"{ref}/layer_{li:02}_prefill_qsa_v_post_rope.npy")).astype(mx.bfloat16)
    print(qr.shape,kr.shape,vr.shape)
    scale=at.scale; d["qr"]=qr; d["kr"]=kr; d["vr"]=vr; print("scale",scale)
    qs=mx.multiply(mx.array(scale,dtype=mx.bfloat16),qr); d['q_scaled']=qs
    qg=qs.reshape(B,2,8,S,256); kk=mx.expand_dims(kr,2); vv=mx.expand_dims(vr,2)
    sc=qg@mx.swapaxes(kk,-1,-2); d['scores']=sc
    qi=mx.arange(0,S)[:,None]; ki=mx.arange(0,S)[None]
    msk=qi>=ki
    scm=mx.where(msk,sc,mx.array(float(np.finfo(np.float32).min) if False else -3.3895313892515355e38,dtype=sc.dtype)); d['masked']=scm
    p=mx.softmax(scm,axis=-1,precise=True); d['probs']=p
    o=p@vv; d['pv']=o
    o2=o.reshape(B,16,S,256)
    fused=mx.fast.scaled_dot_product_attention(qr,kr,vr,scale=scale,mask=mx.array(msk)[None,None]); d['sdpa']=fused
    out=fused.transpose(0,2,1,3).reshape(B,S,-1); d['attn_out']=out
    g=out*mx.sigmoid(gate); d['gated']=g; d['gate']=gate
    o=at.o_proj(g); d['o_proj']=o
    mx.eval(list(d.values()))
    refo=np.load(f"{ref}/layer_{li:02}_prefill_qsa_out.npy")
    print(tag,"o==ref",np.array_equal(f32(o).reshape(refo.shape),refo),"pv==sdpa",np.array_equal(f32(d['pv']).reshape(f32(fused).shape),f32(fused)),flush=True)
    for kk2,vv2 in d.items(): np.save(f"{OUT}/{tag}_L{li:02}_{kk2}.npy", f32(vv2).squeeze(0))
print("OK")
