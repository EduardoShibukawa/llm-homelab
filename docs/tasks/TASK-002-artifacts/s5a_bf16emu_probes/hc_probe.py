import os, sys
sys.argv=[sys.argv[0]]
sys.path.insert(0,"/tmp/mtplx-clean-v2")
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from mtplx.runtime import load
PACK=os.path.expanduser("~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed")
OUT="/private/tmp/claude-501/-Users-shibuka-Projetos-llm-homelab/0c176275-fbc1-4d93-aa08-958655c009e5/scratchpad/hc"
os.makedirs(OUT, exist_ok=True)
rt=load(PACK, mtp=False); m=rt.model
L=m.language_model.model.layers
def f32(a): return np.array(a.astype(mx.float32))
for tag, ref in (("P2","/tmp/s5a-ref-all"),("P3","/tmp/s5a-ref-p3")):
  for li in [0,3]:
    for role in ("attn","mlp"):
      hc=getattr(L[li], f"{role}_hyper_connection")
      x=mx.array(np.load(f"{ref}/layer_{li:02}_prefill_hc_{role}_in.npy")).astype(mx.bfloat16)
      if x.ndim==2: x=x[None]
      d={'x':x}
      normed=hc.hc_norm(x); d['normed']=normed
      dn=hc.input_mix_weight_down(normed); d['down']=dn
      dv=dn/hc.hc_count; d['div']=dv
      si=nn.silu(dv); d['silu']=si
      up=hc.input_mix_weight_up(si); d['up']=up
      sg=mx.sigmoid(up); d['sig']=sg
      mix=sg.reshape(*sg.shape[:-1],4,2048)
      grouped=normed.reshape(*normed.shape[:-1],4,2048)
      prod=mix*grouped; d['prod']=prod.reshape(*prod.shape[:-2],-1)
      mean=mx.mean(prod,axis=-2); d['mean']=mean
      lg=hc.block_inject_weight(normed); d['logits']=lg
      lg4=lg/4; d['lg4']=lg4
      s2=mx.sigmoid(lg4); d['lsig']=s2
      inj=2.0*s2; d['inject']=inj
      res=hc(x); 
      mx.eval(list(d.values())+list(res))
      refm=np.load(f"{ref}/layer_{li:02}_prefill_hc_{role}_mixed.npy")
      print(tag,li,role,"eager==ref",np.array_equal(f32(mean).reshape(refm.shape),refm),"module==ref",np.array_equal(f32(res[0]).reshape(refm.shape),refm), "inj eq", np.array_equal(f32(res[2]),f32(inj)),flush=True)
      for kk,v in d.items(): np.save(f"{OUT}/{tag}_L{li:02}_{role}_{kk}.npy", f32(v).squeeze(0))
print("OK")
