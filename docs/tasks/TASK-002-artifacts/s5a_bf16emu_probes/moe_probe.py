import os, sys, time
sys.argv=[sys.argv[0]]
sys.path.insert(0,"/tmp/mtplx-clean-v2")
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from mtplx.runtime import load
from mlx_lm.models.switch_layers import _gather_sort, _scatter_unsort
from mlx_lm.models.activations import swiglu
PACK=os.path.expanduser("~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed")
OUT="/private/tmp/claude-501/-Users-shibuka-Projetos-llm-homelab/0c176275-fbc1-4d93-aa08-958655c009e5/scratchpad/moe"
os.makedirs(OUT, exist_ok=True)
rt=load(PACK, mtp=False); m=rt.model
L=m.language_model.model.layers
def f32(a): return np.array(a.astype(mx.float32))
for tag, ref in (("P2","/tmp/s5a-ref-all"),("P3","/tmp/s5a-ref-p3")):
  for li in [0,3,12,23]:
    b=L[li].mlp
    x=mx.array(np.load(f"{ref}/layer_{li:02}_prefill_moe_in.npy")).astype(mx.bfloat16)
    if x.ndim==2: x=x[None]
    d={}
    d['x']=x
    logits=b.gate(x); d['router_logits']=logits
    g=mx.softmax(logits,axis=-1,precise=True); d['probs']=g
    k=b.top_k
    inds=mx.argpartition(g,kth=-k,axis=-1)[..., -k:]; d['inds']=inds
    sc=mx.take_along_axis(g,inds,axis=-1); d['scores_raw']=sc
    ssum=sc.sum(axis=-1,keepdims=True); d['scores_sum']=ssum
    sc=sc/ssum; d['scores']=sc
    sw=b.switch_mlp
    xe=mx.expand_dims(x,(-2,-3))
    do_sort=inds.size>=64
    idx=inds; inv=None
    if do_sort: xe,idx,inv=_gather_sort(xe,inds)
    up=sw.up_proj(xe,idx,sorted_indices=do_sort)
    gt=sw.gate_proj(xe,idx,sorted_indices=do_sort)
    act=sw.activation(up,gt)
    dn=sw.down_proj(act,idx,sorted_indices=do_sort)
    def us(t):
      if do_sort: t=_scatter_unsort(t,inv,inds.shape)
      return t.squeeze(-2)
    d['e_up']=us(up); d['e_gate']=us(gt); d['e_act']=us(act); d['e_down']=us(dn)
    y=d['e_down']
    prod=y*sc[...,None]; d['wprod']=prod
    yc=prod.sum(axis=-2); d['ycomb']=yc
    se=b.shared_expert
    sg=se.gate_proj(x); su=se.up_proj(x); d['s_gate']=sg; d['s_up']=su
    sa=swiglu(sg,su); d['s_act']=sa
    sd=se.down_proj(sa); d['s_down']=sd
    sl=b.shared_expert_gate(x); d['sg_logit']=sl
    sig=mx.sigmoid(sl); d['sg_sig']=sig
    sy=sig*sd; d['shared_y']=sy
    out=yc+sy; d['out']=out
    full=b(x); d['block_out']=full
    refout=np.load(f"{ref}/layer_{li:02}_prefill_moe_out.npy")
    mx.eval(list(d.values()))
    for kk,v in d.items():
      if v.dtype in (mx.uint32,mx.int32): np.save(f"{OUT}/{tag}_L{li:02}_{kk}.npy", np.array(v).astype(np.int64).squeeze(0))
      else: np.save(f"{OUT}/{tag}_L{li:02}_{kk}.npy", f32(v).squeeze(0))
    print(tag, li, d['e_up'].shape, d['wprod'].dtype, "out==ref", np.array_equal(f32(out).reshape(refout.shape), refout), "block==ref", np.array_equal(f32(full).reshape(refout.shape),refout), flush=True)
print("OK")
