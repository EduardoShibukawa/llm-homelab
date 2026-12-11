"""Floor experiment: run the MLX reference forward on P3 with Metal f32
transcendentals swapped for correctly rounded ones (numpy float64 -> f32),
and measure the drift of the logits vs the official P3 dump."""
import os, sys
sys.argv=[sys.argv[0]]
sys.path.insert(0,"/Users/shibuka/Projetos/llm-homelab/docs/tasks/TASK-002-artifacts")
sys.path.insert(0,"/tmp/mtplx-clean-v2")
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import capture_blocks_v2 as cap
from mtplx.runtime import load
import mlx_lm.models.gated_delta as gd
import mtplx.models.qwen4_exp as q4
PACK=os.path.expanduser("~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed")
ids=np.load(os.path.expanduser("~/.cache/llm-homelab/dumps/v2/P3/ids.npy")).tolist()
ref=np.load(os.path.expanduser("~/.cache/llm-homelab/dumps/v2/P3/global_prefill_logits.npy")).astype(np.float64)
rt=load(PACK, mtp=False); model=rt.model
orig_g=gd.compute_g
def cr_exp(a):  # a: mx f32 array
    return mx.array(np.exp(np.array(a).astype(np.float64)).astype(np.float32))
def compute_g_cr(A_log, a, dt_bias):
    e=cr_exp(A_log.astype(mx.float32))
    sp=nn.softplus(a+dt_bias)
    t=-e*sp
    mx.eval(t)
    return cr_exp(t)
orig_cs=q4._rope_cos_sin; orig_csh=q4._rope_cos_sin_half
def cs_cr(positions, inv_freq, attention_scaling=1.0):
    ang=positions.astype(mx.float32)[:,None]*inv_freq[None,:]
    emb=np.array(mx.concatenate([ang,ang],axis=-1)).astype(np.float64)
    return mx.array(np.cos(emb).astype(np.float32)), mx.array(np.sin(emb).astype(np.float32))
def csh_cr(positions, inv_freq, attention_scaling=1.0):
    ang=np.array(positions.astype(mx.float32)[:,None]*inv_freq[None,:]).astype(np.float64)
    return mx.array(np.cos(ang).astype(np.float32)), mx.array(np.sin(ang).astype(np.float32))
def metrics(lg):
    lg=lg.astype(np.float64)
    def lsm(z):
        z=z-z.max(-1,keepdims=True); return z-np.log(np.exp(z).sum(-1,keepdims=True))
    lr=lsm(ref); lc=lsm(lg)
    kl=(np.exp(lr)*(lr-lc)).sum(-1)
    top_r=ref.argmax(-1); top_c=lg.argmax(-1)
    srt=np.sort(ref,-1); margin=srt[:,-1]-srt[:,-2]
    best=srt[:,-1].astype(np.float32)
    # bf16 ulp of best: 2^(exp-7)
    e=np.floor(np.log2(np.abs(best))); ulp=2.0**(e-7)
    elig=margin>=2*ulp
    return kl.mean(), kl[elig].mean(), np.mean(top_r[elig]==top_c[elig]), int(elig.sum())
def run(tag):
    cache=model.make_cache()
    lg=cap.manual_forward(model, ids, cache, pass_name="prefill", full_layers=set(), all_layer_io=False, selected_outputs=set())
    mx.eval(lg)
    lg=np.array(lg.astype(mx.float32))[0]
    print(tag, "KL mean(all)=%.6f KL mean(elig)=%.6f top1(elig)=%.4f n=%d" % metrics(lg), flush=True)
cap.capture_ctx.enabled=False if hasattr(cap.capture_ctx,'enabled') else None
run("A stock")
gd.compute_g=compute_g_cr; run("B compute_g CR exp")
gd.compute_g=orig_g; q4._rope_cos_sin=cs_cr; q4._rope_cos_sin_half=csh_cr; run("C rope CR cos/sin")
gd.compute_g=compute_g_cr; run("D both")
