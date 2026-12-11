import numpy as np, mlx.core as mx
pos=mx.arange(0,64,2,dtype=mx.float32)
pf=10000000.0**(pos/64)
inv=1.0/pf
P=mx.arange(0,2048,dtype=mx.int32)
ang=P.astype(mx.float32)[:,None]*inv[None,:]
c=np.array(mx.cos(ang)); s=np.array(mx.sin(ang))
invn=np.array(inv); np.save('rope_inv.npy',invn); np.save('rope_cos.npy',c); np.save('rope_sin.npy',s)
# compare with float64-based CR
pf64=(10000000.0**(np.arange(0,64,2)/64.0))
inv_cr=(1.0/ (pf64.astype(np.float32).astype(np.float64))).astype(np.float32)
print("pf==CR(f32 pow)", np.mean(np.array(pf)==pf64.astype(np.float32)), "inv==", np.mean(invn==inv_cr))
angn=np.array(ang)
c_cr=np.cos(angn.astype(np.float64)).astype(np.float32); s_cr=np.sin(angn.astype(np.float64)).astype(np.float32)
print("cos==CR", np.mean(c==c_cr), "sin==CR", np.mean(s==s_cr))
# rust-style powf in f32: base.powf(exponent) where exponent=(2i)/64 f32
exp=(np.arange(0,64,2)/np.float32(64)).astype(np.float32)
print(np.array(pf)[:5], pf64[:5])
