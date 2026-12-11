import numpy as np
m=np.arange(0,1<<23,dtype=np.uint32)
t=((127<<23)|m).view(np.float32)
y=np.load("ex2_1_2.npy")
cr=np.exp2(t.astype(np.float64))
lo=np.float32(cr)  # nearest
# lower representable
low=np.where(lo.astype(np.float64)>cr, np.nextafter(lo,np.float32(0)), lo)
ulp=np.spacing(low).astype(np.float64)
r=(cr-low.astype(np.float64))/ulp  # in [0,1)
up=(y!=low)
for a in np.linspace(0,1,21)[:-1]:
    sel=(r>=a)&(r<a+0.05)
    print(f"r in [{a:.2f},{a+0.05:.2f}): P(up)={np.mean(up[sel]):.4f}")
