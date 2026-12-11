import numpy as np
m=np.arange(0,1<<23,dtype=np.uint32)
t=((127<<23)|m).view(np.float32)
y=np.load("ex2_1_2.npy")
cr=np.exp2(t.astype(np.float64))
lo=np.float32(cr)
low=np.where(lo.astype(np.float64)>cr, np.nextafter(lo,np.float32(0)), lo)
ulp=np.spacing(low).astype(np.float64)
r=(cr-low.astype(np.float64))/ulp
up=(y!=low)
need=0.5-r  # delta >= need if up, delta < need if not up
for shift in [16,14,12,10]:
    seg=m>>shift
    nseg=1<<(23-shift)
    lb=np.full(nseg,-9.0); ub=np.full(nseg,9.0)
    np.maximum.at(lb, seg[up], need[up])
    np.minimum.at(ub, seg[~up], need[~up])
    gap=ub-lb
    print(f"segments of 2^{shift}: inconsistent(lb>ub) {np.sum(lb>ub)} / {nseg}; median width {np.median(gap):.4f}; min width {gap.min():.4f}")
seg=m>>16
lb=np.full(128,-9.0); ub=np.full(128,9.0)
np.maximum.at(lb, seg[up], need[up]); np.minimum.at(ub, seg[~up], need[~up])
print(np.round(lb[:32],3)); print(np.round(ub[:32],3))
