import numpy as np, mlx.core as mx
def K(expr, name):
    return mx.fast.metal_kernel(name=name, input_names=["inp"], output_names=["out"],
        source=f"uint i = thread_position_in_grid.x; float x = inp[i]; out[i] = {expr};")
def run(expr, x, name):
    k=K(expr,name)
    return np.array(k(inputs=[mx.array(x)], grid=(x.size,1,1), threadgroup=(256,1,1), output_shapes=[x.shape], output_dtypes=[mx.float32])[0])
# all f32 in [1,2): mantissa grid 2^23 values -> exp2 over t in [1,2)
m=np.arange(0,1<<23,dtype=np.uint32)
t=((127<<23)|m).view(np.float32)  # [1,2)
y=run("metal::exp2(x)",t,"a")
cr=np.exp2(t.astype(np.float64))
crf=cr.astype(np.float32)
d=(y.view(np.int32).astype(np.int64)-crf.view(np.int32).astype(np.int64))
print("t in [1,2): match", np.mean(d==0), np.unique(d,return_counts=True))
# scaling: exp2(t+1) vs 2*exp2(t) for t in [1,2)
y2=run("metal::exp2(x)",(t+np.float32(1)).astype(np.float32),"b")
print("scaling exact:", np.mean(y2==2*y))
# check t-1 in [0,1) -> exp2(t-1)*2 == exp2(t)?
y0=run("metal::exp2(x)",(t-np.float32(1)).astype(np.float32),"c")
print("scaling down:", np.mean(y0*2==y))
# error relative to exact in ulps (fraction)
ulp=np.spacing(crf).astype(np.float64)
err=(y.astype(np.float64)-cr)/ulp
print("max |err| ulps", np.abs(err).max(), "mean err", err.mean())
np.save("ex2_1_2.npy", y)
# Look at error as function of position: bucket by top mantissa bits
b=m>>16
for i in range(0,128,16):
    sel=b==i
    print(i, np.mean(err[sel]), np.abs(err[sel]).max(), np.mean(d[sel]!=0))
