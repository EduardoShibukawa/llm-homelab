import numpy as np, mlx.core as mx
def K(expr, name):
    return mx.fast.metal_kernel(name=name, input_names=["inp"], output_names=["out"],
        source=f"uint i = thread_position_in_grid.x; float x = inp[i]; out[i] = {expr};")
def run(expr, x, name):
    k=K(expr,name)
    return np.array(k(inputs=[mx.array(x)], grid=(x.size,1,1), threadgroup=(256,1,1), output_shapes=[x.shape], output_dtypes=[mx.float32])[0])
rng=np.random.default_rng(3)
x=rng.uniform(-20,5,1_000_000).astype(np.float32)
ref=np.array(mx.exp(mx.array(x)))
for e,n in [("metal::exp(x)","e1"),("metal::precise::exp(x)","e2"),("metal::fast::exp(x)","e3"),("metal::exp2(x*1.4426950408889634f)","e4"),("metal::precise::exp2(x*1.4426950408889634f)","e5")]:
    y=run(e,x,n); print(f"{e:45s} == mx.exp: {np.mean(y==ref):.5f}")
t=rng.uniform(-30,30,1_000_000).astype(np.float32)
cr=np.exp2(t.astype(np.float64)).astype(np.float32)
for e,n in [("metal::exp2(x)","f1"),("metal::precise::exp2(x)","f2"),("metal::fast::exp2(x)","f3")]:
    y=run(e,t,n); print(f"{e:45s} == CR exp2: {np.mean(y==cr):.5f}")
