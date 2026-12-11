import numpy as np, mlx.core as mx
def run(body, x, name):
    k=mx.fast.metal_kernel(name=name, input_names=["inp"], output_names=["out"],
        source="uint i = thread_position_in_grid.x; float x = inp[i];\n"+body)
    return np.array(k(inputs=[mx.array(x)], grid=(x.size,1,1), threadgroup=(256,1,1), output_shapes=[x.shape], output_dtypes=[mx.float32])[0])
rng=np.random.default_rng(5)
x=rng.uniform(-20,3,1_000_000).astype(np.float32)
ref=np.array(mx.exp(mx.array(x)))
H={
"H1": "float th=x*1.44269504f; float tl=metal::fma(x,1.44269504f,-th); out[i]=metal::exp2(th)*metal::exp2(tl);",
"H2": "float th=x*1.44269504f; float tl=metal::fma(x,1.44269504f,-th); out[i]=metal::exp2(th)*metal::fma(tl,0.693147182f,1.0f);",
"H3": "float th=x*1.44269504f; float tl=metal::fma(x,1.44269504f,-th)+x*1.925963e-8f; out[i]=metal::exp2(th)*metal::fma(tl,0.693147182f,1.0f);",
"H4": "float th=x*1.44269504f; float tl=metal::fma(x,1.44269504f,-th)+x*1.925963e-8f; out[i]=metal::exp2(th)*metal::exp2(tl);",
"H5": "float n=metal::rint(x*1.44269504f); float r=metal::fma(-n,0.693145752f,x); r=metal::fma(-n,1.42860677e-6f,r); out[i]=metal::ldexp(metal::exp2(r*1.44269504f),int(n));",
"H6": "out[i]=metal::precise::exp(x);",
}
for k,b in H.items():
    y=run(b,x,"h"+k); print(k, np.mean(y==ref))
