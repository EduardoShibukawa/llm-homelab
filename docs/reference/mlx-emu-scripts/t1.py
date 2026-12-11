import mlx.core as mx, numpy as np
# Test whether bf16 x[i]+x[i+1]+... in load_vector rounds in bf16
for bits in (4,8):
  K, N = 512, 8
  W = mx.zeros((N, K), dtype=mx.float32)
  w, s, b = mx.quantize(W, group_size=64, bits=bits)
  s = mx.ones_like(s).astype(mx.bfloat16); b = mx.ones_like(b).astype(mx.bfloat16)
  for M in (1,2,13,64):
    x = np.zeros((M, K), np.float32); x[:,0]=256; x[:,1]=1; x[:,2]=1; x[:,3]=1
    y = mx.quantized_matmul(mx.array(x).astype(mx.bfloat16), w, s, b, transpose=True, group_size=64, bits=bits)
    print(bits, M, y[0,0].item())
