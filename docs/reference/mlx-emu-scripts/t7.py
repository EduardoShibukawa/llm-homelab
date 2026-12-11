import mlx.core as mx, numpy as np
rng = np.random.default_rng(5)
def bf(a):
    a = np.ascontiguousarray(a, np.float32); u = a.view(np.uint32).astype(np.uint64)
    return (((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000).astype(np.uint32)).view(np.float32)
def seqmm(A, B):  # A [..,M,K], B [..,K,N] f32 (bf16 values) -> sequential fp32 accumulation
    C = np.zeros(np.broadcast_shapes(A.shape[:-1]+(1,), B.shape[:-2]+(1,B.shape[-1])), np.float32)
    for k in range(A.shape[-1]):
        C = (C + (A[..., k:k+1]*B[..., k:k+1, :]).astype(np.float32)).astype(np.float32)
    return bf(C)
for (M,K,N) in [(23,256,23),(23,23,256),(156,256,156),(156,156,256),(5,40,256)]:
    A = mx.array(rng.standard_normal((1,2,8,M,K)).astype(np.float32)).astype(mx.bfloat16)
    B = mx.array(rng.standard_normal((1,2,1,K,N)).astype(np.float32)).astype(mx.bfloat16)
    y = np.array((A@B).astype(mx.float32))
    e = seqmm(np.array(A.astype(mx.float32)), np.array(B.astype(mx.float32)))
    print(f"bf16 matmul M={M} K={K} N={N}: seq-fp32 emu exact={np.mean(e==y):.5f}")
def seqmm_rf(A, B, BK=16):
    K = A.shape[-1]; kl = (K // BK) * BK
    order = list(range(kl, K)) + list(range(0, kl))
    C = np.zeros(np.broadcast_shapes(A.shape[:-1]+(1,), B.shape[:-2]+(1,B.shape[-1])), np.float32)
    for k in order:
        C = (C + (A[..., k:k+1]*B[..., k:k+1, :]).astype(np.float32)).astype(np.float32)
    return bf(C)
for (M,K,N) in [(23,23,256),(156,156,256),(23,1000,256)]:
    A = mx.array(rng.standard_normal((1,2,8,M,K)).astype(np.float32)).astype(mx.bfloat16)
    B = mx.array(rng.standard_normal((1,2,1,K,N)).astype(np.float32)).astype(mx.bfloat16)
    y = np.array((A@B).astype(mx.float32))
    e = seqmm_rf(np.array(A.astype(mx.float32)), np.array(B.astype(mx.float32)))
    print(f"bf16 matmul M={M} K={K} N={N}: remainder-first emu exact={np.mean(e==y):.5f}")
