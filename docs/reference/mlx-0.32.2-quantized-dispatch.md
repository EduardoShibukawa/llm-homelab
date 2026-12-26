# MLX 0.32.2 on Metal (M3 Max): dispatch and arithmetic of quantized_matmul / gather_qmm / SDPA / softmax / argpartition

Date: 2026-12-11. Source: `git clone --branch v0.32.2 https://github.com/ml-explore/mlx` (commit `1f8e74e3f12f31365464a6867c6579f0e9b29d85`, exact tag).
The headers installed in `~/Projetos/mtplx/.venv/.../mlx/include/mlx/backend/metal/kernels/` (`quantized.h`, `quantized_utils.h`, `sdpa_vector.h`, `softmax.h`, `sort.h`, `steel/gemm/gemm.h`, `steel/attn/kernels/steel_attention.h`) are **byte-identical** to the tag's (I checked with `cmp`). The venv's `mx.__version__` is `0.32.2`.

Abbreviated links: `Q.cpp` = [mlx/backend/metal/quantized.cpp](https://github.com/ml-explore/mlx/blob/v0.32.2/mlx/backend/metal/quantized.cpp), `Q.h` = [mlx/backend/metal/kernels/quantized.h](https://github.com/ml-explore/mlx/blob/v0.32.2/mlx/backend/metal/kernels/quantized.h). In the other files, paths are relative to the repository root.

Legend: **[code]** = read in the source. **[empirical]** = measured on the M3 Max with bit-for-bit numpy emulators (the scripts are in `/private/tmp/<session>/scratchpad/exp/`, which is temporary). **[inferred]** = conclusion without direct proof.

One caveat applies to everything that follows. I ran the bit-exact validations in two modes. In f32 mode (x f32) the output is f32, so summation order and FMA become visible. In bf16 mode the output is bf16 and the rounding hides almost all differences. All the recipes below gave **100% equality in both modes**, except where I state another number.

---

## 0. Device facts that change the dispatch

- The M3 Max presents itself as `applegpu_g15s`, with `arch_gen = 15` and size `'s'` [empirical: `mx.device_info()`]. The parsing is in `mlx/backend/metal/device.cpp:592-601`.
- **NAX is not available** because it requires gen ≥ 17 (`device.cpp:947-966`). The `qmm_nax`, `gather_qmm_nax` and `gather_qmm_rhs_nax` branches are never used on the M3.
- `use_qmv_wide("affine")` is `true` because `arch_gen >= 15` (`Q.cpp:538-541`). That is why the M3 Max uses **qmv_wide** for 2 ≤ M < limit. On M1/M2 (gen 13/14) the path would be different.

---

## 1. `mx.quantized_matmul(x, w, scales, biases, transpose=True)`: dispatch rule

The op (`mlx/ops.cpp` ~4794-4835) does `astype(x, dtype)` and `astype(scales/biases, dtype)` with `dtype = promote(x, scales)`. For x in bf16 everything stays in bf16.

`QuantizedMatmul::eval_gpu` is in `Q.cpp:1782-1875` [code]:

```
K = x.shape[-1]
M = (w.ndim==2 && x row_contiguous) ? x.size/K : x.shape[-2]   # x [1,L,D] -> M = L
N = out.shape[-1];  B = out.size/(M*N)
VL = get_qmv_batch_limit(K, N)          # Q.cpp:85-142 (D=K, O=N)
   # gen>=15 and arch!='d' (M3 Max):  K<=2048 && N<=2048 -> 13
   #                                  K<=4096 && N<=4096 -> 15
   #                                  otherwise          -> 13
if M >= VL:
    if B == 1: qmm_splitk(...)           # Q.cpp:1120-1217; may fall back to qmm if split_k<=1
    else:      qmm (affine_qmm_t, batched)
else:  dispatch_qmv (Q.cpp:1739-1780):
    if K in {64,128} (bits a power of 2): qmv_quad
    elif M >= 2:                         qmv_wide   (affine, gen>=15)
    else (M==1):
        fast = (N % 8 == 0) && (K % (pack_factor32(bits)*2*32) == 0)   # Q.cpp:147-149, 484
             # 4 bits: K % 512 == 0 ; 8 bits: K % 256 == 0
        fast ? qmv_fast : qmv
```

**Split-k choice** (`Q.cpp:1134-1155`) [code]:

```
n_tiles = ceil(N/32); m_tiles = ceil(M/32)
sk = max(1, 512 / (n_tiles*m_tiles))          # integer division
k_align = max(group_size, 32)                 # =64
sk = min(sk, K / k_align)
while sk > 1 && K % (sk*k_align) != 0: sk--
if sk <= 1: -> qmm (affine_qmm_t, aligned = N%32==0)
```

Each K/sk partition is an `affine_qmm_t_splitk` (`Q.h:1967-2024`) that writes to an **intermediate buffer of dtype `x.dtype()` = bf16** (`Q.cpp:1168`). Then there is a strided `sum` reduction over axis 0 (`Q.cpp:1210-1216`).

Confirmed thresholds [empirical, f32 mode]:
- K=4096, N=4096: M=14 matches qmv_wide and M=15 matches split-k.
- K=2048, N=8192: M=12 matches qmv_wide and M=13 matches split-k.

Examples with group_size 64:

| M | N | K | path |
|---|---|---|---|
| 1 | 2048 | 2048 | qmv_fast |
| 2–12 | ≤2048 | ≤2048 | qmv_wide |
| 23 | 2048 | 2048 | split-k, sk=8 |
| 23 | 4096 | 2048 | split-k, sk=4 |
| 23 | 512 | 2048 | split-k, sk=32 ("looped" reduction) |
| 156 | 2048 | 2048 | 320 tiles, so sk=1 and falls back to qmm_t |
| 156 | 512 | 2048 | 80 tiles, sk=6→5→4, ends at sk=4 |
| any M ≥ VL | 151936 (lm_head) | – | sk=1 and falls back to qmm_t |

---

## 2. `mx.gather_qmm(..., rhs_indices, transpose=True, sorted_indices=...)` (SwitchGLU)

`mlx_lm/models/switch_layers.py` in the venv (`~/Projetos/mtplx/.venv/lib/python3.13/site-packages/mlx_lm/models/switch_layers.py`, `mlx_lm.__version__` = 0.31.3):
- `x = mx.expand_dims(x, (-2, -3))` turns x into `[B, L, 1, 1, D]`.
- `do_sort = indices.size >= 64` (line 181).
- `_gather_sort` (lines 12-17) does an `argsort` of the flattened experts and `x.flatten(0,-3)[order // k]`, which gives x in `[B·L·k, 1, D]` and idx in `[B·L·k]`.
- The three projectors (up, gate, down) receive `sorted_indices=do_sort` (lines 188-193).

The op is in `mlx/ops.cpp:5560-5636`. It passes `right_sorted = sorted_indices && !lhs_indices_` (line 5633). SwitchGLU only passes `rhs_indices`, so `right_sorted == sorted_indices`.

`GatherQMM::eval_gpu` is in `Q.cpp:1877-1985` [code]:

```
M = x.shape[-2]          # == 1 ALWAYS in SwitchGLU (with or without sort)
B = out.size/(M*N)       # = no. of (token, expert) pairs = indices.size
E = no. of experts in w
if M == 1 && B >= 16 && right_sorted && B/E >= 4:   # integer division, Q.cpp:1905
    gather_qmm_rhs(..., M_total = x.size/K)
elif M >= VL:  gather_qmm (affine_gather_qmm_t)     # never happens in SwitchGLU (M=1)
else:          gather_qmv  (fast if N%8==0 && K%512 [4b] / K%256 [8b])   # Q.cpp:1310-1380
```

The criterion therefore depends on three things:
- the **total number of pairs** R = B·L·k, which decides the sort in switch_layers (R ≥ 64);
- **R/E ≥ 4** (integer division) **with** `sorted_indices` (R ≥ 16 is already implied);
- nothing else. The number of rows per expert does not enter directly, only the mean R/E. In particular, **gather_qmv does not use qmv_wide**: each (token, expert) pair goes through a qmv with M=1.

| Regime | Path | Validation (E=64, N=512, K=2048, k=8, bits 4 and 8) |
|---|---|---|
| R < 64 (no sort) | gather_qmv(_fast) | T=2: 100% bit-exact |
| R ≥ 64, R/E < 4 | gather_qmv(_fast), in sorted order | T=23 (R=184, R/E=2): 100% |
| R ≥ 64, R/E ≥ 4 | gather_qmm_rhs (BM=16, BN=32, BK=32, WM=1, WN=2; `Q.cpp:1652-1653`) | T=156 (R=1248): 100% |

With the real E values, the regime changes:
- E=256 and k=8: gather_qmm_rhs only from T ≥ 128 tokens.
- E=512 and k=10: gather_qmm_rhs only from T ≥ 205.
- ~~For T=23 or T=156 with large E, the path is still **gather_qmv**.~~ **Correction (coordinator):** with E=256/k=8, T=23 → gather_qmv, but T=156 (R/E=4) → gather_qmm_rhs, as in the table above.

---

## 3. Arithmetic per kernel

Notation: `bf()` = f32→bf16 RNE rounding. `q` = dequantized integer. `s` and `b` = scale and bias (bf16 promoted to f32).

| Kernel | (a) weight rounded to bf16? | (b) x | (c) accumulation | (d) reduction structure | (e) output |
|---|---|---|---|---|---|
| qmv_fast / qmv / gather_qmv(_fast) (`Q.h:757-986`) | **No**. There is no dequantized weight: it uses `s*Σ(x·q) + b*Σx` | read as bf16. **4 bits: partial sums of 4 in bf16 arithmetic** (see §4). x→f32 in `x_thread` | f32 | blocks per lane, then tree `simd_sum` | `bf()` once |
| qmv_wide (`Q.h:988-1080`) | **No**: `w = f32(s*q + b)` (`dequantize<float>`) | bf16 → f32 element by element | f32 | 8 lanes per row × interleaved groups; sub-blocks of 8 | `bf()` once |
| qmm_t / gather_qmm_t (`Q.h:1192-1318`) | **Yes**: `bf(f32(s*q + b))` in the `QuantizedBlockLoader` (`Q.h:571-698`, `dequantize<T>` in `Q.h:485-569`) | bf16 in threadgroup → `MMATile<float>` | f32 (`BlockMMA` with AccumType=float by default, `steel/gemm/mma.h:439-453`) | **sequential over k = 0..K-1** (BK=32, frag 8×8×8) [empirical] | `bf()` once |
| qmm_t_splitk | Yes (like qmm) | same | f32 within the partition | sequential within the partition; **each partition becomes bf16**; then summed in bf16 (see below) | bf16 per partition + bf16 at each sum |
| gather_qmm_rhs (`Q.h:2425-2619`) | Yes (`QuantizedBlockLoader`) | bf16 → f32 | f32 | sequential k=0..K-1 (K%32==0); segmenting into BM=16 tiles per expert does not change the per-row result | `bf()` once |

Confirmed details:

- **Product in the MMA.** bf16×bf16 is exact in f32. The sum inside `simdgroup_multiply_accumulate` behaves like `C += a_k*b_k` in increasing k order, with f32 rounding at each step. In f32 mode, "rounded mul then add" gave 100%. A pairwise tree or an exact sum of 8 gave only 9–60% equality [empirical].
- **qmm dequantization.** For 4 bits, the high term uses `(s/16)*(w&0xf0)`, which is exactly `s*q`. Since `s*q` is exact in f32, the weight is `bf(fl32(s*q + b))`, with double rounding f32→bf16. That is the behavior that matched.
- **Split-k reduction** [code: `reduce.cpp:245-302` (`remap_reduce_types` keeps bf16→bf16), `reduce.cpp:937-967`, `kernels/reduction/reduce_col.h`, `kernels/reduce.metal:149` (accumulator `U = bfloat16_t`); empirical: 100%]:
  - **sk < 32** (`col_reduce_small`): `ty = min(8, sk)`. For `j in 0..ty`: `t_j = 0; for r in j, j+ty, …: t_j = bf(p_r + t_j)`. Then `out = t_0; for j in 1..ty: out = bf(t_j + out)`. With sk ≤ 8 this is `bf(...bf(bf(p0+p1)+p2)...)`.
  - **32 ≤ sk ≤ 256** (`col_reduce_looped`, BM=32): `lane_y = bf`-sequential sum of `p_y, p_{y+32}, …`. Then `out = bf(simd_sum_f32(lane_0..31))`. The bfloat `simd_sum` converts to float and rounds once at the end (`kernels/bf16_math.h:361-377`).
  - sk > 256 with `out.size/32 < 1024` uses `strided_reduce_2pass`. I did not emulate this case; it is practically unreachable with gs=64.
- **qmv_wide** (k_lanes=8, `Q.cpp:556-564`): lane `l` processes the groups `g ≡ l (mod 8)`. Per group, there are 8 sub-blocks of 8 values. In each sub-block, `acc = Σ_{i=0..7} x_i*w_i` (sequential, f32) and then `result += acc`. The reduction across the 8 lanes uses `shuffle_down` 4, 2, 1: `((l0+l4)+(l2+l6)) + ((l1+l5)+(l3+l7))`. `vecs_per_tg` (tiles of up to 5 vectors) does not affect the arithmetic of each vector. FMA on `acc` gave the same result as without FMA, because the x·w products are usually exact (w = s·q+b has ≤ ~11 significant bits when s and b are bf16 of similar magnitude). If b ≫ s·q, FMA contraction may matter [inferred].

---

## 4. Exact qmv algorithm (M=1) to emulate the summation order

`load_vector` is in `Q.h:28-105`, `qdot` in `Q.h:191-290`, `qmv_fast_impl` in `Q.h:757-822` and `qmv_impl` in `Q.h:824-986`.

Yes, x is pre-scaled: for 4 bits, `x_thread = [x0, x1/16, x2/256, x3/4096]`, multiplied by the **masked, unshifted** nibbles (`ws & 0x000f`, `0x00f0`, `0x0f00`, `0xf000`, reading uint16). The result is algebraically `x_i*q_i`, and each product is **exact** in f32. For 8 bits there is no pre-scaling. The return is `scale*accum + sum*bias` (`Q.h:289`).

Parameters:
- `fast` (qmv_fast): `values_per_thread` (vpt) = 16 for 4 bits and 8 for 8 bits. Block = vpt·32 = 512 (4 bits) or 256 (8 bits).
- non-fast `qmv`: vpt = 8 for 4 bits and 4 for 8 bits. Block = 256 or 128. Lanes past the end of K do not contribute (`load_vector_safe` / `qdot_safe`).
- With gs=64, all vpt values of a lane fall in the same group.

Pseudocode per output row `n` and vector `x`, validated at 100% in f32 and bf16 modes, bits 4 and 8, fast and non-fast, including K=2112 and N=4:

```
lane_res[0..32] = 0f32
for kb in (0..K).step_by(BLOCK):
  for l in 0..32:
    k0 = kb + l*vpt;  if k0 >= K: continue
    xs = x[k0..k0+vpt]                                    # bf16 values
    # --- sum (load_vector) ---
    sum = 0f32
    if bits==4:  for i in (0..vpt).step_by(4):
                    t = bf(bf(bf(xs[i]+xs[i+1]) + xs[i+2]) + xs[i+3])   # bf16 ARITHMETIC (Metal bfloat+bfloat)
                    sum = sum + t                                        # f32
    if bits==8:  for i in 0..vpt: sum = sum + f32(xs[i])                # f32
    # --- accum (qdot) ---
    accum = 0f32
    if bits==4:  for i in (0..vpt).step_by(4):
                    t = xs[i]*q[i]; t += xs[i+1]*q[i+1]; t += xs[i+2]*q[i+2]; t += xs[i+3]*q[i+3]   # f32, exact products
                    accum += t
    if bits==8:  for i in 0..vpt: accum += xs[i]*q[i]
    g = k0 / gs
    r = fma(s[g], accum, f32(sum*b[g]))      # [empirical] the compiler contracts it this way
    lane_res[l] += r
# simd_sum: pairwise tree of adjacent lanes (xor 1,2,4,8,16) [empirical]
for off in [1,2,4,8,16]: v[l] = v[l] + v[l^off]
y[n] = bf(v[0])
```

Two points here were measured and do not appear in the source:
- **(i)** The sum of 4 in bf16 for 4 bits. The targeted test x=[256,1,1,1], w=0, s=b=1 gives 256 in qmv with M=1 and 4 bits, versus 260 in qmv_wide, qmm and 8 bits.
- **(ii)** `fma(scale, accum, sum*bias)` plus the xor 1→16 tree. The other combinations (no FMA, `fma(sum, bias, …)`, sequential `simd_sum` or xor 16→1) gave 18% to 42% equality in f32 mode.

---

## 5. `mx.fast.scaled_dot_product_attention` (bf16, D=256, GQA 16/2 = 8, causal)

`has_fused_kernel` is in `mlx/backend/metal/scaled_dot_product_attention.cpp:636-711` and `use_fallback` in `:715-767` [code]:

- **q_len ≤ 8 (vector mode)** requires `q_len·gqa ≤ 32` (`:703`). With gqa=8, only **q_len ≤ 4** uses a fused kernel:
  - `sdpa_vector` (`kernels/sdpa_vector.h:15-176`);
  - `sdpa_vector_2pass` if `kL ≥ 1024` on device 's' or 'd' (`:871-879`). The M3 Max is 's'.
- **q_len 5..8**: there is no fused kernel and the **fallback** runs (composition of ops).
- **q_len > 8 with D=256**: `use_fallback` returns `true` explicitly (`:762-763`, "Unfused path is faster"). **Steel full attention is NOT used** for q_len = 23 or 156. [Empirical] The output of `mx.fast.sdpa` is bit-identical (100%) to the manual composition for L=5, 23 and 156.

**Fallback** (`mlx/fast.cpp:818-891`), everything in bf16 in the tensors:

1. `q = bf(bf16(scale) * q)`. With scale=1/16 the operation is exact.
2. `scores = matmul(q, kᵀ)`, a bf16 steel GEMM with f32 accumulation and bf16 output. On the M3 Max ("medium device", `mlx/backend/metal/matmul.cpp:~160`) BK is 16. **The K remainder (K % 16) is processed first**, and then 0..k_last-1 (`kernels/steel/gemm/kernels/steel_gemm_fused.h:132-160`). [Empirical] This emulation gives 100%. Without "remainder first" it stayed at 99.99%.
3. Causal mask: `where(q_idx ≥ k_idx, scores, finfo(bf16).min)`, with offset `kL - qL`. It does not use `-inf`.
4. `softmax(scores, precise=True)` returns **bf16** (see §6). Therefore **P is rounded to bf16 before P·V** and normalization happens inside the softmax, before P·V.
5. `out = matmul(P_bf16, v)`, steel GEMM with sequential f32, K remainder first, bf16 output. There is no split-k because `batch_size_out > 1` (`matmul.cpp:925`).

**sdpa_vector** (q_len ≤ 4):
- q is converted to f32 and multiplied by `scale` in f32, without rounding to bf16.
- The score is `Σ q·k` in f32 per lane (8 elements per lane), followed by `simd_sum`.
- Online softmax with `fast::exp`: P stays in f32 and `o = o*factor + exp_score*v`.
- The 32 simdgroups (one key every 32) are combined with `fast::exp`, there is a **division by the sum at the end in f32** and a single `bf()`.
- In the 2-pass, per-block partials are written in **bf16** (intermediate `q.dtype()`, `:85`), while sums and maxs stay in f32. Pass 2 divides at the end.

**Steel attention** (for reference only; it does not run at D=256 without `force_fused`). `kernels/steel/attn/kernels/steel_attention.h`: S and P stay in `MMATile<float>` (`:186-190`), it uses `exp2` with scale `scale*log2(e)`, P·V is done with P in **f32** (no cast to bf16, `:438-449`), and the `DivOp` normalization comes at the end in f32 (`:460`).

---

## 6. precise softmax and argpartition

**`mx.softmax(x, precise=True)` with x in bf16** [code]:
- `ops.cpp:4102-4108` creates the `Softmax` primitive with output dtype bf16.
- `softmax.cpp:53-57` chooses `block_softmax_precise_bfloat16` (axis ≤ 4096) or `looped_` (axis > 4096).
- `softmax.metal:16-24` instantiates `AccT = float`.

Algorithm (`kernels/softmax.h:10-90`):
1. Each thread reads N_READS=4 contiguous elements (`defines.h:14`) and converts them to f32.
2. Maximum: `simd_max` and then the maximum across simdgroups.
3. `e_i = fast::exp(x_i − max)` in f32. The per-thread normalizer is the sequential sum of the 4, followed by `simd_sum` and then `simd_sum` across the simdgroups.
4. `out = bf(e_i * (1/sum))`. It is **multiplication by the reciprocal**, not division.

So the computation is in f32 and the output in bf16. `fast::exp` is not the correct `expf` [inferred from the name; empirical: emulation with exact `exp` gave 99.997% equality on 64×512]. Without `precise`, the bf16 is computed entirely in bf16 (`AccT = T`).

**`mx.argpartition` on the GPU** [code]:
- `ArgPartition::eval_gpu` (`mlx/backend/metal/sort.cpp:342-353`) calls `gpu_merge_sort(..., argsort=true)`, that is, a **full ascending argsort**.
- This sort is **stable**. The per-thread sort is odd-even transposition and only swaps when `op(v[j+1], v[j])` is strictly less (`kernels/sort.h:66-84`). The merge picks B only if `b < a` strictly (`sort.h:142`). NaN goes to the end (`LessThan`, `sort.h:40-58`).
- On ties, the smaller index comes first. So `argpartition(g, kth=-k)[..., -k:]` (`mlx_lm/models/qwen3_moe.py:131`, `qwen3_next.py:338`) takes the **larger index** among those tied at the boundary. This confirms your measurement.
- [Empirical] `g = [.1,.5,.3,.5,.5,.2,0,.4]` gives `[6 0 5 2 7 1 3 4]`, identical to `argsort`.

---

## Emulation recipe in Rust (Bf16Emu)

Primitives: `bf(x: f32) -> f32` (RNE via bits: `u + 0x7FFF + ((u>>16)&1)`, then `& 0xFFFF0000`), `fma` = `f32::mul_add`. Weights: `q[n][k]` as integers; `s[n][g]` and `b[n][g]` as bf16 values in f32. `x` holds bf16 values in f32. This recipe applies to the M3 Max (g15s), affine, gs=64, transpose=True.

```rust
// ---------- quantized_matmul ----------
fn quantized_matmul(x: &[[f32]] /*M×K*/, w: &QW /*N×K*/, bits) -> Vec<Vec<f32>> /*M×N, bf16 values*/ {
    let vl = if K<=2048 && N<=2048 {13} else if K<=4096 && N<=4096 {15} else {13};
    if M >= vl {
        let sk = choose_split_k(M,N,K);           // §1
        if sk <= 1 { return qmm(x, w, 0..K).map(bf) }
        let p = K/sk;
        let parts: Vec<Mat> = (0..sk).map(|i| qmm(x, w, i*p..(i+1)*p).map(bf)).collect();
        return splitk_reduce(parts);               // §3: <32 small, >=32 looped
    }
    if K==64 || K==128 { unimplemented!("qmv_quad") }
    if M >= 2 { return rows(x).map(|xr| qmv_wide(xr, w)) }
    let fast = N%8==0 && K % (if bits==4 {512} else {256}) == 0;
    qmv(x[0], w, vpt = if fast { if bits==4 {16} else {8} } else { if bits==4 {8} else {4} })
}

// qmm / qmm_splitk partition / gather_qmm_rhs: SEQUENTIAL f32 accumulation over k, bf16 weight
fn qmm(x, w, kr: Range) -> Mat /*f32, unrounded*/ {
    for m, n: let mut c = 0f32;
        for k in kr { let wd = bf(fma(s[n][k/64], q[n][k] as f32, b[n][k/64]));   // s*q exact ⇒ fma == mul+add
                      c = c + x[m][k]*wd; }       // exact bf16×bf16 product
        out[m][n] = c
}

fn splitk_reduce(p: Vec<Mat>) -> Mat {
    let sk = p.len();
    if sk < 32 { let ty = sk.min(8);
        let t: Vec<Mat> = (0..ty).map(|j| (j..sk).step_by(ty).fold(0, |t, r| bf(p[r] + t))).collect();
        t[1..].iter().fold(t[0], |o, tj| bf(tj + o))
    } else { // 32..=256
        let lanes: [Mat;32] = (0..32).map(|y| (y..sk).step_by(32).fold(0, |t, r| bf(p[r] + t)));
        bf(xor_tree(lanes))                       // xor 1,2,4,8,16 in f32
    }
}

// qmv_wide (2 <= M < VL): f32 weight (NO bf16), 8 lanes, interleaved groups
fn qmv_wide(xr, w) -> Vec<f32> {
    for n: let mut lane = [0f32; 8];
        for g in 0..K/64 { let l = g % 8;
            for sc in 0..8 { let k0 = g*64 + sc*8; let mut acc = 0f32;
                for i in 0..8 { let wd = s[n][g]*q[n][k0+i] as f32 + b[n][g];   // f32
                                acc = acc + xr[k0+i]*wd; }                        // (mul_add equivalent in the typical case)
                lane[l] += acc; } }
        y[n] = bf(((lane[0]+lane[4]) + (lane[2]+lane[6])) + ((lane[1]+lane[5]) + (lane[3]+lane[7])))
}

// qmv / qmv_fast / gather_qmv (M == 1 per row): see the pseudocode in §4
//   - 4 bits: sums of x, 4 by 4, in bf16 (bf at each +)
//   - r = s.mul_add(accum, sum*b); lane_res[l] += r; xor tree 1..16; bf at the end

// ---------- gather_qmm (SwitchGLU) ----------
fn switch_linear(x_tokens /*T×D*/, idx /*T×k*/, E, w_experts, bits) -> /*T×k×N*/ {
    let r = T*k;
    let use_rhs = r >= 64 /*do_sort*/ && r >= 16 && (r / E) >= 4;
    for (t, j) in pairs { let e = idx[t][j];
        out[t][j] = if use_rhs { qmm(&[x[t]], w[e], 0..K).map(bf) }    // no split-k
                    else { qmv(x[t], w[e], vpt_fast_or_not) }           // NEVER qmv_wide
    }
    // sorted/unsorted order does not change the value of each pair (each row is independent)
}
```

For attention, separate two regimes:
- **q_len ≤ 4**: sdpa_vector in f32 with `fast::exp` and a single `bf` at the end. Bit-exactness is not possible without emulating `fast::exp`.
- **q_len ≥ 5**: bf16 composition. The steps are `q·bf16(scale)`, then sequential f32 GEMM with the K%16 remainder first and bf16 output, then `where(finfo.min)`, then precise softmax (f32, `fast::exp`, multiplication by the reciprocal, bf16 output) and finally GEMM P_bf16·V.

Items not emulated: `qmv_quad` (K ∈ {64,128}), `strided_reduce_2pass` (sk > 256) and the exact `fast::exp` algorithm (which prevents bit-exactness in softmax and sdpa_vector, with equality of ~99.997%).
