# MLX 0.32.2 em Metal (M3 Max): despacho e aritmética de quantized_matmul / gather_qmm / SDPA / softmax / argpartition

Data: 2026-12-11. Fonte: `git clone --branch v0.32.2 https://github.com/ml-explore/mlx` (commit `1f8e74e3f12f31365464a6867c6579f0e9b29d85`, tag exata).
Os headers instalados em `/Users/shibuka/Projetos/mtplx/.venv/.../mlx/include/mlx/backend/metal/kernels/` (`quantized.h`, `quantized_utils.h`, `sdpa_vector.h`, `softmax.h`, `sort.h`, `steel/gemm/gemm.h`, `steel/attn/kernels/steel_attention.h`) são **byte-idênticos** aos da tag (verifiquei com `cmp`). O `mx.__version__` do venv é `0.32.2`.

Links abreviados: `Q.cpp` = [mlx/backend/metal/quantized.cpp](https://github.com/ml-explore/mlx/blob/v0.32.2/mlx/backend/metal/quantized.cpp), `Q.h` = [mlx/backend/metal/kernels/quantized.h](https://github.com/ml-explore/mlx/blob/v0.32.2/mlx/backend/metal/kernels/quantized.h). Nos outros arquivos os caminhos são relativos à raiz do repositório.

Legenda: **[código]** = lido no fonte. **[empírico]** = medido no M3 Max com emuladores numpy bit-a-bit (os scripts estão em `/private/tmp/claude-501/-Users-shibuka-Projetos-llm-homelab/0c176275-fbc1-4d93-aa08-958655c009e5/scratchpad/exp/`, que é temporário). **[inferido]** = conclusão sem prova direta.

Uma ressalva vale para tudo o que segue. Rodei as validações bit-exatas em dois modos. No modo f32 (x f32) a saída é f32 e por isso ordem de soma e FMA ficam visíveis. No modo bf16 a saída é bf16 e o arredondamento esconde quase todas as diferenças. Todas as receitas abaixo deram **100% de igualdade nos dois modos**, salvo onde eu indico outro número.

---

## 0. Fatos do dispositivo que mudam o despacho

- O M3 Max se apresenta como `applegpu_g15s`, com `arch_gen = 15` e tamanho `'s'` [empírico: `mx.device_info()`]. O parsing está em `mlx/backend/metal/device.cpp:592-601`.
- **NAX não está disponível** porque exige gen ≥ 17 (`device.cpp:947-966`). Os ramos `qmm_nax`, `gather_qmm_nax` e `gather_qmm_rhs_nax` nunca são usados no M3.
- `use_qmv_wide("affine")` vale `true` porque `arch_gen >= 15` (`Q.cpp:538-541`). Por isso o M3 Max usa **qmv_wide** para 2 ≤ M < limite. Em M1/M2 (gen 13/14) o caminho seria outro.

---

## 1. `mx.quantized_matmul(x, w, scales, biases, transpose=True)`: regra de despacho

O op (`mlx/ops.cpp` ~4794-4835) faz `astype(x, dtype)` e `astype(scales/biases, dtype)` com `dtype = promote(x, scales)`. Para x em bf16 tudo fica em bf16.

`QuantizedMatmul::eval_gpu` está em `Q.cpp:1782-1875` [código]:

```
K = x.shape[-1]
M = (w.ndim==2 && x row_contiguous) ? x.size/K : x.shape[-2]   # x [1,L,D] -> M = L
N = out.shape[-1];  B = out.size/(M*N)
VL = get_qmv_batch_limit(K, N)          # Q.cpp:85-142 (D=K, O=N)
   # gen>=15 e arch!='d' (M3 Max):  K<=2048 && N<=2048 -> 13
   #                                K<=4096 && N<=4096 -> 15
   #                                senão              -> 13
if M >= VL:
    if B == 1: qmm_splitk(...)           # Q.cpp:1120-1217; pode cair em qmm se split_k<=1
    else:      qmm (affine_qmm_t, batched)
else:  dispatch_qmv (Q.cpp:1739-1780):
    if K in {64,128} (bits potência de 2): qmv_quad
    elif M >= 2:                         qmv_wide   (affine, gen>=15)
    else (M==1):
        fast = (N % 8 == 0) && (K % (pack_factor32(bits)*2*32) == 0)   # Q.cpp:147-149, 484
             # 4 bits: K % 512 == 0 ; 8 bits: K % 256 == 0
        fast ? qmv_fast : qmv
```

**Escolha de split-k** (`Q.cpp:1134-1155`) [código]:

```
n_tiles = ceil(N/32); m_tiles = ceil(M/32)
sk = max(1, 512 / (n_tiles*m_tiles))          # divisão inteira
k_align = max(group_size, 32)                 # =64
sk = min(sk, K / k_align)
while sk > 1 && K % (sk*k_align) != 0: sk--
if sk <= 1: -> qmm (affine_qmm_t, aligned = N%32==0)
```

Cada partição K/sk é um `affine_qmm_t_splitk` (`Q.h:1967-2024`) que grava num **buffer intermediário de dtype `x.dtype()` = bf16** (`Q.cpp:1168`). Depois há uma redução `sum` strided sobre o eixo 0 (`Q.cpp:1210-1216`).

Limiares confirmados [empírico, modo f32]:
- K=4096, N=4096: M=14 bate com qmv_wide e M=15 bate com split-k.
- K=2048, N=8192: M=12 bate com qmv_wide e M=13 bate com split-k.

Exemplos com group_size 64:

| M | N | K | caminho |
|---|---|---|---|
| 1 | 2048 | 2048 | qmv_fast |
| 2–12 | ≤2048 | ≤2048 | qmv_wide |
| 23 | 2048 | 2048 | split-k, sk=8 |
| 23 | 4096 | 2048 | split-k, sk=4 |
| 23 | 512 | 2048 | split-k, sk=32 (redução "looped") |
| 156 | 2048 | 2048 | 320 tiles, logo sk=1 e cai em qmm_t |
| 156 | 512 | 2048 | 80 tiles, sk=6→5→4, termina em sk=4 |
| qualquer M ≥ VL | 151936 (lm_head) | – | sk=1 e cai em qmm_t |

---

## 2. `mx.gather_qmm(..., rhs_indices, transpose=True, sorted_indices=...)` (SwitchGLU)

`mlx_lm/models/switch_layers.py` no venv (`/Users/shibuka/Projetos/mtplx/.venv/lib/python3.13/site-packages/mlx_lm/models/switch_layers.py`, `mlx_lm.__version__` = 0.31.3):
- `x = mx.expand_dims(x, (-2, -3))` transforma x em `[B, L, 1, 1, D]`.
- `do_sort = indices.size >= 64` (linha 181).
- `_gather_sort` (linhas 12-17) faz `argsort` das experts achatadas e `x.flatten(0,-3)[order // k]`, o que dá x em `[B·L·k, 1, D]` e idx em `[B·L·k]`.
- Os três projetores (up, gate, down) recebem `sorted_indices=do_sort` (linhas 188-193).

O op está em `mlx/ops.cpp:5560-5636`. Ele passa `right_sorted = sorted_indices && !lhs_indices_` (linha 5633). O SwitchGLU só passa `rhs_indices`, então `right_sorted == sorted_indices`.

`GatherQMM::eval_gpu` está em `Q.cpp:1877-1985` [código]:

```
M = x.shape[-2]          # == 1 SEMPRE no SwitchGLU (com ou sem sort)
B = out.size/(M*N)       # = nº de pares (token, expert) = indices.size
E = nº de experts em w
if M == 1 && B >= 16 && right_sorted && B/E >= 4:   # divisão inteira, Q.cpp:1905
    gather_qmm_rhs(..., M_total = x.size/K)
elif M >= VL:  gather_qmm (affine_gather_qmm_t)     # nunca acontece no SwitchGLU (M=1)
else:          gather_qmv  (fast se N%8==0 && K%512 [4b] / K%256 [8b])   # Q.cpp:1310-1380
```

O critério depende portanto de três coisas:
- o **número total de pares** R = B·L·k, que decide o sort em switch_layers (R ≥ 64);
- **R/E ≥ 4** (divisão inteira) **com** `sorted_indices` (R ≥ 16 já está implícito);
- de nada mais. O número de linhas por expert não entra diretamente, só a média R/E. Em particular, **gather_qmv não usa qmv_wide**: cada par (token, expert) passa por um qmv com M=1.

| Regime | Caminho | Validação (E=64, N=512, K=2048, k=8, bits 4 e 8) |
|---|---|---|
| R < 64 (sem sort) | gather_qmv(_fast) | T=2: 100% bit-exato |
| R ≥ 64, R/E < 4 | gather_qmv(_fast), em ordem sorted | T=23 (R=184, R/E=2): 100% |
| R ≥ 64, R/E ≥ 4 | gather_qmm_rhs (BM=16, BN=32, BK=32, WM=1, WN=2; `Q.cpp:1652-1653`) | T=156 (R=1248): 100% |

Com os E reais, o regime muda:
- E=256 e k=8: gather_qmm_rhs só a partir de T ≥ 128 tokens.
- E=512 e k=10: gather_qmm_rhs só a partir de T ≥ 205.
- ~~Para T=23 ou T=156 com E grande, o caminho continua sendo **gather_qmv**.~~ **Correção (coordenador):** com E=256/k=8, T=23 → gather_qmv, mas T=156 (R/E=4) → gather_qmm_rhs, como na tabela acima.

---

## 3. Aritmética por kernel

Notação: `bf()` = arredondamento f32→bf16 RNE. `q` = inteiro desquantizado. `s` e `b` = scale e bias (bf16 promovidos a f32).

| Kernel | (a) peso arredondado a bf16? | (b) x | (c) acumulação | (d) estrutura da redução | (e) saída |
|---|---|---|---|---|---|
| qmv_fast / qmv / gather_qmv(_fast) (`Q.h:757-986`) | **Não**. Não há peso desquantizado: usa `s*Σ(x·q) + b*Σx` | lido como bf16. **4 bits: somas parciais de 4 em aritmética bf16** (ver §4). x→f32 no `x_thread` | f32 | blocos por lane, depois `simd_sum` em árvore | `bf()` uma vez |
| qmv_wide (`Q.h:988-1080`) | **Não**: `w = f32(s*q + b)` (`dequantize<float>`) | bf16 → f32 elemento a elemento | f32 | 8 lanes por linha × grupos intercalados; sub-blocos de 8 | `bf()` uma vez |
| qmm_t / gather_qmm_t (`Q.h:1192-1318`) | **Sim**: `bf(f32(s*q + b))` no `QuantizedBlockLoader` (`Q.h:571-698`, `dequantize<T>` em `Q.h:485-569`) | bf16 em threadgroup → `MMATile<float>` | f32 (`BlockMMA` com AccumType=float por padrão, `steel/gemm/mma.h:439-453`) | **sequencial em k = 0..K-1** (BK=32, frag 8×8×8) [empírico] | `bf()` uma vez |
| qmm_t_splitk | Sim (como qmm) | idem | f32 dentro da partição | sequencial dentro da partição; **cada partição vira bf16**; depois soma em bf16 (ver abaixo) | bf16 por partição + bf16 a cada soma |
| gather_qmm_rhs (`Q.h:2425-2619`) | Sim (`QuantizedBlockLoader`) | bf16 → f32 | f32 | sequencial k=0..K-1 (K%32==0); a segmentação em tiles de BM=16 por expert não muda o resultado por linha | `bf()` uma vez |

Detalhes confirmados:

- **Produto no MMA.** bf16×bf16 é exato em f32. A soma dentro do `simdgroup_multiply_accumulate` se comporta como `C += a_k*b_k` em ordem k crescente, com arredondamento f32 a cada passo. No modo f32, "mul arredondado e depois add" deu 100%. Árvore pairwise ou soma exata de 8 deram só 9–60% de igualdade [empírico].
- **Desquantização do qmm.** Para 4 bits, o termo alto usa `(s/16)*(w&0xf0)`, que é exatamente `s*q`. Como `s*q` é exato em f32, o peso é `bf(fl32(s*q + b))`, com arredondamento duplo f32→bf16. Esse é o comportamento que bateu.
- **Redução do split-k** [código: `reduce.cpp:245-302` (`remap_reduce_types` mantém bf16→bf16), `reduce.cpp:937-967`, `kernels/reduction/reduce_col.h`, `kernels/reduce.metal:149` (acumulador `U = bfloat16_t`); empírico: 100%]:
  - **sk < 32** (`col_reduce_small`): `ty = min(8, sk)`. Para `j in 0..ty`: `t_j = 0; for r in j, j+ty, …: t_j = bf(p_r + t_j)`. Depois `out = t_0; for j in 1..ty: out = bf(t_j + out)`. Com sk ≤ 8 isso é `bf(...bf(bf(p0+p1)+p2)...)`.
  - **32 ≤ sk ≤ 256** (`col_reduce_looped`, BM=32): `lane_y = bf`-soma sequencial de `p_y, p_{y+32}, …`. Depois `out = bf(simd_sum_f32(lane_0..31))`. O `simd_sum` de bfloat converte para float e arredonda uma vez no fim (`kernels/bf16_math.h:361-377`).
  - sk > 256 com `out.size/32 < 1024` usa `strided_reduce_2pass`. Não emulei esse caso; ele é praticamente inatingível com gs=64.
- **qmv_wide** (k_lanes=8, `Q.cpp:556-564`): a lane `l` processa os grupos `g ≡ l (mod 8)`. Por grupo, há 8 sub-blocos de 8 valores. Em cada sub-bloco, `acc = Σ_{i=0..7} x_i*w_i` (sequencial, f32) e depois `result += acc`. A redução entre as 8 lanes usa `shuffle_down` 4, 2, 1: `((l0+l4)+(l2+l6)) + ((l1+l5)+(l3+l7))`. `vecs_per_tg` (tiles de até 5 vetores) não afeta a aritmética de cada vetor. FMA no `acc` deu o mesmo resultado que sem FMA, porque os produtos x·w costumam ser exatos (w = s·q+b tem ≤ ~11 bits significativos quando s e b são bf16 de magnitude parecida). Se b ≫ s·q, a contração por FMA pode importar [inferido].

---

## 4. Algoritmo exato do qmv (M=1) para emular a ordem de soma

`load_vector` está em `Q.h:28-105`, `qdot` em `Q.h:191-290`, `qmv_fast_impl` em `Q.h:757-822` e `qmv_impl` em `Q.h:824-986`.

Sim, x é pré-escalado: para 4 bits, `x_thread = [x0, x1/16, x2/256, x3/4096]`, multiplicado pelos nibbles **mascarados sem deslocamento** (`ws & 0x000f`, `0x00f0`, `0x0f00`, `0xf000`, lendo uint16). O resultado é algebricamente `x_i*q_i`, e cada produto é **exato** em f32. Para 8 bits não há pré-escala. O retorno é `scale*accum + sum*bias` (`Q.h:289`).

Parâmetros:
- `fast` (qmv_fast): `values_per_thread` (vpt) = 16 para 4 bits e 8 para 8 bits. Bloco = vpt·32 = 512 (4 bits) ou 256 (8 bits).
- `qmv` não-fast: vpt = 8 para 4 bits e 4 para 8 bits. Bloco = 256 ou 128. As lanes depois do fim de K não contribuem (`load_vector_safe` / `qdot_safe`).
- Com gs=64, todos os vpt valores de uma lane caem no mesmo grupo.

Pseudocódigo por linha de saída `n` e vetor `x`, validado em 100% nos modos f32 e bf16, bits 4 e 8, fast e não-fast, incluindo K=2112 e N=4:

```
lane_res[0..32] = 0f32
for kb in (0..K).step_by(BLOCK):
  for l in 0..32:
    k0 = kb + l*vpt;  if k0 >= K: continue
    xs = x[k0..k0+vpt]                                    # valores bf16
    # --- sum (load_vector) ---
    sum = 0f32
    if bits==4:  for i in (0..vpt).step_by(4):
                    t = bf(bf(bf(xs[i]+xs[i+1]) + xs[i+2]) + xs[i+3])   # ARITMÉTICA bf16 (Metal bfloat+bfloat)
                    sum = sum + t                                        # f32
    if bits==8:  for i in 0..vpt: sum = sum + f32(xs[i])                # f32
    # --- accum (qdot) ---
    accum = 0f32
    if bits==4:  for i in (0..vpt).step_by(4):
                    t = xs[i]*q[i]; t += xs[i+1]*q[i+1]; t += xs[i+2]*q[i+2]; t += xs[i+3]*q[i+3]   # f32, produtos exatos
                    accum += t
    if bits==8:  for i in 0..vpt: accum += xs[i]*q[i]
    g = k0 / gs
    r = fma(s[g], accum, f32(sum*b[g]))      # [empírico] o compilador contrai assim
    lane_res[l] += r
# simd_sum: árvore pairwise de lanes adjacentes (xor 1,2,4,8,16) [empírico]
for off in [1,2,4,8,16]: v[l] = v[l] + v[l^off]
y[n] = bf(v[0])
```

Dois pontos aqui foram medidos e não aparecem no fonte:
- **(i)** A soma de 4 em bf16 no 4 bits. O teste dirigido x=[256,1,1,1], w=0, s=b=1 dá 256 no qmv com M=1 e 4 bits, contra 260 em qmv_wide, qmm e 8 bits.
- **(ii)** `fma(scale, accum, sum*bias)` mais a árvore xor 1→16. As outras combinações (sem FMA, `fma(sum, bias, …)`, `simd_sum` sequencial ou xor 16→1) deram de 18% a 42% de igualdade no modo f32.

---

## 5. `mx.fast.scaled_dot_product_attention` (bf16, D=256, GQA 16/2 = 8, causal)

`has_fused_kernel` está em `mlx/backend/metal/scaled_dot_product_attention.cpp:636-711` e `use_fallback` em `:715-767` [código]:

- **q_len ≤ 8 (modo vector)** exige `q_len·gqa ≤ 32` (`:703`). Com gqa=8, só **q_len ≤ 4** usa kernel fundido:
  - `sdpa_vector` (`kernels/sdpa_vector.h:15-176`);
  - `sdpa_vector_2pass` se `kL ≥ 1024` em dispositivo 's' ou 'd' (`:871-879`). O M3 Max é 's'.
- **q_len 5..8**: não há kernel fundido e roda o **fallback** (composição de ops).
- **q_len > 8 com D=256**: `use_fallback` retorna `true` explicitamente (`:762-763`, "Unfused path is faster"). **O steel full attention NÃO é usado** para q_len = 23 ou 156. [Empírico] A saída do `mx.fast.sdpa` é bit-idêntica (100%) à composição manual para L=5, 23 e 156.

**Fallback** (`mlx/fast.cpp:818-891`), tudo em bf16 nos tensores:

1. `q = bf(bf16(scale) * q)`. Com scale=1/16 a operação é exata.
2. `scores = matmul(q, kᵀ)`, um steel GEMM bf16 com acumulação f32 e saída bf16. No M3 Max ("medium device", `mlx/backend/metal/matmul.cpp:~160`) o BK é 16. **A sobra de K (K % 16) é processada primeiro**, e depois 0..k_last-1 (`kernels/steel/gemm/kernels/steel_gemm_fused.h:132-160`). [Empírico] Essa emulação dá 100%. Sem o "resto primeiro" ficava em 99.99%.
3. Máscara causal: `where(q_idx ≥ k_idx, scores, finfo(bf16).min)`, com offset `kL - qL`. Não usa `-inf`.
4. `softmax(scores, precise=True)` devolve **bf16** (ver §6). Portanto **P é arredondado para bf16 antes de P·V** e a normalização ocorre dentro do softmax, antes do P·V.
5. `out = matmul(P_bf16, v)`, steel GEMM com f32 sequencial, resto de K primeiro, saída bf16. Não há split-k porque `batch_size_out > 1` (`matmul.cpp:925`).

**sdpa_vector** (q_len ≤ 4):
- q é convertido a f32 e multiplicado por `scale` em f32, sem arredondar para bf16.
- O score é `Σ q·k` em f32 por lane (8 elementos por lane), seguido de `simd_sum`.
- Online softmax com `fast::exp`: P fica em f32 e `o = o*factor + exp_score*v`.
- As 32 simdgroups (uma chave a cada 32) são combinadas com `fast::exp`, há **divisão pela soma no fim em f32** e um único `bf()`.
- No 2-pass, as parciais por bloco são gravadas em **bf16** (intermediário `q.dtype()`, `:85`), enquanto sums e maxs ficam em f32. O pass 2 divide no fim.

**Steel attention** (só para referência; não roda em D=256 sem `force_fused`). `kernels/steel/attn/kernels/steel_attention.h`: S e P ficam em `MMATile<float>` (`:186-190`), usa `exp2` com escala `scale*log2(e)`, P·V é feito com P em **f32** (sem cast para bf16, `:438-449`), e a normalização `DivOp` vem no fim em f32 (`:460`).

---

## 6. softmax precise e argpartition

**`mx.softmax(x, precise=True)` com x em bf16** [código]:
- `ops.cpp:4102-4108` cria o primitive `Softmax` com dtype de saída bf16.
- `softmax.cpp:53-57` escolhe `block_softmax_precise_bfloat16` (eixo ≤ 4096) ou `looped_` (eixo > 4096).
- `softmax.metal:16-24` instancia `AccT = float`.

Algoritmo (`kernels/softmax.h:10-90`):
1. Cada thread lê N_READS=4 elementos contíguos (`defines.h:14`) e converte para f32.
2. Máximo: `simd_max` e depois máximo entre simdgroups.
3. `e_i = fast::exp(x_i − max)` em f32. O normalizador por thread é a soma sequencial dos 4, seguida de `simd_sum` e depois `simd_sum` entre as simdgroups.
4. `out = bf(e_i * (1/sum))`. É **multiplicação pelo recíproco**, não divisão.

Portanto o cálculo é em f32 e a saída em bf16. `fast::exp` não é o `expf` correto [inferido pelo nome; empírico: emulação com `exp` exato deu 99.997% de igualdade em 64×512]. Sem `precise`, o bf16 é calculado inteiro em bf16 (`AccT = T`).

**`mx.argpartition` na GPU** [código]:
- `ArgPartition::eval_gpu` (`mlx/backend/metal/sort.cpp:342-353`) chama `gpu_merge_sort(..., argsort=true)`, ou seja, um **argsort completo ascendente**.
- Esse sort é **estável**. A ordenação por thread é odd-even transposition e só troca quando `op(v[j+1], v[j])` é estritamente menor (`kernels/sort.h:66-84`). O merge escolhe B apenas se `b < a` estrito (`sort.h:142`). NaN vai para o fim (`LessThan`, `sort.h:40-58`).
- Em empates, o índice menor vem antes. Então `argpartition(g, kth=-k)[..., -k:]` (`mlx_lm/models/qwen3_moe.py:131`, `qwen3_next.py:338`) pega o **índice maior** entre os empatados na fronteira. Isso confirma a sua medição.
- [Empírico] `g = [.1,.5,.3,.5,.5,.2,0,.4]` dá `[6 0 5 2 7 1 3 4]`, idêntico a `argsort`.

---

## Receita de emulação em Rust (Bf16Emu)

Primitivos: `bf(x: f32) -> f32` (RNE via bits: `u + 0x7FFF + ((u>>16)&1)`, depois `& 0xFFFF0000`), `fma` = `f32::mul_add`. Pesos: `q[n][k]` como inteiros; `s[n][g]` e `b[n][g]` como valores bf16 em f32. `x` contém valores bf16 em f32. Esta receita vale para M3 Max (g15s), affine, gs=64, transpose=True.

```rust
// ---------- quantized_matmul ----------
fn quantized_matmul(x: &[[f32]] /*M×K*/, w: &QW /*N×K*/, bits) -> Vec<Vec<f32>> /*M×N, valores bf16*/ {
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

// qmm / qmm_splitk partição / gather_qmm_rhs: acumulação f32 SEQUENCIAL em k, peso bf16
fn qmm(x, w, kr: Range) -> Mat /*f32, sem arredondar*/ {
    for m, n: let mut c = 0f32;
        for k in kr { let wd = bf(fma(s[n][k/64], q[n][k] as f32, b[n][k/64]));   // s*q exato ⇒ fma == mul+add
                      c = c + x[m][k]*wd; }       // produto bf16×bf16 exato
        out[m][n] = c
}

fn splitk_reduce(p: Vec<Mat>) -> Mat {
    let sk = p.len();
    if sk < 32 { let ty = sk.min(8);
        let t: Vec<Mat> = (0..ty).map(|j| (j..sk).step_by(ty).fold(0, |t, r| bf(p[r] + t))).collect();
        t[1..].iter().fold(t[0], |o, tj| bf(tj + o))
    } else { // 32..=256
        let lanes: [Mat;32] = (0..32).map(|y| (y..sk).step_by(32).fold(0, |t, r| bf(p[r] + t)));
        bf(xor_tree(lanes))                       // xor 1,2,4,8,16 em f32
    }
}

// qmv_wide (2 <= M < VL): peso f32 (SEM bf16), 8 lanes, grupos intercalados
fn qmv_wide(xr, w) -> Vec<f32> {
    for n: let mut lane = [0f32; 8];
        for g in 0..K/64 { let l = g % 8;
            for sc in 0..8 { let k0 = g*64 + sc*8; let mut acc = 0f32;
                for i in 0..8 { let wd = s[n][g]*q[n][k0+i] as f32 + b[n][g];   // f32
                                acc = acc + xr[k0+i]*wd; }                        // (mul_add equivalente no caso típico)
                lane[l] += acc; } }
        y[n] = bf(((lane[0]+lane[4]) + (lane[2]+lane[6])) + ((lane[1]+lane[5]) + (lane[3]+lane[7])))
}

// qmv / qmv_fast / gather_qmv (M == 1 por linha): ver pseudocódigo do §4
//   - 4 bits: somas de x de 4 em 4 em bf16 (bf a cada +)
//   - r = s.mul_add(accum, sum*b); lane_res[l] += r; árvore xor 1..16; bf no fim

// ---------- gather_qmm (SwitchGLU) ----------
fn switch_linear(x_tokens /*T×D*/, idx /*T×k*/, E, w_experts, bits) -> /*T×k×N*/ {
    let r = T*k;
    let use_rhs = r >= 64 /*do_sort*/ && r >= 16 && (r / E) >= 4;
    for (t, j) in pares { let e = idx[t][j];
        out[t][j] = if use_rhs { qmm(&[x[t]], w[e], 0..K).map(bf) }    // sem split-k
                    else { qmv(x[t], w[e], vpt_fast_ou_nao) }           // NUNCA qmv_wide
    }
    // a ordem sorted/unsorted não muda o valor de cada par (cada linha é independente)
}
```

Para a atenção, separe dois regimes:
- **q_len ≤ 4**: sdpa_vector em f32 com `fast::exp` e um único `bf` no fim. Não dá para ter bit-exato sem emular `fast::exp`.
- **q_len ≥ 5**: composição bf16. Os passos são `q·bf16(scale)`, depois GEMM f32 sequencial com a sobra de K%16 primeiro e saída bf16, depois `where(finfo.min)`, depois softmax precise (f32, `fast::exp`, multiplicação pelo recíproco, saída bf16) e por fim GEMM P_bf16·V.

Pendências não emuladas: `qmv_quad` (K ∈ {64,128}), `strided_reduce_2pass` (sk > 256) e o algoritmo exato de `fast::exp` (o que impede o bit-exato em softmax e sdpa_vector, com igualdade de ~99.997%).
