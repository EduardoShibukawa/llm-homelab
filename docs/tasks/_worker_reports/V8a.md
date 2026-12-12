# Relatório do worker — V8a (qmv_wide 2 ≤ M < VL + gather_qmv por par)

Modelo worker: Claude (subagente do coordenador)
Data: 2026-12-12 · Máquina: M3 Max, na tomada (`pmset -g batt` = AC Power, 100%).

## Resultado curto

| Item | Resultado |
|---|---|
| T0 real (6 matrizes × M ∈ {2,3,4,8,12}) | **30/30**, `mismatch=0`, `ulp=0`, `rel_l2=0` |
| `gather_qmv` R=24 (E=256, 512×2048 q4) | T0 `mismatch=0`, 1 command buffer, determinístico |
| Sintético (`cargo test`, debug) | **verde**: 7 especificações (q4/q8, g32/g64, K=512/832/4096, N com cauda), M ∈ {2,3,4,8,12} e M=13/14 em K=4096, todos `mismatch=0` |
| `cargo test --workspace` (debug) | **verde** (EXIT=0) |
| `ratchet.py check` | **RATCHET OK** |
| Desempenho, cadeia q4 8192×2048 (31 matrizes) | wide M=3 **205,1 GB/s** vs base M=1 **309,3 GB/s** → **razão 0,663** (alvo ≥ 0,9) — **FALHA** (rodada 2; rodada 1: 204,7/309,6 → 0,661) |
| Desempenho, lm_head q8 248320×2048 | wide M=3 **384,2 GB/s** vs base M=1 **400,3 GB/s** → razão **0,960** — ok |
| Gate da fatia | **FALHA** (só pelo critério de desempenho da cadeia q4) |

Conclusão honesta: os problemas 1 (T0 do sintético / workspace vermelho) e 3 (artefatos) estão resolvidos. O problema 2 (razão ≥ 0,9) **não** foi atingido: subiu de 0,485 para 0,661 na cadeia q4; o lm_head passou de 0,917 para 0,961. Não relaxei nenhum limiar (`MIN_WIDE_OVER_BASE = 0.9`, `ROWS = [2,3,4,8,12]` intactos). Pela orientação do juiz (§4 P2), o caso 0,6–0,9 é de **emenda do plano pelo owner**; a análise de por que 0,9 não cabe na aritmética exata está abaixo.

## Arquivos alterados (só os da seção V8a)

- `engine/crates/gpu/kernels/k_qmv_wide.metal` — kernel `qmv_wide` reescrito; `gather_qmv` mantido (mesmo código, agora sob `fp contract(off)`, sem efeito porque seus produtos são exatos e o termo de grupo já é `fma` explícito).
- `engine/crates/gpu/src/k_qmv_wide.rs` — despacho com um único tile de M vetores (kernels `k_qmv_wide_q{4,8}_m{2..14}`), constantes de layout separadas do gather, validação de alinhamento 16 B (x e peso lidos em vetores), testes unitários atualizados (+ `every_wide_width_has_a_kernel`, checagem de `fp contract(off)` sem `contract(on)`).
- `engine/crates/gpu/tests/v8a_qmv_wide.rs` — sintético ampliado (K=832: chunk parcial e k-lanes ociosas; K=4096 com M=13/14), artefatos gravados **antes** do veredito (um gate que falha deixa `pass: false` em vez de não deixar nada), métrica extra `V8a.qmv_wide_lm_head_m3_gbps`.
- Artefatos: `docs/tasks/TASK-003-artifacts/compare_V8a.json` (31 linhas T0, `pass: true`), `bench_V8a.json` (`pass: false`, razão 0,661), `ratchet_pending/V8a.json` (`V8a.qmv_wide_m3_gbps` = 204,72, max; `V8a.qmv_wide_lm_head_m3_gbps` = 384,33, max). Não editei `docs/benchmarks/ratchet.json`.

`lib.rs` não foi tocado (a linha `pub mod k_qmv_wide;` já existia). Os arquivos da V7 (`k_attn.metal`, `v7_qsa.rs`, artefatos V7) aparecem modificados no worktree pela V7 em paralelo; não os toquei.

## Rodada de correção

### P1 — FMA escondida no sintético (resolvido)

- `#pragma METAL fp contract(off)` no escopo do arquivo inteiro, logo após o `#include` (antes ficava só em volta do helper de dequantização e era religado com `contract(on)`).
- Toda `fma()` restante é explícita e bit-idêntica à forma não fundida:
  - na dequantização, `fma(s, q, b)`: `s*q` é exato (BF16 × inteiro ≤ 8 bits), então a fusão não muda nada. No 4 bits uso o nibble mascarado no lugar e `s/16^j` (potência de 2, exato);
  - no MAC do sub-bloco, `acc = fma(x, w, acc)` **só** em grupos em que se prova que todo produto `x*w` é exato. Com `w = W·2^e0` (|W| < 2^16, onde e0 é o menor expoente do último bit de s e b) e x BF16 (≤ 8 bits significativos, último bit ≥ 2^-133), `x*w` tem < 24 bits e é representável quando `e0 ≥ -16` e não há overflow (checado com o maior expoente de x do chunk). Nesse caso `fma(x,w,acc) == round(round(x*w)+acc)` para todo acc. Os grupos que não passam no teste (existem no sintético, nunca no pack real: 100% dos 262.144 grupos de `in_proj_qkv` passam, e0 entre -15 e -13) usam o caminho literal mul+add. Inf/NaN em s, b ou x também forçam o caminho literal.
- Provas: o sintético passa 100% (antes `wide_q4_g64 M=12` tinha 1 ULP). Com o MAC fundido **sem** o teste de exatidão, o mesmo sintético falha (verifiquei nos experimentos), então o sintético cobre o caminho não-exato. O T0 real 30/30 continua bit-exato.

### P2 — desempenho (melhorou; não chegou a 0,9)

Mudanças estruturais, nenhuma delas mexe na aritmética por (linha, vetor):
1. **Cada peso é lido uma vez por dispatch.** Um threadgroup carrega todos os M vetores (o MLX divide em tiles de ≤ 5 e relê o peso por tile). Cada lane carrega 2 linhas de saída. As 8 k-lanes por linha, a posse de grupos `g ≡ l (mod 8)`, os sub-blocos de 8 sequenciais e a escada `shuffle_down 4/2/1` são os do MLX.
2. x é arredondado a BF16 uma vez por threadgroup, em memória de threadgroup com **buffer duplo** e prefetch do próximo chunk em registradores (uma barreira por chunk). Esse foi o maior ganho isolado: o staging síncrono travava todos os simdgroups em cada barreira, à espera da latência global.
3. MAC fundido só onde é provadamente exato (ver P1).
4. 4 simdgroups × 4 slots × 2 linhas = 32 linhas por threadgroup (varri SG ∈ {2,4,8} × linhas/lane ∈ {1,2,3,4}; 4×2 foi o melhor).

Medições (processo único, mediana de 15 amostras; razão cadeia / lm_head):

| Variante | Cadeia | lm_head |
|---|---|---|
| Código herdado (juiz) | 0,485 | 0,917 |
| 1 tile, 2 linhas/lane, mul+add literal | 0,50 | 0,91 |
| + MAC exato-fundido (ramo por grupo) | 0,59 | 0,80–0,92 |
| + x com buffer duplo e prefetch (final) | **0,661** | **0,961** |
| Prefetch de pesos do próximo grupo | 0,50–0,54 (pior) | 0,82 |
| Chunk de 1024 / x inteiro em TG | 0,42–0,59 (pior) | — |
| Layout de x sem conflito de banco | pior | — |
| Estilo MLX (sem TG, x lido do device) | 0,375 com x f32 | 0,69 |

Experimentos de ablação (só para diagnóstico, sem resultado correto), na cadeia:
- sem MAC (só carga + dequantização): ~274 GB/s (≈ memória);
- **sem ler pesos nem x**, só dequantização trivial + 3 FMA/peso: ~27 µs por matriz, contra um alvo de 33,6 µs por matriz para 0,9 × 309,6 GB/s.

Ou seja, para q4 com K=2048 o kernel é **limitado pela ALU**, não pela leitura de pesos. Com M=3 cada peso exige pelo menos dequantização (≈ 3 op) + 3 MAC = ~6,5 op/peso, cerca de 109 M op por matriz. A vazão prática medida fica em ~3,4 T op/s, o que dá ~32 µs só de ALU. Para 0,9 a ALU teria de se sobrepor perfeitamente aos ~30 µs de memória. A premissa do plano ("a leitura de pesos domina") vale para q8 (lm_head 0,961) e não vale para q4.

Referência MLX (venv do mtplx, sob lock, pesos aleatórios 8192×2048 q4, 31 matmuls): com dispatches **independentes** (encoder concorrente do MLX) M=3/M=1 = 280/288 GB/s; em **cadeia dependente** (com um elementwise entre os passos), 189/211 → 0,90 diluído pelo elementwise. Mesmo assim, o kernel do MLX usa contração FMA livre (não bit-exata contra o oráculo) e x em BF16 (metade dos bytes). O Recorder do engine serializa os dispatches, então o custo por dispatch fica todo exposto.

**Pedido ao owner/coordenador:** decidir entre (a) emendar o critério da V8a para q4 (por exemplo, exigir ≥ 0,9 só no lm_head q8 e registrar a razão q4 medida, 0,661, como ratchet `max`), ou (b) manter 0,9 e aceitar um kernel q4 não bit-exato (fora do tier T0). Não tomei nenhuma das duas decisões sozinho.

### P3 — artefatos (resolvido)

O gate agora grava `compare_V8a.json`, `bench_V8a.json` e `ratchet_pending/V8a.json` antes dos `ensure!` de desempenho. Os três existem, com `bench.pass = false` refletindo o veredito.

## Comandos rodados e saídas

```
cd engine
export LLMH_PACK=$HOME/.cache/llm-homelab/pack-aligned LLMH_DUMPS=$HOME/.cache/llm-homelab/dumps/v2
lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test v8a_qmv_wide -- --ignored --nocapture
```
```
paridade: lm_head q8/g64 (248320x2048)            M=2..12  mismatch=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
paridade: in_proj_qkv q4/g64 (8192x2048)          M=2..12  mismatch=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
paridade: out_proj q8/g64 (2048x4096)             M=2..12  mismatch=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
paridade: q_proj q8/g64 (8192x2048)               M=2..12  mismatch=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
paridade: q_proj q4/g32 (MTP, 8192x2048)          M=2..12  mismatch=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
paridade: shared_expert_gate q8/g64 N=1           M=2..12  mismatch=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
gather: R=24 E=256 512x2048 k_gather_qmv_fast_q4 mismatch=0.000e0 ulp=0 rel_l2=0.000e0 command_buffers=1 determinismo=true pass=true
cadeia: wide M3 204.5 GB/s (1.439 ms), base M1 309.6 GB/s (0.949 ms), razão 0.661   [processo 0]
cadeia: wide M3 204.7 GB/s (1.438 ms), base M1 309.7 GB/s (0.949 ms), razão 0.661   [processo 1]
cadeia: wide M3 204.8 GB/s (1.437 ms), base M1 309.6 GB/s (0.949 ms), razão 0.662   [processo 2]
lm_head: razões 0.962 / 0.961 / 0.961
=== V8a gate (N = 3 processos, mediana) ===
cadeia q4 8192x2048: wide M3 204.7 GB/s, base M1 309.6 GB/s, razão 0.661 (alvo >= 0.9)
lm_head q8: wide M3 384.3 GB/s, base M1 399.8 GB/s, razão 0.961 (alvo >= 0.9)
paridade T0: 30 casos reais (6 matrizes x 5 larguras) + gather R=24 = true
determinismo: cadeia wide bit-idêntica = true
V8a gate FAIL: cadeia wide/base = 0.661 < 0.9
EXIT=101
```

```
cd engine && cargo test --workspace      → EXIT=0 (todas as suítes ok; v8a sintético ok)
python3 docs/tasks/_runner/ratchet.py check → RATCHET OK
```

## Desvios e observações

- Layout de despacho diferente do MLX (1 tile com M vetores em vez de tiles de ≤ 5; 2 linhas por lane; 4 simdgroups). A aritmética por saída é a mesma; `mlx_tile_layout` fica só como documentação e teste.
- Os kernels vão até M=14 (VL=15 em K,N ≤ 4096). Para M ≥ 8 o staging usa buffer único (memória de threadgroup ≤ 28 KiB).
- Validação nova em `qmv_wide`: `group_size ∈ {32, 64}`, x alinhado a 16 B e peso alinhado a 16 B (o pack realinhado tem offsets múltiplos de 256 e a arena também é alinhada).

## Rodada de correção 2 — resposta à mensagem do coordenador ("porte literal do MLX")

O coordenador mediu o MLX 0.32.2 no `qwide.py`: q4 M=1 364,4 / M=3 353,0 GB/s (0,969). Pediu um porte literal do `qmv_wide` com `load_vector`/`qdot`. Verifiquei os dois pontos.

1. **O `qmv_wide` do MLX não usa `load_vector`/`qdot`.** Em `quantized.h` do venv, `qmv_wide_impl` (l. 989–1080) usa `dequantize<U, 8, bits>` (l. 1039) e `acc += x[i]*w_dq[i]` por sub-bloco de 8. `load_vector` (l. 29) e `qdot` (l. 192), com x pré-escalado e `scale*accum + sum*bias`, aparecem só em `qmv_fast_impl`/`qmv_impl`/`qvm`, isto é, nos caminhos com M=1. O oráculo aprovado (`mlx_emu.rs::qmv_wide_decoded`) e a receita (§3) seguem o fonte real. Pôr `qdot` dentro do wide quebraria o T0, então não fiz isso.
2. **O 0,969 vem da forma de medir, não do kernel.** O `qwide.py` enfileira 200 matmuls independentes sobre **a mesma** matriz de 8,4 MB. O encoder concorrente do MLX sobrepõe os dispatches e o peso fica no cache de último nível (M=1 a 364 GB/s, acima do que a DRAM sustenta neste shape). Rodei, sob `lockf`, o script do coordenador (reproduz: 371,3 / 342,0 → 0,921) e uma variante com **31 matrizes distintas**, como a cadeia do gate (`qwide_distinct.py` no scratchpad):
   - dispatches independentes: M=1 **307,4**, M=3 **286,7** → 0,933. O M=1 do MLX iguala a nossa base de 309;
   - cadeia dependente (cada passo usa a saída do anterior, com um elementwise no meio): M=1 238,0, M=3 213,4 → 0,897, diluído pelo elementwise.
   O `Recorder` do engine usa encoder serial: cada dispatch espera o anterior terminar, como na cadeia dependente.
3. **Kernel do MLX transplantado literalmente para o nosso harness.** Copiei `qmv_wide_impl` + `dequantize` (template `bfloat`, group_size 64, bits 4, vecs 3, k_lanes 8, 2 simdgroups, `fp contract(fast)` como no MLX, x lido como bf16) e medi em A/B intercalado com o meu kernel, 3 rodadas, mesmo processo de medida:

   | | rodada 1 | rodada 2 | rodada 3 |
   |---|---|---|---|
   | meu kernel exato (final) | 205,7 GB/s (0,657) | 204,1 (0,660) | 204,0 (0,654) |
   | MLX literal (sem a garantia T0, x já em bf16) | 220,9 (0,707) | 224,4 (0,658) | 240,6 (0,774) |

   Em rodadas isoladas o MLX literal ficou entre 176 e 303 GB/s. A variância é alta nesse período, com outras fatias usando a GPU. Mesmo assim, o kernel do próprio MLX **não chega a 0,9 com dispatch serial**, e ainda conta com duas vantagens que o T0 não permite aqui:
   - contração FMA livre;
   - x já em bf16 na memória. Com x em f32, arredondando dentro do laço, o literal cai para 141 GB/s, seja com o arredondamento manual, seja com `bfloat()` em hardware.

   O experimento foi removido do código (`grep k_exp_mlx|V8A_EXP` = 0).

**Métricas pedidas (bônus).** `bench_V8a.json` agora traz:
- `V8a.qmv_wide_m3_q4_gbps` = **205,1**, contra 353 do MLX no `qwide.py` (peso em cache, dispatch concorrente) e 286,7 com 31 matrizes distintas;
- `V8a.qmv_m1_q4_base_gbps` = **309,3**, só informativa, fora do ratchet; o MLX dá 364 no `qwide.py` e 307,4 com matrizes distintas.

`ratchet_pending/V8a.json` traz `V8a.qmv_wide_m3_gbps`, `V8a.qmv_wide_m3_q4_gbps` e `V8a.qmv_wide_lm_head_m3_gbps`, todas com direction max.

**Gate, rodada 2** (`lockf`, `--release`, pack realinhado, na tomada):
```
T0 real 30/30 mismatch=0 ulp=0 ; gather R=24 mismatch=0, 1 command buffer
cadeia: 0.665 / 0.664 / 0.659 por processo
=== V8a gate (N = 3 processos, mediana) ===
cadeia q4 8192x2048: wide M3 205.1 GB/s, base M1 309.3 GB/s, razão 0.663 (alvo >= 0.9)
lm_head q8: wide M3 384.2 GB/s, base M1 400.3 GB/s, razão 0.960 (alvo >= 0.9)
determinismo: cadeia wide bit-idêntica = true
V8a gate FAIL: cadeia wide/base = 0.663 < 0.9     (EXIT=101)
cargo test --workspace → EXIT=0 ; ratchet.py check → RATCHET OK
```

**Situação.** O gate continua **FAIL**, só pelo critério de razão q4. Não relaxei o limiar. O caminho que eu vejo para 0,9 fica fora dos arquivos da V8a: (a) encoder concorrente no `Recorder` (backend), sobrepondo matmuls independentes como faz o MLX, e/ou (b) ativações guardadas em bf16 para quem consome o qmv_wide. Fica com o coordenador/owner.
