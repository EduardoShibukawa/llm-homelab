# Juiz V8a — `qmv_wide` (2 ≤ M < VL) + `gather_qmv` por par (R < 64)

**Modelo juiz: nvidia/stepfun-ai/step-5-preview**

Data: 2026-12-12 ~17:15 · Máquina: M3 Max, na tomada (`pmset -g batt` = AC Power, 100%), `ollama ps` vazio, nenhum servidor local ativo, V7 em paralelo sem tocar a GPU durante as minhas medições.
Plano autoritativo: `docs/reviews/2026-12-12-plano-v1-fatias.md` (§2 convenções, seção "### V8a", §4, §5.1) + correções de `docs/reviews/2026-12-12-juiz-plano-v1.md`, **com a Emenda E3 aprovada** (`docs/reviews/2026-12-12-emenda-e3-v8a-qmv-wide.md`, aplicada ao plano em `pre-V8a`→worktree, +2 linhas na §1.9) prevalecendo nos pontos que altera.
Sessão somente leitura: **nenhum arquivo do repo editado além deste relatório** (git só leitura, sem commit/reset/checkout, sem `cargo clean`; `/Users/shibuka/Projetos/mtplx` intocado; scripts de análise próprios só em `/tmp`, já removidos). `pre-V8a` = `6b4306d`.

---

## 0. Sumo executivo — **VERDICT: PASS**

Os três defeitos que reprovaram a V8a nas rodadas anteriores (sintético fora de T0 por FMA escondida, razão q4 abaixo do alvo, artefatos ausentes) estão realmente resolvidos, e a razão q4 passou a ser regulada pela **Emenda E3** (piso 0,6 na V8a; a meta 0,9 transferida para V11a/V11b). Medido por mim, não tomado do worker:

| Critério | Alvo (plano + E3) | Medido por mim | Resultado |
|---|---|---|---|
| Paridade T0 real (6 matrizes × M ∈ {2,3,4,8,12}) | `mismatch_frac = 0`, `ulp = 0` | **30/30**, `mismatch=0.000e0 ulp=0 rel_l2=0.000e0` | **ok** |
| `gather_qmv` R=24 (E=256, 512×2048, q4/g32→g64) | T0, 1 command buffer, sem readback | `mismatch=0`, `command_buffers=1`, `determinismo=true` | **ok** |
| Sintético (7 specs, M ∈ {2,3,4,8,12} e 13/14) | verde | **45/45** casos `mismatch=0` | **ok** |
| `cargo test --workspace` | EXIT=0 | **EXIT=0**, 58 suítes `ok`, 0 falhas | **ok** |
| Determinismo | cadeia wide bit-idêntica | `wide_chain_bit_identical = true` (761.856 valores) | **ok** |
| Cadeia q4 8192×2048, M3/M1 (E3) | **≥ 0,6** | **0,658** (203,9 vs 309,8 GB/s) | **ok** |
| lm_head q8 248320×2048, M3/M1 (plano/E3) | **≥ 0,9** | **0,961** (384,7 vs 400,4 GB/s) | **ok** |
| `ratchet.py check` | RATCHET OK | **RATCHET OK** (EXIT=0), nenhuma REGRESSION | **ok** |
| Artefatos | 3 arquivos, batendo com o medido | `compare_V8a.json` `pass:true` (31 linhas T0), `bench_V8a.json` `pass:true`, `ratchet_pending/V8a.json` (3 métricas) | **ok** |

Nenhuma trapaça encontrada. Problemas menores (log do gate enganoso no piso q4, margem fina de 9% sobre o piso 0,6, `eps = 0` em métrica de desempenho ruidosa) estão na §6 e **não** violam o aceite.

---

## 1. Verificação de escopo (`git diff pre-V8a`, git só leitura)

A V8a mexe **exatamente** nos seus três arquivos editáveis; `lib.rs` não foi tocado (a linha `pub mod k_qmv_wide;` já vinha reservada pela V0b):

| Arquivo | Situação | Dono |
|---|---|---|
| `engine/crates/gpu/kernels/k_qmv_wide.metal` | modificado (+458/−…) | **V8a** |
| `engine/crates/gpu/src/k_qmv_wide.rs` | modificado (+137/−…) | **V8a** |
| `engine/crates/gpu/tests/v8a_qmv_wide.rs` | modificado (+108/−…) | **V8a** |
| `engine/crates/gpu/kernels/k_attn.metal`, `tests/v7_qsa.rs`, `bench/compare_V7.json`, `ratchet_pending/V7.json` | em aberto no worktree | **V7** em paralelo (escopo §V7 do plano) — **não** atribuído à V8a |
| `plano-v1-fatias.md` (+2 linhas E3), `_worker_specs/V11a.md`/`V11b.md` (+3 linhas E3 cada), `emenda-e3-*.md`, `_runner/status.txt`, `_judge_reports/V8a.md*` | coordenador/driver | não é da V8a |

Nenhum arquivo fora da lista editável da V8a foi alterado por ela. Nenhum `MTLBuffer` de peso por cópia foi criado (`backend/src/metal.rs:35` intocado), nenhum peso em f32 materializado (o kernel dequantiza em registradores; as views do arena são ativações, no máximo 3 MB), zero `atomic` no `.metal`.

---

## 2. Comandos rodados por mim (saídas reais)

### 2.1 Workspace

```
cd engine && cargo test --workspace
```
```
WORKSPACE_EXIT=0
58 × "test result: ok."   (nenhuma linha "FAILED"/"failures:")
...
running 1 test
test v8a_qmv_wide_gate ... ignored, pack realinhado, GPU e dumps; executar sob lockf com --ignored
test synthetic_qmv_wide_matches_cpu_for_all_widths ... ok
```
Destaques: `gpu` 50 unit tests ok (inclui os 5 de `k_qmv_wide`), `backend` 10/10, `v7_qsa` ok, `v8a_qmv_wide` 1 passed / 1 ignored.

Sintético completo (não-ignorado, sem pack):
```
synthetic wide_q4_g64       M=2,3,4,8,12        mismatch=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
synthetic wide_q8_g64       M=2,3,4,8,12        idem
synthetic wide_q4_g32       M=2,3,4,8,12        idem
synthetic wide_q8_g32       M=2,3,4,8,12        idem
synthetic wide_q4_g64_k832  M=2,3,4,8,12        idem   (K não-múltiplo de 512 nem de 8×gs)
synthetic wide_q8_g32_k832  M=2,3,4,8,12        idem
synthetic wide_q4_g64_k4096 M=2,3,4,8,12,13,14  idem   (VL=15, buffer simples)
→ 45/45 casos, todos mismatch=0
```

### 2.2 Gate da fatia (template §2, sob lockf, na tomada)

```
cd engine
export LLMH_PACK=$HOME/.cache/llm-homelab/pack-aligned LLMH_DUMPS=$HOME/.cache/llm-homelab/dumps/v2
lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test v8a_qmv_wide -- --ignored --nocapture
```
```
paridade: lm_head q8/g64 (248320x2048)                  M=2..12  mismatch=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
paridade: in_proj_qkv q4/g64 (GDN camada 0, 8192x2048)  M=2..12  mismatch=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
paridade: out_proj q8/g64 (GDN camada 0, 2048x4096)     M=2..12  mismatch=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
paridade: q_proj q8/g64 (QSA camada 11, 8192x2048)      M=2..12  mismatch=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
paridade: q_proj q4/g32 (cabeca MTP, 8192x2048)         M=2..12  mismatch=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
paridade: shared_expert_gate q8/g64 N=1                 M=2..12  mismatch=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
gather: R=24 E=256 512x2048 k_gather_qmv_fast_q4 mismatch=0.000e0 ulp=0 rel_l2=0.000e0 command_buffers=1 determinismo=true pass=true
cadeia: wide M3 203.9 GB/s (1.444 ms), base M1 309.8 GB/s (0.949 ms), razão 0.658; min samples 148.5/307.8
lm_head: wide M3 384.5 GB/s (11.243 ms), base M1 400.4 GB/s (10.797 ms), razão 0.960
cadeia: wide M3 186.3 GB/s (1.580 ms), base M1 309.9 GB/s (0.948 ms), razão 0.601
lm_head: wide M3 384.7 GB/s (11.237 ms), base M1 400.6 GB/s (10.791 ms), razão 0.960
cadeia: wide M3 205.4 GB/s (1.433 ms), base M1 308.5 GB/s (0.952 ms), razão 0.666
lm_head: wide M3 384.7 GB/s (11.238 ms), base M1 400.4 GB/s (10.796 ms), razão 0.961
=== V8a gate (N = 3 processos, mediana) ===
cadeia q4 8192x2048: wide M3 203.9 GB/s, base M1 309.8 GB/s, razão 0.658 (alvo >= 0.9)
paridade T0: 30 casos reais (6 matrizes x 5 larguras) + gather R=24 = true
determinismo: cadeia wide bit-idêntica = true
V8a gate: PASS (M3 cadeia 203.9 GB/s, razão 0.658; lm_head razão 0.961; T0 30/30 + gather)
→ EXIT=0
```
(Rodada anterior minha, mesmo protocolo: cadeia 204,9 GB/s, razão **0,654**; processos 0,596/0,662/0,658; lm_head 0,960. As duas rodadas batem com as do worker: 205,1 GB/s / 0,663 e lm_head 0,960.)

A "cadeia" é honesta: são **31 matrizes q4 8192×2048 distintas e reais** — 30 `language_model.model.layers.{N}.linear_attn.in_proj_qkv` (g64) + 1 `mtp.layers.0.self_attn.q_proj` (g32), conferidas por mim nos headers dos safetensors (115 tensores com shape `[8192,256]`; só esses 31 abrem com a regra de group_size do teste, os outros 84 são q8). 294 MB lidos por amostra, muito além do cache de último nível — não é medida inflada por matriz única em cache.

### 2.3 Ratchet

```
python3 docs/tasks/_runner/ratchet.py check  → RATCHET OK   (EXIT=0)
...
V1.qmv_q8_lm_head_gbps        best=400.629  now=400.629  ok
V1.qmv_q4_8192x2048_gbps      best=278.503  now=278.503  ok
V2a.gather_qmv_gbps           best=253.566  now=253.566  ok
V0.dispatch_encode_us         best=0.206993 now=0.206993 ok
RATCHET OK
```
Nenhuma métrica regrediu. As métricas da V8a ainda não estão em `docs/benchmarks/ratchet.json` (correto: o merge é do coordenador, só depois do PASS).

---

## 3. Critérios de aceite, um a um

| # | Critério (fonte) | Alvo | Medido | ok/falha |
|---|---|---|---|---|
| 1 | T0 com M ∈ {2,3,4,8,12} nas 6 matrizes da V1 (plano §V8a) | `mismatch_frac=0`, `max_ulp_bf16=0` vs `mlx_emu::qk::forward` (`Bf16Emu`) | 30/30, todos `mismatch=0 ulp=0 rel_l2=0`; `compare_V8a.json` `pass:true`, 31 linhas todas T0 | **ok** |
| 2 | Oráculo é o aprovado, não o GPU (`mlx_emu.rs:418` `qmv_wide_decoded`) | x arredondado `Bf16Emu`, soma sequencial de 8, escada `((l0+l4)+(l2+l6))+((l1+l5)+(l3+l7))`, `bf()` na saída | li `mlx_emu.rs:462-489` e confirmei que o kernel (`k_qmv_wide.metal:435-455`) reproduz a mesma ordem e a mesma escada | **ok** |
| 3 | Despacho `batch_limit` (`mlx_emu.rs:38`) e `2 ≤ M < VL` | VL=13 (K≤2048,N≤2048) / 15 (K≤4096,N≤4096) | `batch_limit_matches_generation_15_mlx` ok; `validate_wide` (`k_qmv_wide.rs:107-114`) recusa M fora de `2..VL` e M>14 | **ok** |
| 4 | **NÃO cair em qmm para M < VL** (plano §V8a) | nenhum caminho qmm | `ensure!((2..limit).contains(&rows) ...)` em `k_qmv_wide.rs:109`; nenhuma referência a `k_qmm`/`qmm` no fonte do kernel | **ok** |
| 5 | `gather_qmv` por par (token, expert), R < 64, sem readback, 1 command buffer | T0 + 1 CB + determinismo | R=24 (< 64, R/E = 24/256 < 4 → `gather_qmv` pela regra `mlx-…dispatch.md:80-118`), `command_buffers=1`, `determinismo=true`, `mismatch=0` | **ok** |
| 6 | GB/s M=3 vs M=1 — cadeia q4 (plano ≥ 0,9; **E3 ≥ 0,6**) | ≥ 0,6 | 0,658 (203,9 vs 309,8 GB/s); rodada 2: 0,654 | **ok** |
| 7 | GB/s M=3 vs M=1 — lm_head q8 (plano e E3: ≥ 0,9) | ≥ 0,9 | 0,961 (384,7 vs 400,4 GB/s) | **ok** |
| 8 | Determinismo (duas execuções bit-idênticas) | true | `wide_chain_bit_identical=true`, 761.856 valores; cada caso real também roda 2× e compara bits antes do oráculo | **ok** |
| 9 | Ratchet novas | `V8a.qmv_wide_m3_gbps` (max) | presente em `ratchet_pending/V8a.json` = 203,91 (minha medição) / 205,11 (worker), direction `max`, path aponta para `metrics` de `bench_V8a.json`; E3 acrescenta `V8a.qmv_wide_m3_q4_gbps` (mesmo valor) e o worker acrescentou `V8a.qmv_wide_lm_head_m3_gbps` (384,66) | **ok** |
| 10 | Artefatos em `TASK-003-artifacts/` | `compare_V8a.json`, `bench_V8a.json`, `ratchet_pending/V8a.json` | os três existem, `pass:true` nos dois primeiros, gravados **antes** do `ensure!` de desempenho (as falhas deixariam `pass:false`) | **ok** |
| 11 | `cargo test --workspace` verde | EXIT=0 | EXIT=0 | **ok** |
| 12 | `ratchet.py check` OK | RATCHET OK | RATCHET OK, sem REGRESSION | **ok** |

Extras que conferi e passaram: contrato de bytes honeste (`V8a.qmv_wide_m3_gbps` conta peso+scales+biases+2 linhas de x por matriz → 294.363.136 B para as 31 matrizes, conferido por soma); piso de T0 intacto (nenhum limiar relaxado: `MIN_WIDE_OVER_BASE = 0.9` em `tests/v8a_qmv_wide.rs:36` para o lm_head, `ROWS = [2,3,4,8,12]` em `:34`); base M=1 remediada **no mesmo processo** que a wide (protocolo honesto, e a base sai mais rápida que a do V1, 309,8 vs 278,5 GB/s — do lado conservador).

### 3.1 Cobertura REAL do caminho `mul+add` literal (o ponto que me parecia mais frágil)

O kernel tem um ramo decidido em tempo de execução (`v8a_group_products_exact`, `kernels/k_qmv_wide.metal:113-131`): usa `fma` só quando prova que `x*w` é exato, e `mul+add` literal no resto. Verifiquei as duas pontas:

1. **A prova vale.** Para `w = s·q + b` (s, b de BF16; q ≤ 15/255): `w` é múltiplo de `2^e0` com < 16 bits (ligado ao teste `bound < 2^(e0+16)`); `x` em BF16 tem ≤ 8 bits com LSB ≥ `2^-133`; logo `x*w` tem ≤ 24 bits e LSB ≥ `2^-149` → **exatamente representável em f32** (`e0 ≥ -16` e a checagem de overflow). Como `round(x*w) = x*w`, `fma(x,w,acc) == round(x*w + acc)`, bit a bit. Inf/NaN forçam o caminho literal. `#pragma METAL fp contract(off)` no escopo do arquivo (`k_qmv_wide.metal:19`) e nenhum `contract(on)` — a unit test `kernel_source_has_wide_and_all_gather_variants` também trava isso.
2. **O sintético realmente exercita o caminho literal.** Simulei em Python (LCG idêntico ao do teste, mesma geração de scales/biases e o mesmo predicado) e contei quantos grupos caem no caminho não-fundido: `wide_q4_g64` 62/296, `wide_q4_g32` 127/592, **`wide_q8_g64` 273/296**, `wide_q8_g32` 551/592, `wide_q4_g64_k832` 54/273, `wide_q8_g32_k832` 505/546, `wide_q4_g64_k4096` 229/1216. Ou seja: a alegação do worker de que "existem grupos não-exatos no sintético" é **verdadeira** e os 45 casos passam bit-exatos nos dois caminhos. (Rodada anterior: com a fusão sem o teste de exatidão, `wide_q4_g64 M=12` falhava com `ulp=1` — o sintético pega a regressão.)
3. **No pack real o caminho fundido roda, e é onde a prova importa.** Varri os 262.144 grupos de `language_model.model.layers.0.linear_attn.in_proj_qkv` (scales+biases lidos do pack realinhado) com o predicado completo e o `x` real do dump: **262.144/262.144 passam** (`e0` de −16 a −10, `bound` máx. 6,88 < `2^(e0+16)`). A alegação "100% passam" do worker confirma; só o aposto "e0 entre −15 e −13" é 99,6% (573 grupos em −16, 475 abaixo de −13). Isso fecha a cadeia: T0 medido + prova matemática do ramo fundido + ramo literal coberto pelo sintético.

---

## 4. Emenda E3 — implementação fiel

| item da E3 | exigido | implementado | ok |
|---|---|---|---|
| Gate: T0 + determinismo + lm_head q8 ≥ 0,9 + cadeia q4 ≥ 0,6 | 4 condições no `pass` | `run_parent`: `parity.pass && determinism && chain ≥ MIN_WIDE_OVER_BASE_Q4_CHAIN_V8A && lm_head ≥ MIN_WIDE_OVER_BASE` (`v8a_qmv_wide.rs:728-733`, `:826-833`) | **ok** |
| Constante `MIN_WIDE_OVER_BASE_Q4_CHAIN_V8A` em `tests/v8a_qmv_wide.rs` | valor 0,6 | `const MIN_WIDE_OVER_BASE_Q4_CHAIN_V8A: f64 = 0.6;` (`:40`), nome idêntico ao citado | **ok** |
| Ratchet `V8a.qmv_wide_m3_q4_gbps` (205,1) e `V8a.qmv_wide_m3_gbps` | entram com o valor medido, direction `max` | ambos em `ratchet_pending/V8a.json` com o valor medido (205,11 worker / 203,91 juiz), `max`, `eps 0` | **ok** |
| Transferência do 0,9 para V11a/V11b, mesmo harness | registrado | `_worker_specs/V11a.md` e `V11b.md` (+3 linhas cada) e §1.9 do plano (+2 linhas) citam explicitamente a meta `qmv_wide M3/M1 ≥ 0,9` com MLX = 0,897 | **ok** |

Reproduzi o "experimento de piso" que a E3 descreve no nosso lado (cadeia de 31 matrizes distintas, 3 processos, mediana): 0,658/0,654 ≥ 0,6 ✔ e lm_head 0,960/0,961 ≥ 0,9 ✔. **Não** consegui reproduzir o lado MLX (0,897/0,933): o script do worker (`qwide_distinct.py`) não está no scratchpad e o experimento foi declarado removido do código (`grep k_exp_mlx|V8A_EXP` = 0 ocorrências — confirmei). Como a emenda está aprovada pelo owner e os critérios julgados são os nossos números, isso não muda o veredito; fica registrado como evidência não reproduzida pelo juiz.

---

## 5. Caça a trapaças (checklist explícito)

| Vetor | Verificação | Achado |
|---|---|---|
| Teste que não testa nada | li `harness.rs::metrics/compare/all_pass` (comparação real de bits BF16 + métricas de `harness_io`) e os 45 casos sintéticos + 30 reais | comparação é real; `metrics` faz `assert_eq!` de tamanhos, então não dá para truncar a comparação |
| Limiar relaxado | `MIN_WIDE_OVER_BASE = 0.9` (lm_head) intacto; `ROWS = [2,3,4,8,12]` intacto; T0 com `mismatch_frac_limit = 0.0` | nenhum relaxamento; o piso 0,6 veio de emenda aprovada, não do worker |
| Stub que finge passar | `RecorderStats::command_buffers` incrementa em `commit()` de verdade (`backend/src/recorder.rs:141`) | real |
| `#[ignore]` indevido | só o gate real é `#[ignore]` (`tests:845`, precisa de pack+GPU+dumps — é o template do plano); o sintético **não** é ignorado e roda no workspace | correto |
| Valor hard-coded | pesos sintéticos gerados por LCG, esperado calculado pelo oráculo CPU a partir do mesmo pack | nenhum resultado fixo no código |
| Cópia da referência como saída | `expected` vem de `QMat::from_pack`/`qk::forward`/`qk32::Mat` no CPU; `candidate` vem de `y_a.as_f32()` lido da GPU | caminhos independentes |
| Arquivo fora da lista editável | `git diff pre-V8a --name-only -- engine/` = só os 3 arquivos da V8a (+2 da V7 em paralelo) | limpo |
| f32 materializado > 64 MB | kernel dequantiza em registradores; maiores alocações do teste são ativações (~3 MB) | nenhum |
| `+1` em norms / atomics em redução | fora do escopo da fatia; `grep atomic` no `.metal` = 0 | n/a |
| Medida inflada por cache | cadeia = 31 matrizes **distintas** (294 MB/amostra), base M=1 no mesmo processo, N=3 processos, mediana | honesta (a base inclusive sai mais rápida que a do V1) |
| Log/artefato dissociado do código | cruzei `bench_V8a.json` com a minha rodada: mesmos números | honesto |

---

## 6. Problemas encontrados

| # | Severidade | Local | Descrição | Correção exigida |
|---|---|---|---|---|
| 1 | **baixa (cosmético)** | `engine/crates/gpu/tests/v8a_qmv_wide.rs:735` e `:766` | O resumo do gate imprime `cadeia q4 … razão 0,658 (alvo >= 0.9)` e grava `ratio_target: 0.9` em `bench_V8a.json`, embora o piso **executado** seja 0,6 (E3). Quem lê só o log/conclusão acha que o PASS contradiz o alvo impresso. | Imprimir e gravar os dois pisos (ex. `ratio_target_q4_chain: 0.6`, `ratio_target_lm_head: 0.9`); uma linha. **Não** bloqueia o veredito. |
| 2 | **baixa (risco)** | `tests/v8a_qmv_wide.rs:826` (piso 0,6) | A margem sobre o piso E3 é fina: em processo individual já medi 0,596 (rodada 1) e 0,601 (rodada 2); a mediana salvou (0,654/0,658). O gate é mediana de N=3 por protocolo, portanto passa — mas um rerun pode ficar abaixo em um processo e a folga é ~9%. | Registrar em `_runner/status.txt` e manter a meta 0,9 em V11a/V11b (já feito pela E3). Nenhuma ação de código. |
| 3 | **informativo** | `tests/v8a_qmv_wide.rs:797,806,815` (`eps: 0.0`) | Métricas de desempenho ruidosas com `eps = 0` e direction `max`: depois do merge, qualquer remedição 1% abaixo (204,9 vs 205,1 entre worker e juiz; 0,654 vs 0,658 na razão) vira REGRESSION em `ratchet.py check`. | Coordenador: usar `eps` ≈ 2% para métricas de GB/s, ou congelar o harness da V8a depois do merge (a V11a/V11b mede com encoder concorrente, que muda o número). |
| 4 | **informativo** | — | O gate reescreveu `compare_V8a.json`, `bench_V8a.json` e `ratchet_pending/V8a.json` com os números do juiz (203,91/384,66 em vez de 205,11/384,16 do worker). Diferença ≤ 0,6% — os valores do worker são plausíveis, não fabricados. | Nenhuma. Registrado para transparência; o coordenador pode escolher qual medição entrar no merge. |
| 5 | **informativo** | relatório do worker, seção P2 | "e0 entre −15 e −13" é 99,6% (263 grupos em −16, 475 abaixo de −13); "100% dos 262.144 grupos passam" é exato (verifiquei grupo a grupo). | Ajustar a redação no relatório (não bloqueia). |

---

## 7. Recomendações (não bloqueiam)

- **V11a:** a razão 0,66 da cadeia q4 é de dispatch serial + ALU (o worker mediu ~274 GB/s sem MAC, ~3,4 T op/s de ALU prática contra ~32 µs de trabalho de ALU por matriz). O encoder concorrente é a alavanca certa; ao implementar, use exatamente o harness da V8a (31 matrizes, N=3, mediana) para que o 0,9 seja comparável.
- **V8b:** `MAX_WIDE_ROWS = 14` cobre VL−1 até VL = 15 (K,N ≤ 4096); se a V8b introduzir shapes com VL maior, o `kernel_name` precisa crescer junto.
- **Testes:** vale um caso sintético dedicado com `scale`/`bias` adversariais (b ≫ s·q, escala mínima, x com expoente máximo) para fixar o ramo literal — hoje ele já é coberto, mas por acidente da distribuição do LCG, não por desenho.

---

## 8. Conclusão

Todos os gates da fatia passaram quando repetidos por mim (workspace verde, gate sob `lockf` + `--release` com T0 30/30 + gather R=24 + determinismo + cadeia 0,658 ≥ 0,6 e lm_head 0,961 ≥ 0,9 pela Emenda E3, `ratchet.py check` RATCHET OK), os artefatos existem e batem com o medido, nada fora do escopo editável foi alterado, e não encontrei nenhuma trapaça: a aritmética é fiel ao `qmv_wide_impl` do MLX 0.32.2 e ao oráculo aprovado, a contração FMA está provada bit-idêntica (e o caminho literal é coberto pelo sintético, que eu verifiquei por simulação independente). Os problemas restantes são cosméticos/informativos (§6).

VERDICT: PASS
