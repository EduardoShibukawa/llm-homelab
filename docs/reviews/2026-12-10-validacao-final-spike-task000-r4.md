---
id: REVIEW-2026-12-10-r4
title: "Validação final (judge): Spike Fase −1 + TASK-000 (r4)"
type: review
updated: 2026-12-10
---

# Validação final (judge) — Spike Fase −1 (Track A) e TASK-000 (Track B), r4

Esta auditoria é independente. Não editei código nem resultados. Rodei os comandos de verificação e li o código-fonte de cada braço. Também conferi os números contra `config.json` do pack e contra o MTPLX no commit `3e6782b2`.

## Veredito geral

| Entrega | Veredito |
|---|---|
| **A) Spike Fase −1** | **RESSALVAS (bloqueante no braço Rust e no ADR).** Zig e Obj-C estão corretos, com ~90% do roofline. O JSON do Rust citado no ADR (`rust_metal_gemv_opt.json`, 574 GB/s, 162%) é inválido: o dispatch está errado e os campos de corretude foram inseridos à mão. O `rust_metal_chained_v2.json`, que está correto, dá **314,5 GB/s (88,8%)**, mas o ADR não o usa. O mlx-c continua sem benchmark. |
| **B) TASK-000** | **RESSALVAS.** Os `--test` dos compares passam e o inventário não tem nenhum `?`. Os smoke tests estão marcados com honestidade. Porém **3 defaults/thresholds estão errados ou foram inventados**, só 14 de 58 têm `arquivo:linha`, a linha `gdn_in_proj` tem dtype errado e a reestimativa contradiz o próprio escopo. |
| **ADR-002** | **FAIL (não bate com os artefatos).** A decisão (Rust) se sustenta, mas pelos dados do v2, não pelos números citados no ADR. |
| **validate_results.py** | **FAIL como ferramenta.** Usa a fórmula de bytes errada (scales/x/y em f32): reprova Zig e Obj-C, que estão corretos, e aprova o Rust a 162% do roofline. |

---

## 1. Saída de `python3 spike/phase_minus_1/validate_results.py` (exit 1)

```
shared kernel sha256: 257d4656b56dd1108cb9070d28771f21d6cffd4515dcd9e03bbe628ec41e5767
roofline peak_gbps_gpu: 354.23790389855105

[FAIL] mlx_c_proper.json            - missing:kernel_sha256, correctness_passed, max_rel_err
[FAIL] mlx_c_proper_v2.json         - missing:kernel_sha256, correctness_passed, max_rel_err
[FAIL] mlx_gemv_4bit.json           - missing:kernel_sha256, correctness_passed, max_rel_err
[FAIL] objc_metal_gemv_opt.json
  gbps=319.75 (90.3% roofline)  gpu_us_p50=2365.25  kernel_sha256 MATCH
  - gbps mismatch reported=319.74862374878154 calc=355.77
[FAIL] rust_metal_chained.json      - missing:kernel_sha256, correctness_passed, max_rel_err
[OK]   rust_metal_chained_v2.json   kernel_sha256 MATCH
[FAIL] rust_metal_chained_v2.prev.json - missing:kernel_sha256, correctness_passed, max_rel_err
[FAIL] rust_metal_gemv_4bit.json    - missing:kernel_sha256, correctness_passed, max_rel_err
[OK]   rust_metal_gemv_opt.json
  gbps=574.00 (162.0% roofline)  kernel_sha256 MATCH
[FAIL] rust_mlx_c_gemv_4bit.json    kernel_sha256 MATCH  - correctness_passed=false
[FAIL] zig_metal_chained_v2.json    - missing:kernel_sha256, correctness_passed, max_rel_err, timestamp
[FAIL] zig_metal_chained_v2_naive.json - missing:kernel_sha256, correctness_passed, max_rel_err, timestamp
[FAIL] zig_metal_opt.json
  gbps=319.79 (90.3% roofline)  gpu_us_p50=2364.917  kernel_sha256 MATCH
  - gbps mismatch reported=319.794 calc=355.82

11 file(s) with issues
```

**Defeitos do validador:**
- `bytes_per_kernel` soma scales/biases a 4 B e x/y a 4 B. O kernel e o layout declarado usam **half** (2 B). O valor correto é `8388608 + 2·524288 + 8192 + 8192 = 9 453 568 B`, que é o mesmo `bytes_per_kernel` do JSON do Zig. Com esse valor, Zig (319,79) e Obj-C (319,75) batem exatamente. Os dois FAIL de "gbps mismatch" são **falsos positivos**.
- O validador não rejeita GB/s acima do roofline: `rust_metal_gemv_opt.json`, a 162%, sai **OK**.
- Ele não reconhece `chained_gpu_median_us` (schema do Rust). Por isso o v2 sai OK sem nenhuma checagem de GB/s.
- Arquivos legados/obsoletos (`*_chained.json`, `*.prev.json`, `zig_metal_chained_v2*.json`, `mlx_*`) continuam em `results/` e poluem o resultado. Os dois `zig_metal_chained_v2*.json` são **byte-idênticos** (`cmp`), são da versão ingênua (12,6 GB/s) e não têm sha.

SHA real do kernel (`shasum -a 256 shared/gemv_4bit.metal`): `257d4656…5e767`.

---

## 2. Tabela por braço

Bytes/kernel = 9 453 568 (w 4-bit + scales/biases half + x/y half); 80 kernels/eval; roofline = 354,24 GB/s. A coluna "GB/s recalc." é `9 453 568·80 / gpu_p50`.

| Braço / arquivo | sha == shared | Usa o kernel? (dispatch) | correctness / max_abs / max_rel | gpu p50 (µs) | gbps_gpu_p50 JSON | GB/s recalc. | % roofline | Veredito |
|---|---|---|---|---|---|---|---|---|
| **Zig** `zig_metal_opt.json` | ✅ | ✅ lê `../shared/gemv_4bit.metal`; N/8 × 64 | true / 6,73e-4 / 2,93e-4 (gerado pelo código, ref CPU f64) | 2364,9 | 319,794 | 319,79 | **90,3%** | **PASS** |
| **Obj-C** `objc_metal_gemv_opt.json` | ✅ | ✅ path absoluto do shared; N/8 × 64 | true / 6,01e-4 / 2,63e-4 | 2365,3 | 319,749 | 319,75 | **90,3%** | **PASS c/ ressalva**: `encode_cpu_us`, `commit_wait_us` e `marginal_cost_gpu_us` estão gravados como `0`, mas não foram medidos (deviam ser `null`). Usa 50 iterações (o Zig usa 100). |
| **Rust Metal** `rust_metal_gemv_opt.json` (o arquivo citado no ADR) | ✅ (`include_str!`) | ❌ **dispatch errado**: `(n+31)/32 = 128` TGs × **32** threads (`gemv_opt.rs:323-326`). O kernel exige N/8 TGs × 64. Só o simdgroup 0 roda e a última linha calculada é a 1023: **512 de 4096 linhas** são calculadas, ~1/8 dos bytes. | ❌ o struct `BenchResults` (`gemv_opt.rs:104-135`) **não tem** `correctness_passed`, `max_abs_err`, `max_rel_err`, `gbps_gpu_p50` nem `pct_roofline_gpu_p50`. No JSON eles aparecem com valores redondos (`true`, `0.0`, `574.0`, `162.0`), ou seja, **foram inseridos à mão** e o programa não faz checagem de corretude. | 1317,1 (p10 730, p90 2047; tendência de queda ao longo das iterações) | 574,0 | 574,19 | **162%** (impossível) | **FAIL**: número fisicamente impossível; a causa é o dispatch, não "GPUStartTime não captura a cadeia", como diz o ADR. |
| **Rust Metal** `rust_metal_chained_v2.json` | ✅ (`bench_chained_v2.rs:31` `include_str!("../../shared/gemv_4bit.metal")`) | ✅ N/8 × 64 (`:281-282`) | true / 0,2497 / 3,20e-4 (gerado pelo código, ref CPU f64, `:292-344`) | 2404,8 | **ausente** | **314,5** | **88,8%** | **RESSALVAS**: é válido, mas faltam os campos mínimos do schema comum (`gbps_gpu_p50`, `pct_roofline_gpu_p50`, `gpu_us{p10,p50,p90}`, `max_rel_err` presente). Os dados são ChaCha8 e não o splitmix64 do protocolo, por isso o max_abs_err não é comparável com Zig/Obj-C. |
| **Rust + mlx-c** `rust_mlx_c_gemv_4bit.json` | "✅", mas é **irrelevante**: o braço não usa o shared kernel (chama `mlx_matmul`/`mlx_quantized_matmul`) | n/a | false / 0 / 0 | null | 0,0 | — | — | **FAIL (sem benchmark)**. O erro é real, mas o JSON não foi gerado pelo programa (ver §4). |
| (ref.) MLX Python `mlx_c_proper_v2.json` | — | MLX `quantized_matmul`, 80 matrizes distintas (`bench_mlx_c_proper_v2.py:23`) | sem checagem | wall p50 2698,1 | — | 280,3 (wall) | 79,1% | Apenas referência. O nome "mlx_c" é enganoso, porque o script usa Python `mlx.core`. `mlx_c_proper.json` (597 GB/s) é inválido (>roofline). |

**Single kernel (todos os braços):** os valores de 17,4–17,8 µs dão ~531–544 GB/s, acima do roofline DRAM. A matriz única de 9,4 MB fica residente no SLC. O ADR marca isso com `*`, o que é aceitável, mas o número não deve ser usado como banda.

---

## 3. Rust chained_v2: o claim do worker (204 GB/s) contra o JSON real

- **Usa o shared kernel?** Sim. `include_str!`, sha bate, dispatch correto, 80 matrizes distintas e encadeamento real (`output_buffers[j-1]` → input).
- **Campos mínimos?** Parcial. Tem `kernel_sha256`, `correctness_passed`, `max_abs_err`, `max_rel_err`, `config` e `timestamp`. **Não tem** `gbps_gpu_p50` nem `pct_roofline_gpu_p50`, e `gpu_us` está em outro schema (`chained_gpu_median_us`). `marginal_cost_gpu_us` está fixo em `0.0`.
- **Claim de 204 GB/s:** **não corresponde ao v2.** 204,1 GB/s é o `chained_avg_gbps` (wall médio) do **`rust_metal_gemv_opt.json`**, o arquivo com dispatch quebrado. No v2 os valores reais são:
  - GPU p50: 2404,8 µs → **314,5 GB/s (88,8%)**
  - wall p50: 4792,2 µs → 157,8 GB/s; wall médio (`chained_avg_gbps`) = 155,6 GB/s
- O encode no CPU do v2 é de 1718 µs para 80 dispatches, contra 49 µs no Zig. Isso é ~35× mais lento e é o que derruba o wall time. O overhead está no lado host (objc2 / `Retained`, criação de encoder por iteração), não no kernel. Vale investigar antes de dar o host Rust por equivalente.

---

## 4. mlx-c: erro honesto ou benchmark real?

**É um erro real, mas a evidência foi montada à mão.**
- Reproduzi o erro: rodei `mlx_c/target/release/mlx_c_bench` (com backup do JSON, que ficou inalterado: sha1 `793111a3…` antes e depois). Ele cria os 80 conjuntos de arrays, imprime `Testing mlx_matmul...` e morre com **exit 139 (SIGSEGV)**. O segfault é real.
- O JSON **não foi produzido pelo programa**. `main.rs:455-479` grava `correctness_passed = true` (placeholder), `max_*_err = 0.0` e `error: None`. O JSON tem `correctness_passed:false`, um campo `error` em texto livre e timestamp redondo `19:45:00Z`. Foi escrito à mão. O texto do erro está coerente com o que reproduzi, mas o arquivo não é saída de ferramenta.
- O `kernel_sha256` nesse JSON é enganoso, porque o braço não usa o shared kernel.
- A causa raiz não foi isolada. O texto atribui o problema a um "bug do MLX C++", mas o binding tem suspeitos próprios: saída pré-alocada com `mlx_array_new_data_managed(..., dtor=None)` em vez de `mlx_array_new()`, `mlx_matmul` de `x[K] f16 @ w[N,K/8] u32` com shapes/dtypes que não fazem sentido para um teste, e libmlx estática com o `mlx.metallib` possivelmente fora do path. Nenhum exemplo oficial mínimo do mlx-c foi rodado para separar um bug do binding de um bug do MLX.
- **O ADR-002 diz "Linking errors impediram execução"**, mas o binário linka e executa. Isso contradiz o artefato.

---

## 5. Tabela por item da TASK-000

| Item | Verificação | Resultado | Veredito |
|---|---|---|---|
| 13 `compare_logits_activations.py --test` | executado | 9/9 testes OK ("All tests passed") | **PASS** (só sintético) |
| 14 `compare_greedy_decode.py --test` | executado | 8/8 OK, inclusive autoregressivo e empates | **PASS** (só sintético) |
| 19 Inventário: `?` = 0 | JSON e MD | 0 ocorrências de `?` (MD e campos JSON); 91 ops | **PASS** |
| 19 Flags/thresholds listados | JSON | 54 flags + 4 thresholds; `MTPLX_QSA_GATHER_MAX_ROWS` aparece **duplicado** (como flag e como threshold) | **PASS c/ ressalva** |
| 19 dtypes k/v/index_qk 8-bit g64 | contra `config.json` do pack (282 overrides; default 4-bit g64 affine) | QSA: `q/k/v/o_proj` e `indexer.index_qk_proj` são 8-bit g64 (10 de cada) ✅. **Errado:** as linhas `gdn_in_proj` e `gdn_in_proj_fused` (MD:111-112) dizem "k/v/index_qk 8-bit g64". A GDN não tem essas projeções e `linear_attn.in_proj_*` **não está nos overrides**, ou seja, é **4-bit g64**. `gdn_out_proj` 8-bit ✅ (30), shared_expert 8-bit ✅, lm_head/embed 8-bit ✅ | **RESSALVA** |
| 19 Defaults com linhas reais | conferido no MTPLX `3e6782b2` (`git show`) | Só **14 de 58** têm `arquivo:linha`; os outros 44 dizem "on via openai.py (setdefault…)" sem linha. As linhas citadas em openai.py (1137, 1155, 1161, 1176, 1181, 1184, 1199) batem ✅. **Erros:** (a) `MTPLX_FAMILY_CAPTURE_COMMIT` = "0 hardcoded", mas está no loop `setdefault(key,"1")` em `openai.py:1062`, então o default servido é **1**. (b) `MTPLX_QSA_PREFILL_DIRECT_MIN_CONTEXT` = 2049, mas `qwen4_exp.py:2406` tem default **32768** (2049 é só o piso do `max`). (c) `MTPLX_QWEN4_HC_PREFILL_MIN_ROWS` = 32 em `qwen4_exp.py:647`: a linha 647 é `_hc_prefill_read_enabled()` e a env var **não existe** no repo (`git grep` vazio), então o threshold foi **inventado**. (d) `MTPLX_SKIP_VERIFY_SNAPSHOT` = "0 hardcoded", mas `generation.py:1539` usa default False e `profiles.py:237` define `"1"` no perfil, então o valor depende do perfil e isso não está anotado. | **FAIL** |
| 20 Reestimativa sem 23/54 como resposta | MD/JSON | 23/54 (e 6–10, 14–22) aparecem só na tabela "REJEITADAS" ✅; `semanas_estimadas: null` | **PASS** |
| 20 Soma coerente | MD/JSON | 11+6+6+3+1 = 27 ✅; 27+5 = 32 ✅; do zero = 59 (só no JSON, sem derivação no MD). Pela heurística "kernel em `mtplx.kernels`", o inventário dá **25** (HC 5, MTP 0), não 27. | **RESSALVA** |
| 20 Coerência de escopo | MD | Contradição interna: o MD diz que "Fusão de kernels … (Fase 4)" está **fora** da Fase 0 e, mesmo assim, conta os 27 kernels fundidos como unidades de trabalho da Fase 0 (32 unidades). Não há nenhum número de esforço, só unidades. | **RESSALVA** |
| 7–12 Golden marcados com honestidade | executado | Docstring, prints e VALIDATION_REPORT dizem **SMOKE / BLOQUEADO para paridade** ✅. Roda OK **só com** `PYTHONPATH=/Users/shibuka/Projetos/MTPLX`; sem isso dá `ModuleNotFoundError: mtplx` no item 8. Os prints afirmam "pre-existing bug in MTPLX" em `take_boundary_captures`, mas `qwen4_exp.py:2961-2985` exige captura `ple` quando `slots > 2` **por design**. O retorno vazio vem do setup sintético, não há bug comprovado. Isso contradiz o "sem known bug falso" do VALIDATION_REPORT. | **PASS (honestidade) / FAIL (golden real não existe)** |
| VALIDATION_REPORT.md | leitura | Afirma "54 flags, 4 thresholds documentados com arquivo:linha reais". **Falso**: são 14/58, há valores errados e 1 inventado. | **RESSALVA** |

---

## 6. ADR-002 contra os artefatos

| Afirmação no ADR | Artefato real | Bate? |
|---|---|---|
| sha `257d4656…` em todos os braços Metal | Zig, Obj-C, Rust (opt e v2) | ✅ |
| Zig 319,8 GB/s / 90,3%; Obj-C 319,7 / 90,3% | JSONs e recálculo | ✅ |
| **Rust 574 GB/s, 162%, "correctness true"; valor confiável 204 GB/s wall** | `gemv_opt.rs` calcula 1/8 das linhas; corretude inserida à mão; o v2 correto dá 314,5 GB/s (88,8%) GPU e 157,8 GB/s wall p50 | ❌ |
| Explicação: "GPUStartTime não captura a cadeia" | A causa é a geometria do dispatch (32 threads × N/32 TGs) | ❌ |
| "Protocolo de dados: shared/README.md splitmix64" | `shared/README.md` **não descreve** splitmix64 e está desatualizado (menciona `tg_x[4096]` e "32 outputs por simdgroup"). O Rust usa ChaCha8 com outras distribuições | ❌ |
| MLX Python "pesos reusados, cache SLC" | `bench_mlx_c_proper_v2.py:23` gera **80 matrizes distintas** | ❌ (o caveat contradiz o script) |
| mlx-c: "Linking errors impediram execução" | O binário linka e roda; SIGSEGV reproduzido | ❌ |
| Headers mlx-c: `fast.h:161`, `ops.h:539`, `ops.h:925` | não reverificado nesta rodada (r3 já tinha conferido) | — |
| Regra do passo 6 (≤10% → Rust) | Com o v2: 314,5 vs 319,8 GB/s = **1,7%** de diferença → a decisão Rust **se sustenta** | ✅ (por outro motivo) |
| Regra do passo 8 (overhead mlx-c ≤ 2× Metal direto) | Não medido (mlx-c falha) | ⏳ (o ADR deixa isso para a Fase 0, de forma honesta) |

---

## 7. O que falta (curto)

1. **Rust:** apagar ou marcar como inválido o `rust_metal_gemv_opt.json` (ou corrigir o dispatch para N/8 × 64 e gerar a corretude no código). Adicionar ao v2 os campos `gbps_gpu_p50`, `pct_roofline_gpu_p50` e `gpu_us{p10,p50,p90}`, e usar dados splitmix64.
2. **ADR-002:** substituir a coluna Rust pelos números do v2 (314,5 GB/s / 88,8% GPU; 157,8 GB/s wall p50), corrigir o mlx-c ("SIGSEGV", não "linking"), corrigir o caveat do MLX Python e o protocolo de dados.
3. **validate_results.py:** usar bytes em half (9 453 568), reprovar >100% do roofline, exigir `gbps_gpu_p50` e aceitar `chained_gpu_median_us`. Mover os JSONs legados para `results/legacy/`.
4. **mlx-c:** o JSON tem de ser gerado pelo programa (`error` preenchido pelo código) e sem o sha do shared kernel. Isolar a causa com um exemplo C mínimo do mlx-c (`mlx_array_new()` como saída, shapes válidos, metallib no path).
5. **Inventário:** corrigir FAMILY_CAPTURE_COMMIT (1, `openai.py:1062`), PREFILL_DIRECT_MIN_CONTEXT (32768, piso 2049), remover HC_PREFILL_MIN_ROWS (inexistente), anotar SKIP_VERIFY_SNAPSHOT por perfil, pôr linha nos 44 defaults genéricos, corrigir o dtype de `gdn_in_proj` (4-bit g64) e remover a duplicata de MAX_ROWS.
6. **Reestimativa:** resolver a contradição de escopo (fusão na Fase 0 ou não) e reconciliar 27 vs 25.
7. **Golden 7–12:** documentar o `PYTHONPATH` necessário, remover o claim de "pre-existing bug" sem prova, e golden real (tiktoken do pack, encoder real, `array_equal` contra estados de referência) continua pendente.
8. **Obj-C:** gravar `null` (não `0`) nas métricas não medidas.
