# Juiz V5b — GDN: delta-rule scan, gated norm, bloco completo

Modelo juiz: nvidia/stepfun-ai/step-5-preview

Data: 2026-12-12 (sessão 21:30–22:0x, M3 Max, na tomada, ociosa exceto pela sessão do juiz V4b#2 que dividiu a máquina).
Escopo: `docs/reviews/2026-12-12-plano-v1-fatias.md` §2 + seção "### V5b" + §4 + correções JV1 (P1–P4, já aplicadas pelo coordenador); spec `docs/tasks/_worker_specs/V5b.md` e `_worker_specs/COMMON.md`. Nenhum arquivo além deste relatório foi editado por mim; git somente leitura; nada de commit/checkout/reset; `/Users/shibuka/Projetos/mtplx` intocado.

**Estado entregue:** HEAD = `2f657d6` (V6 PASS). O commit `216098d` (rotulado "V7 PASS") é o que trouxe o código da V5b (`blk_gdn.rs`, `k_gdn_rec.metal`, `tests/v5b_gdn_block.rs`). Worktree ainda carrega edições **não commitadas e inacabadas** do worker V5b (`k_gdn_rec.metal`, `blk_gdn.rs`, `v5b_gdn_block.rs`) — a sessão do worker (`_logs/V5b-worker-182959.log`) morreu com erros HTTP 503 consecutivos ("router policy … max_wait_ms limit reached") durante uma limpeza cosmética do código:

```
# worker V5b exit=0 end Sat Dec 12 21:30:17 -03 2026
```

O relatório do worker (`docs/tasks/_worker_reports/V5b.md`) **não existe**, e os artefatos `compare_V5b.json` / `bench_V5b.json` / `ratchet_pending/V5b.json` **não existiam** quando comecei (só passaram a existir porque eu rodei o gate). Julgo, portanto, o estado real do workspace.

---

## 1. Comandos rodados por mim (com saídas)

### 1.1 `cargo test --workspace` (item obrigatório do gate, §2) — **FALHA**

```
$ cd engine && cargo test --workspace
...
---- blk_gdn::tests::source_contains_every_stage_and_keeps_state_f32 stdout ----
thread 'blk_gdn::tests::source_contains_every_stage_and_keeps_state_f32' panicked at crates/gpu/src/blk_gdn.rs:642:9:
assertion failed: !REC_KERNEL_SOURCE.contains("atomic")

failures:
    blk_gdn::tests::source_contains_every_stage_and_keeps_state_f32
test result: FAILED. 66 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.08s
error: test failed, to rerun pass `-p gpu --lib`
```

Reexecução com `--no-fail-fast`: **esta é a ÚNICA falha de todo o workspace** (todas as outras suítes, inclusive das fatias V4b/V6/V7 em andamento, passaram). Atribuição: a falha está em arquivo da própria V5b (`engine/crates/gpu/src/blk_gdn.rs`), e tanto o teste quanto a string que o quebra vieram no commit `216098d`, que carregou o código da V5b — confirmei em `git show HEAD:engine/crates/gpu/src/blk_gdn.rs` (linha 604, assertiva idêntica) e `git show HEAD:engine/crates/gpu/kernels/k_gdn_rec.metal` (linha 8). A edição não commitada do worker não é a causa: ela não toca nem a assertiva nem o comentário.

Causa raiz: falso-positivo de substring. A assertiva `!REC_KERNEL_SOURCE.contains("atomic")` (blk_gdn.rs:642) casa com a palavra **"atomics"** dentro do comentário do kernel em `k_gdn_rec.metal:8`: "…no cross-time parallelism, atomics or global barrier is needed". Não há nenhuma operação atômica no kernel (conferido: `grep -n "atomic_" k_gdn_rec.metal` → vazio; a redução é `simd_sum` xor, uma por simdgroup).

Impacto colateral: enquanto isso não é corrigido, **`cargo test --workspace` fica vermelho para qualquer fatia** do workspace (V9, V10, …), não só para a V5b.

### 1.2 Gate da fatia sob lock (rodei 2×, protocolo §2)

```
$ cd engine
$ export LLMH_PACK=$HOME/.cache/llm-homelab/pack-aligned LLMH_DUMPS=$HOME/.cache/llm-homelab/dumps/v2
$ lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test v5b_gdn_block v5b_gdn_block_gate -- --exact --ignored --nocapture
```

Rodada 1 (EXIT=0, 129 s):

```
=== V5b gate (N=3 processos, mediana) ===
30 camadas × 156 passos; state156=1.462774e-7 (lim 1.0e-4)
bloco×CPU=1.455366e-3 (lim 2.0e-3); bloco×MLX=8.264695e-3 (lim 1.0e-2)
decode=217.687 µs/camada; AC=true; determinismo=true; comparações=14101
V5b gate: PASS
{"layer":0,"steps":156,"state_step_worst_rel_l2":6.302768108269165e-8,"state_rel_l2_156":3.4741145302484515e-8,"block_worst_rel_l2_vs_cpu":0.00009991570737880376,"conv_worst_rel_l2":1.3941163181005579e-9,"pass":true}
{"layer":2,"steps":156,...,"block_worst_rel_l2_vs_cpu":0.0010039826502524054,...}
{"layer":29,"steps":156,...,"block_worst_rel_l2_vs_cpu":0.0014553661818241697,...}   # pior camada
{"test":"V5b.p3.determinism","steps":12,"bit_identical":true,"pass":true}
V5b bench layer 0: 322.250 µs GPU p50/decode; weights=23208320 B, live state=2195456 B
```

Rodada 2 (EXIT=0, 129 s): paridade **bit-a-bit reproduzida** (state156=1.462774e-7, bloco×CPU=1.455366e-3, bloco×MLX=8.264695e-3, determinismo=true); apenas o tempo variou: `decode=353.792 µs/camada` (a sessão do juiz V4b#2 estava na máquina).

Testes não-ignorados da fatia:

```
$ LLMH_PACK=... cargo test --release -p gpu --test v5b_gdn_block
running 3 tests
test v5b_gdn_block_gate ... ignored, requires aligned pack, GPU and v2 dumps; run under lockf with --ignored
test bad_shapes_fail_before_dispatch ... ok
test synthetic_widths_match_the_cpu_oracle ... ok
```

### 1.3 Ratchet

```
$ python3 docs/tasks/_runner/ratchet.py check
...
V2b.moe.rel_l2_vs_cpu                    best[05f31e0b530b]=0.000174485  now=0.000174485      ok
V6.ple_decode_us                         best[05f31e0b530b]=534.708     now=534.708           ok
RATCHET OK
```

---

## 2. Critérios de aceite (medidos por mim)

| # | Critério (plano §3 V5b / §2) | Limite | Medido | Ok? |
|---|---|---|---:|---|
| 1 | Estado recorrente em T2 por passo, 30 camadas GDN × 156 passos (P3, teacher-forced) | rel_l2 ≤ 1e-5 | pior passo 1,5501e-7 (4.681 linhas `rec_state`) | ✅ |
| 2 | Estado depois de 156 passos (P3) | rel_l2 ≤ 1e-4 | 1,462774e-7 (máx. sobre 30 camadas) | ✅ |
| 3 | Saída do bloco GPU × CPU `Bf16Emu` (teacher-forced P3, decode linha a linha) | rel_l2 ≤ 2e-3 | 1,455366e-3 (pior: camada 29; 4.680 linhas) | ✅ (margem de só 27% — ver observação O1) |
| 4 | GDN × MLX abaixo do limiar da S3c: recorrência isolada `rec_state` | ≤ 1e-4 | 2,0055e-7 (camadas 0 e 2) | ✅ |
| 5 | GDN × MLX: `gdn_y` isolado | ≤ 1e-2 | 7,7701e-6 | ✅ |
| 6 | GDN × MLX: bloco `gdn_out` (prefill 23 linhas e decode) | ≤ 1e-2 | 8,2647e-3 | ✅ |
| 7 | GDN × MLX: `conv_state` do bloco | ≤ 1e-2 | 5,7172e-3 | ✅ |
| 8 | Determinismo (2 execuções bit-idênticas) | bit-idêntico | `bit_identical:true` (12 passos: saídas + conv + rec, T0 mismatch 0) e métricas reproduzidas entre minhas 2 rodadas | ✅ |
| 9 | Tempo por camada registrado | (sem limite) | 217,7 µs (rodada 1) / 353,8 µs (rodada 2) por decode, GPU p50, N=3 processos × 20 amostras, 3 warmups, AC=true | ✅ (ruidoso, ver P5) |
| 10 | `cargo test --workspace` verde | verde | **VERMELHO** (1 falha, arquivo da V5b) | ❌ |
| 11 | `ratchet.py check` sem REGRESSION | OK | RATCHET OK | ✅ |
| 12 | Métricas novas em `ratchet_pending/V5b.json` (existem e batem com o medido) | — | `V5b.gdn_decode_layer_us` (min) e `V5b.gdn.state_rel_l2_156` (min) presentes; `state_rel_l2_156=1.462774e-7` bate com o medido; `gdn_decode_layer_us=353,79` é o valor da minha 2ª rodada (a 1ª mediu 217,69) | ✅ (com ressalva P5) |
| 13 | Artefatos `compare_V5b.json` / `bench_V5b.json` | — | Criados por mim (não existiam antes): 14.101 comparações, 2.588.114.944 elementos, `pass:true`, 0 linhas `pass:false` | ⚠️ (ver P2) |
| 14 | Estado guardado em f32 (não bf16); recorrência não paralelizada no tempo no decode | — | `GdnStateGpu` em f32 (`device float* state`); um simdgroup por (head,dv) percorre as linhas em ordem; 1 dispatch | ✅ |
| 15 | Sem atomics em redução | — | `simd_sum` xor; nenhuma `atomic_*` (a palavra "atomic" só aparece em comentário) | ✅ |
| 16 | Só arquivos editáveis alterados | 3 arquivos | Worktree: apenas `k_gdn_rec.metal`, `blk_gdn.rs`, `v5b_gdn_block.rs` (V5b); `k_gdn.rs`, `k_gdn_pre.metal`, `v5a_gdn_pre.rs` (V5a) sem diff após `pre-V5a`; as demais modificações do worktree são da V4b#2 | ✅ |
| 17 | API de checkpoint pronta para a V14 (`ckpt: Option<BufView>`) | — | `forward(..., rows, ckpt)` + `k_gdn_conv_checkpoints`/`k_gdn_recurrence` gravando `[conv \| rec]` por linha; exercitada nos sintéticos larguras 1..4 (conv T0 exato; rec T2 ≤ 1,96e-6) | ✅ |

Anti-fraude, verificado: os limiares do teste são **exatamente** os do plano/S3c (T2 1e-5/1e-4; bloco 2e-3; MLX 1e-2 e rec 1e-4) — nada relaxado; as comparações são reais (GPU por dispatches Metal, oráculo CPU e dumps MLX independentes; as linhas ×MLX têm `mismatch_frac` até 0,80, o que descarta cópia da referência como saída); nenhum `#[ignore]` indevido (só o gate de pack real, como manda o template); nenhum valor de referência embutido; sem stubs; `f32` materializado máximo no teste é a entrada P3 de uma camada (~5 MB), muito abaixo de 64 MB.

---

## 3. Problemas encontrados

| ID | Sev. | Arquivo:linha | Problema | Correção exigida |
|---|---|---|---|---|
| P1 | **Bloqueador (gate)** | `engine/crates/gpu/src/blk_gdn.rs:642` + `engine/crates/gpu/kernels/k_gdn_rec.metal:8` | `cargo test --workspace` vermelho: a assertiva anti-atomics `!REC_KERNEL_SOURCE.contains("atomic")** casa com a palavra "atomics" do comentário do kernel. Ambos vieram no commit `216098d` (código da V5b) e falham também em HEAD. | Corrigir a assertiva para algo exato (regex/`contains("atomic_fetch")`/`contains("atomic_add")` etc.) **ou** reescrever o comentário sem a substring "atomic" (ex.: "no cross-time parallelism and no global barrier"). É um gate binário do template §2. |
| P2 | **Bloqueador (processo)** | `docs/tasks/_worker_reports/V5b.md` (inexistente) | O worker nunca escreveu o relatório: a sessão morreu com 503 consecutivos da NVIDIA durante uma limpeza cosmética e não rodou o gate final — os 3 artefatos (`compare_V5b.json`, `bench_V5b.json`, `ratchet_pending/V5b.json`) só passaram a existir porque eu os gerei. O worktree ficou com edição não commitada inacabada. | Rodada de correção: worker aplica o fix de P1, termina a limpeza (P3/P4), roda o gate completo e escreve o relatório (o driver depois commita `V5b PASS`). |
| P3 | Médio | `engine/crates/gpu/src/blk_gdn.rs:198-199` | Trabalho duplicado no caminho do bloco: chama `k_gdn::split_l2norm` (V5a) e em seguida `l2norm_precise`, que sobrescreve `q_l2/q/k` a cada passo (o `v` da V5a é o único reaproveitado). O próprio log do worker registra a intenção de eliminar a duplicação ("I call both original and precise, original needed v"), não executada. | Fundir em um kernel só (precise rsqrt + cópia de `v`) ou documentar por que as duas chamadas são necessárias; hoje é dispatch extra por passo sem necessidade. |
| P4 | Baixo | `engine/crates/gpu/kernels/k_gdn_rec.metal:120-137` | Lixo de depuração em código de produção: `k_gdn_compute_g_precise` ainda escreve 4 saídas alternativas não usadas (`alt_exp`, `alt_pexp2`, `alt_exp2`, `alt_df`), consumindo largura de banda global a cada passo. A limpeza planejada pelo worker não foi aplicada. | Remover as 4 saídas `alt_*` do kernel e do wrapper `compute_g_precise` (`blk_gdn.rs:360-405`). |
| P5 | Baixo/informativo | `docs/tasks/TASK-003-artifacts/ratchet_pending/V5b.json` | Tempo por camada ruidoso entre minhas duas rodadas (217,7 → 353,8 µs; processos individuais 322/218/127 µs) porque outra sessão de juiz (V4b#2) dividia a máquina. O pending gravado pela 2ª rodada carrega o valor pior (métrica é `min`, então não regride, mas suja o best inicial). | Antes do merge pelo coordenador, o worker re-mede `V5b.gdn_decode_layer_us` com a máquina ociosa (N=3, mediana) e regrava o pending. |

Observação O1 (não bloqueante): a margem do critério 3 é de apenas 27% (1,4554e-3 contra 2e-3, pior caso na camada 29) e o valor depende de dois kernels "precise" extras (`compute_g_precise`, `l2norm_precise`) que a V5b introduziu para casar com o oráculo CPU — o fix de P3/P4 não pode piorar esse número; vale re-medir depois.

---

## 4. Veredito

A fatia está **numericamente correta** (T2, bloco × CPU, × MLX nos limiares do plano/S3c, determinismo, checkpoints para a V14, arquivos certos, sem fraude) — todos os critérios de aceite que medi passam. Mas o **gate falha**: `cargo test --workspace` está vermelho por uma assertiva da própria V5b (P1) e a fatia foi entregue **sem relatório do worker e sem artefatos** (P2), com o worktree em estado inacabado. Pelas regras do COMMON ("FAIL se qualquer gate falhar…"), o veredito é reprovação, com correção pontual e rápida (uma linha de assertiva/comentário + limpeza + rerun do gate).

VERDICT: FAIL