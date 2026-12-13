---
id: PLANO-V1-FATIAS
title: "Plano V1 — fatias da Fase 4 (Metal) e da Fase 5 (MTP) do engine Rust Qwen4"
type: review
status: proposta (aguarda juiz de outra família)
date: 2026-12-12
author: planejador V1 (Claude Opus 5.5, sessão somente leitura no código)
---

# Plano V1 — fatias Metal + MTP

Fontes lidas: `docs/PLANO_ENGINE.md` (Fases 4 e 5, l. 317-336), `docs/ADRs/003-rota-gpu-mvp.md`, `docs/benchmarks/2026-12-10-decode-referencia.md`, `docs/benchmarks/ratchet.json`, `docs/reference/mlx-0.32.2-quantized-dispatch.md`, as Emendas E1 e E2, o plano J1 (`docs/reviews/2026-12-10-juiz-j1-plano-fatias-mvp.md`), `docs/ASRs/ASR-001-performance.md`, `docs/specs/SPEC-002-hybrid-state.md`, o spike `spike/phase_minus_1/`, todo `engine/crates/{backend,loader,model,server}`, a referência limpa `/tmp/mtplx-clean-v2/mtplx` e os headers do pack real.

---

## 0. Evidências novas desta revisão (reprodutíveis, sem tocar a GPU)

| # | Verificação | Resultado | Consequência |
|---|---|---|---|
| N1 | Offset absoluto dos tensores nos `.safetensors` do pack (header lido com `struct`/`json`) | `model-00001/2/4` e `mtp.safetensors`: todos os tensores em **offset ímpar** (alinhamento 1 byte), porque `8 + len(header)` é ímpar (53.593, 57.833, 57.923, 6.825). `00003`: alinhamento 4. `00005`: 16. Os offsets **relativos** à área de dados são todos ≥ 8 B (a maioria ≥ 64 B). | Buffer Metal no-copy direto sobre o mmap do pack original **não funciona**: um `device const uint*` precisa de alinhamento natural, e o `newBufferWithBytesNoCopy` exige ponteiro e tamanho alinhados a página (16 KiB). É preciso um **pack realinhado**, criado uma vez (fatia V0a). |
| N2 | `hw.pagesize` = 16384; RAM 51.539.607.552 B; disco livre 394 GiB | — | O pack realinhado ocupa cerca de 22 GB a mais. O vision fica de fora e o ngram entra por symlink. |
| N3 | Spike `results/rust_metal_chained_v2.json` | GPU p50 314,5 GB/s (88,8% de 354,24), mas **`encode_cpu_us` = 1.718 µs para 80 dispatches (≈21 µs/dispatch)** e wall p50 4.792 µs contra 2.405 µs de GPU | Um decode tem cerca de 1.000 dispatches (≈25 por camada × 40). Com 21 µs por dispatch, só o encode custaria ~21 ms por token, ou seja, teto < 50 tok/s. Overhead de encode/sincronização é o **risco nº 1** de desempenho: medir na V0b e atacar na V11. |
| N4 | `mtp.safetensors` (58 tensores) + `qwen4_exp.py:6983-7230` | A cabeça MTP é 1 `DecoderLayer` **QSA** completo (QSA q4/g32 + MoE 256 experts q4/g32 + 2 HC) + `fc_embedding`/`fc_hidden` BF16 2048² + `pre_fc_norm_*` + mixer HC próprio + **lm_head compartilhado do tronco** (q8, ~540 MB) | Cada draft lê ~0,62 GB, e o lm_head responde por 87% disso. Com depth 3 o custo por passo fica pior que com depth 2 (ver §1.3). |
| N5 | `bench/decode_bench.py` + ASR-001 l. 27 | O decode_bench usa `decode_1k.txt` (~1K tokens) + 256 tokens, abaixo do cap de 2.048. O prefill 8K/32K e o gate agêntico (janela de 65.536) **passam de 2.048** | O indexer QSA (S10, adiado no J1) é pré-requisito do DoD completo da V1, mas não do gate de decode. Fica numa trilha separada (T-IDX). |
| N6 | `engine_thread.rs:198-247` e `thinking.rs:288-320` | O laço do servidor é `prefill → sample → decode(id)`, um token por vez, e o `ThinkingEngine` altera logits a cada passo | O speculative decode precisa de uma extensão do trait (`spec_step`) e de aplicar o processador de logits do thinking **por posição verificada** (V15). |

---

## 1. Estratégia e orçamento de desempenho

### 1.1 Estratégia

1. **O oráculo é a CPU.** O `Qwen4Model` em `Bf16Emu` (padrão, ADR-003) e em `F32`, ambos aprovados (S5a/S5b), é a referência de cada kernel e de cada bloco Metal. Os dumps MLX v2 (P1/P2/P3) continuam sendo o gate end-to-end com os limiares da E1.
2. **Kernel "mlx-exato" primeiro, kernel otimizado depois.** O `Bf16Emu` emula **a aritmética dos kernels Metal do MLX** (`mlx_emu.rs:11-32`). Um kernel MSL que porte a mesma ordem de soma (qmv_fast, qmv_wide, qmm sequencial em k, gather, gemv denso) deve sair **bit-idêntico** ao oráculo `Bf16Emu`. Isso dá um teste anti-bug quase gratuito. Variantes mais rápidas (tiles maiores, fusões, outra ordem) entram depois e precisam (a) passar a tolerância T1 contra o oráculo e (b) melhorar uma métrica do ratchet. "Melhor que o MLX" continua permitido (E1 §4, E2).
3. **Crate novo `gpu`.** O crate `model` (CPU) fica congelado como oráculo, e nenhuma fatia Metal edita arquivo de `model/src`, com uma única exceção declarada: o oráculo CPU da MTP, na V13a. O crate `gpu` depende de `backend` (Metal), `loader` e `model` (constantes + oráculo nos testes). O `server` passa a depender de `gpu`.
4. **Uma `MTLCommandBuffer` por passo, sem ida e volta à CPU dentro do passo.** Roteamento MoE, top-k e argmax rodam na GPU. A CPU só lê 4 bytes (greedy) ou top-k (amostragem) no fim do passo. O PLE é a única exceção: o hash n-gram e o gather de 16 linhas do sidecar (12,8 GB) continuam na CPU.
5. **A meta exige MTP.** Pela §1.2, o AR puro tem teto de ~100 tok/s com a eficiência do spike, e de 65-80 tok/s com a eficiência realista. ≥ 96 tok/s só fecha com speculative decode (§1.3).

### 1.2 Bytes por token e teto do decode AR

Pela tabela do J1 §1, o tronco lê ≈ 2,95 GB/token: HC bf16 0,68 GB, GDN 0,65 GB, QSA 0,29 GB, MoE 0,65 GB (0,54 GB dos 8 experts roteados), lm_head 0,54 GB, PLE 0,04 GB. Somando leitura e escrita do estado GDN f32 (32×128×128×4 B × 30 camadas × 2 ≈ 0,12 GB) e o KV (~20 KB/token/camada QSA, desprezível com 1-2K de contexto), chega-se a **W_AR ≈ 3,07 GB/token**.

| Banda efetiva B (GB/s) | Origem | Teto AR (tok/s) = B / 3,07 |
|---:|---|---:|
| 354 | roofline medido (`roofline.json`) | 115 |
| 314 | spike, 80 GEMV encadeados | 102 |
| 280 | 79% do roofline | 91 |
| 250 | 71% | 81 |
| 220 | 62% | 72 |
| 200 | 56% | 65 |

Conclusão: para ≥ 96 tok/s em AR seriam precisos ≥ 295 GB/s **sustentados** e overhead zero, o que é irrealista. A meta da rota AR vira marco intermediário (V-M2 ≥ 60 tok/s, ou seja, B_eff ≥ ~185 GB/s mais overhead).

### 1.3 Quanto a MTP precisa render

Calibração com o próprio MTPLX (contadores idênticos em todas as sessões, `decode-referencia.md`):
- off: 146 aceitos / 220 propostos, depth 2 → 110 passos para 256 tokens → **2,33 tokens/passo** (aceitação por posição α ≈ 0,69, de α + α² = 1,33);
- thinking: 133/245 → **2,08 tokens/passo** (α ≈ 0,61);
- tempo por passo do MTPLX: 101,1 / 2,33 = 43,4 passos/s → **23 ms/passo**.

Modelo de custo de um passo com depth k: verify com r = k+1 linhas, mais k drafts.
- Verify: 2,41 GB não roteados + U(r) × 67,6 MB (U = experts únicos por camada, cada um 1,69 MB × 40 camadas) + estado GDN + checkpoints por linha (~0,06 GB por linha extra). Hipótese a medir na V14: U(3) ≈ 19 e U(4) ≈ 24. Isso dá V(3) ≈ 3,93 GB e V(4) ≈ 4,33 GB.
- Draft: ≈ 0,62 GB (N4).
- Passo: depth 2 → **5,17 GB**; depth 3 → **6,19 GB**.

Banda efetiva necessária, com overhead fixo O por passo:

| depth | tokens/passo (off / thk) | B necessária para 96 off (O = 0 / 1 / 2 ms) | B necessária para 80,7 thk high (O = 0 / 1 / 2 ms) |
|---:|---|---|---|
| 2 | 2,33 / 2,08 | 213 / **222** / 232 GB/s | 201 / **209** / 218 GB/s |
| 3 | 2,49 / 2,21 | 238 / 248 / 258 GB/s | 226 / 235 / 244 GB/s |

E no sentido inverso, os tokens/passo necessários para 96 tok/s com depth 2 e O = 1 ms são 2,58 a 200 GB/s, 2,08 a 250 e 1,87 a 280.

Leituras:
- O alvo é **depth 2, B_eff ≥ 225 GB/s (≈ 64% do roofline, 72% do spike), O ≤ 1 ms e aceitação igual à do MTPLX** (≥ 2,2 tokens/passo off). O MTPLX opera em ~226 GB/s efetivos (5,17 GB / 23 ms), então a meta equivale a igualar a eficiência de banda dele.
- Depth 3 só compensa com um lm_head de draft mais barato (o MTPLX tem `draft_lm_head.py`, p. ex. 4 bits ⇒ draft ≈ 0,35 GB). Isso fica como otimização opcional (V16b) e não está no caminho crítico.
- O ganho da MTP depende de U(r): verify com r linhas lê até r × 8 experts. A V14 mede U(r) real e grava a métrica.

### 1.4 Prefill

O prefill é limitado por compute: ~2 × 3 B parâmetros ativos ≈ 6 GFLOP/token (somando o HC, ~7). A GPU do M3 Max tem ~14 TFLOPS f32/bf16, e a 50% isso dá ~1.000-1.200 tok/s, coerente com o MTPLX (~1.200 a 1K). O caminho é qmm com dequant para bf16 em threadgroup (steel), `gather_qmm_rhs` ordenado por expert, GDN em blocos e atenção unfused (q_len > 8, D = 256, `mlx-…dispatch.md:189-216`). Metas: V-M2.5 com prefill 1K ≥ 600 tok/s (0,5×) e ratchet a partir daí. O prefill **não** é gate da V1 (`ratchet.json:410-424` só fixa decode), mas o TTFT entra no relatório.

---

## 1.9 Correções do juiz JV1 (aplicadas pelo coordenador em 12-12 05:05; prevalecem sobre o texto abaixo)
- **P1:** a V0b reserva, além dos 17 módulos, `pub mod prefill;` e `pub mod k_fused;` em `engine/crates/gpu/src/lib.rs`, com stubs `prefill.rs`/`k_fused.rs` (`// owned by V12` / `// owned by V11b`).
- **P2:** gate de encode da V0b = **≤ 5 µs/dispatch, OU ≤ 10 µs com causa raiz investigada no relatório** e `V0.dispatch_encode_us` registrado em `ratchet_pending/V0b.json`. A meta de 5 µs continua sendo do marco V-M0 e é fechada na V11a.
- **P3:** dependências: V14 ← V8a, V5b, V6, V7, V11b; V13b ← V13a, V9 (driver ajustado).
- **P4 (errata):** a V0b lida com 2.116 tensores (2.058 do tronco + 58 da MTP; o manifest tem 2.452 contando vision e ngram); são 24 fatias (V0a…V16a), mais a V16b opcional; em N3, "4.792 µs" deve ser lido como ms; em N1, os offsets ≥ 8 B são absolutos.

- **E3 (12-12):** a V8a passa a exigir cadeia q4 M3/M1 ≥ 0,6. A meta de 0,9 vai para V11a/V11b (ver `docs/reviews/2026-12-12-emenda-e3-v8a-qmv-wide.md`).

- **E4/R1 (12-12):** gate da V7 para o 2-pass × dense = rel_l2(GPU×dense) ≤ 2,0 × rel_l2(MLX×dense) caso a caso (9 casos, pisos constantes) + T1 contra o oráculo estrutural. A V11b precisa chegar a razão ≤ 1,0. O 2-pass fiel ao MLX e o custo do 1-pass vão para a V11b (ver `docs/reviews/2026-12-12-emenda-e4-v7-sdpa-2pass.md`).

## 2. Convenções comuns a todas as fatias V (copiar para cada spec de worker)

- Raiz `/Users/shibuka/Projetos/llm-homelab`, Rust em `engine/`. Git **só leitura**. O coordenador cria `pre-V<x>` e faz o commit `V<x> PASS`.
- **Pack realinhado** (depois da V0a): `LLMH_PACK=$HOME/.cache/llm-homelab/pack-aligned` em **todos** os testes, inclusive os do oráculo CPU, para que GPU e CPU dividam o mesmo page cache (ver R2). O servidor usa `QWEN4_PACK` com o mesmo valor.
- Dumps: `LLMH_DUMPS=$HOME/.cache/llm-homelab/dumps/v2`. Artefatos novos ficam em `docs/tasks/TASK-003-artifacts/` (`compare_V<x>.json`, `bench_V<x>.json`) e os relatórios em `docs/tasks/_worker_reports/V<x>.md`.
- **Lock:** todo comando que toca o pack, a GPU ou o MLX leva o prefixo `lockf -k /tmp/llmh-pack.lock`. Sempre `--release`. Nenhum `local.mtplx.qwen4`, Ollama ou llama-server ativo. Medidas de tempo são feitas **na tomada** (`pmset -g batt` = AC), com a máquina ociosa, N = 3 processos e mediana.
- **Ratchet sem conflito de arquivo:** os workers **não** editam `docs/benchmarks/ratchet.json`. Cada fatia grava as métricas novas em `docs/tasks/TASK-003-artifacts/ratchet_pending/V<x>.json`, no mesmo formato de entrada do `ratchet.json`. O coordenador faz o merge e roda `ratchet.py update` depois do PASS do juiz. Workers e juízes rodam `python3 docs/tasks/_runner/ratchet.py check`.
- **Tiers de paridade kernel GPU × oráculo CPU** (o teste imprime JSON `{"test","tensor","tier","mismatch_frac","max_ulp_bf16","rel_l2","max_abs","pass"}`):
  - **T0 (exato):** `mismatch_frac == 0` contra `Bf16Emu`. Vale para kernels que portam a ordem do MLX sem transcendentais: qmv_fast/qmv, qmv_wide, qmm/qmm_splitk, gather_qmv, gather_qmm_rhs, gemv/matmul denso bf16, embed. Se uma contração FMA impedir o T0, o worker documenta e aplica `#pragma METAL fp contract(off)` / `precise::`. Na última instância, a fatia é rebaixada a T1 **com aprovação do juiz**.
  - **T1 (≤ 1 ULP bf16):** `max_ulp_bf16 ≤ 1`; `mismatch_frac ≤ 1e-3` em ops lineares e ≤ 2e-2 em ops com `exp/sigmoid/softplus/silu/cos/sin/rsqrt`; `rel_l2 ≤ 3e-3`.
  - **T2 (estado f32):** estado recorrente GDN/PLE com `rel_l2 ≤ 1e-5` por passo e ≤ 1e-4 depois de 156 passos (P3), comparado ao oráculo no mesmo modo.
- **Paridade por bloco** (pack real, entrada teacher-forced = saída do bloco anterior nos dumps P2/P3): GPU × CPU-`Bf16Emu` com `rel_l2 ≤ 2e-3`. GPU × dumps MLX abaixo do limiar absoluto da fatia S equivalente do J1. O valor fica registrado como métrica nova `V<x>.gpu.<bloco>.rel_l2_vs_mlx` (ratchet próprio, que não substitui o da CPU).
- **End-to-end (rígido, E1):** P1 com KL ≤ 1e-3 e top-1 igual; P2 com 40/40 camadas teacher-forced e `rel_l2 ≤ 1e-2`; P3 com média elegível de KL ≤ 0,212894 e top-1 ≥ 0,8926; greedy de 32 tokens pela regra E1(b). Somam-se dois critérios novos: **determinismo** (duas execuções produzem logits bit-idênticos, logo sem atomics em reduções) e P2 teacher-forced GPU × CPU-`Bf16Emu` com `rel_l2 ≤ 2e-3` em todas as 40 camadas.
- Proibido em todas as fatias: criar `MTLBuffer` de peso por cópia (`backend/src/metal.rs:35` `buffer_from_bytes` copia; só serve para ativações pequenas e testes sintéticos); ler peso em f32 materializado; `waitUntilCompleted` dentro de um passo de decode, fora do harness de teste; atomics em reduções; editar arquivo fora da lista; relaxar limiar.
- Template de gate (cada fatia indica o nome do teste):
```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
cargo test --workspace
export LLMH_PACK=$HOME/.cache/llm-homelab/pack-aligned LLMH_DUMPS=$HOME/.cache/llm-homelab/dumps/v2
lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test <TESTE> -- --ignored --nocapture
cd .. && python3 docs/tasks/_runner/ratchet.py check
```

---

## 3. Fatias

### Ordem e dependências

```
V0a Pack realinhado ─┐
V0b Infra Metal ─────┼─> V1 qmv q4/q8 ───────┬─> V2a router+gather_qmv ─> V2b MoE decode ──┐
                     ├─> V3 elementwise/norm ┤                                             │
                     ├─> V4a gemv denso bf16 ┴─> V4b HC + mixer + lm_head ─────────────────┤
                     │   V1+V3 ─> V5a GDN conv/gates ─> V5b GDN recorrência + bloco ───────┼─> V9 MetalEngine decode e2e ─> V10 servidor + bench ─> V11a sync/encode ─> V11b fusões ─┐
                     │   V1+V3+V4a ─> V6 PLE na GPU ───────────────────────────────────────┤                                                                                 │
                     │   V1+V3 ─> V7 QSA decode (RoPE, KV GPU, sdpa_vector) ───────────────┘                                                                                 │
                     └─> V8a qmv_wide (M 2..12) ─> V8b qmm/splitk + gather_qmm_rhs ─> V12 prefill em lote (V-M2.5)                                                           │
V13a oráculo CPU MTP + captura MTPLX ─> V13b MTP na GPU ──────────────────────────────────────────────────────────────────────────────────────────┐                          │
V8a + V5b + V7 ─> V14 verify largura r + checkpoints/rollback ───────────────────────────────────────────────────────────────────────────────────┴─> V15 laço spec + servidor ─┴─> V16a gate V1
Trilha T-IDX (fora do caminho do decode_bench): IDXa indexer QSA CPU-oráculo ─> IDXb indexer GPU (contexto > 2048)
```

Caminho crítico: **V0a → V0b → V1 → V2a → V2b → V9 → V10 → V11a → V11b → V14 → V15 → V16a**. V13a pode começar no primeiro dia (é CPU e MLX).

Lotes paralelos seguros (arquivos disjuntos): {V0a, V0b, V13a}; {V1, V3, V4a}; {V2a, V5a, V7, V8a}; {V2b, V4b, V5b, V6}; {V12, V13b} ao lado de V11; IDXa a qualquer momento depois da V0a.

**Esqueleto criado pela V0b** para que fatias paralelas não colidam em `lib.rs`: `engine/crates/gpu/src/lib.rs` já com todas as linhas `pub mod`, e stubs `// owned by V<x>` para `k_qmv, k_gather, k_elem, k_dense, k_gdn, k_attn, k_qmm, blk_moe, blk_hc, blk_gdn, blk_ple, blk_qsa, blk_top, metal_engine, mtp, verify, spec`, além de `engine/crates/gpu/kernels/<mesmo nome>.metal` vazios.

---

### V0a — Pack realinhado para no-copy (CPU, disco)

- **Objetivo:** gerar `~/.cache/llm-homelab/pack-aligned/` com cada `.safetensors` do tronco e o `mtp.safetensors` reescritos com o header JSON preenchido por espaços (válido pela spec safetensors), de modo que `8 + len(header)` seja múltiplo de 16.384. Cada tensor fica realocado em offset múltiplo de 256 B e cada arquivo é preenchido até múltiplo de 16.384. Arquivos pequenos (`config.json`, `model.safetensors.index.json`, tokenizer, `mtplx_runtime.json`) são copiados. `ngram-table.safetensors` (já alinhado em 8 e lido só pela CPU) entra por **symlink**. O vision é omitido.
- **Dependências:** nenhuma.
- **Arquivos editáveis:** `engine/crates/loader/src/align.rs` (novo), `engine/crates/loader/src/bin/pack_align.rs` (novo), a linha `pub mod align;` em `engine/crates/loader/src/lib.rs`, `engine/crates/loader/tests/pack_align.rs` (novo), `engine/crates/loader/Cargo.toml` (só `sha2` se precisar).
- **Gate:**
```bash
cd /Users/shibuka/Projetos/llm-homelab/engine && cargo test --workspace
lockf -k /tmp/llmh-pack.lock cargo run --release -p loader --bin pack_align -- \
  --src $HOME/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed --dst $HOME/.cache/llm-homelab/pack-aligned
lockf -k /tmp/llmh-pack.lock cargo test --release -p loader --test pack_align -- --ignored --nocapture
LLMH_PACK=$HOME/.cache/llm-homelab/pack-aligned lockf -k /tmp/llmh-pack.lock \
  cargo test --release -p model --test parity_s5b_decode -- --ignored --nocapture
```
- **Critérios:** sha256 dos bytes de **cada** tensor idêntico à origem (o teste percorre todos); todo offset absoluto `% 256 == 0`; todo arquivo `len % 16384 == 0`; `Pack::open` (`loader/src/lib.rs:141`) abre o diretório novo; S5b **bit-idêntico** ao original (`compare_S5b.json`: `cache.logits.rel_l2 == 0`, greedy 32/32). Manifesto `docs/tasks/TASK-003-artifacts/pack_aligned_manifest.json` com sha de cada arquivo e de cada tensor. A ferramenta é idempotente: se o manifesto bater, não reescreve.
- **Ratchet:** nenhuma métrica nova. Registrar o tempo de geração no relatório.
- **NÃO fazer:** alterar o pack original; quantizar ou converter dtypes; incluir vision; copiar o ngram (12,8 GB); mudar o comportamento de `SafeTensorsFile::open`.

### V0b — Infra Metal: device, buffers no-copy, pipeline cache, recorder, harness GPU × CPU

- **Objetivo:** criar o crate `engine/crates/gpu` e estender o `backend`:
  1. `backend`: `MetalContext` com checagem de `maxBufferLength` (deve ser ≥ maior arquivo, 4,3 GB) e `recommendedMaxWorkingSetSize`; `NoCopyRegion` (mmap próprio do arquivo alinhado → `newBufferWithBytesNoCopy`, um buffer por arquivo, `deallocator` nulo, com o mmap vivo enquanto o buffer existir); `MTLResidencySet`, se disponível, com todos os buffers de peso; `PipelineCache` (função + function constants → `MTLComputePipelineState`), compilado uma vez por processo; `Recorder` (um command buffer, encoder reaproveitado, `setBytes` para parâmetros pequenos, timestamps `GPUStartTime/GPUEndTime`).
  2. `gpu`: `GpuPack` (nome do tensor → `(buffer, offset, shape, dtype)`, reusando o header do `loader`); `Arena` de ativações (bf16/f32, `StorageModeShared`); `harness.rs` com `compare(tier, ref, cand) -> ParityReport` reusando `harness_io::metrics` (`rel_l2`, `bf16_ulp`) e gravação de `compare_V<x>.json`.
  3. Microbench `v0_dispatch`: (a) 1.000 dispatches de kernel trivial num command buffer → µs de encode CPU por dispatch e µs de GPU; (b) GEMV 4-bit do spike (`spike/phase_minus_1/shared/gemv_4bit.metal:38`) sobre um tensor **real** do pack via no-copy (`…layers.0.linear_attn.in_proj_qkv`) → GB/s.
- **Dependências:** V0a (para o teste no-copy real; o resto pode andar em paralelo).
- **Arquivos editáveis:** `engine/Cargo.toml` (adicionar o membro `crates/gpu`), `engine/crates/backend/{Cargo.toml,src/lib.rs,src/metal.rs,src/nocopy.rs,src/pipeline.rs,src/recorder.rs}`, `engine/crates/gpu/**` (crate novo inteiro, com os stubs listados acima), `engine/crates/gpu/tests/v0_infra.rs`.
- **Gate:** template com `--test v0_infra`.
- **Critérios:** buffer no-copy de 4,3 GB criado sem cópia (RSS antes/depois do `newBuffer` cresce < 50 MB); GEMV real com resultado igual ao `QLinear::forward` (`model/src/qlinear.rs:268`) dentro de T1 (o kernel do spike não é o do MLX); **encode ≤ 5 µs/dispatch** no microbench (se medir ≥ 10 µs, o relatório investiga a causa: retain/autorelease, `setBuffer` repetido, encoder recriado); GEMV real ≥ 250 GB/s GPU p50; dois runs bit-idênticos.
- **Ratchet novas:** `V0.dispatch_encode_us` (min), `V0.gemv_spike_real_gbps` (max).
- **NÃO fazer:** usar `buffer_from_bytes` para pesos; um `MTLBuffer` por tensor (são ~1.700, e o custo de criação e residência não compensa); compilar MSL a cada teste sem cache; puxar `metal-rs` ou outro binding (manter `objc2-metal`, como no spike).

### V1 — qmv q4/q8 (M = 1), porta exata do MLX

- **Objetivo:** MSL `qmv_fast` e `qmv` (affine, bf16 scales/biases, `transpose=True`, g64 e g32, bits 4 e 8) reproduzindo `scale·Σ(x·q) + bias·Σx`, as somas parciais bf16 de 4 em 4 bits e o `simd_sum` xor (`mlx-…dispatch.md:144-187`). API Rust `k_qmv::qmv(rec, w: &GpuTensor, x: BufView, y: BufView)`.
- **Dependências:** V0b.
- **Arquivos editáveis:** `engine/crates/gpu/src/k_qmv.rs`, `engine/crates/gpu/kernels/k_qmv.metal`, `engine/crates/gpu/tests/v1_qmv.rs`.
- **Gate:** template com `--test v1_qmv`.
- **Critérios:** **T0** contra `mlx_emu::qk::forward` (`mlx_emu.rs:464`, `qmv_row` :365) com rows = 1 em: lm_head q8 (248.320 × 2.048), `in_proj_qkv` q4 da camada 0, `out_proj` q8 de uma GDN, `q_proj` q8 de uma QSA, e uma matriz q4/g32 da MTP. Entradas x = linhas reais de `layer_*_out` do P3. GB/s GPU p50: **lm_head ≥ 250**, matriz 8.192 × 2.048 ≥ 230. Determinismo bit-exato.
- **Ratchet novas:** `V1.qmv_q8_lm_head_gbps`, `V1.qmv_q4_8192x2048_gbps` (max).
- **NÃO fazer:** otimizar antes de fechar o T0; dequantizar para buffer intermediário; somar em ordem diferente "porque dá na mesma".

### V2a — Router MoE + gather_qmv na GPU

- **Objetivo:** (1) `softmax_precise` sobre os 256 logits do router com saída **bf16** (`mlx-…dispatch.md:218-232`, `mlx_emu.rs:761`); (2) top-8 com a semântica do argsort estável do MLX, em que no empate de fronteira vence o **índice maior** (`decoder.rs:315` `mlx_topk_order`, `moe_block.rs:97`), mais a normalização dos pesos (`moe_block.rs:115`); (3) `gather_qmv` lendo os índices de um buffer GPU (sem readback) para gate/up/down 3D `[256, out, kp]`.
- **Dependências:** V1.
- **Arquivos editáveis:** `engine/crates/gpu/src/k_gather.rs`, `engine/crates/gpu/kernels/k_gather.metal`, `engine/crates/gpu/tests/v2a_router_gather.rs`.
- **Gate:** template com `--test v2a_router_gather`.
- **Critérios:** índices top-8 **iguais** aos do oráculo em 100% das 156 linhas × 40 camadas do P3 (entrada teacher-forced = `mixed` da CPU), com casos sintéticos de empate; probabilidades em T1; `gather_qmv` em T0 contra `mlx_emu::qk::gather` (`mlx_emu.rs:538`) com rows = 1; sem nenhum `waitUntilCompleted` entre router e gather (verificado por contagem de command buffers = 1).
- **Ratchet novas:** `V2a.gather_qmv_gbps` (max).
- **NÃO fazer:** copiar índices para a CPU; usar ordenação instável; usar `exp` diferente de `metal::fast::exp` no softmax (é o que o MLX usa).

### V2b — Bloco MoE de decode (M = 1) na GPU

- **Objetivo:** compor router, gather gate/up, `swiglu_bf16` (`mlx_emu.rs:751`), gather down, combine com a ordem de soma do MLX (`moe_block.rs:455`), shared expert q8 com `shared_expert_gate` sigmoid, e arredondamentos de fronteira idênticos aos de `decoder.rs:283` `moe_forward_mlx_order`.
- **Dependências:** V2a, V3.
- **Arquivos editáveis:** `engine/crates/gpu/src/blk_moe.rs`, `engine/crates/gpu/tests/v2b_moe_block.rs`.
- **Gate:** template com `--test v2b_moe_block`.
- **Critérios:** por bloco, GPU × CPU-`Bf16Emu` com `rel_l2 ≤ 2e-3` nas 40 camadas (entrada `mixed` teacher-forced do P3, decode linha a linha); GPU × MLX abaixo do limiar da S3b; tempo por camada medido.
- **Ratchet novas:** `V2b.moe_decode_layer_us` (min), `V2b.moe.rel_l2_vs_cpu` (min).
- **NÃO fazer:** fundir kernels nesta fatia (isso é V11b); mudar a ordem do combine.

### V3 — Elementwise, normas e embed

- **Objetivo:** kernels `rms_norm_row` (`mlx_emu.rs:632`), `grouped_rms_norm` (:677), `mean_streams` (:697), `sigmoid_bf16` e `sigmoid_bf16_compiled` (:714, :732, que reproduzem o quirk do JIT), `silu`, `round_bf16`, add/mul com arredondamento de fronteira (`rp`, `precision.rs:20`), `embed_tokens` (linha bf16 do embed, `model40.rs:261`) e `tile_embed` (`decoder.rs:332`).
- **Dependências:** V0b.
- **Arquivos editáveis:** `engine/crates/gpu/src/k_elem.rs`, `engine/crates/gpu/kernels/k_elem.metal`, `engine/crates/gpu/tests/v3_elem.rs`.
- **Gate:** template com `--test v3_elem`.
- **Critérios:** T0 para embed, tile, add e round; T1 para norm, sigmoid e silu, em vetores reais (P3) e sintéticos (inclusive NaN/Inf e subnormais na entrada do `round_bf16`).
- **Ratchet novas:** nenhuma (fatia de corretude).
- **NÃO fazer:** fundir normas em matmul (V11b).

### V4a — GEMV/GEMM denso bf16 (HC, PLE, fc da MTP)

- **Objetivo:** porta do `gemv` denso e do `steel_dot` do MLX para pesos bf16 2D (`mlx_emu.rs:882-1078`: `dense_kernel` :946 escolhe o caminho; `gemv_dot` :989; `matmul` :1024), com M = 1..4 (decode e verify) e M grande (prefill).
- **Dependências:** V0b.
- **Arquivos editáveis:** `engine/crates/gpu/src/k_dense.rs`, `engine/crates/gpu/kernels/k_dense.metal`, `engine/crates/gpu/tests/v4a_dense.rs`.
- **Gate:** template com `--test v4a_dense`.
- **Critérios:** T0 contra `dense::matmul` em `input_mix_weight_down/up` (256 × 8.192 / 8.192 × 256) e `block_inject` de uma camada, e em `mtp.fc_hidden` (2.048²); GB/s em 8.192 × 256 ≥ 200 (matriz pequena: registrar também µs).
- **Ratchet novas:** `V4a.dense_gemv_8192x256_us` (min).
- **NÃO fazer:** converter os pesos bf16 para f16/f32 em buffer.

### V4b — HC read/write, top mixer e lm_head

- **Objetivo:** blocos `hc_read` (`hc.rs:253`) e `hc_write` (`hc.rs:385`) na GPU; `top_mixer` (`top_head.rs:30`) + lm_head q8 (`top_head.rs:166`, via V1); argmax na GPU (redução determinística em 2 passes).
- **Dependências:** V1, V3, V4a.
- **Arquivos editáveis:** `engine/crates/gpu/src/blk_hc.rs`, `engine/crates/gpu/src/blk_top.rs`, `engine/crates/gpu/kernels/blk_hc.metal`, `engine/crates/gpu/kernels/blk_top.metal`, `engine/crates/gpu/tests/v4b_hc_top.rs`. (Errata 12-12 21:10, P4 do juiz V4b#1: os dois `.metal` já eram da V4b pela regra geral da §4 e pelos stubs da V0b.)
- **Gate:** template com `--test v4b_hc_top`.
- **Critérios:** HC por bloco × CPU com `rel_l2 ≤ 2e-3` em todas as camadas (attn e mlp), teacher-forced no P3; logits do top × CPU em T1, partindo de `layer_39_out`; argmax igual ao da CPU em 156/156 posições (empates resolvidos pelo índice menor, como `greedy_token` dos testes S8).
- **Ratchet novas:** `V4b.top_head_us` (min).
- **NÃO fazer:** ler os logits na CPU para fazer o argmax.

### V5a — GDN: conv1d causal, split + L2 norm, gates

- **Objetivo:** kernels de decode (1 linha) e de largura r ≤ 4 para `emu_stages::conv1d` (`gdn.rs:548`, estado `[3, 8192]` pré-conv), `split_l2norm` (:602), `softplus_bf16` (:630) e `gates` (:641, com o `exp` de `compute_g`, o mesmo da variante B da E1: usar `metal::exp`, como o MLX).
- **Dependências:** V1, V3.
- **Arquivos editáveis:** `engine/crates/gpu/src/k_gdn.rs` (só as funções `conv1d`, `split_l2norm`, `gates`), `engine/crates/gpu/kernels/k_gdn_pre.metal` (novo, separado da V5b), `engine/crates/gpu/tests/v5a_gdn_pre.rs`.
- **Gate:** template com `--test v5a_gdn_pre`.
- **Critérios:** T0 no conv1d e no estado de conv (ordem fixa de 4 taps); T1 nos gates e nas normas; 156 passos encadeados do P3 na camada 0 e numa camada do meio.
- **Ratchet novas:** nenhuma.
- **NÃO fazer:** editar `k_gdn_rec.metal` (é da V5b).

### V5b — GDN: delta-rule scan, gated norm, bloco completo

- **Objetivo:** recorrência (`gdn.rs:667` `emu_stages::recurrence`, estado `[32, 128, 128]` f32 `[Hv, Dv, Dk]`, `gdn.rs:19-23`) residente na GPU; `rms_norm_heads` (:715) + `sigmoid_gate` (:730); bloco GDN completo com projeções via V1 (`gdn.rs:170` `forward`) e checkpoints opcionais do estado por linha (API pronta para a V14: `ckpt: Option<BufView>`).
- **Dependências:** V5a.
- **Arquivos editáveis:** `engine/crates/gpu/src/blk_gdn.rs`, `engine/crates/gpu/kernels/k_gdn_rec.metal`, `engine/crates/gpu/tests/v5b_gdn_block.rs`.
- **Gate:** template com `--test v5b_gdn_block`.
- **Critérios:** estado em T2 depois de 156 passos (P3) nas 30 camadas GDN; saída do bloco × CPU com `rel_l2 ≤ 2e-3`; GDN × MLX abaixo do limiar da S3c; tempo por camada.
- **Ratchet novas:** `V5b.gdn_decode_layer_us` (min), `V5b.gdn.state_rel_l2_156` (min).
- **NÃO fazer:** guardar o estado em bf16 (o MLX usa f32, ver memória do pack); paralelizar a recorrência sobre o tempo no decode.

### V6 — PLE na GPU (com gather do sidecar na CPU)

- **Objetivo:** a CPU calcula as linhas n-gram (`ple.rs:60` `NGramConstants::rows`, int64 com wrap, `%` não negativo) e faz o gather q4/g32 das 16 linhas (`ple.rs:162`) para um buffer shared. Na GPU ficam `key_proj`/`value_proj` bf16 (V4a), a conv dilatada (kernel 4, dilação 3, `ple.rs:17-19`) com estado na GPU, e o restante de `forward_embedding_bf16emu` (`ple.rs:374`). Histórico `[i64; 2]` (`ple.rs:448`) guardado em struct Rust com API de snapshot e restore.
- **Dependências:** V3, V4a.
- **Arquivos editáveis:** `engine/crates/gpu/src/blk_ple.rs`, `engine/crates/gpu/kernels/k_ple.metal`, `engine/crates/gpu/tests/v6_ple.rs`.
- **Gate:** template com `--test v6_ple`.
- **Critérios:** índices de linha **exatos** contra a CPU; saída por bloco × CPU com `rel_l2 ≤ 2e-3` (camada 1, `layers.1.ple`, 1-indexed `ple_layer_ids=[2]`); estado de conv em T2; × MLX abaixo do limiar da S4a.
- **Ratchet novas:** `V6.ple_decode_us` (min).
- **NÃO fazer:** subir o sidecar de 12,8 GB para buffer GPU; usar o campo `bits` do manifest (R11 do J1).

### V7 — QSA decode: projeções, RoPE parcial, KV cache GPU, sdpa_vector

- **Objetivo:** q/k/v/o (V1), `q_norm`/`k_norm` (`qsa.rs:315`), RoPE parcial de 64 dims com θ = 1e7 (`qsa.rs:348`, `rope_tables` :363); KV cache bf16 na GPU, pré-alocado com cap configurável (padrão 2.048, ver T-IDX), `append`/`truncate(len)` O(1); `sdpa_vector` (q_len ≤ 4, gqa 8) e `sdpa_vector_2pass` para kL ≥ 1.024 (`mlx-…dispatch.md:191-205`), na ordem: `scale` em f32, `fast::exp`, divisão no fim; gate de saída sigmoid; `o_proj`.
- **Dependências:** V1, V3.
- **Arquivos editáveis:** `engine/crates/gpu/src/blk_qsa.rs`, `engine/crates/gpu/src/k_attn.rs`, `engine/crates/gpu/kernels/k_attn.metal`, `engine/crates/gpu/tests/v7_qsa.rs`.
- **Gate:** template com `--test v7_qsa`.
- **Critérios:** RoPE em T1 contra `apply_partial_rope_at`; atenção de decode × `dense_attention_head` (`qsa.rs:387`) em T1 para kL ∈ {1, 23, 156, 1.100}; bloco QSA × CPU com `rel_l2 ≤ 2e-3` nas 10 camadas, prefill do P3 via decode linha a linha; × MLX abaixo do limiar da S4b; `truncate(n)` seguido de re-append reproduz bit a bit.
- **Ratchet novas:** `V7.qsa_decode_layer_us_kL1k` (min).
- **NÃO fazer:** implementar o indexer (T-IDX); usar a cópia head-major `keys_head_major()` por passo (`kvcache.rs:118`); usar `-inf` na máscara (o MLX usa `finfo(bf16).min`).

### V8a — qmv_wide (2 ≤ M < VL): verify e prefill curto

- **Objetivo:** porta de `qmv_wide` (8 lanes por grupo módulo 8, sub-blocos de 8, redução `shuffle_down` 4/2/1, `mlx-…dispatch.md:139`; oráculo `mlx_emu.rs:418`) e despacho `batch_limit` (`mlx_emu.rs:38`), além de `gather_qmv` por par (token, expert) para R = r × 8 < 64.
- **Dependências:** V1.
- **Arquivos editáveis:** `engine/crates/gpu/src/k_qmv_wide.rs` (novo), `engine/crates/gpu/kernels/k_qmv_wide.metal` (novo), a linha `pub mod k_qmv_wide;` (já reservada pela V0b), `engine/crates/gpu/tests/v8a_qmv_wide.rs`.
- **Gate:** template com `--test v8a_qmv_wide`.
- **Critérios:** T0 com M ∈ {2, 3, 4, 8, 12} nas mesmas matrizes da V1; GB/s com M = 3 ≥ 0,9 × GB/s com M = 1 (a leitura de pesos domina).
- **Ratchet novas:** `V8a.qmv_wide_m3_gbps` (max).
- **NÃO fazer:** cair em qmm para M < VL.

### V8b — qmm / qmm_splitk / gather_qmm_rhs (prefill)

- **Objetivo:** GEMM com dequant para bf16 (`bf(f32(s·q + b))`), BK = 32 e acumulação f32 sequencial em k; split-k (`choose_split_k`, `mlx_emu.rs:49`) com redução de coluna bf16 (`mlx-…dispatch.md:128-136`); `gather_qmm_rhs` com linhas ordenadas por expert quando R ≥ 64 e R/E ≥ 4.
- **Dependências:** V8a.
- **Arquivos editáveis:** `engine/crates/gpu/src/k_qmm.rs`, `engine/crates/gpu/kernels/k_qmm.metal`, `engine/crates/gpu/tests/v8b_qmm.rs`.
- **Gate:** template com `--test v8b_qmm`.
- **Critérios:** T0 contra `mlx_emu::qk::forward` com rows ∈ {13, 23, 64, 156, 512} (`qmm_decoded` :441) e contra `gather` com R ≥ 64; TFLOPS medidos em 1.024 × 2.048 × 8.192.
- **Ratchet novas:** `V8b.qmm_1024_tflops` (max).
- **NÃO fazer:** usar NAX/simdgroup_matrix de gen ≥ 17 (o M3 é gen 15, `mlx-…dispatch.md:16-18`).

### V9 — `MetalEngine`: decode end-to-end na GPU (marco V-M1)

- **Objetivo:** `gpu::metal_engine::MetalEngine: LmEngine` (`engine_api.rs:3`) compondo embed → 40 × (PLE?, HC, GDN|QSA, HC, MoE, HC) → mixer → lm_head, com os mesmos `rp` de fronteira de `decoder.rs:202-280` e `model40.rs:158-183`. Uma command buffer por token, com `wait` só no fim. Prefill inicial = laço de decode M = 1 (simples e invariante por chunk; o prefill em lote é a V12). `reset()` zera estados e KV.
- **Dependências:** V2b, V4b, V5b, V6, V7.
- **Arquivos editáveis:** `engine/crates/gpu/src/metal_engine.rs`, `engine/crates/gpu/tests/v9_e2e.rs`, `engine/crates/gpu/tests/v9_bench.rs`.
- **Gate:** template com `--test v9_e2e` e depois `--test v9_bench`.
- **Critérios:** E2E rígido (§2): P1, P2 40/40, P3 no piso E1, greedy 32 pela regra E1(b), determinismo e P2 GPU × CPU ≤ 2e-3. Bench (protocolo S8: N = 3 processos, P3 de 156 tokens, 1 aquecimento + 64 decodes cronometrados, mediana): **decode ≥ 20 tok/s (V-M1)**; RSS de pico e startup registrados.
- **Ratchet novas:** `V9.metal.decode_tok_s` (max), `V9.metal.P3.mean_kl_eligible_vs_mlx` (min), `V9.metal.P3.top1_vs_mlx` (max), `V9.metal.P2.worst_layer_rel_l2` (min), `V9.metal.greedy_matched_prefix` (max), `V9.metal.peak_rss_gb` (min), `V9.metal.startup_s` (min).
- **NÃO fazer:** otimizar sincronização (V11a); mexer no `server`; esconder divergência trocando o oráculo de modo.

### V10 — Servidor com backend Metal + decode_bench próprio

- **Objetivo:** `serve.rs` escolhe o motor por `LLMH_BACKEND=cpu|metal` (padrão `cpu` até a V16a). Rodar `bench/decode_bench.py --base-url http://127.0.0.1:<porta>/v1 --mode decode --variant both --runs 6` contra o nosso servidor, sem o MTPLX ativo.
- **Dependências:** V9.
- **Arquivos editáveis:** `engine/crates/server/src/bin/serve.rs`, `engine/crates/server/Cargo.toml`, `engine/crates/server/tests/v10_metal_smoke.rs` (novo, `#[ignore]`).
- **Gate:** `cargo test --workspace`; `lockf … cargo test --release -p server --test v10_metal_smoke -- --ignored --nocapture` (sobe o servidor, faz 1 chat, termina); depois o `decode_bench` sob lock, com o JSON em `docs/tasks/TASK-003-artifacts/bench_V10.json`.
- **Critérios:** SSE, thinking e tool-calls continuam passando nos testes existentes do server; decode_bench off dentro de ±10% do `V9.metal.decode_tok_s` (o overhead de HTTP e detok é pequeno).
- **Ratchet novas:** `V10.decode_bench.off_tok_s`, `V10.decode_bench.thinking_low_tok_s` (max), `V10.ttft_1k_s` (min).
- **NÃO fazer:** trocar o padrão para `metal`; mudar `engine_thread.rs` (é da V15).

### V11a — Sincronização e encode (marco V-M2, parte 1)

- **Objetivo:** reduzir o overhead do host medido na V0b: encoder único e reaproveitado; `setBytes` para parâmetros; argumentos pré-resolvidos por camada (tabela de `(pipeline, buffers, offsets, grid)` montada no load e só reproduzida por token); `MTLDispatchType::Concurrent` com `memoryBarrier` só onde há dependência; double buffering (encode do passo n+1 enquanto a GPU executa o n, quando o token é conhecido) ou `MTLIndirectCommandBuffer` se o encode continuar acima de 3 µs por dispatch.
- **Dependências:** V10.
- **Arquivos editáveis:** `engine/crates/backend/src/recorder.rs`, `engine/crates/gpu/src/metal_engine.rs` (só o caminho de encode), `engine/crates/gpu/src/plan.rs` (novo), `engine/crates/gpu/tests/v11a_bench.rs`.
- **Gate:** E2E da V9 inteiro (não pode piorar nada) + `--test v11a_bench`.
- **Critérios:** CPU de encode por token ≤ 2 ms; GPU-idle por token (wall − GPU) ≤ 1,5 ms; decode ≥ 40 tok/s.
- **Ratchet novas:** `V11a.host_overhead_ms_per_token` (min); atualiza `V9.metal.decode_tok_s`.
- **NÃO fazer:** mudar kernels ou aritmética.

### V11b — Fusões guiadas por perfil (marco V-M2, parte 2)

- **Objetivo:** com o perfil por kernel (timestamps da V0b), fundir o que o MTPLX também funde (`/tmp/mtplx-clean-v2/mtplx/kernels/`: `gdn_step_fused.py`, `gdn_conv_norm.py`, `gdn_out_fused.py`, `moe_glu_decode.py`, `hyper_connection_v3.py`, `fused_norm.py`, `logits_topk.py`). Lista inicial: GDN conv+silu+l2norm+gates; gated norm + `out_proj`; gather gate/up + swiglu; HC read (down + norm + up) num kernel; top-k/argmax no lm_head.
- **Dependências:** V11a.
- **Arquivos editáveis:** `engine/crates/gpu/kernels/fused_*.metal` (novos), `engine/crates/gpu/src/k_fused.rs` (novo), `engine/crates/gpu/src/plan.rs`, `engine/crates/gpu/tests/v11b_fused.rs`. (Errata 12-13 03:20, coordenadora: para a E4 também `engine/crates/gpu/kernels/k_attn.metal`, `engine/crates/gpu/src/k_attn.rs` e `engine/crates/gpu/tests/v7_qsa.rs` (só o critério/pisos do 2-pass, sem afrouxar); para a E3, os consumidores do `qmv_wide` em `engine/crates/gpu/src/metal_engine.rs` (só tipo de ativação). A V7 e a V8a já estão PASS; o E2E da V9 e os gates V7/V8a precisam continuar verdes.)
- **Gate:** E2E da V9 + `--test v11b_fused` (cada fusão comparada ao par não fundido, no tier do pior componente).
- **Critérios:** **decode ≥ 60 tok/s (V-M2)**; B_eff = 3,07 GB × tok/s ≥ 185 GB/s; nenhuma métrica de paridade V9 pior que o ratchet + eps.
- **Ratchet novas:** `V11b.metal.beff_gbps` (max); atualiza `V9.metal.decode_tok_s`.
- **NÃO fazer:** introduzir atomics; deixar a fusão sem o caminho não fundido atrás de flag (é preciso manter o A/B).

### V12 — Prefill em lote na GPU (marco V-M2.5)

- **Objetivo:** prefill com M = T linhas: projeções por qmm (V8b), MoE por `gather_qmm_rhs`, GDN com conv sobre T e scan sequencial por token dentro de um kernel (um threadgroup por head), atenção unfused (q_len > 8: GEMM de scores com o resto de K primeiro, máscara `bf16::min`, softmax precise bf16, P·V; `mlx-…dispatch.md:206-213`, oráculo `mlx_emu.rs:1106` `attn::unfused_row`), HC e PLE em largura T. Chunk de 512 tokens.
- **Dependências:** V8b, V9 (pode rodar em paralelo com V11).
- **Arquivos editáveis:** `engine/crates/gpu/src/prefill.rs` (novo), `engine/crates/gpu/kernels/k_prefill_attn.metal` (novo), `engine/crates/gpu/tests/v12_prefill.rs`. `metal_engine.rs` só no método `prefill`, coordenado com a V11 (rodar em sequência se as duas estiverem abertas).
- **Gate:** `--test v12_prefill` + E2E da V9.
- **Critérios:** P3 no piso E1 com prefill em lote; logits do último token do prefill em lote × prefill por decode com `rel_l2 ≤ 1e-2` e top-1 igual; estado GDN/KV depois do prefill em lote × por decode com `rel_l2 ≤ 1e-3`; **prefill 1K ≥ 600 tok/s**.
- **Ratchet novas:** `V12.metal.prefill_tok_s_1k` (max), `V12.metal.ttft_1k_s` (min).
- **NÃO fazer:** prometer invariância exata entre chunks no modo `Bf16Emu` (nem o MLX tem; E1).

### V13a — Oráculo CPU da cabeça MTP + captura MTPLX

- **Objetivo:** (1) script `docs/tasks/TASK-003-artifacts/capture_mtp/capture_mtp.py` (venv do MTPLX, extração `/tmp/mtplx-clean-v2`, sob lock) que, para o P3 e para 32 passos de greedy, grava: stream widened pré-mixer do tronco por posição (`hidden_states` de `mtp_forward`, `qwen4_exp.py:6916-6944`), `next_token_ids`, saída de `_prepare_inputs_eager` (:7025), saída pré-mixer da camada MTP (`fuse_and_run`, :7166), logits de draft depth 1 e 2 (recursão com `return_hidden`) e o KV da cache MTP (`make_mtp_cache`, :6967). (2) `engine/crates/model/src/mtp.rs` com o oráculo CPU: `pre_fc_norm_hidden` (largura 8.192), `fc_hidden` compartilhado por substream, `pre_fc_norm_embedding → fc_embedding` somado em broadcast, uma `DecoderLayer` QSA com tensores `mtp.layers.0.*` e **g32**, mixer próprio, lm_head do tronco.
- **Dependências:** nenhuma (CPU e MLX). Roda em paralelo com V0.
- **Arquivos editáveis:** o script acima e o `README.md` ao lado; `engine/crates/model/src/mtp.rs` (novo); linha `pub mod mtp;` em `model/src/lib.rs`; **construtores com prefixo e group size** em `model/src/qsa.rs` (`Qsa::new_with_prefix`, hoje fixo em :53), `model/src/moe_block.rs` (`open_with_prefix`), `model/src/hc.rs` (`load_with_prefix`, hoje fixo em :161) e `model/src/decoder.rs` (`load_mtp`). São só aditivos: as funções antigas delegam para as novas com o prefixo atual. Teste `engine/crates/model/tests/parity_v13a_mtp.rs`.
- **Gate:**
```bash
cd /Users/shibuka/Projetos/llm-homelab
lockf -k /tmp/llmh-pack.lock /Users/shibuka/Projetos/mtplx/.venv/bin/python -I docs/tasks/TASK-003-artifacts/capture_mtp/capture_mtp.py --out $HOME/.cache/llm-homelab/dumps/v2/MTP
cd engine && cargo test --workspace
lockf -k /tmp/llmh-pack.lock cargo test --release -p model --test parity_v13a_mtp -- --ignored --nocapture
for t in parity_s3a_hc parity_s3b_moe parity_s4b_qsa parity_s5a_full parity_s5b_decode; do lockf -k /tmp/llmh-pack.lock cargo test --release -p model --test $t -- --ignored --nocapture || exit 1; done
cd .. && python3 docs/tasks/_runner/ratchet.py check
```
- **Critérios:** teacher-forced (entrada = widened do dump), `prepare` com `rel_l2 ≤ 1e-2` e camada MTP com `rel_l2 ≤ 1e-2`; logits de draft depth 1 com KL médio ≤ 1e-2 e top-1 ≥ 97% nas posições elegíveis (margem ≥ 2 ULP bf16); se o piso medido do MLX for pior, aplicar a lógica da E1 com floor.py adaptado e registrar. Todos os gates S antigos continuam verdes e bit-idênticos (ratchet).
- **Ratchet novas:** `V13a.mtp.draft1_top1_vs_mtplx` (max), `V13a.mtp.draft1_mean_kl_vs_mtplx` (min).
- **NÃO fazer:** alterar a aritmética dos blocos existentes; usar o `_compiled_draft` do MTPLX como referência sem registrar (a captura usa o caminho eager e grava `MTPLX_*` no manifesto).

### V13b — Cabeça MTP na GPU

- **Objetivo:** `gpu::mtp::MtpHead` reusando `blk_qsa` (cache KV própria), `blk_moe` (g32), `blk_hc`, `k_dense` e lm_head; `draft(widened, token) -> (logits ou argmax/top-k, h_pre_mixer)` e `update_history(widened_rows, tokens)` (equivalentes a `mtp_forward` e `mtp_update_cache`, :6916 e :6946).
- **Dependências:** V13a, V9 (blocos GPU); pode correr em paralelo com V11/V12.
- **Arquivos editáveis:** `engine/crates/gpu/src/mtp.rs`, `engine/crates/gpu/tests/v13b_mtp.rs`.
- **Gate:** `--test v13b_mtp`.
- **Critérios:** GPU × oráculo CPU da V13a com `rel_l2 ≤ 2e-3` na camada, logits em T1 e top-1 igual em ≥ 99% das posições; tempo de um draft ≤ 0,62 GB / B_eff + 0,3 ms.
- **Ratchet novas:** `V13b.mtp_draft_ms` (min).
- **NÃO fazer:** um lm_head de draft com outra quantização (isso é a V16b, opcional).

### V14 — Verify de largura r e rollback do estado híbrido

- **Objetivo:** `verify(tokens: [u32; r]) -> logits[r]` no tronco com r ∈ {2, 3, 4}: qmv_wide e gather por par (V8a), sdpa_vector q_len = r com máscara causal interna, GDN processando as r linhas em sequência e gravando **checkpoint de estado por linha** (conv + recorrente; ~2,2 MB por linha por camada), PLE com histórico por linha e HC em largura r. `commit(n_accept)`: GDN restaura o checkpoint da linha `n_accept`, KV faz `truncate`, PLE restaura conv e histórico, cache MTP faz `truncate`. Contrato igual ao do MTPLX (`cache_state.py:5053` `rollback_after_verify`, :5130 `trim_verified_window_to_prefix`; kernel de referência `kernels/gdn_tape_headquarter.py`) e à SPEC-002 (l. 76 e 149-154).
- **Dependências:** V8a, V5b, V6, V7, V11b (para medir o custo real).
- **Arquivos editáveis:** `engine/crates/gpu/src/verify.rs`, `engine/crates/gpu/tests/v14_verify.rs`. Os blocos já expõem `ckpt` (V5b) e `truncate` (V7); qualquer mudança neles é pedida ao coordenador. (Errata 12-13 08:10, coordenadora: pré-requisito da V14 — corrigir os bugs latentes achados na V13b nos kernels compartilhados: `engine/crates/gpu/kernels/k_attn.metal` (`k_sdpa_vector`: corrida WAR em `sg_red` e redução do normalizador; `qsa_output_gate`: exp/divisão exatas) e `engine/crates/gpu/kernels/k_qmv.metal` (`k_qmv_fast_{q4,q8}`: `#pragma METAL fp contract(off)`), com os wrappers `.rs` correspondentes só se necessário. Os gates V1, V7, V9, V11b e o ratchet devem continuar verdes.) (Errata 12-13 12:45, coordenadora: a V14 também pode editar `engine/crates/gpu/src/plan.rs` e `engine/crates/gpu/src/metal_engine.rs` para expor e encadear o verify (planos concorrentes do verify, sem mudar o caminho de decode), `engine/crates/gpu/src/blk_ple.rs` para o checkpoint/restauração do histórico por linha, e `engine/crates/gpu/src/k_attn.rs` como wrapper do pré-requisito. Autorizado na spec do worker; registrado aqui.)
- **Gate:** `--test v14_verify` + E2E da V9.
- **Critérios:** (a) `verify([t0..t_{r-1}])` seguido de `commit(r)` × r decodes M = 1: logits com `rel_l2 ≤ 1e-2` e top-1 igual em todas as linhas (a diferença vem de qmv_wide × qmv), e estados com `rel_l2 ≤ 1e-3`; (b) `verify` seguido de `commit(j)` para cada j < r e depois decode do token correto: **bit-idêntico** a nunca ter verificado (rollback exato); (c) medir U(r) (experts únicos por camada) no decode_1k; (d) tempo de verify(3) ≤ 1,35 × tempo de decode(1).
- **Ratchet novas:** `V14.verify3_ms` (min), `V14.unique_experts_r3` (informativa), `V14.rollback_ms` (min).
- **NÃO fazer:** snapshot completo com cópia de 126 MB por passo quando o checkpoint por linha resolve; recomputar o prefixo aceito.

### V15 — Laço especulativo + integração com sampler, thinking e servidor (marco V-M3)

- **Objetivo:** `spec.rs`: o passo é `draft × k` (MTP, recursão em `h_pre_mixer`), `verify(r = k+1)` e `accept`. Greedy: aceita enquanto `argmax(target) == draft`. Amostragem: regra probability-ratio + residual (`sampling.py:384` `acceptance_probability`, :392 `residual_distribution`, :447 `verify_one_token`), com o sampler CPU existente (`model/src/sampler.rs`) aplicado **por posição**, penalidades sobre o histórico aceito e processador do thinking por posição. Depois vem `commit` e `mtp.update_history` com as linhas aceitas. Extensão do trait em `gpu` (`SpecLmEngine::spec_step(&mut self, last: u32, policy: &mut dyn TokenPolicy) -> Result<Vec<u32>>`), consumida por `engine_thread.rs::generate` (`:198`) quando o motor a suporta. `ThinkingEngine` (`thinking.rs:288`) expõe o processador de logits por posição. Depth configurável (`LLMH_MTP_DEPTH`, padrão 2, máximo 3, `mtplx_runtime.json: mtp_depth_max 3`).
- **Dependências:** V13b, V14.
- **Arquivos editáveis:** `engine/crates/gpu/src/spec.rs`, `engine/crates/server/src/engine_thread.rs`, `engine/crates/server/src/thinking.rs`, `engine/crates/server/src/bin/serve.rs`, `engine/crates/gpu/tests/v15_spec.rs`, `engine/crates/server/tests/v15_spec_server.rs`.
- **Gate:** `--test v15_spec` + todos os testes do server + E2E da V9.
- **Critérios:** (a) **MTP × AR greedy**, 256 tokens no decode_1k e no P3: sequência idêntica ao AR GPU, ou primeira divergência só em posição com margem AR < 2 ULP bf16 (regra E1(b)); (b) amostragem com seed fixa: distribuição marginal testada por χ² em 10⁴ amostras sintéticas, `p ≥ 0,01`, contra `speculative_output_marginal`; (c) budget do thinking idêntico com spec ligado e desligado; (d) aceitação off ≥ 0,95 × MTPLX (accepted/drafted ≥ 0,63 com depth 2) e thinking ≥ 0,51; (e) **decode ≥ 96 tok/s off no bench interno (V-M3)**.
- **Ratchet novas:** `V15.spec.tokens_per_step_off`, `V15.spec.tokens_per_step_thinking` (max), `V15.spec.decode_tok_s_off` (max), `V15.spec.depth_sweep` (informativa: 1/2/3).
- **NÃO fazer:** aceitar draft por "logits próximos"; pular o processador do thinking em posições verificadas; desligar penalidades no caminho spec.

### V16a — Gate V1 (oficial)

- **Objetivo:** protocolo da `decode-referencia.md`: máquina fria, na tomada, bank do MTPLX esvaziado (ASR-001 L87). Primeiro o braço MTPLX (plist congelado), depois o nosso servidor (`LLMH_BACKEND=metal`, `LLMH_MTP_DEPTH=2`), um braço por vez, com `decode_bench.py --mode all --variant both --runs 6` e uma rodada extra `--effort high`. Registrar `peak_phys_gb`, Δswap, TTFT 1K/8K/32K (8K/32K só se a T-IDX estiver pronta; senão, "n/d — cap 2048") e startup.
- **Dependências:** V15 (V12 recomendado).
- **Arquivos editáveis:** `docs/benchmarks/2026-12-xx-gate-v1.md` (novo), `docs/tasks/TASK-003-artifacts/bench_V16a_*.json`, `docs/ADRs/004-metal-backend.md`, `docs/ADRs/005-mtp-speculative.md` (novos), `ratchet_pending/V16a.json`.
- **Gate:** os JSONs do `decode_bench` dos dois braços + `ratchet.py check`.
- **Critérios:** `off ≥ 0,95 × MTPLX_off_medido` (≥ 96,0 se o MTPLX repetir 101,1) **e** `thinking_high ≥ 0,95 × MTPLX_high_medido` (≥ 80,7); Δswap = 0; E2E e MTP × AR verdes no mesmo commit.
- **Ratchet novas:** `V16a.decode_bench.off_tok_s`, `V16a.decode_bench.thinking_high_tok_s` (max), `V16a.peak_phys_gb` (min), `V16a.startup_s` (min).
- **NÃO fazer:** medir emendado a outra bateria (−9%/−21%, `decode-referencia.md`); comparar com número de outro dia sem remedir o MTPLX.

### V16b (opcional) — lm_head de draft barato / depth 3

O lm_head de draft fica em 4 bits (ou com vocabulário podado, como em `draft_lm_head.py` do MTPLX), derivado offline do q8 do tronco. A paridade não muda, porque o verify garante a exatidão; o critério é a métrica `V15.spec.decode_tok_s_off` melhorar. Entra só depois da V16a ou se a V15 ficar abaixo de 96.

### Trilha T-IDX — indexer QSA para contexto > 2.048 (necessária ao DoD completo)

- **IDXa (CPU):** oráculo do indexer em `model/src/qsa_indexer.rs` (novo): pooled keys, top-k de blocos (`block_topk = 512`) e desempate, conforme `qwen4_exp.py` ~4589 (dense == sparse se `last_nb ≤ block_topk`). Captura MLX com prompt de 8K. Gate: logits P8K × MLX no piso medido à maneira da E1.
- **IDXb (GPU):** kernels de seleção e atenção esparsa (referência: `kernels/qsa_indexer_*.py`, `qsa_verify_select.py`) + cap de KV em 65.536.
- Fora do caminho crítico do decode_bench, mas exigida para TTFT 8K/32K e para o gate agêntico da ASR-001 (janela de 65.536).

---

## 4. Onde estão os detalhes críticos (arquivo:linha)

| Fatia | Detalhe | Onde |
|---|---|---|
| V0a | Header safetensors, `view_bytes`, abertura do pack (index + `mtp` + `ngram` fora do index) | `engine/crates/loader/src/lib.rs:47-110`, `:141-183` |
| V0a | Testes resolvem o pack por `LLMH_PACK`/`PACK` | `engine/crates/model/tests/bench_s8.rs:39-45` |
| V0b | Contexto Metal existente; `buffer_from_bytes` **copia** | `engine/crates/backend/src/metal.rs:11-50` |
| V0b | Medição GPU × wall, encode CPU de 1,7 ms / 80 dispatches | `spike/phase_minus_1/rust/examples/bench_chained_v2.rs:233-410`; `spike/phase_minus_1/results/rust_metal_chained_v2.json` (`gbps_gpu_p50`, `encode_cpu_us`) |
| V0b | Kernel GEMV 4-bit do spike (2 simdgroups × 4 linhas, `simd_sum`) | `spike/phase_minus_1/shared/gemv_4bit.metal:1-110`; cópia em `engine/crates/backend/kernels/gemv_4bit.metal` |
| V0b | Roofline 354,24 GB/s | `spike/phase_minus_1/results/roofline.json` |
| V1 | Regras de despacho qmv/qmv_fast/qmv_wide/qmm, `batch_limit` | `docs/reference/mlx-0.32.2-quantized-dispatch.md:22-78`; `engine/crates/model/src/mlx_emu.rs:38-60` |
| V1 | Aritmética exata do qmv (somas bf16 de 4, ordem do `simd_sum`) | `mlx-…dispatch.md:144-187`; `mlx_emu.rs:313-417` (`simd_sum_xor`, `qmv_row`) |
| V1 | Layout U32 + scales/biases BF16, bits derivados do shape | `engine/crates/model/src/qlinear.rs:24-140`, `:310-400` |
| V2a | softmax precise com saída bf16 e `fast::exp` | `mlx-…dispatch.md:218-232`; `mlx_emu.rs:761-800` |
| V2a | top-k com empate favorecendo o índice maior | `mlx-…dispatch.md:233-240`; `engine/crates/model/src/decoder.rs:315-330`; `moe_block.rs:97-160` |
| V2a/V8a | gather_qmm: regra `R ≥ 64` e `R/E ≥ 4` | `mlx-…dispatch.md:80-118`; `mlx_emu.rs:538-594` |
| V2b | Ordem do combine e shared expert; fronteiras bf16 | `moe_block.rs:397-600`; `decoder.rs:283-313` |
| V3 | norms, sigmoid (quirk do JIT), swiglu, somas bf16 | `mlx_emu.rs:623-880`; `precision.rs:9-27` |
| V3 | embed (linha bf16) e tile 4 streams | `engine/crates/model/src/model40.rs:261-370`; `decoder.rs:332-350` |
| V4a | gemv/steel denso (escolha de kernel por shape) | `mlx_emu.rs:882-1078` |
| V4b | HC read/write, top mixer, lm_head | `engine/crates/model/src/hc.rs:253-434`; `top_head.rs:30-190` |
| V5a/V5b | Constantes e layout do estado GDN `[32, 128, 128]` f32 | `engine/crates/model/src/gdn.rs:10-56` |
| V5a/V5b | Etapas Bf16Emu (conv1d, split_l2norm, softplus, gates, recurrence, rms_norm_heads, sigmoid_gate) | `gdn.rs:542-737`; forward `:170-200` |
| V5a | `exp` de `compute_g` é a transcendental mais sensível (E1, variante B) | `docs/reviews/2026-12-11-emenda-e1-gate-p3-s5a.md` (tabela) |
| V6 | hash n-gram int64/wrap, gather q4/g32 do sidecar, Bf16Emu, estado | `engine/crates/model/src/ple.rs:24-107`, `:115-192`, `:374-446`, `:448-467`, `:513-544` |
| V7 | constantes QSA, RoPE parcial, atenção densa, KV | `engine/crates/model/src/qsa.rs:12-21`, `:118-265`, `:337-386`, `:387-461`; `kvcache.rs:4-127` |
| V7/V12 | sdpa_vector (q_len ≤ 4), 2-pass para kL ≥ 1.024, fallback unfused | `mlx-…dispatch.md:189-216`; `mlx_emu.rs:1080-1131` |
| V8b | split-k e redução de coluna bf16 | `mlx-…dispatch.md:120-142`; `mlx_emu.rs:49-60`, `:325-364`, `:441-463` |
| V9 | Ordem completa da camada e fronteiras `rp` | `decoder.rs:202-281`; `model40.rs:158-195` |
| V9 | Trait a implementar | `engine/crates/model/src/engine_api.rs:3-11` |
| V9 | Protocolo de bench S8 (N = 3, P3, 64 decodes) | `engine/crates/model/tests/bench_s8.rs:84-290` |
| V10 | Escolha do motor no binário | `engine/crates/server/src/bin/serve.rs:7-45` |
| V10/V16a | Cliente do bench, prompts com sha | `bench/decode_bench.py:119-312`; `bench/decode_bench/prompts/SHA256SUMS` |
| V11b | Fusões de referência do MTPLX | `/tmp/mtplx-clean-v2/mtplx/kernels/{gdn_step_fused,gdn_conv_norm,gdn_out_fused,moe_glu_decode,hyper_connection_v3,fused_norm,logits_topk}.py`; uso em `models/qwen4_exp.py:835-1160`, `:1384-1450` |
| V13a | Fiação da MTP (prepare, `fa_idx`, camada, mixer, lm_head compartilhado) | `/tmp/mtplx-clean-v2/mtplx/models/qwen4_exp.py:6916-6965`, `:6983-7032`, `:7166-7230` |
| V13a | Prefixos fixos que precisam virar parâmetro | `qsa.rs:53`; `hc.rs:161`; `decoder.rs:65-140` |
| V13a | Contrato MTP do pack (g32, `post_norm`, `mtp_position_mode=cache`, depth máximo 3) | `~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed/mtplx_runtime.json` (`mtp_contract`) |
| V14 | Rollback, trim do KV e checkpoints GDN | `/tmp/mtplx-clean-v2/mtplx/cache_state.py:4953-5060`, `:5130-5200`; `kernels/gdn_tape_headquarter.py`; `docs/specs/SPEC-002-hybrid-state.md:76`, `:149-154` |
| V15 | Regra de aceitação e residual; laço do MTPLX | `/tmp/mtplx-clean-v2/mtplx/sampling.py:384-470`; `generation.py:11384` (`generate_mtpk`) |
| V15 | Laço atual do servidor; decorator do thinking | `engine/crates/server/src/engine_thread.rs:184-247`; `thinking.rs:285-330` |
| V16a | Protocolo frio, ε = 5% e números de referência | `docs/benchmarks/2026-12-10-decode-referencia.md`; `docs/ASRs/ASR-001-performance.md:16`, `:27-35` |
| T-IDX | QSA denso só até 2.048 | `qwen4_exp.py:4589-4590`; `qsa.rs:38-39`; `kvcache.rs:4` |

---

## 5. Paralelização segura e riscos

### 5.1 Regras de paralelização

- **GPU serial.** Só um teste com GPU/pack por vez (`lockf`). Fatias paralelas dividem o tempo de GPU, e o worker espera o lock em vez de matar o processo de outro. O desenvolvimento de MSL, a compilação e os testes sintéticos sem `--ignored` rodam fora do lock.
- **Arquivos disjuntos:** cada fatia tem `src/<mod>.rs`, `kernels/<mod>.metal` e `tests/v<x>_*.rs` próprios. `lib.rs` do `gpu` é escrito só pela V0b. `metal_engine.rs` pertence à V9 e depois à V11a. A V12 só toca o método `prefill`, em sequência com a V11a. `engine_thread.rs`/`thinking.rs` só na V15. `model/src` só na V13a (aditivo e com gates S re-rodados).
- **ratchet.json** fica só com o coordenador (`ratchet_pending/` por fatia).
- **Juiz de outra família** em todas as fatias. Nas fatias T0, o juiz roda o teste duas vezes (determinismo) e confere que o kernel não lê o oráculo (nenhum valor de referência embutido).

### 5.2 Riscos

| ID | Risco | Sev. | Mitigação |
|---|---|---|---|
| R1 | **Overhead de encode/sincronização** (21 µs/dispatch no spike × ~1.000 dispatches/token) | Alta | Medir na V0b (meta ≤ 5 µs); V11a com plano pré-resolvido, encoder único, concurrent dispatch e ICB se preciso; V11b reduz o número de dispatches |
| R2 | **Memória: page cache duplicado.** Se o oráculo CPU ler o pack original e a GPU o realinhado, são 2 × 21 GB + ngram > 48 GB, com swap | Alta | `LLMH_PACK` = pack realinhado em **todos** os testes (CPU também); nenhum processo MLX junto; o teste mede Δswap = 0 |
| R3 | **No-copy sobre mmap:** alinhamento (N1), `maxBufferLength`, residência (páginas despejadas sob pressão causam page fault na GPU e travam o command buffer) | Alta | V0a realinha; V0b checa `maxBufferLength` e usa `MTLResidencySet` (ou `useResource`/`useHeap`); medir o primeiro token frio × quente |
| R4 | **Memória da V1 (ASR-001: MTPLX −2 GB).** Com no-copy, o RSS conta as páginas de arquivo tocadas (até ~21,5 GB), contra 10,4-14,3 GB de `peak_phys_gb` do MTPLX | Média-alta | Medir `phys_footprint` e RSS desde a V9; se o RSS por arquivo mapeado não for comparável ao do MTPLX, levar ao owner uma emenda de métrica antes da V16a. Não é gate da V16a sem essa decisão |
| R5 | **Precisão/caos do MoE:** a GPU usa `metal::fast::exp` como o MLX e a CPU usa a emulação; diferenças mínimas trocam experts (8% das linhas têm quase-empate) | Média | Paridade de bloco teacher-forced, com roteamento forçado onde preciso; E2E pelo piso da E1; na GPU, a paridade × MLX pode **melhorar** (bom para o ratchet) |
| R6 | **Determinismo:** reduções com atomics ou ordem dependente de agendamento | Média | Proibido usar atomics em redução; teste de duas execuções bit-idênticas em toda fatia |
| R7 | **MTP × AR não idênticos** por diferença qmv_wide × qmv (r linhas × 1 linha) | Média | Critério E1(b) por margem; o verify **não** é comparado bit a bit com o AR, e a sequência greedy é a métrica |
| R8 | **Aceitação abaixo do MTPLX** (erro de fiação da MTP só custa velocidade, `qwen4_exp.py:6996-6998`) | Média | A V13a mede draft × MTPLX teacher-forced antes da GPU; a V15 mede tokens/passo × contadores do MTPLX (146/220, 133/245) |
| R9 | **U(r) maior que o estimado** (verify lê mais experts) | Média | A V14 mede; se U(3) > 22, avaliar depth 2 com lm_head de draft barato (V16b) |
| R10 | **Térmico/carga sustentada** (−9% a −21% no MTPLX) | Média | Protocolo frio, um braço por vez, na tomada; benches internos com N = 3 e mediana |
| R11 | **Startup < 20 s (ASR-001).** Compilar MSL em runtime + residency de 21 GB | Baixa-média | Pré-compilar `.metallib` no build (`xcrun metal` em `build.rs`) ou `MTLBinaryArchive`; medir `V9.metal.startup_s` |
| R12 | **Contexto > 2.048** no gate agêntico e no prefill 8K/32K | Média (para o DoD completo) | Trilha T-IDX; o `bail!` explícito no cap continua até lá |
| R13 | Conflito entre V11a e V12 em `metal_engine.rs` | Baixa | Rodar em sequência ou separar o `prefill` num arquivo próprio (`prefill.rs`) já na V9 |

---

## 6. Definição de pronto da V1 e marcos

### Marcos mensuráveis (cada um vira linha do ratchet)

| Marco | Depois de | Critério |
|---|---|---|
| **V-M0** infra | V0a, V0b, V1 | pack realinhado com sha idêntico; encode ≤ 5 µs/dispatch; qmv q8 no lm_head ≥ 250 GB/s em T0 |
| **V-M1** decode Metal correto | V9 | E2E rígido verde na GPU (P1, P2 40/40, P3 no piso E1, greedy E1(b), determinismo, P2 GPU × CPU ≤ 2e-3) e **decode ≥ 20 tok/s** |
| **V-M2** decode AR eficiente | V11b | **≥ 60 tok/s** AR, B_eff ≥ 185 GB/s, overhead do host ≤ 1,5 ms/token, nenhuma regressão de paridade |
| **V-M2.5** prefill | V12 | prefill 1K ≥ 600 tok/s (o MTPLX faz ~1.200) |
| **V-M3** MTP | V15 | MTP × AR greedy equivalente; tokens/passo ≥ 2,2 off e ≥ 1,95 thinking; **≥ 96 tok/s off** no bench interno |
| **V-M4 = V1** | V16a | gate oficial abaixo |

### Definição de pronto da V1

1. **Gate oficial (ASR-001, `ratchet.json` `targets.v1_goal`):** decode_bench, máquina fria, mesmo dia, braço MTPLX remedido. Exige `decode_off ≥ 0,95 × MTPLX` (≥ 96,0 se o MTPLX repetir 101,1) e `decode_thinking_high ≥ 0,95 × MTPLX` (≥ 80,7), com Δswap = 0.
2. **Corretude no commit do gate:** E2E rígido na GPU (P1, P2, P3 piso E1, greedy E1(b)); MTP × AR equivalente (critério (a) da V15); amostragem especulativa com marginal correta (critério (b) da V15); todos os testes `cargo test --workspace` e S/V `--ignored` verdes; `ratchet.py check` sem REGRESSION.
3. **Servidor:** `LLMH_BACKEND=metal` com MTP depth 2 vira o padrão; SSE, thinking (budget por posição) e tool-calls com os testes existentes verdes.
4. **Registrados (não bloqueiam sem emenda do owner):** memória (`peak_phys_gb` × MTPLX −2 GB, ver R4), startup < 20 s, TTFT 1K. TTFT 8K/32K e contexto de 65.536 dependem da T-IDX. Sem ela a V1 é declarada **"V1-decode"**, com o cap de 2.048 explícito no `/health` e no ADR. O gate agêntico da ASR-001 exige a T-IDX.
5. **Documentação:** ADR-004 (backend Metal: pack realinhado, no-copy, plano de dispatch, tiers de paridade), ADR-005 (MTP: fiação, depth, rollback por checkpoint, regra de aceitação) e relatório `docs/benchmarks/2026-12-xx-gate-v1.md`.

### Estimativa

São 22 fatias de 2 a 4 h, somando cerca de 60-75 h de worker. O caminho crítico tem 12 fatias, ~35-45 h de relógio, com até 4 fatias em paralelo nos lotes da §3. A GPU serial é o gargalo provável nos lotes {V2a, V5a, V7, V8a} e {V2b, V4b, V5b, V6}. O coordenador deve intercalar os testes `--ignored` (cada um leva poucos minutos) em vez de deixar workers esperando em fila longa.
