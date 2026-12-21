# Plano & Spec — Otimizações para Agente de Codificação Real (`llm-homelab`)

**Data:** 2026-12-21
**Hardware:** Apple M3 Max 48 GB (AC Power, Unified Memory)
**Modelo:** `Qwen4-35B-A3B HF` (`~/.cache/llm-homelab/qwen4-hf-q4pack`, PLE ON, QSA sparse indexer ON)
**HEAD base:** `80e354c` (`main`)
**Escopo:** Executar e medir todas as otimizações remanescentes de alto ROI descobertas na auditoria das referências (`MTPLX`, `MTPLX-perf-qwen4`, `omlx`, `nibbler`) cruzadas com o uso real no `agentsview`, **antes** da refatoração/limpeza de código (adiada para outra aba).

---

## 1. Workload Real (Extraído do `agentsview`)

Análise de 10 sessões reais usando `llmh` (8 no `pi`, 2 no `opencode`):

| Perfil (`pi`, 8 sessões / 144 turnos) | Valores observados |
|---|---|
| Prompt inicial (turno 1, frio) | `7,954 – 9,416` tok (`~8K`) |
| Contexto pico | `15,072 – 74,154` tok (`pi:01a2966e`: 69 turnos em `10m54s` = `9.5s/turno`) |
| `Δin` mediano por turno quente | `339 – 1,812` tok (típico `~500–811` tok) |
| Taxa de overlap de prefixo | **`95–98%`** (com `PREFIX_CACHE=exact`) |
| Saída mediana por turno (`out`) | `69 – 334` tok (típico `~220–270` tok; rajadas até `1,260`) |
| Falhas de ferramenta | `0` em 7/8 sessões (`1` em 1 sessão) |

*(Sessões `opencode` atingiram `251K` e `578K` de pico, com `Δin` mediano `208–223` tok e `out` mediano `140–151` tok.)*

**Implicação:** O gargalo dominante em agente real **não** é `ab_ttft.py` frio em `8K` com palavras aleatórias, e sim:
1. **Decode em `16K–74K`** (`~70–85%` do tempo de parede da sessão).
2. **Prefill incremental (`Δin ≈ 500–1,200` tok)** sobre prefixo cacheado de `16K–74K`.
3. **Memória/KV em `32K–74K+`** (e em multi-agente `B=2..8`) sem cair em swap.
4. **Precisão de tool calls / JSON / diffs** (qualquer regressão em `kl_mean` custa turnos inteiros).

---

## 2. Baseline Atual Verificado (`main` @ `80e354c`)

| Métrica | Valor atual | Nota |
|---|---|---|
| `1K` single (`cache=off`, 5 runs) | `bf16`: `0.833s / 101.6 tok/s` · `int8`: `0.807s / 111.7 tok/s` | Fatia A (`91f6d21`) |
| `8K` single (`prompt=5949`, `cache=off`, 5 runs) | `bf16`: `5.901s / 108.7 tok/s` · `int8`: `5.261s / 86.5 tok/s` | `int8` TTFT `-37.5%` vs `8.417s`; decode `+26.3%` vs `68.5` |
| `32K` formal suite (`bf16`, `cache=off`) | TTFT `23.202s` · decode `77.4 tok/s` | Sem OOM |
| `BatchEngine` (`1K`, `64 tok`, 4 reqs, quente) | `B=4 nospec`: `~146` vs `spec+packed`: `~116` (`-20%`) · `B=8 nospec`: `~143` vs `spec+packed`: `~134` (`-7%`) | Flags não promovidas |
| Qualidade `int8` KV (`bb7eeed`) | `kl_mean = 0.0129` (mediana `~0`) | Meta Nibbler: `<= 0.005` |
| `LLMH_PREFILL_CHUNK_ADAPTIVE=1` (`8K`) | `5.329s` vs default `5.282s` | Neutro em `8K` (sem pressão de RAM) |

---

## 3. Spec Técnica por Fatia (S0 → S7)

### S0 — Telemetria `cached_tokens` + Benchmark Real de Coding Agent
- **Objetivo:** Medir otimizações contra o workload real do `pi` e tornar o `agentsview` preciso.
- **Mudanças:**
  1. Emitir `usage.prompt_tokens_details.cached_tokens` no response HTTP/SSE do `serve` quando `PREFIX_CACHE=exact` tiver hit (`cp_len`).
  2. Criar `scripts/bench_coding_agent.py`:
     - **Cenário A (sessão `pi` quente):** prompt inicial `~8K` de arquivos reais `.rs` + schemas de tools, 10 turnos incrementais `Δin ≈ 800` tok (`8K → 16K`) e cenário longo (`32K → 40K`), `out = 256` tok, `PREFIX_CACHE=exact`. Reporta: TTFT frio (T1), TTFT incremental med/p95 (T2..N), decode `tok/s` med, `cached_tokens` hit rate, RSS/swap delta.
     - **Cenário B (multi-agente):** `2` e `4` sessões concorrentes em `8K–16K` com `out = 128` tok (`agg tok/s`, latência p95 por turno).
     - **Cenário C (qualidade tool-call):** smoke estruturado (5 prompts com JSON/edit) + `scripts/quality_gate.py` (`kl_mean`, `kl_p99`).
- **Aceitação:** Script roda sob `lockf` em `< 3 min` e gera JSON reprodutível em `/tmp/bench_coding_agent_<label>.json`.
- **Risco:** Zero (somente telemetria + script).

### S1 — Fusão GDN `norm + gate + out_proj` (verify & batch)
- **Teoria & motivo:** Hoje o caminho GDN emite dispatches separados para `RMSNorm(y) * SiLU(z)` e projeção `out_proj`. Fundir em 1 kernel elimina **1 dispatch + 1 roundtrip de memória por camada GDN** (~30 camadas em `Qwen4-35B-A3B`).
- **Ref:** `MTPLX/mtplx/kernels/gdn_out_fused.py:1-35`
- **Alvos:**
  - `engine/crates/gpu/kernels/k_gdn.metal` (novo kernel `k_gdn_norm_gate_out_proj` para `M=1..16` ou fusão de `norm+gate` com quantização/staging inline)
  - `engine/crates/gpu/src/verify/state.rs:527-545`
  - `engine/crates/gpu/src/batch_engine.rs:1522-1584`
- **Aceitação:** Paridade numérica (`max_abs <= 1e-4`, `rel_l2 <= 1e-4` vs separado), `v5b_gdn_block` PASS, `bench_coding_agent.py` sem regressão e ganho mensurado em decode `16K–32K` (e/ou `B=4`).
- **Rollback:** Manter caminho antigo atrás de flag/env caso haja regressão no M3 Max.

### S2 — Fusão Q/K `RMSNorm + partial RoPE` (verify & batch QSA)
- **Teoria & motivo:** Nas camadas QSA, `q_norm`/`k_norm` e `partial RoPE` rodam como kernels separados em sequência sobre o mesmo tensor. Fundir reduz latência de lançamento e leituras/escritas intermediárias.
- **Ref:** `MTPLX/mtplx/kernels/qwen4_m4_rope.py:1-45`, `qwen4_verify_glue.py:13-24`
- **Alvos:**
  - `engine/crates/gpu/kernels/k_attn.metal`
  - `engine/crates/gpu/src/verify/state.rs:559-573`
  - `engine/crates/gpu/src/batch_engine.rs:1587-1693`
- **Aceitação:** Paridade `<= 1e-5` em `v7_qsa` / `idxj_verify_identity`, sem regressão no `bench_coding_agent.py`.

### S3 — Overhaul KV Quantizado (`u8` assimétrico + fim do dual-write + qualidade `<= 0.005`)
- **Teoria & motivo:**
  1. `u8` assimétrico `GROUP=16` (`scale` + `min` em `f16`) mantém **exatamente `1.25 bytes/elem`** (mesmo footprint do atual `i8` `GROUP=8`, `1.60×` vs `bf16`) usando toda a faixa `0..255` e acomodando ativações deslocadas (outliers de K pós-RoPE).
  2. No dot product: `q · (q_u8 * scale + min) = scale * (q · q_u8) + min * sum(q)`, onde `sum(q)` é pré-computado **uma vez por lane** fora do loop de tokens (custo ~zero no inner loop).
  3. Eliminar **dual-write** desnecessário quando em modo quantizado e avaliar `raw int8/u8 dot` + escala `fp32`/grupo conforme `MTPLX`.
- **Ref:** `MTPLX/mtplx/kernels/sdpa_gqa_packed_quant.py:1-24`, `docs/reference/nibbler-analysis.md:26,92`
- **Alvos:**
  - `engine/crates/gpu/src/kv_quant.rs` (CPU oracle + roundtrip tests)
  - `engine/crates/gpu/kernels/k_attn.metal:1544-1986`
  - `engine/crates/gpu/kernels/paged_kv_i8.metal`
  - `engine/crates/gpu/src/blk_qsa.rs:136-154,524-617`
- **Aceitação:**
  - `quality_gate.py`: `kl_mean <= 0.005` (meta Nibbler, abaixo do `0.0129` atual).
  - Paridade GPU + `5/5` needle-in-a-haystack até `7.5K+`.
  - `bench_coding_agent.py` `32K→40K`: memória menor e decode igual ou superior ao `bf16` (ou ganho claro em `64K`/multi-agente).
  - Se não bater `kl_mean <= 0.005`, manter `bf16` default e documentar trade-off exato (ex.: `K` em `bf16` / `V` em `u8` ou `i8`).

### S4 — `BatchEngine` Speculative Decoding de Verdade
- **Teoria & motivo:** Hoje `LLMH_BATCH_SPEC_PACKED=1` perde `-20%` em `B=4` e `-7%` em `B=8` porque:
  1. Em `B=8` com `max_depth=3`, `sum(1 + draft_len) <= 32 > MAX_BATCH_DECODE_ROWS (16)` → **nem entra no modo packed** e cai no loop serial (`1 + max_draft` passes + snapshot completo de todos os 8 slots).
  2. Em `B=4`, qualquer rejeição restaura o snapshot completo (GDN/PLE) e faz **replay serial** de `[last] ++ emitted[..len-1]`.
  3. Não há política adaptativa por slot (slots com baixa aceitação desperdiçam linhas de verify).
- **Ref:** `omlx/patches/mlx_lm_mtp/batch_policy.py:13-150`, `omlx/patches/mlx_lm_mtp/cache_rollback.py:69-170`
- **Sub-fatias:**
  - **S4a:** Política adaptativa por slot (`park / no-spec` quando aceitação EMA < threshold; depth dinâmico `0..3` garantindo `sum(1 + draft_len) <= MAX_BATCH_DECODE_ROWS`).
  - **S4b:** Undo log / rollback incremental para KV + só salvar GDN/PLE quando `draft_len > 0` (evita snapshot full em slots sem draft).
  - **S4c:** Avaliar subir `MAX_BATCH_DECODE_ROWS` `16 → 24/32` (medindo VRAM/latência/occupancy no M3 Max).
- **Alvos:** `engine/crates/gpu/src/batch_engine.rs:49-50,351-420,1005-1255`, `engine/crates/gpu/src/batch_spec.rs`, `engine/crates/server/src/engine_thread.rs:1013-1021`
- **Aceitação:** `B=4` e `B=8` `spec+packed` **batem** `nospec` (`~146` / `~143 agg tok/s`) no workload de código real (`bench_coding_agent.py` Cenário B) com paridade greedy exata (`batch_engine_smoke`).

### S5 — Fusão MoE Stage3 (verify)
- **Teoria & motivo:** Fundir `down / route / shared-down / combine` na pilha MoE de verify reduz roundtrips e dispatches por camada.
- **Ref:** `MTPLX/mtplx/kernels/qwen4_m4_defaults.py:20-35`, `qwen4_m4_stage3.py:88,117`
- **Alvos:** `engine/crates/gpu/src/verify/state.rs:778-860`, `engine/crates/gpu/src/plan.rs:339-342`
- **Aceitação:** Paridade `v2b_moe_block` + ganho mensurado (`>= 3%` decode) em `bench_coding_agent.py`; caso contrário descartar.

### S6 — PLE Prefill Lookahead / Prefetch (Condicional a Profiling)
- **Teoria & motivo:** Só atacar se o profile de prefill frio `8K` (T1) ou incremental `Δin=1K` mostrar stall real de host no gather PLE.
- **Ref:** `MTPLX/mtplx/ple_prefill_lookahead.py:13-43`
- **Alvos:** `engine/crates/gpu/src/prefill.rs:1355-1390`, `engine/crates/gpu/src/metal_engine.rs:1367-1488`
- **Aceitação:** Profile antes confirma stall > `5%` do TTFT; após patch, TTFT cai >= `3%` sem regressão de qualidade.

### S7 — Documentação Técnica Final + Comparativo entre Engines (M3 Max 48 GB)
- Criar `docs/architecture/llm-homelab-engine-guide.md` consolidando:
  1. Arquitetura completa do engine (`pack`, `metal_engine`, `QSA sparse`, `GDN`, `PLE`, `MoE`, `MTP/SamLookup`, `PREFIX_CACHE`, `paged_kv`, `BatchEngine`).
  2. **Teoria, motivo e implementação** de cada otimização aplicada (e também das rejeitadas/revertidas com dados!).
  3. **Comparativo final no Apple M3 Max 48 GB**: baseline inicial vs `llm-homelab` otimizado vs `MTPLX` / `omlx` (e limitações de hardware M3 Max vs M4/M5 tensor-units).
  4. Guia de configuração recomendada por perfil (`pi` single-agent, contexto longo `64K+`, multi-agente `B=4/B=8`).

---

## 4. Checklist de Execução

| Status | Fatia | Descrição | Commit | Antes → Depois (resumo) |
|---|---|---|---|---|
| [x] | **S0a** | Emitir `prompt_tokens_details.cached_tokens` no `serve` | `6f0b8ad` | `server --lib` 16/16 PASS; omite quando `0`, emite quando `> 0` |
| [x] | **S0b** | Criar `scripts/bench_coding_agent.py` e rodar **baseline real** | `eee3ba9` | `8K→17K`: T1 `9.97s/103.2`, quente `1.03–1.27s/91.6–108.0` (hit `91.9–94.4%`); `32K→44K`: T1 `42.93s/84.4`, quente `1.42–1.82s/80.3–86.5` (hit `97.7%`, swap `0.0MB`) |
| [x] | **S1** | Fusão GDN `norm + gate + out_proj` (verify & batch) | *no-go* | **Rejeitado no design (`ctx_8a1080ccfa94`)**: `out_proj` é `q8/g64 [2048,4096]` (512 TGs); fundir força `64×–512×` recompute ou `32–128 KB` staging; tentativa M=1 anterior (`k_fused_gdn_out`) já regrediu `+0.635 ms/tok` |
| [x] | **S2** | Fusão Q/K `RMSNorm + partial RoPE` (verify & batch QSA) | *pending* | `v7_qsa` T0 **bit-exact** (`ulp=0`, 6/6); `32K→44K` quente: TTFT `1.42–1.82s → 1.23–1.44s`, decode `80.3–86.5 → 96.5–113.0 tok/s` |
| [x] | **R1** | `restore_prefix_snapshot` zero-copy quando prefixo já está residente na GPU (`metal_engine.rs:1113-1178`) | *pending* | `gpu --lib` 146/146 PASS; `32K→44K`: T1 `41.18s/100.5`, quente `1.32–1.90s / 97.6–110.7 tok/s` (0 bytes copiados host→GPU) |
| [x] | **R2** | Cachear pesos de prefill + `LLMH_V12_DEBUG_LAYERS` fora do loop de chunks (`metal_engine.rs:1586-1742`) | `e187814` | `32K→42K`: T1 `47.66s/103.6`; quente **T2 `1.11s/104.9`, T3 `1.12s/98.0`, T4 `1.23s/106.5`** (**`-22%` TTFT, `+23%` decode vs S0b!**) |
| [x] | **R3** | Corrigir `sync_qsa_cache_lengths` `int8` O(n²) (`metal_engine.rs:2756-2789`) | *pending* | `8K` `int8` decode: `86.5 → 92.4 tok/s` (pico `96.0`, **`+34.9%`** vs `68.5` inicial!) |
| [x] | **R4** | `decode_greedy` sem copiar `248K f32` logits no caminho AR/fallback (`metal_engine.rs:2030,2247`) | `797160e` | `CopyLogits` em `forward_token_planned/legacy`; `gpu --lib` 154/154 PASS |
| [x] | **S3** | Overhaul KV quant (`u8` assimétrico `GROUP=16`, `1.25 B/elem`) | `1245663`, `762b110` | `8K` **`68.5 → 94.5 tok/s` (`+38.0%`, pico `96.9`)**; `32K→42K` quente `91.8–97.9 tok/s`; `max_abs=0.00171` == Python `0.00172` |
| [x] | **S4a** | `BatchEngine`: política adaptativa por slot + budget `<= MAX_BATCH_DECODE_ROWS` | `fe2c0d8` | `batch_engine_smoke` **5/5 PASS**; `B=8` quente `~134 → ~145.5` (**supera `nospec` `~143`!**); `B=4` quente `~116 → 136.8` (falta S4b) |
| [x] | **S4b** | `BatchEngine`: reusar buffers `SlotStateSnapshot` (`63.09 MiB/slot`) | `3b71564` | `batch_engine_smoke` **5/5 PASS**; `B=4` `113.4/109.3`, `B=8` `134.9/139.0` (alloc não era o gargalo — resta `memcpy` físico / GPU blit) |
| [x] | **S4-blit** | `BatchEngine`: snapshot/restore via `MTLBlitCommandEncoder::copyFromBuffer` (`StorageModePrivate`) | `d75293c` | `batch_engine_smoke` **5/5 PASS** (`174.9` vs `161.2`, `+8.5%`); HTTP `2.6K` Rust: **`B=4` `+14.6%`** (`59.0` vs `51.5`), **`B=8` `+10.8%`** (`74.0` vs `66.8`)! |
| [x] | **S5** | Fusão MoE stage3 (verify) — validar ROI | *no-go* | **Rejeitado no design:** `MOE_GATE_UP_SWIGLU`/`MOE_DOWN` (`8,192` TGs)/`SHARED_GATE_UP` já rodam concorrentes; fundir `down+combine` exigiria atomics ou colapso de grid; `shared_down+combine` economiza só `~0.2ms/step` (`<0.5%`) duplicando 24 especializações `qmv_wide` |
| [x] | **S6** | Profile PLE prefill → lookahead/prefetch se stall > `5%` | *no-go* | **Medido (`LLMH_V12_PROFILE_LAYERS=1`, `9,022` tok frio, `9.586s`):** `layer 18 moe` `0.589s` vs `layer 10` `0.191s` → **`delta=0.398s` (`4.15%` < `5%` gate; `0%` em turnos quentes/decode)** |
| [x] | **S7** | Documentação final (`docs/architecture/llm-homelab-engine-guide.md`) + comparativo M3 Max | *pending* | `llm-homelab-engine-guide.md` (225 l.) + `CONTRIBUTING.md` (102 l.); 18 hashes verificados |
| [x] | **S8b–d** | GPU top-k verify (`CopyLogits::TopK(k)`, `blk_top::topk_rows`, `ThinkingTokenPolicy`) + A/B | `a7ae647`, `f20a291`, `3dacd00` | `accept_host_ms` **`746.9→0.69ms`**; `T=0.2`: **`84.14 tok/s (+13.5%, 19/20)`**, `T=0.6`: **`81.45 tok/s (+17.4%, 19/20)`** |
| [x] | **OPS-1** | Subir `LLMH_PREFIX_CACHE_MAX_MB` `2048 → 6144` (`Makefile:78`) | *pending* | Elimina cliff de evicção em `73,727` tok (`1,998.4 MB`, TTFT `111.9s`) no M3 Max 48 GB |
| [x] | **S8e-0** | Emitir `spec_prof:` (`SpecStats` por request) no `serve` (`engine_thread.rs`) | *pending* | Worker local **`ctx_bbed2d334734` (`pi/llmh`) ~1 min**, 3 arq. `+35` l., `server --lib` 16/16 PASS |
| [x] | **S8e-1** | Draft não-greedy com GPU `topk_rows` + `draft_probs` esparso (`Vec<(usize, f64)>`) + `shaped_distribution_from_topk` | `7381c8b` | Worker local **`ctx_6df2662affd2` (`pi/llmh`)**, 5 arq. `+451/-62`, `gpu --lib` **157/157**, `server --lib` **16/16** |
| [x] | **S8e-2** | Fundir `pending_mtp_history` + `draft_0` + `topk_rows` em 1 CB (`T>0`) | `10ac70d` | Worker local **`ctx_408f8ae17c8e` (`pi/llmh`, ~4.5m)**; `T=0.2`: **`97.96`**, `T=0.6`: **`99.97 tok/s`** (`accept_host_ms` `0.54–0.59ms`) |
| [x] | **S9** | Fusão GDN `recurrence → norm+gate` (opt-in `LLMH_VERIFY_GDN_FUSE=1`) | `bfd1ac8`, `4e7cc47` | Worker local **`ctx_ef4d28491ca1` (`pi/llmh`)**; paridade GPU **`max_abs==0.0` (`0.07s`)**; **`OUTPUT_BIT_IDENTICAL=True`**; A/B 3/3: **`+1.4%..+1.9%` (`121.2→123.1`, `114.2→116.2`, `113.1→114.7 tok/s`), `verify_ms -52..-92ms`** |
| [x] | **S10a** | Acelerar `VisionEncoder::attn` com Accelerate `cblas_sgemm` (`vision.rs`) | `b6c742b` | Worker local **`ctx_fdf4eb7a4276` (`pi/llmh`, ~3.5m)**; `model --lib vision` **7/7**; `1280×800` encode **`51–65s → ~5.1s` (`~10×`!)** (lazy load `1.26s`) |
| [x] | **S10b** | Otimizar `prefill_vision` via `prefill_batched_chunk` (`metal_engine.rs`) | `beedb65` | Worker local **`ctx_813864ae8acb` (`pi/llmh`, ~3.5m)**; **`vision_prefill_ms`: `21,025 → 1,350 ms` (`15.6×`!)**; E2E `1280×800` quente **`6.27s`** (frio **`7.59s`**) |
| [x] | **S3-q** | `quality_gate.py` teacher-forced `kl_mean` no `u8 group-16` (`LLMH_KV_DTYPE=int8`) | *measured* | `top1_exact=97.78%` (`441/451`), `nll_delta=+0.00067`, `kl_median=8.7e-5`, **`kl_mean=0.0135` (`>0.005`, FAIL)** → manter **`bf16` default**, `u8` opt-in p/ capacidade |

---

## 5. Regras de Execução & Governança
- **Hardware:** GPU exclusivamente em **AC Power**, **1 processo GPU por vez** sob `lockf -k /tmp/llmh-pack.lock`, coordenando porta `:8011` com a aba `OC`.
- **Segurança:** Sem `git push`/deploy. **Não tocar** `docs/benchmarks/ratchet.json` nem `docs/tasks/TASK-003-artifacts/compare_V12.json`.
- **Critério de promoção:** Só vira default no `Makefile` / código o que **bater o baseline no `bench_coding_agent.py`** com paridade numérica/qualidade preservada. O que regredir ou ficar neutro é documentado e revertido ou mantido opt-in.
- **Orquestração:** Fatias independentes de CPU/design podem rodar em workers Orca; GPU é sempre serial.
- **Fora de escopo desta trilha:** Remoção de caminhos legados (ex.: server single) e refatoração estrutural — ficam para a aba dedicada depois que S0–S7 estiverem fechados.
