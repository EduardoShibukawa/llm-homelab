# Reference Inference Engine Audit — 2026-12-20

Auditoria focada de `llm-homelab` (Rust+Metal, Qwen4-35B-A3B, M3 Max 48 GB) contra os
engines de referência: **MTPLX / MTPLX-perf-qwen4**, **oMLX**, **Nibbler**, **Strata**.
Fontes: `docs/reference/llmh-vs-mtplx-findings.md`, `nibbler-analysis.md`,
`strata-analysis.md`, `inference-engine-ideas.md`, `docs/benchmarks/2026-12-20-batch-engine.md`
e inspeção targeted dos repos irmãos (read-only).

Estado atual de partida (baseline desta auditoria):
- Decode single-user: `SpecMetalEngine` MTP3 + SamLookup, **137–151 tok/s** (1k).
- Multi-agent: `BatchEngine` B=8 com `lowreg` MoE + streaming `wide_qmv` + vectorized
  `q8 dot(float4)` + AMX `simdgroup_matrix` `lm_head`: **180.9 agg tok/s** (B=8,
  `same_prompt`), 2.71× vs AR, step-1 top-1 4/4 exact.
- Gargalo restante: **prefill/TTFT GPU-bound** (8k: `prefill_ms ~7.38s`) e capacidade
  de contexto longo (32k: TTFT 34.8s, MTPLX OOM).
- Prefix cache multi-slot LRU já existe (`engine_thread.rs`: `LLMH_PREFIX_CACHE`,
  `_SLOTS`, `_MAX_MB`, exact hit + `extend_hit` comprovados), **default off**, sem
  block alignment nem disco.
- **Atualizações pós-auditoria (2026-12-20)**:
  - **Paged KV hot tier (Fases 1–3)** implementado e validado na GPU em `3f710f8` +
    `e4f3697` (`engine/crates/gpu/src/paged_kv.rs` + `kernels/paged_kv.metal`,
    `PAGE_TOKENS=64`, `refcount` + `fork_prefix` + `cow_if_shared`, cap dinâmico
    `qsa_context_cap_for_model` via `max_position_embeddings` e `LLMH_KV_BUDGET_MB`,
    paridade GPU `max_abs < 1e-4` PASS). Resta o tier frio em disco e o wiring
    default no `BlkQsa`/`BatchSlotPool`.
  - **MTP adaptativo (`LLMH_MTP_ADAPTIVE=1`)** já existe e está ligado no `serve`
    (além do `depth=2/3` fixo dos benchmarks).
  - **QSA sparse indexer em `qwen4_moe`** reativado em `395888a` (antes era pulado
    por `is_hf_qwen35_moe`), com needle-in-a-haystack `5/5` até `7,500` tok e teto
    elevado para `256K` (`074499c`).

Legenda de status: `have` / `partial` / `missing`. Esforço: S (<1 dia) / M (1–3 dias) / L (>3 dias).

---

## 1. MTPLX / MTPLX-perf-qwen4

Repo `MTPLX` (branch principal) + `MTPLX-perf-qwen4` (branch `perf/qwen4-moe-cpp-metal`,
kernels Metal nativos + lanes compiladas). Mesmo modelo Qwen4-35B-A3B, medido lado a lado
em `llmh-vs-mtplx-findings.md`.

### 1.1 Prefill chunk adaptativo por memória — `missing`
- **Técnica/arquivo:** `settle_wide_prefill_chunk` + `_wide_prefill_pressure_fraction`
  (admissão a 0.97 do limite Metal), `MTPLX/mtplx/generation.py`,
  `MTPLX/mtplx/server/prefill_safety.py`, teste
  `tests/test_wide_prefill_chunk_after_reclaim.py`.
- **Estado llmh:** chunk **fixo** 2048 (`engine/crates/gpu/src/prefill.rs:231`
  `static CHUNK: OnceLock<usize>`, `LLMH_PREFILL_CHUNK`). Achado #1 do findings doc,
  ainda não portado ("Nosso chunk é fixo").
- **Impacto esperado:** elimina OOM em 32k (MTPLX OOMou onde llmh rodou), reduz
  variância de TTFT sob pressão de memória; habilita chunks maiores quando há headroom.
- **Sketch:** em `prefill.rs`, trocar `PrefillChunkStrategy::Fixed` por variante
  `MemoryAdaptive` que consulta resident budget do `MetalEngine` (já existe arena +
  contexto Metal em `metal_engine.rs::open_with_context`) e escolhe 2k/4k/8k por
  admissão; `next_chunk_rows()` já consome `prefill_cfg.chunk`. **S/M, risco baixo**
  (caminho já parametrizado, só a política muda).

### 1.2 Session bank / prefix KV block-aligned + restore de maior prefixo — `partial`
- **Técnica/arquivo:** `MTPLX/mtplx/session_bank.py`, `mtplx/cache_bank/cold_tier.py`,
  `mtplx/prefill_plan.py` (KV block-aligned, restore do maior prefixo comum, tier frio).
- **Estado llmh:** prefix cache 1→N slots com snapshot completo (GDN conv/rec + QSA +
  PLE + history) existe e foi comprovado (exact hit 0.92s→0.135s; `extend_hit`
  multi-turno). Faltam: **block alignment** (compartilhar prefixos parciais entre
  conversas divergentes), **default on** para agentes, e `prefill_continue` batched
  (hoje token-a-token — noted no findings doc 2026-12-18).
- **Impacto esperado:** TTFT ~0 em repeat/agent loops; `extend_hit` com delta grande
  hoje paga prefill token-a-token — batched continua cortaria delta prefill ~Nx.
- **Sketch:** `engine_thread.rs::PrefixCache` já tem `find_longest_prefix_idx`;
  adicionar `prefill_batched_with_hidden_from` no caminho `extend_hit`
  (`metal_engine.rs` já expõe esse método para o path batched) + flip do default
  `LLMH_PREFIX_CACHE=exact` para serve-agent. **M, risco médio** (exige G-ident no
  path batched — já sabemos que batched ≠ bit-identical ao token path, tasks 19/20;
  resolver primeiro a paridade numérica do path batched).

### 1.3 MoE packed gate+up projections (dispatch reduction) — `have` (kernel) / `partial` (single-request)
- **Técnica/arquivo:** `MTPLX/mtplx/moe_packed_projections.py` — concatena gate+up no
  load time, um matmul em vez de dois por MoE; ganho é **dispatch count**, não
  aritmética ("several hundred kernel launches... far below the memory-bandwidth
  roofline").
- **Estado llmh:** o BatchEngine já funde em kernel (`KERNEL_MOE_GATE_UP_SWIGLU`,
  `batch_engine.rs`); o caminho single-request `verify` usa `k_batch_moe_gate_up_swiglu`
  também (tile n≤4). Equivalente alcançado via fusão de kernel em vez de packing de
  pesos. **Have** no caminho de decode batched.
- **Impacto:** já capturado; manter como referência quando o caminho single-request
  divergir.

### 1.4 Fixed-M compiled verify lane (capture/compila shapes fixas) — `missing`
- **Técnica/arquivo:** `MTPLX/mtplx/qwen4_fixed_verify.py` — banco compila um forward
  por comprimento; lane default-on após A/B M3 Max ("compiled replay beat the eager
  verifier at every measured context with zero probe failures");
  `MTPLX-perf-qwen4`: commit `bfd3be01` "qwen4 fixed-M verify as a native-engine
  replay site", `3c9c67de` "compiled Qwen4ExpMTP draft tail" (mx.compile do tail
  pós-QSA **só após bitwise parity probe** contra o eager).
- **Estado llmh:** decode já tem `plan.rs` (DAG de ~2.052 dispatches pré-resolvidos,
  replay sem alloc) — o análogo de "compiled replay" existe para o trunk; o que falta é
  **compilar o verify/draft window por shape** (MTP depth 2 => shapes fixas) e o
  **padrão "compile behind parity probe"** do perf branch.
- **Impacto esperado:** decode latency single-user (hoje 137–151 tok/s; MTPLX decode
  61–70 tok/s — já ganhamos, mas o headroom de dispatch é o mesmo princípio).
- **Sketch:** estender `verify/` com bank por (depth, rows); parity probe obrigatório
  (já há infra `parity_s*` tests). **M, risco médio** (shapes fixas; fallback eager).

### 1.5 GDN fused conv+norm parametrizado por geometria — `partial`
- **Técnica/arquivo:** `MTPLX-perf-qwen4` commit `3c9c67de`: kernels GDN com C/KEY/QK
  como template params, geometrias (8192,2048) e (10240,2048), selfcheck bitwise por
  geometria (`mtplx/kernel_selfcheck.py`).
- **Estado llmh:** `blk_gdn.rs` + `k_gdn.rs` existem com `MAX_ROWS` estendido para B=8
  (`batch_slots.metal` tem `k_batch_gdn_conv1d`/`k_batch_gdn_recurrence`), mas sem
  parâmetrização de geometria + probe bitwise por geometria.
- **Impacto:** portável como **disciplina** (selfcheck por geometria) mais do que
  código; nosso modelo alvo tem shapes fixas.
- **Sketch:** adicionar probe de geometria no `kernel_selfcheck` equivalente
  (`cargo test` de paridade por shape). **S, risco baixo.**

### 1.6 Chat encode cache (SHA256 + LRU) — `missing` (baixo valor p/ nós)
- **Técnica/arquivo:** `MTPLX/mtplx/chat_encode_cache.py` (memo por segmento evita
  retokenizar histórico).
- **Estado llmh:** tokenização no server é barata vs prefill GPU (HOST_PROF:
  `vf_encode 0.8ms/step`); ganho mensurável desprezível. **Não priorizar.**

### 1.7 Memory plan / OS admission — `partial`
- **Técnica/arquivo:** `MTPLX/mtplx/memory_plan.py`, `os_memory.py`,
  `system_memory.py`, `thermal.py` (admissão por pressão, thermal sidecar).
- **Estado llmh:** `arena.rs` (bump allocator, sem alloc por step) + byte budget do
  prefix cache (`LLMH_PREFIX_CACHE_MAX_MB`) + menção a byte budget em `engine_thread.rs`.
  Falta política de admissão por pressão de memória do macOS (memoria unificada 48 GB,
  teto de segurança 22–26 GB por sessão — ver AGENTS.md).
- **Impacto:** estabilidade multi-agente + 32k; evita OOM silencioso.
- **Sketch:** checar `os_proc_listraced`/pressure sources no admit de request em
  `engine_thread.rs`; reduzir slots/chunk antes de negar. **S/M, risco baixo.**

---

## 2. oMLX

Repo `/Users/shibuka/Projetos/omlx` (fork MLX-based, Apple Silicon, server multi-model).

### 2.1 KV cache paginado em 2 tiers: GPU hot (CoW + prefix sharing) + SSD cold — `missing`
- **Técnica/arquivo:** `omlx/cache/paged_cache.py` + `omlx/cache/paged_ssd_cache.py`
  (blocks em safetensors, dir por hash, LRU, startup scan; "restored from disk instead
  of recomputed... even after a server restart" — README L188–191). Inspiração vLLM.
- **Estado llmh:** **hot tier (Fases 1–3) pronto e validado na GPU** (`3f710f8` +
  `e4f3697`: `paged_kv.rs` + `paged_kv.metal`, `PAGE_TOKENS=64`, `refcount`,
  `fork_prefix`, `cow_if_shared`, `qsa_context_cap_for_model`). Falta wiring default
  em `BlkQsa`/`BatchSlotPool` e o **tier frio em disco** (prefix cache atual é
  RAM-only).
- **Impacto esperado:** (a) TTFT ~0 após restart de serve em agentes (hoje cold
  prefill sempre); (b) RAM: hoje o snapshot do prefix cache copia KV inteiro por slot
  (`PrefixCacheSlot.logits` + snapshot); páginas compartilhadas eliminariam cópias
  entre conversas que compartilham system prompt; (c) contexto 32k+ com pool maior.
- **Sketch:** maior peça da lista. Fases: (1) bloco de 256 tokens + page table por
  conversa em `metal_engine.rs` KV; (2) refcount + CoW de página parcial; (3) tier
  disco opcional. **L, risco médio-alto** (correta exige G-ident por página; começar
  só em contexto >N).

### 2.2 TurboQuant KV quantization — `missing`
- **Técnica/arquivo:** `omlx/turboquant_kv.py` (wrapper `mlx_vlm.turboquant` +
  `BatchTurboQuantKVCache` para o scheduler de continuous batching).
- **Estado llmh:** zero KV quant (`rg -i "kv.?quant"` vazio no engine).
- **Impacto esperado:** RAM/capacidade: KV bf16 Qwen4 ≈ 21.7 KB/token (números
  Nibbler análogos) → int8 corta ~2×; 32k ctx e mais slots de prefix cache cabem no
  budget de 2 GB. Decode le menos KV → pequena ganho de banda em ctx longo.
- **Sketch:** atrás do gate de qualidade (§4.1): quantizar KV p/ int8 com escala
  power-of-two por 32 (evidência Nibbler gate D2: passa); kernel em
  `k_batch_kv_append`/sdpa já isolados em `batch_slots.metal`. **M, risco de
  qualidade** — só com gate PASS.

### 2.3 SpecPrefill: admission/scoring de draft no prefill — `missing`
- **Técnica/arquivo:** `omlx/specprefill/{policy,planning,draft,target}.py` — decide
  quais tokens do prompt pontuar/draftar com threshold + `keep_pct` excluindo o
  system prefix cached.
- **Estado llmh:** prefill é always-full; não há política de "quanto do prompt
  precisa mesmo de score". Baixa prioridade vs 2.1/2.2.
- **Impacto:** TTFT marginal em prompts longos com prefix cached. **M, risco baixo.**

### 2.4 DFlash block-diffusion speculative decoding — `partial` (direção coberta por MTP)
- **Técnica/arquivo:** `omlx/speculative/dflash/{drafter,kernels,selection,depth}.py`
  (crédito a dflash-mlx); README cita fused DSA prefill ~30× (845 vs ~29 tok/s M3
  Ultra) como prova de kernels fundidos.
- **Estado llmh:** MTP depth 2 + SamLookup no single-request; **batched spec decode é
  o item #1 de "Remaining Work"** do benchmark 2026-12-20 ("200–300+ agg tok/s").
- **Impacto:** é o maior teto de decode do roadmap próprio (§5 prioridade #2).
- **Sketch:** ver §5.2. **L, risco médio.**

### 2.5 Custom kernels de quant (trellis/oQh, lowbit, nax skinny qmm) — `missing` (exploratório)
- **Técnica/arquivo:** `omlx/custom_kernels/{trellis,lowbit,quant_matmul,nax_*}`,
  `docs/oQ_Quantization.md`, `affine4.md`, `affine8.md`.
- **Estado llmh:** q4/q8 packed próprios (`pack.rs`, `hf2pack`); sem trellis/trellis-like.
- **Impacto:** só se decidirmos trocar formato de peso; hoje o pack MTPLX-Bare-Speed
  já nos dá 21.6 GB com qualidade aprovada. **Não priorizar** (L, risco alto).

---

## 3. Nibbler

Análise consolidada em `docs/reference/nibbler-analysis.md` (repo C++/CUDA, um modelo,
uma máquina; portamos **método**, não código).

### 3.1 Byte budget por token como métrica de design nº1 — `missing`
- **Técnica:** `T_round(W) = (B_dense + B_experts + B_draft + B_state)/280GB/s +
  t_fixed`; tabela GiB/token por componente; toda otimização declara "bytes removidos".
- **Estado llmh:** nenhum (`rg bytes_per_token` só em docs). Temos `roofline_profile`
  conceitual em MTPLX (`mtplx/roofline_profile.py`) mas nada nosso.
- **Impacto:** não é speedup direto; é o critério que torna cada proposta abaixo
  auditável. **S, risco zero.**

### 3.2 Gate de qualidade KL/top1/NLL + forced routing + bootstrap — `partial`
- **Técnica:** `tests/gate` do Nibbler: corpus 35 docs/34.8k posições, top-256
  logprobs, forced routing isola erro aritmético do routing chaos, thresholds
  (mean KL ≤0.005, p99 ≤0.05, top1 decided ≥99.9%), `compare.py` PASS/FAIL.
- **Estado llmh:** temos paridade **bitwise/numérica por stage** (extensa suíte
  `engine/crates/gpu/tests/parity_s*.rs`, `bf16emu_*`) e `bench/gate/run_gate.py`
  (LiveBench-style, Newcombe interval) — mas **não** há gate KL/NLL com bootstrap sobre
  corpus de tokens para mudanças lossy (quant KV, formatos novos).
- **Impacto:** destrava §2.2 (KV quant) e futuros kernels lossy com segurança.
- **Sketch:** `bench/gate/` novo runner: corpus próprio (chat/código/agent/copy),
  score mode no engine atual como referência stage-1, métricas KL/top1/NLL +
  bootstrap por doc. **M, risco baixo** (infra de teste).

### 3.3 Harness A/B B/A reprodutível — `partial`
- **Técnica:** alterna A B B A na mesma sessão, seed fixa, warmup, p50/p95, registra
  ruído (~10% drift entre sessões).
- **Estado llmh:** `bench/decode_bench/run_decode.py` + `bench/analyze_ab.py`
  (cluster-bootstrap por task) existem; falta o protocolo alternado com lock de GPU
  (`lockf /tmp/llmh-pack.lock` já é regra do projeto) e relatório de variância.
- **Sketch:** wrapper `bench/ab/run_ab.sh` em volta do run_decode + analyze_ab.
  **S, risco baixo.**

### 3.4 Paged KV + refcount + CoW de página parcial — `missing`
- Idêntico à conclusão do §2.1 (convergência oMLX/Nibbler/vLLM/mistral.rs). Fonte
  de evidência extra: fork de prefixo custa ≤5.6 MB / ~40 µs de cópia.
- **L, risco médio-alto.** Ver §5.

### 3.5 Prompt-lookup drafting (CPU) — `partial`
- **Técnica:** matcher de sufixo do próprio prompt+output, calibração por classe de
  match, política de custo; ótimo para edit/rewrite/copy.
- **Estado llmh:** `SamLookup` no spec engine cobre parte (lookup por amostra); não há
  matcher de sufixo dedicado com calibração E/T.
- **Impacto:** decode em tarefas de edição de código (nossas tasks reais). **M,
  risco baixo** (CPU puro, fallback = sem draft).

### 3.6 Chunked prefill layer-by-layer com interleave decode — `partial`
- **Técnica:** sub-grafos de 4 camadas; entre subgrafos o host roda 1 decode round;
  escritor espera ≤1 subgrafo (~60 ms), não o chunk inteiro.
- **Estado llmh:** prefill chunked+pipelined existe (`LLMH_IDXP_PREFILL_PIPE`,
  `PrefillPathStrategy::Batched`); **falta interleave com decode** — relevante quando
  `BatchEngine` tem slots ativos e um novo agente entra (item #3 do "Remaining Work"
  do benchmark: "Overlap / reduce prefill cost when admitting new agents").
- **Impacto:** p95 em multi-agente (hoje n=4 cold: prefill 4×0.7s domina wall).
- **M/L, risco médio.**

### 3.7 Planner de batch por custo medido E/T — `missing`
- **Técnica:** mede T(rows,slots,ctx) no device, escolhe janela/drafts por ganho
  marginal; poda drafts com muitos slots.
- **Estado llmh:** B fixo 1..8; nenhum planner. Já sabemos do cliff de colisão de
  experts em B=5..8 (tiling 2× relê pesos) — um planner que **poda B quando a união de
  experts cresce** é o remédio direto do registro "B=4 > B=8 em prompts colidentes".
- **M, risco baixo** (política acima de kernel).

### 3.8 Head screen em 2 estágios (int16 2-plane, top-K exato) — `missing`
- **Técnica:** passa 1 lê plano alto + screen provado; passa 2 reavalia só candidatos
  cujo upper bound alcança top-K.
- **Estado llmh:** `lm_head` já otimizado (AMX `simdgroup_matrix` + `dot(float4)`);
  head não é mais o gargalo medido (lm_head SGM deu só -0.6/-0.87 ms). **Não
  priorizar** até perfil mostrar head no topo.

---

## 4. Strata

Análise em `docs/reference/strata-analysis.md` (C++/CUDA; tiers + expert cache +
spec controller por custo).

### 4.1 Expert residency manager (3 tiers + profile persistente) — `missing` (baixa prioridade no host atual)
- **Técnica:** `{GpuResident, RamResident, FileBacked}` por expert, ranking estático +
  contadores decaídos, `--resident-budget-gib`, profile salvo por workload.
- **Estado llmh:** pesos 100% residentes (21.6 GB do pack); em M3 Max 48 GB com teto
  22–26 GB isso cabe. Valor real seria em Mac 16 GB (alvo citado nos packs Strata
  Compact 11.49 GB). **L, alto effort; só se houver alvo 16 GB.**

### 4.2 KV streaming/quant por faixa de contexto — `missing`
- **Técnica:** `--kv int8` default; `--kv-streaming auto` a partir de 64K (KV em RAM,
  janela quente em VRAM); `--kv-grow` devolve VRAM ao expert cache.
- **Estado llmh:** KV sempre residente, bf16. Convergência com §2.2/§3.4.
- **M, risco de qualidade** (gate primeiro).

### 4.3 Prefix reuse real + cache de sessão em disco — `partial`
- **Técnica:** "keeps the conversation and reads only what is new"; save/restore
  `POST /slots/0?action=save|restore`; conversation cache on disk opt-in.
- **Estado llmh:** `extend_hit` prova delta-prefill em RAM; falta persistência disco
  (mesma conclusão do §2.1 tier frio). **M (disco), risco médio.**

### 4.4 Prefill chunk planner orientado a working set — `missing`
- **Técnica:** chunk/ring = máximo que mantém pipeline cheio sem thrash; planner por
  RAM/IO.
- **Estado llmh:** fixo 2048; convergência com §1.1 (nossa versão: planner por
  pressão de memória Metal, não por PCIe). **S/M, risco baixo.**

### 4.5 Spec controller por custo com EMA (MTP vs lookup vs none) — `partial`
- **Técnica:** `engine/src/spec/controller.cpp`: `step_ms = dense + cpu_miss + sync +
  draft`; compara `E/step_ms` vs min_gain; EMA por posição (`mtp_p_`) e bucket de
  match (`lookup_q_`); drafts verificados como MTP => qualidade preservada.
- **Estado llmh:** `LLMH_MTP_ADAPTIVE=1` já existe no `serve` (depth adaptativo);
  SamLookup existe; falta o controller explícito `E/step_ms` com EMA por posição
  (`mtp_p_`) e bucket de match (`lookup_q_`) para desligar draft quando aceitação cai.
- **Impacto:** decode robusto em tasks divergentes (hoje draft sempre on). **M,
  risco baixo** (telemetria de aceitação já existe no spec engine?).

### 4.6 issue/collect para sidecar IO — `n/a` hoje
- **Técnica:** `ple_reader.cpp`: direct 4KB reads, dedup de página, row cache
  set-associative; esconde latência de SSD sob embedding/layer0.
- **Estado llmh:** PLE roda como CPU sidecar gather no `plan.rs` (RAM); não há tabela
  SSD de 28.8 GB no nosso pack. Padrão só se adotarmos artefato PLE/Engram.

### 4.7 Telemetria de tiers/hit-rate — `partial`
- **Técnica:** expert hit rate, bytes lidos de RAM/file, drafts offered/accepted.
- **Estado llmh:** `host_prof.rs` (SRV_EMIT) cobre latência por fase; falta hit-rate
  de prefix cache e aceitação de draft exportados. **S, risco baixo.**

---

## 5. Top-5 Priority Queue (ROI × menor risco)

| # | Item | Origem | Status | Esforço | Risco | Ganho esperado |
|---|---|---|---|---|---|---|
| 1 | **Fechar prefix cache para agente**: default-on no serve-agent + `prefill_continue` **batched** no `extend_hit` + resolver paridade numérica do path batched (tasks 19/20 → 20/20) | MTPLX session_bank + próprio findings doc | partial | M | médio | TTFT 2ª+ request ~0.9s→~0.15s (comprovado); delta prefill multi-turno Nx menor |
| 2 | **Batched speculative decode sobre `BatchEngine`** (MTP depth 1–2 + SamLookup por slot, verificação em 1 passe) — já é o item #1 do "Remaining Work" do bench 2026-12-20 | Nibbler A13/A14 + Strata controller + oMLX dflash | missing | L | médio | 180.9 → **200–300+ agg tok/s** em B=4..8 (meta do próprio benchmark doc) |
| 3 | **Prefill chunk adaptativo por pressão de memória** (substituir `OnceLock` fixo por admissão 0.97-style) + telemetria do chunk escolhido | MTPLX `settle_wide_prefill_chunk` + Strata planner | missing | S/M | baixo | 32k sem OOM, TTFT 8k/32k com menos variância; habilita chunk maior sob headroom |
| 4 | **Gate de qualidade (KL/top1/NLL + bootstrap) + harness A/B B/A + byte-budget por token** — infra que destrava tudo que é lossy e torna cada otimização auditável | Nibbler §3 (gate, A/B, byte model) | partial/missing | M | baixo | segurança para #5 e futuros kernels; elimina retrabalho de A/B não reprodutível |
| 5 | **KV int8 atrás do gate** (escala power-of-two/32, evidência gate Nibbler D2) para capacidade 32k+ e mais slots de prefix cache dentro do budget | oMLX TurboQuant + Strata `--kv int8` + Nibbler KV8 | missing | M | médio (mitigado por #4) | ~2× capacidade KV; 32k comfortable; +slots de prefix cache nos 2 GB; pequena banda a favor no decode longo |

**Não-objetivos desta fila** (e por quê): expert residency/3 tiers (§4.1 — só faz
sentido em alvo 16 GB; nosso host tem 48 GB com modelo residente), head screen 2-plane
(§3.8 — head deixou de ser gargalo após AMX SGM), trellis/quant format novo (§2.5 —
pack atual aprovado), chat encode cache (§1.6 — 0.8 ms/step, irrelevante), PLE SSD
sidecar (§4.6 — sem artefato no pack).

**Regra de execução** (do próprio repo): 1 hipótese por vez, toggle A/B, G-ident
(`idxj_verify_identity`), bench 1k/8k/32k com `run_decode.py` warmup, tasks temp=0
antes/depois, GPU em `lockf -k /tmp/llmh-pack.lock`, sem push/deploy.
