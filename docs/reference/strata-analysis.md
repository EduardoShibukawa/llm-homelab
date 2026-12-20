# Strata (Niko1221/Strata) — análise para llm-homelab (Rust+Metal)

Data da análise: 2026-12-19
Repo: https://github.com/Niko1221/Strata (engine C++/CUDA/HIP/SYCL/Metal parcial; foco aqui no design do engine)

## TL;DR (o que mais importa para Qwen 35B MoE em hardware limitado)

Strata trata MoE grande como um problema de *working set*: mantém em VRAM só o que é quente (attention/KV/residentes + cache adaptativo de experts), deixa **todos os experts em RAM** (ou mapeados em SSD) e calcula misses de expert na CPU em paralelo ao GPU. Para contexto longo/prompt grande, reduz pressão de VRAM com **KV streaming/quantização/crescimento on-demand** e faz prefill em **chunks grandes com ring de experts streamado por PCIe**. Para decode, combina **MTP (draft interno do modelo) + prompt-lookup/suffix drafting** escolhidos por um **cost model com EMA de aceitação**. O "ngram" deles não é speculative decoding textual: é uma **PLE table de 28.8 GB em SSD** lida por IO direto (4KB) com API `issue/collect` para sobrepor leitura com embedding/layer0.

## Fontes (concretas)

- README (modelos, requisitos, visão geral): https://github.com/Niko1221/Strata/blob/main/README.md
- HOW_IT_WORKS (arquitetura de tiers, draft/check): https://github.com/Niko1221/Strata/blob/main/docs/HOW_IT_WORKS.md
- DETAILS (referência técnica: memory modes, KV, prefill, decode, perf knobs): https://github.com/Niko1221/Strata/blob/main/docs/DETAILS.md
- MODELS (o que cabe na memória, picks por RAM/VRAM): https://github.com/Niko1221/Strata/blob/main/docs/MODELS.md
- QWEN36 (path Qwen3.6-35B-A3B, batching, chunk, visão): https://github.com/Niko1221/Strata/blob/main/docs/QWEN36.md
- N-gram PLE reader (SSD direct IO, row cache, issue/collect): https://github.com/Niko1221/Strata/blob/main/engine/src/ngram/ple_reader.cpp
- Header PLE reader (contrato/overlap): https://github.com/Niko1221/Strata/blob/main/engine/include/strata/ngram/ple_reader.hpp
- Suffix/prompt-lookup drafter: https://github.com/Niko1221/Strata/blob/main/engine/src/spec/suffix_drafter.cpp
- Draft source composition: https://github.com/Niko1221/Strata/blob/main/engine/src/spec/draft_source.cpp
- Spec controller (cost model + EMA + escolha MTP vs lookup): https://github.com/Niko1221/Strata/blob/main/engine/src/spec/controller.cpp
- HY4 Engram reader (sidecar em SSD, outro padrão de "engram"): https://github.com/Niko1221/Strata/blob/main/engine/src/ngram/hy4_engram_reader.cpp
- Código relevante de layout/execução: https://github.com/Niko1221/Strata/tree/main/engine/src/core , https://github.com/Niko1221/Strata/tree/main/engine/src/plan , https://github.com/Niko1221/Strata/tree/main/engine/src/prefill , https://github.com/Niko1221/Strata/tree/main/engine/src/qwen35

## 1) mmap/lazy load, offload RAM/SSD, placement por camada/expert

### O que o Strata faz
- **Tiers explícitos (Qwen3.8-Flash-Next 24.576 experts, 10 ativos/token):** GPU guarda atenção/DeltaNet/gates/routers/shared experts/head/MTP draft + KV (ou parte quente) + **expert cache** adaptativo; RAM guarda **todos os experts** pinados; SSD guarda tabela n-gram 28.8 GB (rows on demand). (HOW_IT_WORKS)
- **Regra prática de memória:** "RAM >= experts + ~10 GB" para modo normal; download/shard e footprint por quantização documentados (MODELS/DETAILS).
- **Modos low-RAM (seleção automática):**
  - `--mmap-experts`: mapeia experts de `experts.bin` do pack (ou GGUF in place) no file cache do OS; bom quando GPU grande/RAM pequena, mas com GPU pequena vira muito lento (SSD-bound). 
  - `--resident-experts`: copia para RAM apenas experts que o GPU não segura; nada de SSD no steady state.
  - `--resident-budget-gib N`: copia os N GiB mais quentes (ranking por profile) e lê o resto do arquivo; usado para UD-Q4_K_XL em 64GB.
  (DETAILS: "Memory modes")
- **Expert cache adaptativo:** cache em VRAM preenchido por experts mais usados e atualizado conforme conversa (`--adapt-every`, `--adapt-swaps`, `--adapt-decay`); pode salvar profile aprendido (`expert_profile_save`) e reutilizar no boot; dump de routing para reordenar profile.
- **Placement por camada/expert:**
  - GPU executa experts cacheados; CPU computa misses in-place simultaneamente (AVX-512/AVX2/ggml). 
  - `--pcie-frac` controla fração de misses enviados por PCIe vs CPU; auto-ajustado a partir de latência real do pool CPU.
  - Em split multi-GPU, reserva RAM para "lend regions" dos stages para prompt não cair em SSD (com knob `STRATA_SPLIT_LEND_RESERVE`).
  - `--kv-grow` / VMM (HIP) permite KV crescer sob demanda e devolver VRAM ao expert cache quando contexto é pequeno.
- **File tier Linux (muito relevante para SSD):** zero-copy quando páginas estão no page cache (`STRATA_COLD_OVERLAP`), io-prefetch threads, gate de decode, `STRATA_EXPERTS_SEQ_READAHEAD=1` (madvisa SEQUENTIAL para mappings de experts) com ganhos grandes em follow-ups quando working set não cabe no page cache; planner de chunk/ring baseado em memória host.
- **Qwen3.6-35B-A3B (path dedicado):** "keeps every expert it can on the graphics card and computes the rest on the CPU"; slots de batch custam ~1.5 GB/slot a 32K (KV fp32 das camadas de atenção + MTP) — tradeoff explícito entre paralelismo e VRAM de experts.

### Aplicação para nosso engine (Rust+Metal)

- Nosso gargalo equivalente: VRAM unificada Apple + pressão de memória em 35B MoE. O desenho "GPU cache de experts quentes + CPU/ANE? (ou CPU) para misses" mapeia bem para Apple Silicon (memória unificada elimina PCIe, mas *bandwidth* e *working set* continuam críticos; copiar/reativar pesos e layout ainda importam).
- A ideia mais portável: **orçamento explícito por tier** (resident GPU/metal heap, resident RAM, mmap/file-backed) + **perfil de calor por expert/layer** persistente por workload.
- O "resident-budget por perfil" é um meio-termo excelente entre mmap puro (latência alta) e carregar tudo.

## 2) ngram/engram sidecar, KV cache, prefix reuse

### O que o Strata faz
- **PLE n-gram table como sidecar em SSD (não RAM):** tabela 28.8 GB (320,001,536 rows; 90B IQ4_NL ou 160B FP8). API split:
  - `issue(rows)` assim que token id é conhecido (antes de embedding+layer0);
  - `collect(ticket)` antes da layer 1 consumir rows.
  Isso esconde latência de SSD sob embedding/layer0. Implementação: direct unbuffered 4KB reads (`DirectFile`), dedup de páginas, ordenação por offset, limite `max_inflight`, row cache set-associative (8 ways, bounded, round-robin) para reuso dentro de prompt/sessão (não é a tabela inteira), keepalive opcional para evitar wake penalty de SSD (ex. SN7100). (ple_reader.hpp/.cpp)
- **Engram (Hy4):** `hy4_engram_reader.cpp` indica sidecar Engram (67.6 GB no modelo Hy4) streamado do SSD — padrão separado do PLE de n-gram.
- **KV cache:**
  - `--kv int8` default; `--kv q4_0` (Hadamard rotation) e `--kv k8v4` (keys 8b, values 4b rotacionados) para reduzir footprint.
  - `--kv-streaming on|off|auto` a partir de 64K: KV residente em RAM e só janela mais lida em VRAM (`--kv-resident 32768`), custo ~13.7 KB/token em RAM; libera VRAM para experts.
  - `--kv-grow`: KV aloca VRAM sob demanda; slots liberados voltam para expert cache; útil em 24GB- com contextos >=128K (CUDA 1-GPU; HIP com VMM).
- **Prefix reuse / conversation reuse:**
  - "After the first message, Strata keeps the conversation and reads only what is new, so follow-ups start in seconds." (HOW_IT_WORKS)
  - Cache de conversas em disco opt-in para Inkling (DETAILS seção "Inkling-2-Mini conversation cache on disk").
  - Save/restore de sessão (`POST /slots/0?action=save|restore`).
  - Prompt-lookup drafting reutiliza sufixo do contexto/prompt anterior para draftar quando repetição é detectada (code edits, quoted text) — é uma forma de reuse para acelerar decode, não de KV prefix tree global.

### Aplicação para nosso engine
- Para nós, **prefix/KV reuse** é o ganho de produto mais direto (chat com follow-ups, coding agent). Strata prova o valor do "ler só o delta" + cache persistente opcional.
- O PLE n-gram sidecar é interessante, mas dependente de formato/modelo específico (tabela no GGUF/pack e kernel de consumo). Só vale portar se nosso stack/modelo alvo tiver esse artefato.
- `issue/collect` é um padrão de design excelente para qualquer sidecar IO-bound (engram/ngram/logit bias tables): desacoplar *submit* do *need*.

## 3) prefill/decode otimizações, chunking, overlap

### O que o Strata faz
- **Prefill chunked:** até 8192 tokens por chunk (`--prefill auto`; 32768 opt-in em gfx12). "The experts of the next layer stream to the GPU over PCIe while the current layer's attention runs" (HOW_IT_WORKS/DETAILS).
- **Ring de experts em bytes, auto-sized:** `STRATA_RING_BYTES` / auto escolhe maior chunk que mantém ring cheio. Planner considera RAM/PCIe/SSD no Linux file tier.
- **CPU+GPU share no prefill:** CPU pool calcula experts que poucos tokens roteiam enquanto GPU processa o resto; auto por camada, com limites baseados em PCIe/link/pool (`STRATA_PREFILL_CPU_SHARE*`). Objetivo: maximizar tokens por leitura de expert (MoE gosta de chunk grande) sem estourar latência.
- **Overlap/pipelining:**
  - Streaming de experts next-layer sobre atenção da layer atual.
  - `--pipeline-windows` em multi-GPU / layer split.
  - Overlap de adaptive swaps (`STRATA_ADAPT_OVERLAP`), async launch de verify window, side mixer em branches.
  - Batch windows para múltiplos requests (decode em conjunto).
- **Decode/speculation:**
  - **MTP draft layer** do modelo: até 3 tokens, verificação em 1 passe sobre 48 camadas; 2.4-3.2 tokens/pass em média.
  - **Prompt lookup / suffix drafter**: até 5 tokens de cópia anterior quando aceitação/custo compensam (code edits/quoted text).
  - **Controller** escolhe `None | Lookup | MTP` por custo: `step_ms = dense + cpu_miss + sync + draft`; compara `expected_tokens / step_ms` com ganho mínimo; atualiza aceitação por EMA (`mtp_p_` por posição, `lookup_q_` por bucket de match length). (controller.cpp)
  - Drafts são verificados como MTP => qualidade final preservada.
  - Numeric progression draft (sufixo numérico) como heurística barata.
- **Chunking de KV/compute:** GDN chunked, chunked scoring etc., mas com tradeoffs por arch.

### Aplicação para nosso engine
- Em Metal, o análogo do "PCIe ring" é "IO/UMA staging + residency + command-buffer overlap". O padrão transferível: **pipeline de (prefetch pesos layer N+1) || (compute layer N)** e **chunking de prefill para amortizar carga de experts**.
- O controller de especulação baseado em custo real é mais robusto que heurística fixa (especialmente em Apple, onde CPU/GPU contention varia).

## 4) Suporte Qwen4-35B-A3B e requisitos de memória

### O que o README/MODELS dizem
- **Qwen4-35B-A3B (Strata packs, README):** Strata Compact 11.49 GB (12 GiB GPU), Balanced 22.64 GB (24 GiB GPU), Ultra 28.08 GB (32 GiB GPU). "Every pack starts on a 6 GiB graphics card or a Mac with 16 GiB, and runs faster with more memory." (README)
- **Qwen3.6-35B-A3B (Unsloth GGUF, MODELS/QWEN36):** UD-Q4_K_XL 22.9 GB (planejamento 32 GB RAM), UD-Q6_K_XL 32.6 GB (44 GB), Q8_0 37.8 GB (52 GB); mmproj 0.9 GB; roda NVIDIA/AMD (não Intel Arc/Mac engine nesse path, segundo docs). Engine mantém o máximo de experts na GPU e resto na CPU.
- **Implicação prática:** para 35B-A3B em consumer, Strata depende de quantização agressiva + offload parcial de experts + RAM suficiente para working set de experts (ou mmap com penalidade). Em Mac 16GB, os packs "Compact" são o alvo; performance escala com memória disponível.

### Aplicação para nosso alvo (llm-homelab)
- Nosso alvo (Qwen4 35B em hardware limitado, Apple/consumer) casa com a faixa "Mac 16GB / 6GB GPU" dos packs Compact — mas precisamos validar formato de pesos suportado pelo nosso engine (Rust+Metal) e custo real de KV+scratch.
- Precisamos medir **bytes/token efetivos** (pesos ativos + KV + temporários) e não só tamanho do arquivo.

## Ideias/learnings aplicáveis (priorizadas)

### P0 (alto impacto, baixo/médio risco, casa com nosso stack)
1. **Budget de memória em 3 tiers (VRAM/Metal resident, RAM, file/mmap) com seleção automática.**
   - Implementar modos equivalentes a `resident-experts` e `resident-budget-gib` antes de mmap puro.
   - Critério: `RAM_livre >= experts_fora_da_GPU + headroom` (Strata usa ~10GB/4GB conforme modo).
   - Links: https://github.com/Niko1221/Strata/blob/main/docs/DETAILS.md#memory-modes

2. **Expert cache adaptativo com profile persistente por workload.**
   - Manter ranking estático (profile) + contadores decaídos por janela de decode; swap N pares por janela.
   - Persistir profile aprendido (opt-in) separado por "tipo de uso" (chat/coding/agent) como Strata recomenda.
   - Links: DETAILS "Expert profile save" / HOW_IT_WORKS "expert cache".

3. **KV streaming + KV quantization escalonada por contexto.**
   - Política: KV int8 default; acima de N tokens, ativar streaming (KV em RAM, janela quente em VRAM) ou k8v4/q4.
   - Expor métrica de bytes/token de KV e VRAM liberada para experts.
   - Links: DETAILS "KV cache".

4. **Prefix reuse real (delta prefill) com cache de sessão.**
   - Garantir que follow-up reaproveita prefixo idêntico (hash de tokens+estado) e processa só sufixo novo.
   - Persistência opcional em disco para sessões longas.
   - Links: HOW_IT_WORKS "After the first message..." ; DETAILS session save/restore.

5. **Prefill chunk planner orientado a working set (não chunk fixo).**
   - Escolher chunk/ring pelo máximo que mantém pipeline cheio sem thrash de RAM/page cache.
   - Em Apple/Metal: chunk que maximiza reuso de experts por camada e mantém IO/prefetch em overlap.
   - Links: DETAILS "Chunk follows the host's memory", "Prompt chunk" (QWEN36).

### P1 (médio impacto, requer medição cuidadosa)
6. **CPU/GPU share no prefill para MoE esparso (ou equivalente UMA-aware).**
   - Em Apple Silicon, "CPU" pode ajudar em misses/experts frios enquanto GPU roda quentes; medir contenção de bandwidth unificada.
   - Gate por medição por camada (Strata mede e só habilita se pagar).
   - Links: DETAILS "STRATA_PREFILL_CPU_SHARE*".

7. **Spec decode com cost model adaptativo (MTP + prompt-lookup).**
   - Implementar controller que escolhe draft source por `E[tokens]/ms` com EMA por posição/match bucket e min_gain.
   - Prompt-lookup é barato e muito bom para edição de código/copy-edit; bom fit para nosso uso.
   - Links: controller.cpp, suffix_drafter.cpp, DETAILS "Speculation".

8. **Overlap explícito prefetch-next-layer/attention-current-layer.**
   - No Metal: usar buffers/heap residency + command queues para pré-carregar pesos de próxima camada/experts previstos.
   - Instrumentar com traces (tempo de compute vs wait de peso).
   - Links: HOW_IT_WORKS/DETAILS prefill streaming.

9. **Telemetria de tiers/hit-rate/pcie-share análoga.**
   - Expor: expert hit rate, bytes lidos de RAM/file, drafts offered/accepted, tok/s prompt/decode por faixa de contexto.
   - Sem isso, knobs de cache/chunk viram chute.
   - Links: DETAILS "Reading the tiers", /metrics.

### P2 (exploratórios / dependem de formato/modelo)
10. **Sidecar n-gram/engram via issue/collect (se o modelo trouxer artefato).**
    - Só se adotarmos modelo/formato com PLE/Engram. Padrão de IO: direct read 4KB, dedup por página, bounded row cache, keepalive.
    - Links: ple_reader.hpp/.cpp, hy4_engram_reader.cpp.

11. **Salvar/restaurar KV/sessão e parking de conversas.**
    - Útil para agente/IDE; reduz cold start de contexto.
    - Links: DETAILS session files / conversation cache.

## Action items propostos (concretos)

1. **[P0][medição]** Instrumentar baseline atual (Qwen4 35B alvo): RSS/Metal footprint, bytes KV/token, hit de reuse de prefixo, tok/s prefill/decode em 1K/4K/32K, % tempo esperando pesos. (Sem código no Strata; usar como critério de aceite.)
2. **[P0][design]** Definir "Expert Residency Manager" em Rust: estados `{GpuResident, RamResident, FileBacked}` por expert, com ranking estático + contadores decaídos; API `plan(step)` -> swaps. Inspirar-se no `--resident-budget-gib`/adapt tier. Ref: DETAILS memory modes.
3. **[P0][KV]** Implementar política de KV por faixa de contexto: int8 default + modo "KV em RAM / janela quente em VRAM" para contextos longos; medir ganho de VRAM para cache de experts. Ref: DETAILS KV cache.
4. **[P0][prefill]** Adicionar prefill chunk auto-tuner (começar conservador, subir até parar de ganhar) e logar chunk escolhido + motivo (memória/throughput). Ref: QWEN36 "Prompt chunk", DETAILS host-memory planner.
5. **[P1][spec]** Prototipar prompt-lookup drafter (suffix match) antes de MTP completo: janela de histórico, verificação batch, gate por aceitação observada. Ref: suffix_drafter.cpp, controller.cpp.
6. **[P1][spec]** Adicionar controller de política de draft (custo/benefício) com EMA; desligar automaticamente quando min_gain não bate. Ref: controller.cpp.
7. **[P1][io]** Se usarmos mmap/file-backed experts: implementar readahead sequencial e prefetch thread pool no macOS (equivalente conceitual ao `STRATA_EXPERTS_SEQ_READAHEAD`/io prefetch), com medição A/B. Ref: DETAILS Linux file tier.
8. **[P2][formato]** Avaliar viabilidade de pack nativo estilo `experts.bin` (layout amigável a mapeamento/residency) vs GGUF puro para nosso loader Rust. Ref: DETAILS `--mmap-experts` (pack experts.bin).

## Riscos / notas de fidelidade

- Strata é C++ e majoritariamente CUDA/HIP; várias otimizações são específicas de GPU/driver (CUDA graphs, HIP VMM, PCIe). Em Apple Silicon não há PCIe host<->GPU, mas há contenção de memória unificada e custos de residency/command submission.
- O PLE n-gram depende de artefato/table específico do modelo/formato; não assumir que Qwen4-35B-A3B no nosso formato terá a mesma tabela.
- "Qwen4-35B-A3B" aparece no README com Strata packs (11.49/22.64/28.08 GB). "Qwen3.6-35B-A3B" aparece em MODELS/QWEN36 como família Unsloth GGUF com path dedicado; tratar como famílias/formatos distintos ao planejar suporte.
- Números de desempenho do Strata são dependentes de hardware/versão (ver seção History no DETAILS); usar como evidência de direção, não como meta absoluta.

## O que eu faria primeiro no llm-homelab

1. Medir baseline + instrumentar tiers/KV/reuse (P0.1/P0.2/P0.3).
2. Implementar residency manager de experts + budget por profile (maior alavanca para 35B MoE em 16GB).
3. Fechar prefix reuse/delta prefill.
4. Só depois investir em speculative decoding (prompt-lookup primeiro, MTP depois).
