# Nibbler — análise e ideias transferíveis (llm-homelab / Qwen4 / Rust+Metal)

Fonte analisada (2026-12-19, branch main `2278754`):
- `README.md`, `BENCHMARKS.md`
- `docs/design/00-architecture.md` (documento de decisão: byte model, F1-F5, A1-A19, gate, milestones)
- `docs/spec/05-nvfp4.md` (formato NVFP4/FP8, W4A16/W4A8/W4A4, verificação numérica)
- `tests/gate/README.md` (gate KL/top1/NLL, forced routing, resultados M-A/kv8/W8A8)
- `src/engine/{cache,batch,lookup,policy,memplan}.{h,cpp}` (cache paginado+snapshots+host tier, batching, prompt lookup, planner/custo, plano de memória)

Contexto do Nibbler: engine C++/CUDA (~47k LOC) para **um modelo** (Qwen4-35B-A3B, checkpoint NVFP4 da NVIDIA) em **uma máquina** (RTX Spark N1X sm_121a, 128 GB LPDDR5X compartilhada CPU/GPU, Windows). Objetivo declarado: “rodar este modelo neste chip na velocidade que a memória entrega os pesos”.

## 1) Arquitetura de memória / pesos / quant (bytes por token, RAM vs VRAM)

### O que é
- **Modelo de bytes primeiro** (`docs/design/00-architecture.md` §1): decode é limitado por leitura de pesos.
  - Leitura medida ~279-283 GB/s (`cudaMalloc` na share) / 286-297 GB/s em grafo PDL; host-mapped ~240 GB/s (compartilha ~257 GB/s com device).
  - **4,84 GiB por token** (as shipped, 1 row): linear attn 1,88 + head 0,95 + HC/router/outros 0,72 + full attn 0,53 + routed experts 0,53 + shared 0,24. Drafter round 1,456 GiB (0,509 próprio + 0,947 head alvo).
  - Fórmula de round: `T_round(W) = (B_dense + B_experts(W) + B_draft + B_state) / 280GB/s + t_fixed`, `tok/s = AL_eff / T_round`. União de experts cresce com W/slots: `E_union(W) <= 256*(1-(1-8/256)^W)`.
- **Princípio “não encolher o modelo”**: experts roteados ficam no NVFP4 do checkpoint (byte a byte). Ganho vem de (a) stream sem pausas, (b) menos bytes onde o gate permite, (c) mais tokens por passada (drafts).
- **Precisão por estágios/grupos** (A6):
  - Stage 1 fiel: tudo como no checkpoint (NVFP4 experts, BF16 resto) — referência.
  - Stage 2 (atrás de gate): GDN proj, HC, head, attn q/k/v/o (seletivo por camada), shared expert (camadas selecionadas), `moe_y` f16, KV int8, drafter int8; router/indexer/norms/gates/PLE/embedding/n-gram mantidos. Formatos só se decodificam **exatamente** para f16 (A1).
  - Head stage 2: int16 fixo em 2 planos (alto/baixo), 1 cópia; passa 1 lê plano alto e faz screen provado; passa 2 reavalia só candidatos cujo upper bound alcança top-K. Exato para top-K.
  - KV: stage 1 BF16 (21.760 B/token, 287.700 tokens no pool); stage 2 int8 (11.840 B/token, 528.800). KV8 reduz capacidade/pressão de memória, pouco efeito em bytes lidos por round curto.
- **NVFP4 (spec/05)**: peso = `E2M1(code) * E4M3(block_scale_byte) * weight_scale_2` (f32). Bloco 16 valores ao longo do eixo de entrada; 2 códigos/byte; escalas UE4M3; `weight_scale_2` por matriz. 4,5 bits/peso efetivos (4 + 8/16). 30.720 matrizes de experts = 18,12 GB; tabela n-gram FP8 = 20,48 GB. `input_scale` existe (W4A4 calibrado) mas ativação em runtime depende do caminho; Nibbler usa W4A16/K3 (decode exato f16) e mediu A4/A8/MXFP8 (M-A: A16 ficou; 2 termos NVFP4 passavam gate mas ganho real pequeno).
- **Evidência W8A8/W4A8 (gate README)**: D2 (int8 ativação, escala power-of-two por 32, dense) passa; D1 por-row falha marginal; MXFP8 dense falha feio (KLD/p99). Para experts, transcode de peso sozinho barato; custo real é ativação MXFP8 (h pior que x). H4 (h int8/32, down weights int8/32, gate+up W4A8 estilo E2) é o melhor “rápido” viável no gate; ainda sensível.

### Onde fica (RAM/VRAM) — Nibbler (análogos para nós)
- **Arena device (share/VRAM), alocada primeiro e verificada** (F2/A9/A19): todos pesos lidos por round, KV paginado, estados GDN, staging, rings. Nada alocado/mapeado/liberado após start.
- **Host pinned/mapped (RAM, acessível pela GPU)**: embedding BF16 (0,95 GiB, 1 linha por token), codebooks do drafter (2×121 MiB), tabela n-gram 19,07 GiB, pool de snapshots, buffers de controle/loader. Embedding/n-gram ficam no host porque acesso é esparso (TLB/gather) e libera share.
- **Orçamento (8 slots, 32 rows, chunk 4K, share 29,7 GiB usável)**: pesos texto 21,19 + drafter 0,50 + scratch prompt ~1,00 + window/logits 0,10 + graphs 0,15 + estados 0,63 + reserva 0,30 = 23,87 GiB fixo; **resto (~5,83 GiB) vira pool de KV** (287k tokens BF16 KV, 528k com KV8). Host pinned ~24,33 GiB.
- **Plano de memória automático** (`memplan.*`): calcula KV/snapshots a partir de RAM/share livre, reserva de driver/display, headroom; reduz KV até floor antes de falhar; dá conselho de share mínima/máxima (Windows RAM + segmento shared mapeável). Falha de memória vira retry com pools menores.

### Transferência para Apple/Metal (Qwen4)
- Mapear “device arena verificada” para **buffers MTLHeap/residentes** com budget explícito; em Apple unified memory o “VRAM vs RAM” é um só pool, mas **residência/working set e pressão** continuam reais (e mapeado host = mesmo DRAM, porém com custo de pattern/TLB/cache).
- Manter **pesos quentes contíguos/estáveis**; coisas esparsas (embedding rows, tabelas gigantes) podem ficar em buffer separado/host-resident sem poluir o working set quente.
- **Byte accounting por token** deve ser a métrica de design nº1 (GiB/token × GB/s = teto). Para Qwen4, calcular B_dense/B_experts/B_kv/B_state por modo (decode/prefill).
- NVFP4 específico do Nibbler é amarrado a `mxf4nvf4`/fragment order Blackwell; em Metal isso NÃO porta. O que porta: *hierarquia* (pesos 4-bit, ativações 8/16 conforme gate, KV quantizado para capacidade), e a disciplina “só muda formato com gate”.

## 2) KV cache / prefix reuse / chunked prefill / batching / spec decode

### KV cache + prefix reuse (A17, `cache.*`)
- **KV paginado**: páginas de 256 tokens; tabela de páginas por conversa; páginas **refcounted**; fork de prefixo compartilhado compartilha páginas cheias e copia só a página parcial (<=5,6 MB, ~40 µs). Pool compartilhado entre conversas.
- **Snapshot de estado não-KV** em pinned host (73,2 MiB): estados GDN + conv history, n-gram (9 linhas + p1,p2), QSA TAILs, drafter ring. Restaura a ~240 GB/s (~0,3 ms). Não guarda KV duplicado.
- **Pontos de snapshot**: fim do system prompt (root); fim do último turno user/tool antes do header de resposta; fim da resposta. (Motivo: templates podem dropar reasoning; (2) é o último ponto que o próximo request certamente repete.)
- **Match**: maior prefixo comum de token-ids (com `cache_salt` separando contextos); retoma do snapshot mais novo <= prefixo comum cujas páginas KV existem; lê o resto por prefill. “Re-spelling”: se ids diferem mas bytes decodificados iguais, compara bytes (sem limite de 131k).
- **Takeover/fork**: continuação exata da conversa idle reutiliza páginas; fork compartilha prefixo.
- **Evicção LRU** sobre conversas idle (páginas+snapshots juntos). Sem spill de KV para host no v1; mas há **host tier**: KV pages + snapshots de conversa evictada são copiados para RAM pinned (LRU lá também) e trazidos de volta async quando match futuro compensa. Cópias rodam ao lado dos rounds (`prepare()` não bloqueante; batch espera quando preciso).
- **Exatidão**: resume produz mesmos bits que leitura fresca (F4); snapshots/pool sem alocação no caminho de request.

### Chunked prefill (A16)
- Chunks de até 4096 tokens (buckets 64/256/1024/4096), **camada por camada** sobre o chunk inteiro (peso lido 1x por chunk). Mesma aritmética do decode (F4/A1) para identidade.
- Prompt curto (<4096) pode usar path 4-bit; >=4096 usa path 8-bit (mais rápido; e no caso deles mais próximo do sem-atalho em KL). `prompt_k8` é exceção documentada à identidade bit-a-bit entre formas (pode desligar).
- **Interleaving** (D8): cada chunk vira subgrafos de 4 camadas; entre subgrafos o host pode rodar 1 decode round — escritores esperam no máx. um subgrafo (~60 ms num chunk 4K), não a leitura inteira.
- Commit de prompt: GDN state in place no fim do chunk; KV/group keys/TAIL/n-gram ring; drafter ring dos últimos 2047; último token vira row 0 do primeiro decode window.
- Leituras curtas (tool results) usam bucket 64, mesmo path.

### Batching (A18, `batch.*`)
- Até 8 slots por default (até 32 numa window; 16 em M8). Rows de todos slots ativos em uma **row table**, uma window por round; id de slot por row seleciona estado/páginas KV/sampling. Pesos densos lidos 1x para todas as rows.
- **Planner conjunto** (A13/`policy.*`): calibra sobrevivência de draft por bins de `q` (greedy/sampled) online; mede `T(R)` (tabela por rows/slots + offset EWMA / fator). Escolhe rows maximizando `E/T` (tokens esperados por ms), com custo marginal real (união de experts cresce com slots/rows). Com muitos slots, planner poda drafts.
- Prompt reads intercalados com decode (sub-grafo), uma stream; admite requests em slots livres; cancela por request entre rounds.
- Drafter: 1 block pass + 1 candidate head pass para todos slots draftados (limitado); acima de 16 slots só alguns draftam.
- **Identidade**: output não depende de carga/ordem de outros slots (A1-A4).

### Spec decode (A13/A14, `lookup.*`)
- **Duas fontes de draft**, escolhidas por `E/T`:
  - DFlash 2: bloco de 8 rows (anchor+7 mask) × 5 camadas; lê ring comprometido; head alvo nos rows 1..7 -> top-16; walk guloso produz d1..d7 e shares q. Pesos drafter pequenos (0,27-0,51 GB) mas head alvo caro.
  - Prompt lookup (host, CPU): maior match de sufixo recente na própria sequência (prompt+output) propõe continuação; calibra aceitação por classe de comprimento de match (geométrico por classe, EWMA/memória limitada) + política de custo. Bom para rewrites/edits/cópias.
- **Wide copy rounds**: ao confirmar cópia longa (>=16 match e muitos drafts aceitos), permite janelas maiores (até 128 rows / 127 drafts) com modelo de sobrevivência de “copy run” (Pareto + observações da request) em vez de geométrico puro.
- **Draft tree / leaves**: pode adicionar leaves (alternativas no 1º draft) quando E/T compensa (calibração separada).
- **Aceitação exata** (A14): sample-and-match (token sampled do alvo por row; mantém drafts enquanto igual). Greedy = argmax. Com A1-A5 logits iguais ao decode sozinho => saída idêntica com/sem draft. Gerador Philox counter-based (draw por posição absoluta) => determinismo/replay/cache-restore safe.
- **Modo rs (opcional)**: speculative sampling para amostragem (distribuição exata, não token-idêntico); default continua match.
- **Invariante de não-undo** (A11): KV escrito por posição (nunca lido acima da posição do row); GDN/n-gram/drafter/TAIL só commitam após saber `k` aceitos. `k==0` legal (cancel). Cancelamento só no boundary entre rounds.

### Transferência para Apple/Metal
- **Paged KV + refcounted prefix sharing** é diretamente aplicável e de alto valor (agent loops repetem prefixo enorme). Em Metal, páginas podem ser `MTLBuffer` suballocados; copy-on-write da página parcial idem.
- **Snapshot de estado não-KV**: muito útil se Qwen4/variante tiver estado recorrente (Mamba/GDN/conv) além de KV; separar “estado pequeno reconstituível/restaurável” de KV paginado.
- **Host tier** (RAM pinned) mapeia para memória unificada/tiers de pressão no macOS: manter conversas “mornas” comprimidas/fora do working set e trazer de volta async.
- **Chunked prefill layer-by-layer** + **interleave com decode**: essencial para TTFT e para não travar geração concorrente. Em Metal, usar command buffers/encoders menores por sub-chunk.
- **Prompt lookup** é portável 100% (CPU). Baixíssimo risco, ótimo para edit/rewrite/copy de código.
- **Planner por custo medido (E/T)**: portar conceito (medir ms por forma/rows/slots no device real, calibrar aceitação online). Não copiar números.
- **Spec decode por drafter pequeno**: portável em ideia, mas DFlash2 é específico do modelo/checkpoint; validar custo de “head pass alvo” no nosso stack.

## 3) Como medem qualidade (gate KL/top1) e performance (A/B)

### Qualidade
- **Gate interno (A7, `tests/gate`)** — compara candidato vs **referência stage-1 fiel** (mesmo engine, sem atalhos) em score mode.
  - Corpus G: 35 docs / 34.860 posições (chat, score, copy, agent), 30.112 após dedup de prefixos repetidos; inclui docs longos (>2k tokens) para exercitar seleção QSA.
  - Por posição guarda top-256 logprobs + massa restante + logp do token real; também experts roteados.
  - **Forced routing**: replay dos experts da referência para isolar erro aritmético do “routing chaos” (diferença pequena de peso muda roteamento e explode KL aparente). Free routing reportado com limites só onde faz sentido.
  - Métricas: KL(F||C) (mean/p99, bootstrap 95% por blocos/docs), top-1 agreement (geral e “decided” margin>=1 p>=0.5), delta NLL do token real; cumulativo para todos stage-2 juntos. Drafter julgado por AL (acceptance length), não por KL de saída.
  - Limiares (single): mean KL <=0.005, p99 <=0.05, top1 decided >=99.9%, delta NLL <=+0.003; cumulativo mean KL <=0.02 e golden/copy preservados.
  - Saídas: `compare.py` dá PASS/FAIL; também mede null candidates (sensibilidade) e emulação de formatos (fake quant) antes de implementar kernel.
- **Validação externa de fidelidade**: `llama-perplexity --kl-divergence` contra **Qwen BF16 original em llama.cpp** (wikitext + código próprio), mesma tokenização/posições; reporta KL mean/median/p99, same-top, perplexity delta, RMS Δp. Também compara llama.cpp NVFP4 GGUF. Transparente sobre limites (top-256 partition para Nibbler, chunks 4K, sem benchmark de tarefas, sem medir drafts).
- **Regra operacional**: toda mudança lossy passa no gate; speedups “semânticos iguais” devem ser bit-identical.

### Performance
- **A/B dentro da mesma sessão** (AGENTS): alterna A B B A; nunca compara com número de ontem. Reconhece ruído: ~10% drift de clock entre sessões, ±5% run-to-run por draft/timing, 15% entre prompts.
- Mede com **timings do próprio servidor** (`timings`), cenários reais de coding agent (new code, rewrite, agent edit, tests, think-then-code; C++/C#/JS; prose; prefill 4K..1M; 1/2/4/8 concorrentes). Seed fixa, cache de prompt off, marca fresca no prefill.
- “Correct before fast”: testes de identidade bit-a-bit (decode window vs token-a-token; chunked prefill vs windows; resume vs fresh; 8 slots vs 1). Suite grande (~48 runs) antes de merge.
- Planejamento por **byte model** + priors medidos (`policy.RoundCost`/tabelas) e calibração online.

### Transferência para Apple/Metal
- Adotar **gate próprio** no llm-homelab: referência = caminho mais fiel (BF16/FP16 ou kernel baseline) + corpus representativo (chat, código, agent/tool traces, copy/rewrite, long context). Métricas KL/top1/NLL com bootstrap.
- Separar **erro de kernel/quant** de **nondeterminismo de roteamento/MoE** (forced routing / fixed routing replay) — isso evita falsos negativos/positivos.
- Para speed: padronizar **A/B B/A** com lock de GPU, mesmo prompt/seed, warmup, e relatório de variância. No nosso caso também registrar AC/thermal.
- Bit-identity tests para otimizações “neutras” (fusão, layout, chunking, cache reuse) — perfeito para Metal kernels.

## 4) Ideias / action items priorizados (para llm-homelab, Qwen4, Rust+Metal)

### P0 — alto impacto, baixo/medio risco, portável já
1. **Formalizar byte budget por token (decode/prefill)** para Qwen4 no nosso engine.
   - Entregar: tabela B_dense/B_attn/B_experts/B_kv/B_state/B_draft + teto GB/s medido no Mac.
   - Uso: toda otimização precisa declarar “bytes removidos” ou “ms fixos removidos”.
2. **Gate de qualidade automatizado (KL/top1/NLL + bootstrap)**.
   - Referência: implementação fiel atual; corpus: prompts reais nossos + código + agent/copy; modo “forced routing” se MoE.
   - Regra: nenhum quant/layout novo sem PASS; cumulativo versionado.
3. **Harness de A/B B/A reprodutível** (script) com ruído/variação.
   - Fixar seed, cache off/on controlado, warmup, N runs alternados, p50/p95, tokens/s e TTFT.
4. **Prompt lookup drafting (CPU)** para cenários de edição/rewrite.
   - Implementar matcher de sufixo + política conservadora por classe de match; fallback para sem draft.
   - Medir em tarefas “editar arquivo / copiar trecho / tool loop”.
5. **Prefix/KV reuse por prefixo comum (hash/id match) + snapshot leve**.
   - Começar por match exato de token ids; snapshots em pontos de turno; invalidar com segurança.
   - Medir TTFT em conversa multi-turno de agente.

### P1 — impacto alto, exige cuidado de corretude
6. **KV paginado com refcount + fork/copy-on-write de página parcial**.
   - Reduz fragmentação e permite prefixos compartilhados (system prompt/few-shot/agent scaffold).
7. **Chunked prefill layer-by-layer com interleave decode**.
   - Limitar chunk por budget de latência; garantir identidade vs decode-step (teste bit-a-bit / tolerância definida).
8. **Planner de batching por custo medido (E/T) em vez de heurística fixa**.
   - Medir T(rows,slots,contexto) no Metal; escolher janela/drafts por ganho marginal real.
9. **KV quantizado (int8/FP8) atrás de gate** para capacidade/contexto longo.
   - Priorizar capacidade e estabilidade de long context; validar qualidade em posições longas.
10. **Política de cancelamento/commit atômico** (no-undo invariant).
   - Só commitar estado após aceitação; cancel no boundary => estado consistente reutilizável.

### P2 — médio prazo / dependente de perfil Metal/Qwen4
11. **Separar pesos “quentes” vs “frios/esparsos”** (embedding, tabelas, codebooks) em buffers/estratégias distintas.
12. **Screen de head em dois estágios** (equivalente Metal) se head virar gargalo.
    - Ideia: shortlist barata + rescore exato top-K; provar exatidão.
13. **Avaliar spec decode com drafter** (só após medir custo do alvo no nosso caminho).
    - Só adotar se `E/T` real subir; manter modo exato (sample-and-match/greedy identity).
14. **Plano automático de memória** (working set, KV floor/max, snapshots) com mensagem acionável.
    - No macOS: considerar pressão de memória/thermal; reduzir KV antes de OOM.
15. **Emulação de formatos antes de kernel** (fake-quant no caminho de score) — copiar o método do gate.
    - Usar para decidir W8A8/W4A8/KV8/FP8 no Metal antes de investir em kernel.

### O que NÃO portar literalmente (CUDA-específico)
- PDL/CUDA graphs, `griddepcontrol`, spin-wait em mapped word, fragment layout `mxf4nvf4`/PTX `mma` específico sm_121a, Win32 BITS/VirtualAlloc nuances.
- Números absolutos (GB/s, tok/s, tamanhos de bucket) — só o método.

## 5) Riscos / observações
- Nibbler é **single-model + single-machine**; várias decisões assumem shapes fixos e NVFP4 NVIDIA específico. Nosso engine precisa generalizar um pouco mais, mas podemos manter “fast path Qwen4”.
- Exatidão bit-a-bit entre chunked/prompt/decode é poderosa, mas cara; em Metal pode ser necessário definir “bitwise quando possível, senão tolerância numérica com gate”.
- Ganho de W4A8 depende do kernel real (no Nibbler, algumas formas passavam no gate mas não davam speedup suficiente). Medir kernel isolado antes.
- Spec decode pode piorar em baixa aceitação; precisa de política adaptativa (E/T) e fallback.
- Cache reuse exige disciplina de invalidação (salt/template/version/parametros de sampling quando relevante ao estado).

## 6) Checklist de implementação sugerida (curto)
- [ ] Instrumentar bytes/token e GB/s efetivo por fase (decode, prefill, draft).
- [ ] Criar `tests/gate` equivalente (corpus + compare + thresholds + forced-routing quando aplicável).
- [ ] Criar `bench/ab` (A/B B/A, seed fixa, CSV).
- [ ] Prototipar prompt-lookup + métricas de aceitação.
- [ ] Prototipar KV paginado + prefix reuse + snapshots de turno.
- [ ] Adicionar interleaved chunked prefill e medir TTFT vs throughput.
- [ ] Só então experimentar quantizações de ativação/KV com fake-quant + gate.
