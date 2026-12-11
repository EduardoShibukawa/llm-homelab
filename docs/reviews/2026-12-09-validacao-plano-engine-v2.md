---
id: REV-2026-12-09-V2
title: "Validação do plano do inference engine — v2 (2026-12-09)"
type: review
status: approved
layer: "7. Reviews, Audits & Model Validations"
updated: 2026-12-09
---

# Validação do plano do inference engine — v2 (2026-12-09)

Revisão da versão corrigida de `docs/PLANO_ENGINE.md`, `ADRs/001` e `ADRs/002`, `vision/{MVP,V1,FINAL}.md`, `PRD-001` a `PRD-004`, `SPEC-001`, `SPEC-002`, `ASR-001`, `ASR-002` e `TASK-001`, comparada com a v1 (`2026-12-09-validacao-plano-engine.md`).

Fatos conferidos no disco nesta rodada:
- **Arquitetura real do Qwen4-35B-A3B** (`mtplx/model_catalog.py:355`, `mtplx/runtime.py:1294`, `mtplx/kernels/qwen4_m4_geometry.py`): 40 camadas, hidden 2048, **256 experts, top-8**, expert compartilhado, routed q4/g64 e shared q8. Ela é **GDN + QSA + PLE + HC**:
  - GatedDeltaNet nas camadas lineares;
  - **QSA** (Qwen Sparse Attention, com um *indexer* que seleciona blocos de tokens, `indexer_budget`) nas camadas de "full attention";
  - **PLE** (per-layer embeddings) mais uma tabela de embeddings de n-gramas (`ngram_vocab_size_base` = 20M, lida sob demanda do SSD como sidecar);
  - **HC** (hyper-connections, 4 fluxos residuais).
- O contexto nativo é de 262.144 tokens. O MTPLX já implementa **YaRN estático** para 1M (`_rope_inv_freq_and_scaling`).
- **O mlx-lm instalado não tem o Qwen4.** O venv tem `qwen3_5`, `qwen3_5_moe` e `qwen3_next`, mas nenhum `qwen4*`. A única implementação de referência é `mtplx/models/qwen4_exp.py` (7.647 linhas), que reaproveita o `GatedDeltaNet` do `qwen3_5` e o MoE do `qwen3_next`. Também existe `mtplx/gdn_capture.py` (3.276 linhas). O MTPLX tem 184 usos de `metal_kernel`.
- O encoder de chat (`encoding_qwen4.py`, 814 linhas, mais `tokenization_qwen4.py`, 351 linhas) aceita `reasoning_effort` ∈ {`xhigh`, `high`, `low`, `off`}. **Não existe `medium`.**
- O MTPLX trata `thinking_budget` (e `thinking.budget_tokens` e `reasoning.max_tokens`) como **teto** de tokens de raciocínio (`openai.py:_client_thinking_budget`), que é a convenção da Qwen, da Anthropic e da OpenAI.
- A tolerância que o próprio MTPLX aceita numa única redução MoE do `qwen4_moe` (q4/g64, sem reduções exatas) é `dmax = 1/64 ≈ 0,0156` (`reduce_tolerance`).

---

## 1. Veredito geral

**APROVADO COM RESSALVAS para a Fase −1. NÃO APROVADO para a Fase 0.**

As correções dos ADRs estão boas: as afirmações falsas saíram, a licença foi corrigida e a decisão ficou condicionada ao spike. Ainda assim, há três problemas.

1. **As correções não chegaram aos outros documentos.** O PLANO, o MVP, o V1, o FINAL e o ASR-001 ainda contradizem os ADRs (seção 3).
2. **Surgiu um bloqueante novo e mais grave que os anteriores.** O modelo-alvo não é só "GDN + full attention + MoE". Ele tem QSA, PLE com tabela de n-gramas e hyper-connections, e nenhum documento menciona essas partes. Pior: a referência de paridade "mlx-lm" não existe para este modelo.
3. **As três otimizações "do vídeo" partem de premissas não verificadas, e uma delas parte de uma premissa errada sobre a arquitetura.** Do jeito que estão escritas, também conflitam com as metas de tok/s (seção 4).

---

## 2. Resposta às perguntas

### P1. As correções são suficientes para desbloquear a Fase −1?
**Sim, com três ajustes no desenho do spike.** Os resíduos da seção 3 não impedem o spike.
1. **O spike, como está, não decide Zig × Rust.** O kernel GEMV é MSL, e o MSL é idêntico nas duas linguagens, então o GB/s vai empatar. O que de fato varia entre as linguagens é:
   - o **overhead de encode/dispatch** por token (~40 camadas × N kernels, command buffers e sincronização);
   - a **produtividade com IA**;
   - o **ecossistema** (tokenizer, HTTP/SSE, templates).

   Meça o dispatch: tokens/s de um "decode sintético" com o mesmo número de kernels por camada. Defina antes a regra de decisão. Exemplo: se os dois ficarem a ≤ 10% um do outro, decide-se pela produtividade (Rust).
2. **Inclua o mlx-c como terceiro braço.** A decisão que realmente pesa no cronograma é **do zero × sobre o mlx-c**, não Zig × Rust. O ADR-001 lista o mlx-c como alternativa, mas a Fase −1 não o mede. Sugestão: rode o mesmo GEMV via `mlx_quantized_matmul` chamado de Rust e de Zig.
3. **Aproveite a semana para testar as hipóteses do vídeo no MTPLX**, que já roda o modelo. Mudar o `top_k` do roteador e o `indexer_budget` são mudanças de configuração. Uma tarde com uma suíte de avaliação diz se os PRD-003 e PRD-004 valem alguma coisa (seção 4).

O Zig não está instalado, e o spike precisa de duas implementações. Uma semana é apertado. Aceite 1,5 semana ou corte o braço Zig se o braço mlx-c ganhar com folga.

### P2. As novas otimizações são viáveis?
Resumo (detalhes na seção 4):

| PRD | Viável no engine? | A premissa se sustenta? | Recomendação |
|---|---|---|---|
| 002 Thinking budget **mínimo** | Sim. É barato: máscara/viés no token de fim de raciocínio (o "budget forcing" do paper s1) | Parcial. Forçar raciocínio às vezes ajuda, às vezes gera loop. "25K" não tem evidência | Implemente primeiro o **teto** (convenção do mercado). O mínimo entra com outro nome, desligado por padrão e com experimento |
| 003 Experts 8→16 | Sim. É mecanicamente trivial (`top_k` do roteador; `gather_qmm` aceita qualquer k) | Não verificada. "+15–30%" vem de um vídeo, e o modelo foi treinado com top-8 | **Experimento**, não parâmetro de API. Meça no MTPLX antes |
| 004 Context attention | Partes não se aplicam ao modelo. O "full" significa outra coisa aqui | Errada. Assume sliding window, que o modelo não tem | Reescrever em torno do knob real: o `indexer_budget` do QSA. Apagar attention sink e "chunked" |

### P3. O cronograma (24–48 semanas) é realista?
- **O número "24–48 semanas" não aparece em nenhum documento.** As fases do PLANO somam **18–25 semanas** (1 + 6–10 + 1 + 2–3 + 2 + 3–4 + 1–2 + 2). As fases 6–12 do V1 e o FINAL não têm estimativa. Os PRDs 002–004 não estão em nenhuma fase.
- Avaliação:
  - **Rota mlx-c, dedicação em tempo integral:** 24–48 semanas é realista para MVP + V1, incluindo MTP com rollback de GDN e QSA.
  - **Rota do zero (kernels próprios):** 24 semanas não chega ao MVP com paridade. O forward tem GDN, QSA com indexer, PLE com n-gramas e HC, e a referência tem 7,6K linhas só de modelo. Chegar a "≥ MTPLX" do zero em 48 semanas é **improvável**: o MTPLX tem 184 kernels sobre o MLX e ainda está em 110 tok/s.
  - **Meio período:** multiplique por 2.
- O documento deve fixar o cronograma por rota e por dedicação (horas por semana). Desacople a meta de 130 tok/s do prazo: ela é *stretch* e não deve definir datas.

### P4. Faltam ressalvas?
Sim. Veja a seção 5. As mais graves são:
- a arquitetura incompleta (QSA, PLE, HC);
- a falta de referência de paridade no mlx-lm;
- a tolerância de paridade inalcançável;
- a semântica invertida de `thinking_budget`;
- `medium` inexistente no encoder.

### P5. O plano está pronto para execução?
**A Fase −1, sim** (com os ajustes de P1). **A Fase 0, não.** Antes dela:
- a SPEC-002 precisa cobrir QSA, PLE e HC;
- o ASR-002 precisa de critérios de paridade alcançáveis e com referência existente;
- os resíduos da seção 3 precisam ser limpos;
- os PRDs 002–004 precisam ser reclassificados como experimentos.

---

## 3. Correções da v1: o que foi aplicado e o que ficou para trás

| # | Ressalva v1 | Status | Onde ficou o resíduo |
|---|---|---|---|
| 1 | ADR-001: "Zig compila para Metal", licença MTPLX | ✅ nos ADRs | ❌ `PLANO_ENGINE.md` ainda diz "### MTPLX (fork local, **proprietário**)" em Engines Analisados |
| 2 | ADR-002: async/await, comptime | ✅ nos ADRs | ❌ `FINAL.md`: "Concorrência: **Zig async/await + io_uring**/kqueue" (o io_uring é do Linux e não existe no macOS) |
| 3 | Stack Zig ou Rust | ✅ ADRs/PLANO topo | ❌ PLANO "Fluxo: IA gera código **(Zig)**", "Fase 0: Setup do projeto **Zig** (zig init, build.zig)", "Fase 2: MTP head **em Zig**"; `MVP.md` e `FINAL.md`: "Linguagem: **Zig 0.13+**" |
| 4 | Fase −1 | ✅ | O spike não mede o mlx-c nem o overhead de dispatch (P1) |
| 5 | SPEC-002 GDN | ✅ criada | Incompleta: sem QSA, PLE e HC (5.1); o "~1/4 full attention" é exatamente 10 de 40 camadas |
| 6 | ASR-002 | ✅ criado | A referência "mlx-lm" não existe para o Qwen4 e a tolerância de 1e-3 é inalcançável (5.2) |
| 7 | TASK-001 paridade/golden | ✅ | O harness de paridade é pré-requisito, mas **nenhuma fase ou task o constrói** |
| 8 | Critérios: paridade, greedy, tool-calling | ✅ no PLANO | ❌ `MVP.md`, `V1.md`, `FINAL.md` e "Métricas de Acompanhamento" ainda dizem "100% (0 falhas em 12 runs)" |
| 9 | MVP ≥ 40 tok/s | ✅ MVP/TASK | ❌ `ASR-001` ainda diz "**MVP: ≥ 80 tok/s**" |
| 10 | MLX/MLX-LM como referência nº 1 | ✅ | É preciso esclarecer: para o Qwen4, o nº 1 é o `mtplx/models/qwen4_exp.py`, e o mlx-lm entra só pelos blocos `qwen3_5`/`qwen3_next` |
| 11 | Rota híbrida mlx-c | ✅ citada | Não entra no spike nem no diagrama (que ainda diz "Model (MLX)") |
| — | Reordenar fases (sugestão 5 da v1) | ❌ não aplicado | O MTP (Fase 2) ainda vem **antes** do KV/estado GDN (Fase 3) e dos kernels (Fase 4). O MVP (0–5) e o V1 (6–12) ainda têm numeração própria |
| — | Limpar o FINAL de CUDA (sugestão 6) | ❌ não aplicado | Multi-GPU, KV host registration (pinned memory) e KV streaming "VRAM" continuam lá |
| — | Frase sem sentido no V1 | ❌ | "Zig + Metal (ainda em Zig + Metal, mas sem otimizações avançadas)" |
| — | Notas do PLANO | ❌ | "Usar **oMLX como base de código**" e "oMTPLX" contradizem a decisão |
| — | Formato oQ3e/oQ4e no loader (R5 da v1) | ❌ | Nenhuma spec trata disso, e a TASK-001 aponta para o checkpoint `oQ3e-mtp` |
| — | Contexto de medição da memória | ❌ | "Memória pico < 36 GB (contexto definido)" sem dizer qual contexto |

---

## 4. Avaliação das otimizações do vídeo

Observação geral: **um vídeo com cenas 3D ("Tomb Raider", "sistema solar") não é evidência.** Os percentuais dos PRDs (+15–30% de precisão, −30–50% de alucinações, +50–100% de latência) não têm fonte nem medição. Trate os três PRDs como **hipóteses**, com um critério de aceite do tipo "melhora de X pontos em uma avaliação fixa, com N ≥ 3 seeds, contra a configuração padrão, no harness". Teste no MTPLX **antes** de escrever qualquer linha no engine.

### 4.1 PRD-002: Thinking budget mínimo
- **Semântica invertida.** `thinking_budget` é, por convenção (API da Qwen, `thinking.budget_tokens` da Anthropic, `reasoning.max_tokens` da OpenAI), um **teto**. O MTPLX já o interpreta assim. Usar o mesmo nome para um **mínimo** faz um cliente (Claude Code, OpenCode, Pi) que manda `thinking_budget: 4096`, querendo limitar, ser **forçado** a pensar 4096 tokens. Correção:
  - `thinking_budget` / `reasoning.max_tokens` = teto (implementar primeiro, é o caso útil para agentes);
  - `min_thinking_tokens` = mínimo, como extensão do engine e desligado por padrão.
- **Mecanismo.** "hard" = suprimir o token de fim de raciocínio (logit −∞) até N tokens. "soft" = ao tentar fechar, injetar "Wait"/continuação (budget forcing do s1). Os dois são baratos no sampler. Defina qual dos dois vale, porque a frase "via prompt ou via stop token manipulation" não é uma spec.
- **Custo.** 25K tokens de raciocínio a 100 tok/s são **~4 minutos por turno**, e a 40 tok/s (MVP), ~10 minutos. Para um loop de agente com tool calls, isso é inviável como "combinação recomendada para código". Os 25K também consomem contexto e somam no KV.
- **Interações não especificadas:** o `max_tokens` menor que o mínimo (qual vence?); o `reasoning_effort`, que o encoder já tem (`low`/`high`/`xhigh`); e o risco de loop/repetição quando se força o raciocínio. Esse risco é medível com a taxa de n-gramas repetidos.
- **Critérios de aceite.** "Modelo não quebra" não é testável. Use "pass@1 em eval X não piora; taxa de loop < Y%".

### 4.2 PRD-003: Experts por token 8→16
- **Erros factuais no PRD:**
  - o modelo tem **256** experts, não 128;
  - `num_experts_per_token=1 → greedy` mistura conceitos (greedy é de sampling, não de roteamento);
  - `expert_load_balancing: aux_loss` é um termo de **treinamento** e não faz nada em inferência;
  - `bias` em inferência altera o modelo;
  - `top_p`/`adaptive` routing são pesquisa, não feature.
- **Fora da distribuição.** O roteador e os pesos foram treinados com top-8 e `norm_topk_prob=True`. Com 16, os pesos renormalizados dos 8 primeiros caem e entram experts que nunca foram combinados no treino. O efeito pode ser positivo, nulo ou negativo. Só a medição diz qual, e ela custa uma tarde no MTPLX.
- **Custo real em decode** (estimado pela geometria): um expert tem 3 × 2048 × 512 ≈ 3,1M parâmetros, ou ~1,8 MB em q4/g64. Top-8 × 40 camadas dão ~0,57 GB/token, e top-16 dá ~1,13 GB/token. Sobre ~1,7–2 GB/token totais, isso é **+30% de bytes, ou −20–25% de tok/s em AR**. Somam-se dois efeitos:
  - **pior aceitação do MTP**, porque o draft head foi treinado contra a saída com top-8;
  - **verify mais caro**, porque cresce a união de experts entre os k+1 tokens.

  Isso é incompatível com a meta de 130 tok/s. "Memória +0%" está correto.
- **Por request** quebra os grafos compilados por geometria (o MTPLX compila por `top_k`; veja `M4Geometry`) e complica o batching contínuo. Se o experimento provar ganho, faça disso uma **configuração de carga do modelo** ou um perfil ("math"), não um campo de request.

### 4.3 PRD-004: Context attention
- **Premissa errada.** O Qwen4-35B-A3B **não tem sliding window.** As camadas de atenção já cobrem o contexto inteiro, e as camadas GDN são recorrentes e não podem ser "full". O que ele **tem** é o **QSA**: as 10 camadas de atenção usam um indexer que seleciona blocos até `indexer_budget` tokens (padrão de código 2048, `compress_ratio` 4). **Este é o único "context attention" com sentido real neste modelo.** Aumentar o `indexer_budget`, ou desligar a seleção (atenção densa), dá mais contexto atendido ao custo de O(n) em atenção. É a reinterpretação provável do vídeo e é testável no MTPLX hoje.
- **Attention sink (StreamingLLM)** só faz sentido quando o KV é **descartado** (janela deslizante). Com KV completo, os primeiros tokens já são atendidos. O default `attention_sink: 4` da SPEC-001 é no-op na melhor hipótese, e na pior (se implementado como eviction) **degrada** o modelo. Remova.
- **"chunked"** (atender chunks separadamente) é uma mudança de arquitetura que precisa de treino (ex.: Llama 4). Em inferência, sobre um modelo treinado sem isso, piora o resultado. Remova.
- **YaRN > 262K** é viável e o MTPLX já faz YaRN estático para 1M. Memória do KV:
  - por token: 10 camadas × 2 cabeças KV × 256 dim × (K+V) × 2 B ≈ **20 KB/token** em fp16;
  - em 262K: ~5,4 GB;
  - em 1M: ~21 GB, que não cabe com ~20 GB de pesos em 48 GB sem KV q4. O PRD diz "com mais memória" e deveria trazer o número.
- **A tabela de trade-offs não tem fonte.** "full: +50–100% compute, +0% memória, −30–50% alucinações" precisa sair ou virar uma hipótese com eval definido.

### 4.4 "Combinação recomendada" do PLANO
"Para código: thinking 25000 + 16 experts + full" é a pior configuração possível para o caso de uso principal (agente de código com tool calls). Ela combina latência de minutos por turno, −25% de tok/s e um modelo fora da distribuição. Remova a recomendação até haver medição.

---

## 5. Ressalvas novas

### 5.1 (Bloqueante) Arquitetura do modelo incompleta no plano e na SPEC-002
Faltam quatro componentes, cada um com kernels, estado e testes de paridade próprios:
- **QSA (sparse attention com indexer):**
  - projeção do indexer (`index_qk_proj`, RMSNorm q/k, RoPE próprio);
  - **cache de chaves do indexer** (comprimido 4×) ao lado do KV;
  - scoring e top-k de blocos;
  - gather do KV selecionado.

  O "KV paginado + prefix cache" precisa paginar e fazer snapshot também do cache do indexer. No MTP verify, a seleção de blocos acontece por token verificado (o MTPLX tem `test_qsa_verify_select.py`).
- **PLE + tabela de n-gramas:** embeddings por camada e uma tabela de n-gramas com base de 20M entradas, que o MTPLX lê **do SSD sob demanda** (sidecar). Isso afeta o loader, a memória, o startup e o mmap.
- **HC (hyper-connections, 4 fluxos):** o resíduo tem 4 × hidden. Isso afeta toda a cadeia de kernels (o MTPLX tem `hyper_connection*.py` e `hc_prefill.py`) e a memória de ativações.
- **Expert compartilhado** com quantização diferente (q8/g64) da dos experts roteados (q4/g64).

**Ação:** renomear a SPEC-002 para "Estado e topologia do Qwen4" e cobrir GDN, QSA, PLE/n-gram e HC. Fazer um inventário de ops a partir do `qwen4_exp.py` (o MTPLX tem `scripts/deepseek_v4_op_census.py` como modelo) **antes** de estimar a Fase 0.

### 5.2 (Bloqueante) Referência e tolerância de paridade
- **O mlx-lm não tem o Qwen4**, então "dump vs mlx-lm" não é executável. A referência é o **MTPLX** (`qwen4_exp.py`), com as fusões e os caminhos compilados **desligados** (há flags `MTPLX_*=0` para a maioria), ou o HF transformers com o modelo em bf16.
- **max abs err < 1e-3 nos logits finais é inalcançável.** O próprio MTPLX aceita `dmax = 0,0156` numa **única** redução MoE do `qwen4_moe`, porque reassociar somas em bf16 já dá alguns ulps. Depois de 40 camadas com HC, logits de magnitude 10–30 divergem na ordem de 1e-2 a 1e-1 mesmo com as duas implementações corretas. **"Greedy idêntico por 256 tokens em 10 prompts"** também falha em qualquer quase-empate.
- **Substituir por:**
  - por camada: erro relativo ‖Δ‖/‖ref‖ < 1e-2 (bf16), com entrada teacher-forced da referência;
  - logits: KL(ref‖engine) < 1e-3 por token e concordância de top-1 ≥ 99,5% em teacher forcing;
  - greedy: idêntico até a primeira posição em que a margem top1−top2 da referência for < ε. Conta-se a divergência só fora de quase-empates.
  - O critério "bit-exato" fica só para o próprio engine: MTP × AR no mesmo caminho e determinismo run a run.

### 5.3 (Alta) Semântica de API
- O `thinking: "medium"` da SPEC-001 **não existe** no encoder (`xhigh`/`high`/`low`/`off`), e o mapeamento "outros → enable_thinking=true + reasoning_effort" falha com `medium`.
- A seção "Thinking" está duplicada na SPEC-001.
- O `thinking_budget` invertido foi tratado em 4.1.
- Os defaults de sampling da SPEC-001 (top_k 20, min_p 0) diferem da config de teste do PRD-001 (top_k 64, min_p 0.1). Diga qual vale e onde.

### 5.4 (Alta) O harness de paridade não tem dono
A TASK-001 o exige como pré-requisito, mas nenhuma fase o constrói. Crie a **TASK-000 "Harness de referência"**:
- dump teacher-forced por camada a partir do MTPLX;
- golden do tokenizer e do encoder (centenas de conversas, com tool calls e os quatro níveis de reasoning);
- golden de snapshot e rollback de GDN e QSA;
- checklist de medição (veja a memória de benchmark: contexto fixo, na tomada, nenhum outro servidor).

### 5.5 (Média) Ordem das fases
Continua a ressalva da v1. O MTP (Fase 2) depende de:
- rollback de GDN **e** do cache do indexer do QSA (Fase 3);
- verify barato (kernels, Fase 4).

O tool-calling a 100% é critério do MVP, mas está na Fase 5. Aplique a ordem sugerida na v1 e coloque os PRDs 002–004 como **experimentos** paralelos no MTPLX, sem ocupar uma fase do engine.

### 5.6 (Média) Metas de memória e contexto do FINAL
"Contexto ≥ 262K" com "memória < 32 GB" deixa ~6 GB acima de ~20–26 GB de pesos e sidecars, mais ~5,4 GB de KV fp16, mais o cache do indexer e ativações. Fica no limite. Defina o contexto e a quantização de KV em que se mede a memória, ou relaxe o número.

### 5.7 (Baixa) Diversos
- A SPEC-002 diz que o estado GDN é "[num_heads, head_dim, head_dim] ou similar". Ele é conhecido: 30 camadas × 32 cabeças v × 128 × 128 em fp32, ≈ **63 MB por sequência**. Cada snapshot e restore no MTP move ~126 MB (≈ 0,3 ms a 400 GB/s). Coloque o número na spec, porque ele limita a profundidade do MTP e o número de checkpoints do prefix cache.
- "Tokenizer: tiktoken BPE + encoder de chat em Python (814 linhas)" no ADR-001 lê como se o engine fosse usar Python. É port, com golden tests. O total é 814 + 351 = 1.165 linhas.
- "Referências: Strata (a pesquisar)" e os números de TensorFold, Strata e Magnitude continuam sem verificação.

---

## 6. Próximos passos (ordem)

1. **Limpar os resíduos** da seção 3. É meia hora de edição: busque `Zig 0.13`, `proprietário`, `async/await`, `12 runs`, `80 tok/s` e `oMLX como base`.
2. **Ajustar e rodar a Fase −1** com três braços (Zig, Rust e mlx-c) e a medição do overhead de dispatch. Em paralelo, **testar no MTPLX** o top-k 8 × 16 e o `indexer_budget` padrão × 4× × denso em uma avaliação fixa (ex.: um subconjunto de matemática mais s2_kv_wal), com N ≥ 3 seeds e medindo tok/s.
3. **Reescrever a SPEC-002** com QSA, PLE/n-gram e HC, a partir de um inventário de ops do `qwen4_exp.py`.
4. **Reescrever o ASR-002** com a referência MTPLX/HF e as tolerâncias da seção 5.2.
5. **Reescrever os PRDs 002–004** como experimentos com hipótese e eval. Separar teto e mínimo de raciocínio. Remover attention sink, chunked, aux_loss e `medium`.
6. **Criar a TASK-000** (harness), reordenar as fases e reestimar o cronograma por rota e dedicação. Só então liberar a Fase 0.
