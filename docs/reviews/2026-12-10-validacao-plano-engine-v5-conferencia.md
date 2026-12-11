---
id: REV-2026-12-10-V5-CONF
title: "Validação do plano do inference engine, v5: conferência independente (2026-12-10)"
type: review
status: approved
layer: "7. Reviews, Audits & Model Validations"
updated: 2026-12-10
---

# Validação do plano do inference engine, v5: conferência independente (2026-12-10)

Conferência de `2026-12-10-validacao-plano-engine-v5.md` (gravado às 00:03) contra o disco e o código do MTPLX (`mtplx/models/qwen4_exp.py`, `mtplx/server/openai.py`, `mtplx/server/request_policy.py`) e o pack `Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed`.

Atenção: entre 00:04 e 00:06, alguém estava editando PLANO, SPEC-002 e ASR-002 para aplicar a v5. As referências de linha abaixo são do estado em que os arquivos estavam às 00:06.

---

## 1. Veredito

**Concordo com o veredito da v5, com uma exceção.** A Fase −1 está aprovada, desde que os itens 6 e 7 saiam do checklist. A TASK-000 está aprovada. A Fase 0 ainda não está liberada.

**A exceção:** a ressalva **N2 da v5 está errada e não deve ser aplicada como está escrita** (seção 2). Ela descreve o caminho genérico do MTPLX, mas este pack é `qwen4_moe`, e nesse caminho a ordem é outra. Se a seção 4.2 da v5 for copiada para a SPEC-001, o engine passa a tratar o thinking de um jeito diferente do MTPLX. É justamente isso que a N2 queria evitar.

Conferi as outras afirmações da v5 e elas batem com o disco:
- **N1:** `make_cache` cria `ArraysCache(4)` só na camada com `ple` e `ArraysCache(2)` nas outras 29 camadas GDN (`qwen4_exp.py:6970–6980`). `ple_layer_ids = [2]` é one-indexed (`:125`, `:171–173`).
- **Forma da PLE:** a conv opera em `hc_hidden = 8192` canais e o estado tem `(4 − 1) × 3 = 9` posições (`:6256–6290`).
- **Profundidade do MTP:** o padrão é 3 (`cli.py:2440/2722/2831/3796`, `openai.py:38141`), e o pack declara `mtp_depth_max = 3`.
- **Pack:** `ngram_vocab_size_base` é 10.000.000. `exactness_baseline` continua `pending_full_load`.
- **Teto de raciocínio:** a precedência é `thinking_budget` > `thinking_token_budget` > `reasoning.max_tokens` > `chat_template_kwargs.thinking_budget`, e só conta inteiro positivo (`openai.py:39716`).
- **N3, recalculado:** com δ = 20 pp, α = 0,05 unilateral e N = 36, o poder é 86% se p = 0,89, 68% se p = 0,80 e 62% se p = 0,75. Com p = 0,80, o N para 80% de poder é ≈ 50.
- **Memória do KV em 1M:** 25,5 KiB × 1.048.576 dá 25,5 GiB ≈ 27,4 GB.
- **Linhas citadas na v5:** todas as que conferi no PLANO, MVP, V1, FINAL, ASR-001/002, SPEC-001/002, TASK-000/001 e PRD-002/004 estão corretas.

---

## 2. Correção da N2: precedência do thinking (alta)

`_thinking_enabled_for_request` (`openai.py:39750`, chamada em `request_policy.py:737`) tem um ramo próprio para `qwen4_moe`. O `config.json` deste pack declara `model_type: "qwen4_moe"`. Nesse ramo:

1. **O `reasoning_effort` decide o liga/desliga.** O servidor lê o `reasoning_effort` do topo do request e, se ele não vier, o de `chat_template_kwargs.reasoning_effort`. Se houver valor, `""`, `off`, `none`, `minimal`, `disable` e `disabled` **desligam** o thinking, e qualquer outro valor liga.
2. **Sem effort, vale o `enable_thinking`.** A ordem é `enable_thinking` no topo, depois `chat_template_kwargs.enable_thinking`, depois `--enable-thinking` do servidor.
3. **O nível vem só do `reasoning_effort` do topo** (`_reasoning_effort_for_state`, `:39802`), e só quando o thinking está ligado. `medium` vira `low`, e um valor inválido devolve 400.
4. **Não existe campo `thinking` em `/v1/chat/completions`.** O `ChatCompletionRequest` (`:1950`) não tem esse campo. O objeto `thinking` do estilo Anthropic só existe em `/v1/messages`: `thinking.type` é convertido em `enable_thinking` e `thinking.budget_tokens` em `thinking_budget` (`:7331–7346`, `:7414`).

O que isso muda na SPEC-001:
- **L36:** a ordem "`reasoning_effort` > `chat_template_kwargs.enable_thinking`" **está certa**. A v5 dizia o contrário. Faltam dois níveis nela: o `enable_thinking` do topo, entre os dois, e o `chat_template_kwargs.reasoning_effort`. Texto proposto: "`reasoning_effort` (topo, depois `chat_template_kwargs`) > `enable_thinking` (topo) > `chat_template_kwargs.enable_thinking` > padrão do servidor".
- **L34:** "`minimal` → `low`" está errado. Com `minimal` o thinking **desliga**; o mapeamento para `low` só acontece com o thinking já ligado, o que nunca é o caso de `minimal`. O correto: "`medium` → `low`; `minimal`/`none`/`off`/`disable(d)` → thinking off".
- **L31–33, campo `thinking` string:** é extensão própria do engine. Documentem assim e ponham abaixo do `reasoning_effort`, senão um cliente que mande os dois recebe comportamentos diferentes nos dois braços.
- **L38:** a precedência do teto está errada. Usem a da v5, que está certa, e incluam `thinking_token_budget` e `chat_template_kwargs.thinking_budget` na lista de campos da L8.
- **Ressalva de fora da SPEC-001:** a v5 manda trocar o PRD-002 L43 ("`null` → sem teto") por "teto padrão por effort". Antes, confiram no MTPLX onde esse teto por effort (1536/6144/12288) é aplicado. Não procurei.

---

## 3. Ressalvas novas desta conferência

**C1 (média). As edições feitas às 00:04 estão incompletas e duplicaram texto.**
As linhas ainda estavam mudando enquanto eu conferia (às 00:07, o PLANO L316 já tinha virado L307). Por isso os pontos abaixo são localizados pelo `grep` do fim desta seção.
- **"padrão 3, máximo 3 (`--depth`), máximo 3":** aparece 4 vezes no PLANO e 2 vezes na SPEC-002 (topologia e cabeça MTP). A substituição de "padrão X" não removeu o "máximo 3" que já existia. Deixem só "padrão 3, máximo 3 (`--depth`)".
- **SPEC-002:** a frase "Cada camada GDN tem `ArraysCache(size=4)`" foi corrigida, mas o resto ainda trata as 30 camadas como iguais:
  - o título "Cache da camada GDN (4 slots)";
  - a tabela "Camadas", que ainda dá "4 slots de cache" para as 30 GDN;
  - "Snapshot/restore por sequência (4 slots)";
  - "Capturar estado GDN (4 slots: …)";
  - o primeiro critério de aceite e o critério de golden tests.
- **TASK-000:** o item 9 e o critério "Golden tests GDN (4 slots)" continuam sem qualificação (a v5 já tinha apontado).

Usem a tabela da v5 §4.1 com as formas: GDN conv `(B, 3, 8192)`, recorrente `(B, 32, 128, 128)` fp32, PLE conv `(B, 9, 8192)` e histórico de n-gramas `(B, 2)` int.
- **`C_conv`, que a v5 deixou em aberto:** é **8192** (`qwen4_exp.py:763–769`, geometria `qwen4_moe` `(8192, 2048, 16, 32, 128, 128)`).
- **`grep` da v5:** acrescentem estes dois padrões, que devem voltar vazios:
  ```
  grep -rnE "máximo 3 \(\`--depth\`\), máximo 3|\(4 slots\)|4 slots de cache|4 slots:" docs/{PLANO_ENGINE.md,ADRs,vision,PRDs,specs/SPEC-00*,ASRs,tasks}
  ```

**C2 (baixa). O pack já registra a distância até o bf16.** O `mtplx_runtime.json` traz `kl_vs_bf16` com KL médio 0,045, p95 0,21 e top-1 de 94,5%. O ruído da quantização é ordens de grandeza maior que as tolerâncias do ASR-002 (KL < 1e-3, top-1 ≥ 99,5%). Essas tolerâncias só valem contra o MTPLX **no mesmo pack**. A referência secundária do ASR-002 L6 está certa porque usa os pesos desquantizados. Acrescentem uma linha: "nunca comparar com o checkpoint bf16 original". O item 4 da TASK-000 (calibrar fusões ligadas × desligadas) continua sendo o que fixa a tolerância real.

---

## 4. Respostas às perguntas

**P1. As correções desbloqueiam a Fase 0?** Ainda não. Faltam as pendências da v5 (B1–B5 parciais, N1, N4, a tabela da seção 3 e os itens 6 e 7 da Fase −1), com a N2 substituída pela seção 2 deste documento e a C1 incluída. Também falta executar a TASK-000. O que falta é cerca de meio dia de edição e não pede uma nova rodada completa de validação.

**P2. Faltam ressalvas?** Sim. Faltam a correção da N2 (seção 2), a C1 e a C2.

**P3. O plano está pronto para execução?** A Fase −1, sem os itens 6 e 7, e a TASK-000 estão prontas. A Fase 0 ainda não.

**P4. A reordenação das fases está correta?** No PLANO, sim. MVP.md e V1.md continuam com numeração própria das fases (v5 P4), e não tenho nada a acrescentar.

**P5. O cronograma é realista?** Concordo com a v5. Na rota mlx-c são 12–18 semanas até o MVP e 22–32 até o V1, mas a tabela ainda não foi derivada das fases. A rota do zero só fica defensável depois do inventário de ops da TASK-000.
