# Validação TASK-000 itens 7–12 e correções de 13, 14, 19 e 20 (Opus 5.5, 2026-12-10)

**Veredito: COM RESSALVAS.** Os itens 13 e 14 melhoraram de verdade: top-k e bf16 estão corrigidos e o limiar de quase-empate agora é em ULP. Os outros não fecham:
- **Item 19:** os números de linha foram inventados e a geometria do QSA, do MoE e do RoPE não confere com o `config.json`.
- **Item 20:** traz números sem derivação, para um escopo que não é o da Fase 0.
- **Itens 7–12:** não são golden tests. Os itens 7 e 8 testam um mock, 5 dos 18 testes falham e nenhum dos três "bugs conhecidos" se reproduz.

Referências:
- MTPLX em `/Users/shibuka/Projetos/MTPLX`, commit `3e6782b2`, diff local `9191a744` (o congelado no item 22). Arquivos: `mtplx/models/qwen4_exp.py` (7.647 linhas), `mtplx/server/openai.py` e `mtplx/cache_state.py`.
- Pack: `~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed/config.json`.
- Execução no venv do MTPLX (`.venv/bin/python`, com `PYTHONPATH` apontando para o repo).
- Sondas em `/private/tmp/claude-501/-Users-shibuka-Projetos-llm-homelab/3a6d4401-8173-4554-bb27-f7fefec11582/scratchpad/probe_*.py`.

## 1. Achados do relatório anterior

| Achado anterior | Estado | Evidência |
|---|---|---|
| Dtypes 8-bit g64 | **Parcial** | `out_proj`, `q_proj`, `o_proj`, router, shared expert e `shared_expert_gate` corrigidos. Ainda errados: `k_proj`/`v_proj` ("4-bit") e `indexer.index_qk_proj` ("4-bit g64"), que no `config.json` estão entre os 282 overrides 8-bit g64 (10 cada). |
| Geometria 30/10/40, D=2048 | **Parcial; erros novos** | O cabeçalho está certo, e GDN 8192/32 heads, `b`/`a` `[B,S,32]` e estado `[B,32,128,128]` foram corrigidos. A tabela segue com valores que não são do alvo (ver lista abaixo da tabela). |
| `fused_gdn_step` só na Flash-Next | **Invertido** | O inventário diz "ONLY qwen4_moe geometry (8192,32 heads); Flash-Next NÃO". O código diz o contrário: `qwen4_exp.py:1122-1126` exige `conv_dim == 10240` e `num_v_heads == 48`. No alvo o kernel nunca dispara. |
| Kernels em lugar errado | **Parcial** | `_hc_compiled_write` ficou certo na observação. O `_verify_inject` continua na coluna de kernel como `mtplx.kernels.hc_verify_read._verify_inject`, que não existe. Ele está em `qwen4_exp.py:1155`. |
| Números de linha | **Regressão (novo)** | 90 de 96 referências `arquivo_fonte` são múltiplos de 10 em sequência (1390, 1400, …, 2260), um por linha da tabela. Nenhuma confere. Ver o detalhe abaixo da tabela. |
| Flags COMPILE/COMPILED_GDN | **Incluída, default errado** | O inventário diz "on (plist item 22)". O plist não define a flag. Quem a liga é `openai.py:1082-1085`, por `setdefault("1")` quando o modelo é `qwen4_moe`. Em `qwen4_exp.py:6425` o default do módulo é off. |
| Defaults no lançamento de referência | **Errado** (e corrijo meu relatório anterior) | `openai.py:1052-1085` faz `setdefault "1"` para o `model_type` `qwen4_moe` (`_served_model_type_is_qwen4_exp`, `:1355`). Afeta `FAMILY_CAPTURE_COMMIT`, `FUSED_HC_V3`, `FUSED_GDN_INPROJ`, `FUSED_GATE_UP`, `FUSED_GDN_CONVNORM`, `FUSED_GDN_STEP`, `FUSED_CONVNORM_VERIFY`, `QSA_GATHER` e `COMPILED_GDN`/`QWEN4EXP_COMPILE`. O inventário marca como "off" os de `GDN_INPROJ`, `GATE_UP`, `HC_V3`, `CONVNORM_VERIFY` e `QSA_GATHER`. Meu relatório anterior (ressalva 6) dava o default `"0"` do módulo e não viu esse override do servidor. |
| `MTPLX_QSA_FUSED_INDEXER` | **Nome errado** | A flag real é `MTPLX_FUSED_QSA_INDEXER` (`qwen4_exp.py:2059`). A grafia do inventário só existe numa docstring (`:4073`). |
| Item 20 em semanas por rota | **Formato sim, conteúdo não** | Ver a seção 2. |
| `topk_agreement` | **Fechado** | Com ref {0,1,2} e cand {1,2,3}, k=3, retorna 0,667. |
| bf16 | **Fechado** | O `to_numpy` faz cast de `mx.bfloat16` para fp32, e o KL entre arrays bf16 roda. |
| Quase-empate em ULP bf16 | **Fechado** | `bf16_ulp_at_logit(20) = 0,125`. Limiar de 2 ULP no top-1. |
| Erro por bloco do modelo | **Parcial, com bug** | Ver a seção 3.3. |
| Greedy autoregressivo | **Parcial, com bug** | Ver a seção 3.3. |
| Código morto | **Parcial** | `simulate_temperature_sweep` e `summarize_metrics` saíram. Continuam: `to_numpy` duplicado nos dois scripts, `greedy_decode_from_logits` sem uso, `List` sem uso, `continuity_after_divergence` (que não tem sentido depois que as sequências divergem). |

**Geometria do QSA, do MoE e do RoPE na tabela** (inventário → alvo):
- QSA: 24 heads → 16 (`num_attention_heads`). `q_proj` 6144 → 8192, porque é `n_heads·head_dim·2` com gate (`qwen4_exp.py:4895-4897`). `o_proj` com entrada 6144 → 4096. GQA 12 → 8.
- MoE: 512 experts → 256, top-10 → top-8, `moe_intermediate` 640 → 512.
- RoPE: `rotary_dim` 512 → 64 (`head_dim` 256 × `partial_rotary_factor` 0,25).
- GDN: `gdn_in_proj` dá `qkv` como `[B,S,4096]`. O `conv_dim` é 8192.
- PLE: `ngram_vocab_size_base` 20M → 10M.

**Números de linha inventados.** As 6 linhas abaixo de 1390 também erram:

| Função | Inventário | Fonte real |
|---|---|---|
| `_rope_inv_freq_and_scaling` | 248 | 191 |
| `_rope_cos_sin` | 279 | 299 |
| `_apply_partial_rope` | 319 | 442 |
| `_rope_cos_sin_half` | 300 | 469 |
| `_apply_partial_rope_half` | 345 | 490 |
| `_mrope_cos_sin` | 378 | 349 |

Para o restante, alguns exemplos do que há de fato na linha citada:
- `qwen4_exp.py:1400` é o import de `moe_glu_decode` no `SparseMoeBlock`, mas está citada para `gdn_fused_conv_norm`.
- As flags são citadas em `:2220`-`:2260`, que estão no meio de uma docstring e numa linha em branco.

O inventário é uma lista escrita à mão dentro de `op_inventory_qwen4_exp.py`, não algo extraído do fonte. Por isso as linhas não têm base.

**Contagens "96 ops" e "65 flags".**
- **96 ops:** são as 91 anteriores mais 5 linhas de flag ou limiar (`FLAG: …`, `THRESHOLD: …`), que não são ops. A contagem infla em 5.
- **65 flags:** 65 é o número de tokens `MTPLX_*` distintos em `qwen4_exp.py`, contando os que só aparecem em comentário. O inventário cita 40 desses 65, então não cobre todos. Ficam de fora, por exemplo, `QSA_PREFILL_MIN_CONTEXT`, `QSA_GATHER_MIN_CONTEXT`, `QSA_PREFILL_DIRECT_MIN_CONTEXT` e `QWEN4_PLE_MIN_ELIGIBLE_TOKENS`. Alguns aparecem só como texto sem o prefixo `MTPLX_`.

## 2. Item 20: 23 semanas (mlx-c) vs 54 (do zero)

**Não é rastreável.** Os números são constantes escritas à mão em `op_inventory_qwen4_exp.py:1289-1323`, um inteiro por componente com um comentário que lista kernels.
- **Sem fator nem premissa.** Não há dias por kernel, peso por complexidade, taxa de reuso nem margem.
- **Não usa o inventário.** O `kernel_counts` é calculado (27 "kernels fundidos") e aparece igual nas duas rotas, mas nenhuma semana sai dele.
- **Escopo errado.** A Fase 0 (`PLANO_ENGINE.md:275-288`) é forward com "kernels corretos e lentos", loader de safetensors e sidecar, tokenizer, encoder de chat, sampling, API HTTP e SSE, mais paridade. A estimativa soma o que pertence a outras fases:
  - fusão de kernels, graph capture e o "fixed-M4" (Fase 4)
  - kernels do MTP e infraestrutura de verify (Fase 5)
  - session bank e SSD (Fase 3)

  E deixa fora o tokenizer, o encoder, a API, o SSE, o loader e o sampling.
- **Sem reconciliação.** Não compara com as estimativas atuais (6–10 e 14–22) nem com o cronograma de `PLANO_ENGINE.md:342-352`. Um 23 contra 6–10 exigiria explicar o que mudou.
- **Erro de digitação:** a chave da rota mlx-c está escrita `mlc_c_hibrida`.

## 3. Itens 7–12 (`golden_tests_task000_7_12.py`) e 13–14

### 3.1 Execução
- **`--test`:** sem `PYTHONPATH` cai em `ModuleNotFoundError: mtplx` já no item 8. Com `PYTHONPATH` aborta no item 9 (`AssertionError: GDN layer 0 should have 2 arrays, got 1`), então a linha "ALL GOLDEN TESTS PASSED!" nunca é impressa. O docstring manda rodar `scripts/golden_tests_task000_7_12.py`, caminho que não existe.
- **`pytest`:** **5 falhas e 13 aprovações em 18.**
  - `test_gdn_snapshot_rollback`
  - `test_gdn_rollback_restores_state` (`'ArraysCache' object has no attribute 'offset'`)
  - `test_qsa_mid_block_snapshot`
  - `test_ple_snapshot_rollback`
  - `test_mtp_snapshot_rollback` (`expected 5, got 4`)

### 3.2 Dados e o que os testes exercitam
- **As "191 conversas" são sintéticas.** São 11 escritas à mão mais 180 geradas por dois templates num laço (`"Question {i}: What is {i} + {i}?"` e `"Tell me about topic {i}"`). Não há nenhuma conversa capturada.
- **Item 7 (tokenizer):** usa um `MockTokenizer` em que cada byte vira um token. O round-trip é uma tautologia (`bytes→ids→bytes`). O tokenizer real do pack (`tiktoken.model`, `tokenization_qwen4.py`) não é carregado. **Não cumpre** "encode/decode byte a byte" do tokenizer alvo.
- **Item 8 (encoder):** chama o `mtplx.chat_encoding.encode_chat_messages` de verdade, mas com o mock. O caminho cai no `apply_chat_template` do mock (`"role: content\n"`). Medido:
  - os 5 níveis (`None`, `minimal`, `low`, `medium`, `high`) produzem **bytes idênticos**
  - a conversa com tool call sai como `"user: …\nassistant: \nassistant: "`, então a tool call e o schema somem

  As asserções são só `len(tokens) > 0`. O `encoding_qwen4.py` do pack (o "encoder de chat, 1.165 linhas" do plano) não é exercitado. **Não cumpre** "tool calls e os 4 níveis de reasoning".
- **Itens 9–12:** exercitam o código do MTPLX (`TextModel`, `make_cache`, `snapshot_untrimmable_cache_lazy`, `commit_verified_window`, `boundary_capture_scope`, `mtp_forward`) com pesos aleatórios de um modelo minúsculo (D=64, 4 camadas). Com isso viram **smoke tests de estrutura, não golden tests.**
  - **Nenhum valor é comparado.** Não há estado esperado gravado, nem verificação de que restaurar e reexecutar reproduz o estado ou os logits originais.
  - **`test_qsa_restore_subprefix_inheriting_pooled` contorna a lógica que deveria testar.** Monta o cache à mão (`pooled_len = nb` e `pooled` já cortado) e não passa pelo setter `QSACache.state` (`qwen4_exp.py:3353-3375`), que é onde está a correção do caso histórico (o pooled inteiro do doador). A única asserção é `offset == 17`.
  - **`test_qsa_historical_cases` (append-only fora de sincronia)** só confere `kv.offset == 12` e não olha `raw_keys`, `pooled` nem `pooled_len`.
  - **`test_ple_ngram_history`** faz o rollback e não compara o histórico restaurado ("Should match…" fica num comentário).
  - **`test_mtp_snapshot_rollback`** reimplementa o restore campo a campo em vez de usar `state = …`.
  - **Comentário errado:** `ple_layer_ids=[2]  # 0-indexed: layer 2`. O `TextArgs` trata o valor como 1-indexed (`qwen4_exp.py:125,171-173`), e o PLE cai na camada 1 (sonda).

### 3.3 Correções dos itens 13 e 14
- **Erro por bloco, nomes com prefixo.** As chaves do formato que o próprio loader documenta (`activations.{name}`) não batem com o `block_mapping` e todas viram `unknown`.
- **Erro por bloco, sobrescrita.** Duas ativações do mesmo bloco sem número de camada no nome caem na mesma chave `GDN_layer0_*`. Só a última sobrevive, o que pode esconder o pior erro.
- **CLI só com logits.** `--compare` com dumps idênticos só de logits falha com `max() iterable argument is empty` e sai com código 1.
- **Greedy autoregressivo, sequência repetida.** A cada passo o `autoregressive_greedy_decode` passa `input_ids` inteiro (prompt + gerados) para o modelo com o mesmo cache. A sonda mostra 8, 9, 10 e 11 tokens alimentados: 38 linhas no cache, onde deveriam ser 11. Com um cache real, o contexto fica duplicado. O mock do teste ignora o cache e por isso não pega o erro.
- **Greedy sem CLI.** Não há CLI nem loader de sequências geradas.

## 4. "Bugs conhecidos" declarados: nenhum se reproduz

Sonda `probe_bugs.py`, com o mesmo modelo minúsculo dos testes:

1. **`commit_verified_window`, "snapshot só com `[conv_state]`": não reproduz.** O snapshot de uma camada GDN tem 2 arrays, e o da camada com PLE tem 4 (`[conv, delta, ple_conv, ngram]`). O `commit_verified_window` (`qwen4_exp.py:6728`) retorna `True` sem nenhuma recusa. O teste falha porque faz `snap.states[idx][0]` (o primeiro array, de comprimento 1 = batch) e porque procura `.offset` num `ArraysCache`, atributo que não existe.
2. **`take_boundary_captures`, "retorna vazio; `ArraysCache.state` tem 3 elementos": não reproduz.** Retorna `{7: [2, 4, 2, None]}`, e o `ArraysCache.state` tem 2 ou 4 elementos. O teste falha porque exige estado não-nulo para a camada QSA, e o contrato (docstring em `qwen4_exp.py:2961-2967`) é `None` para entradas não recorrentes.
3. **`QSACache` "5 vs 4 elementos": não reproduz.** O getter (`qwen4_exp.py:3345-3351`) devolve 4 elementos (`*kv.state` = keys e values, `raw`, `pooled`), e o setter (`:3353`) espera 4. O teste desempacota 5 e quebra.

Os três "bugs" são erros de leitura do próprio teste. Atribuí-los ao MTPLX, ainda por cima com "tracked in the codebase", é afirmação sem evidência.

## 5. Slop

- **Afirmações sem medição ou falsas:**
  - "ALL GOLDEN TESTS PASSED" (o runner aborta)
  - "known bug tracked in the codebase" (não reproduz)
  - "default on (plist item 22)" (o plist não define a flag)
  - números de linha fabricados
  - 23 e 54 semanas sem derivação
- **Testes que absorvem falha.** `if not result: print("⚠ known bug")` seguido de `✓`. É um teste que não pode falhar.
- **Escopo além do pedido.** O item 20 estima as Fases 3, 4 e 5. As 5 linhas de "ops" são flags.
- **Código sem uso.** Imports sem uso em `golden_tests_task000_7_12.py` (`json`, `Path`, `Optional`, `Tuple`, `pytest`, `nn`, `GatedDeltaNet`) e em `op_inventory_qwen4_exp.py` (`TextArgs`, `GatedDeltaNet`). Há ainda um `__pycache__` no diretório de artefatos.

## Itens bloqueantes

1. **Item 19: linhas e geometria.** Gerar `arquivo_fonte` a partir do fonte (por exemplo `inspect`/`ast` sobre `qwen4_exp.py@3e6782b2`) ou retirar a coluna. Corrigir a geometria pelo `config.json`: 16 heads, `q_proj` 8192 com gate, `o_proj` 4096→2048, 256 experts top-8 com inter 512, `rotary_dim` 64, `qkv` GDN 8192, ngram base 10M.
2. **Item 19: dtypes e fused step.** Corrigir para 8-bit g64 `k_proj`, `v_proj` e `index_qk_proj`. Corrigir a condição do `gdn_fused_step` (só Flash-Next, nunca no alvo). Tirar `_verify_inject` da coluna de kernel.
3. **Item 19: defaults.** Recalcular o default no lançamento de referência a partir de `openai.py:1052-1085` (`setdefault "1"` para `qwen4_moe`), não pelo plist nem pelo default do módulo. Corrigir o nome para `MTPLX_FUSED_QSA_INDEXER`. Tirar as 5 linhas de flag da contagem de ops, ou declarar "91 ops + 5 linhas de flag". Declarar a cobertura como 40 de 65 flags.
4. **Item 20.** Refazer no escopo da Fase 0 (`PLANO_ENGINE.md:275-288`), com fórmula explícita: unidades do inventário × custo unitário por rota + itens fora do inventário (tokenizer, encoder, API, SSE, loader, sampling) + margem. Escrever as premissas e reconciliar com 6–10/14–22.
5. **Itens 7 e 8.** Usar o tokenizer e o encoder reais do pack (`tiktoken.model`, `encoding_qwen4.py`). Gravar fixtures com bytes e ids esperados, a partir de conversas reais (por exemplo as sessões `pi` do LiveBench, que o item 18 já cita) e não de templates. Cobrir tool calls com o schema renderizado e os 4 níveis com saídas distintas e verificadas.
6. **Itens 9 a 12.** Transformar em golden tests de verdade: snapshot, avanço, restore pela API do MTPLX (`state =`, `commit_verified_window`, `take_boundary_captures`), e comparar estados e logits com os da execução sem rollback, por igualdade exata. Reproduzir os dois casos históricos do QSA pelo caminho real (setter com o pooled inteiro do doador) e checar `pooled_len` e `raw_keys`.
7. **Corrigir ou remover os três "bugs conhecidos".** Os testes precisam falhar quando algo estiver errado: sem `print("⚠")` seguido de `✓`. O `pytest` tem de passar inteiro, e o comando de execução (com `PYTHONPATH`) tem de estar documentado.
8. **Itens 13 e 14.**
   - Mapear blocos por prefixo ou por nome de camada, sem colisão de chaves.
   - Aceitar dumps só de logits.
   - No greedy, alimentar só o token novo depois do prefill.
   - Adicionar CLI e loader ao item 14.
   - Remover `continuity_after_divergence` e o `to_numpy` duplicado.
