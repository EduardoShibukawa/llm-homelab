# IDXp — draft encadeado (decode) e prefill em lote encadeado (TTFT)

Data: 2026-12-17, 05:00–09:00 (−03). Máquina: M3 Max 48 GB, AC em todas as medições (`pmset` gravado antes e depois de cada servidor e teste). Base: `7f35a59` (código = `judge-IDXo`). Binários: base `/tmp/idxp/serve_base` (`git archive 7f35a59`), novo `/tmp/idxp/serve_new`. Dados brutos e scripts: `/tmp/idxp/`.

## 1. Mudanças

### 1.1 Draft encadeado (`LLMH_IDXP_DRAFT_CHAIN`, padrão ligado)

- **Problema (IDXo §8):** o próximo draft só era comitado depois que o host lia o aceite do verify. Isso custava uma ida e volta de ~0,3–0,4 ms por passo. O draft dependia do aceite em três pontos: o número `h` de linhas de histórico, a posição dos drafts (`base_pos + h + d`, via `select_mut`) e o token `last`.
- **Observação:** `base_pos` (= `cycle_mtp_offset + 1`) não depende do aceite. As linhas de histórico também não dependem umas das outras: cada uma só projeta K/V e faz o append.
- **O CB do draft do passo n+1 é comitado logo atrás do verify do passo n**, de dentro da fonte de tokens do verify encadeado, antes de o draft n terminar. Ele contém:
  1. `k_idxp_resolve`: calcula na GPU `h` (prefixo de drafts iguais ao argmax do verify, a regra greedy) e `last = argmax[h]`, e copia os tokens das linhas de histórico.
  2. `k_idxp_copy_sel`: escolhe por `h` o hidden do draft 0 (linha `h` do `hyper` do verify), as linhas de RoPE e os **parâmetros de posição** dos planos de draft. O host escreve antes uma tabela com as `k_prev + 1` candidatas.
  3. Sempre `k_prev` linhas de histórico. As linhas `h..k_prev` são calculadas também; caem em linhas do cache que o draft sobrescreve ou que ficam além do comprimento. Em seguida os `k_next` drafts, com os parâmetros de posição ligados por buffer (`Recorder::replay_resolved_param_buffers`: `setBuffer` em vez de `setBytes` num argumento `constant uint&`).
- **Cada kernel dos planos de histórico e de draft lê os mesmos bytes do caminho do host.** Resultado bit a bit igual: os tokens, os aceites por profundidade, o estado do tronco e o **cache KV da cabeça MTP depois de cada passo** são idênticos com o encadeamento ligado e desligado (§3).
- **Validade:** depois do aceite, o host confere se o aceite real (com política, token de parada e orçamento) é igual à previsão da GPU. Se o draft encadeado não servir (parada, orçamento, `k` diferente, troca de política, verify não encadeado, `Cycle`), o passo seguinte espera esse CB e o descarta. Um `ensure!` confere `sel`/`last` lidos da GPU contra o host.
  - Nenhum CB fica pendurado: prefill, reset, decode AR, `set_depth`, `trunk_mut` e o `Drop` esperam o draft pendente.
  - As tabelas escritas pelo host são duplicadas (ping-pong), porque o draft anterior ainda pode estar lendo a outra cópia.
- **Profundidade adaptativa:** o controlador escolhe o `k` do passo seguinte no momento do commit do draft encadeado, um passo antes. As sondas e as EMAs não mudam.
- O encadeamento só é usado quando a janela MTP não precisa deslizar e as candidatas caem no mesmo SDPA (1-pass ou 2-pass); fora disso, cai no caminho anterior.

### 1.2 Prefill em lote encadeado (`LLMH_IDXP_PREFILL_PIPE`, padrão **desligado**)

- **Ideia:** codificar e comitar o chunk i+1 enquanto a GPU roda o chunk i. O host só escreve tokens, tabelas de RoPE da QSA e o scratch do PLE; os três ganharam cópia dupla. Se as linhas de hidden do chunk i são necessárias (janela de semeadura do MTP), o commit do i+1 espera o readback.
- **Resultado:** bit a bit igual ao serial (logits, hidden, estado GDN/KV, cache do indexer e as linhas de hidden devolvidas) em 1K, 8K e 32K, com `hidden_from` em P−1, janela de 1537 linhas e 0.
- **Sem ganho de parede:** a folga entre chunks cai de ~490 para ~90 ms em 8K, mas o tempo de GPU de cada chunk cresce na mesma medida. Na janela estrangulada (~1,1 GHz) a GPU está limitada por potência.
  - A/B ABBA de 8K com 6 rodadas, janela do servidor: razão 0,999 (`/tmp/idxp/pipe_ab8k.log`).
  - Na bateria (1 rodada), as razões espalharam de 0,88 a 1,08.
  - Por isso fica desligado por padrão.

## 2. Diagnóstico

- **Decode:** com o draft encadeado, a parede por passo ≈ draft GPU + verify GPU. O "fora da GPU" cai de ~0,33 ms para ~0 (1K adaptativo a 1377 MHz: A 16,25 ms/passo com draft 0,97 + verify 15,14; B 16,59 com 0,98 + 15,28 + 0,33 fora da GPU). O passo agora é limitado pela GPU.
- **Verify k=1** (`/tmp/idxo/prof/vprof_r2_1k.log`): o router custa +0,25 ms no select, mas a projeção dele é 0,2 ms mais barata no verify; o saldo é +0,08 ms. A união de experts do MoE soma +1,1 ms (gate_up +0,63, down +0,53) e é inerente: `hc_read_down` do verify já é 0,85 ms mais rápido. Não achei alavanca bit a bit > 1%.
- **TTFT 8K** (`LLMH_IDXM_PROFILE_QSA=1`, `/tmp/idxp/prof8k.log`; proporções da GPU com sincronização entre estágios):

  | Estágio | % da GPU |
  |---|---|
  | moe.gate_up | 20,5 |
  | gdn.in_proj | 16,7 |
  | moe.down | 10,2 |
  | sparse_attn | 8,5 (~10 ms por camada QSA por chunk) |
  | gdn.scan | 6,1 |
  | gdn.out_proj | 6,0 |
  | hc.down | 5,3 |
  | qkv_proj | 4,2 |
  | hc.up | 4,1 |
  | moe.shared | 4,0 |

  - Fora do tronco: a semeadura MTP leva 85 ms (1%) e o encode ~20 ms por chunk.
  - O TTFT é ~99% prefill do tronco.
  - Mesmo zerando a atenção esparsa, 8K iria de ~8,5 para ~7,8 s, acima do MTPLX (7,0 s). Fechar a diferença exige ~15% a menos de trabalho de GPU no tronco (MoE e GDN).

## 3. Identidade e robustez (`/tmp/idxp/gates/status.txt`, AC, `lockf`, `--release`, `--test-threads=1`, 1148 MHz)

| Teste | Resultado |
|---|---|
| `idxk_spec_identity` padrão / `LLMH_IDXO_CHAIN=0` / `LLMH_IDXP_DRAFT_CHAIN=0` / `LLMH_IDXP_PREFILL_PIPE=1` | `f3fdf74321a79fb7` nos quatro |
| `idxk_spec_identity` legado | `56e71f8c2d52a7a1` |
| `idxj_verify_identity` padrão / legado | `f33bb1fa13d4e76b` / `f04a2a63e7bba900` |
| `idxp_chain_identity` (3 prompts × k=1/2/3 e roteiro de profundidades `1,2,3,2,1,1,3,3,2`) | ligado = desligado bit a bit em tudo, incluindo o cache MTP a cada passo; encadeamento usado em 88–98% dos passos |
| `idxp_chain_discard_paths` | parada (draft pendente descartado no prefill seguinte), verify desligado no meio, encadeamento desligado no meio, política re-setada, `set_depth`, `drop` com draft pendente (78 ms): saída igual à referência |
| `idxp_prefill_pipe_ab` 1K/8K/32K × 3 `hidden_from` | bit a bit igual |
| `idxn_prefill_ab` 1K/8K | bit a bit igual |
| E1(b) (v15) | P3 26/256, decode_1k 41/256, det: igual ao registrado |

## 4. A/B pareado no mesmo processo (`idxp_spec_paired`, número principal)

- **Método:** um motor e o método IDXo, com a variante trocada **em blocos de 5 passos**. O ciclo de 10 fica fora de fase com a sonda do controlador, que roda a cada 12 passos; com blocos de 3 (ciclo 6), as sondas k=2 caíam sempre na mesma variante. Contam só os passos 2–5 de cada bloco, o regime: A usa o draft encadeado e encadeia o seguinte; B não faz nenhum dos dois. A razão é tomada na mesma posição de blocos vizinhos, com o mesmo número de drafts. 6 rodadas + 1 de aquecimento, 96 tokens; tokens idênticos em todas.
- **Janela:** estrangulada, 944–1121 MHz.

| Caso | Clock | pares | razão por passo novo/base (p50) |
|---|---|---|---|
| 1K nonce, adaptativo | 1118 | 182 | **0,9867** |
| 1K nonce, k=1 | 1121 | 228 | **0,9812** |
| 1K código, adaptativo | 1042 | 177 | **0,9869** |
| 8K nonce, adaptativo | 1099 | 181 | 0,9958 |
| 32K, k=1 | 944 | 148 | **0,9840** |
| A/A 1K adaptativo | 1104 | 176 | 0,9949 |
| A/A 8K adaptativo | 995 | 178 | 1,0067 |

- Ganho de 1,3–1,9% por passo em 1K e 32K.
- Em 8K o efeito (0,4%) fica dentro do ruído do A/A.
- Uma rodada anterior, a 1377 MHz com blocos de 3, deu 0,982 em 1K adaptativo (`/tmp/idxp/paired/ad1k.csv` foi sobrescrito; log na seção 4 do relatório).

## 5. Servidor alternado: base × novo × MTPLX (protocolo comum, porta 8120, 120 s de pausa)

- **Ordem:** base_a → novo_a → mtplx_a → novo_b → base_b → mtplx_b, um servidor por vez sob `lockf`. Cliente: `run_decode.py --ctx 1k 8k 32k --runs 3 --warmup 1`.
- **MTPLX:** `/tmp/idxo/mtplx_server.sh` (checkout `/tmp/mtplx-clean-v2`, `--ssd-session-cache off`).
- **Clock:** `gpufreq` durante toda a sessão; média das amostras com GPU > 50% ativa.

| Servidor | Clock (MHz) | 1K | 8K | 32K |
|---|---|---|---|---|
| base_a | 1020 | 89,5 / 85,5 / 86,6 | 85,3 / 89,2 / 88,1 | 94,6 / 76,8 / 91,9 |
| novo_a | 1214 | 98,5 / 100,0 / 105,0 | 102,6 / 108,9 / 92,8 | 95,2 / 90,7 / 94,1 |
| mtplx_a | 1137 | 69,0 / 79,8 / 77,5 | 73,7 / 78,4 / 81,6 | 72,9 / 75,9 / 68,9 |
| novo_b | 1214 | 85,2 / 98,7 / 97,7 | 100,7 / 100,9 / 108,3 | 84,3 / 101,0 / 90,4 |
| base_b | 1214 | 97,4 / 99,5 / 96,4 | 95,6 / 94,0 / 98,6 | 92,8 / 93,5 / 103,9 |
| mtplx_b | 1150 | 75,0 / 76,0 / 73,0 | 84,4 / 87,0 / 77,4 | 81,8 / 75,8 / 79,0 |
| **mediana N=6, novo** | | **98,60** | **101,76** | **92,41** |
| mediana N=6, base | | 92,95 | 91,60 | 93,13 |
| mediana N=6, MTPLX | | 75,48 | 80,03 | 75,88 |

| TTFT p50 | 1K | 8K | 32K |
|---|---|---|---|
| novo | 1,10 s | 8,51 s | 33,42 s |
| base | 1,20 s | 8,80 s | 36,56 s |
| MTPLX | 1,06 s | 7,01 s | 37,94 s |

**Leitura:**
- A janela (~1,21 GHz) ficou abaixo da r2 da IDXo (~1,26 GHz) e o base_a rodou a 1020 MHz.
- Comparando só servidores a 1214 MHz (ms/token do `spec:`):

  | ctx | base_b | novo_a / novo_b |
  |---|---|---|
  | 1K | 10,26 | 10,00 / 10,23 |
  | 8K | 10,45 | 9,74 / 9,91 |
  | 32K | 10,78 | 10,76 / 10,88 |

- O ruído por requisição (±8%) é maior que o efeito de ~1,5%; o número que mede a mudança é o pareado (§4).
- **Alvos:**
  - 1K ≥ 100 (mirando ≥ 103): **não atingido**; mediana 98,6, servidores 100,0 e 97,7.
  - 8K/32K sem perda: 8K 101,8; em 32K as medianas ficaram empatadas com o base (92,4 contra 93,1, dentro do ruído).
  - TTFT 8K ≤ MTPLX: **não atingido** (8,51 contra 7,01 s).
  - O nosso decode fica 23–27% acima do MTPLX, e o TTFT de 32K 12% abaixo do dele.

## 6. Comandos

```sh
lockf -k /tmp/llmh-pack.lock env LLMH_KV_CAP=10240 cargo test --release -p gpu --test idxp_draft_chain idxp_chain_identity -- --ignored --nocapture --test-threads=1
lockf -k /tmp/llmh-pack.lock env LLMH_KV_CAP=10240 cargo test --release -p gpu --test idxp_draft_chain idxp_chain_discard_paths -- --ignored --nocapture --test-threads=1
/tmp/idxp/paired.sh ad1k LLMH_IDXP_ADAPTIVE=1 LLMH_IDXP_DEPTH=2 LLMH_IDXP_PROMPT=/tmp/idxk/idxj-p1k-nonce.txt LLMH_KV_CAP=10240   # LLMH_IDXP_AA=1: A/A
lockf -k /tmp/llmh-pack.lock env LLMH_KV_CAP=32768 LLMH_IDXP_PROMPTS=decode_1k,prefill_8k,prefill_32k cargo test --release -p gpu --test idxp_prefill_pipe -- --ignored --nocapture --test-threads=1
COOL=120 /tmp/idxp/ab.sh /tmp/idxp/srv/r1 "1k 8k 32k" 3 "base_a|/tmp/idxp/serve_base|" "new_a|/tmp/idxp/serve_new|" "mtplx_a|mtplx|" \
  "new_b|/tmp/idxp/serve_new|" "base_b|/tmp/idxp/serve_base|" "mtplx_b|mtplx|"; python3 /tmp/idxo/agg.py /tmp/idxp/srv/r1
/tmp/idxp/gates.sh; /tmp/idxp/abgates.sh; /tmp/idxp/abgates14.sh
```
