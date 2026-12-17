# IDXo — decode no servidor: verify encadeado e A/B contra o MTPLX na mesma janela

Data: 2026-12-17, 01:30–04:45 (−03). Máquina: M3 Max 48 GB, AC em todas as medições (`pmset` gravado antes e depois de cada servidor e de cada teste). Base: `666fb42` (`judge-IDXn`). Binários: base `/tmp/idxo/base/serve` (árvore limpa em `666fb42`); novo `/tmp/idxo/new1/serve` (árvore IDXo; verify encadeado ligado por padrão). Dados brutos e scripts: `/tmp/idxo/`.

## 1. Onde vão os ms do passo (alavanca 1)

`idxk_spec_identity::spec_step_decomposition`, produção (adaptativo), prompts do servidor com nonce (1K `idxj-p1k-nonce`, 8K `p8k-nonce` = `prefill_8k` com nonce), 128 tokens, 3 repetições:

| Config | Clock | ctx | ms/passo | draft (GPU) | verify (GPU) | fora da GPU/passo | ms/token |
|---|---|---|---|---|---|---|---|
| base | 1301 MHz | 1K | 17,00–17,55 | 1,36–1,44 (1,06–1,14) | 15,3–15,9 (14,8–15,3) | 1,02–1,41 | 8,97–9,54 |
| base | 1301 MHz | 8K | 17,47–18,13 | 1,40–1,41 (1,10) | 16,1–16,7 (15,6–15,9) | 0,82–1,12 | 9,63–9,85 |
| novo, `LLMH_IDXO_CHAIN=0` | 1284 MHz | 1K | 17,49–17,57 | 1,39–1,45 (1,09–1,15) | 15,8–15,9 (15,4) | 0,97–0,99 | 9,38–9,50 |
| novo, `LLMH_IDXO_CHAIN=0` | 1284 MHz | 8K | 17,30–18,14 | 1,41–1,50 (1,07–1,20) | 15,6–16,6 (15,1–16,1) | 0,80–1,09 | 9,54–9,86 |
| **novo (padrão)** | 1310 MHz | 1K | 16,49–17,12 | 1,35–1,71 (1,05) | 14,5–15,5 (14,3–15,5) ¹ | **0,58–1,18** | **8,70–9,30** |
| **novo (padrão)** | 1310 MHz | 8K | 17,39–18,10 | 1,40–1,88 (1,09–1,21) | 16,0–16,2 (15,9–16,0) ¹ | **0,37–0,91** | **9,38–9,59** |

¹ No modo encadeado, o "verify GPU" inclui a espera do CB pelo evento do PLE (medida à parte em ~0,06 ms por passo).

Perfil de host no servidor (`LLMH_HOST_PROF=1`, base, 1278 MHz), por passo:
- gather do PLE na CPU (`vf_ple_gather`): 200–490 µs. Fica no caminho crítico entre o fim do draft e o commit do verify, porque as linhas do sidecar de 12,8 GB das posições do draft estão frias (o prefetch só cobre `last`).
- `vf_commit_wait − vf_gpu` (latência de commit + acordar): 600–960 µs.
- encode do verify: 420–480 µs (já sobreposto ao draft desde a IDXi).

Conclusão do perfil: ~1 ms por passo de 17–18 ms fica fora da GPU, e ~0,3–0,5 ms disso é o gather frio do PLE mais um CB inteiro de ida e volta entre o draft e o verify. O resto do passo é GPU (verify k=1 ≈ 1,13× um decode M=1, ver `IDXj`/`IDXn`).

## 2. A mudança: verify encadeado (`LLMH_IDXO_CHAIN`, padrão ligado)

- O PLE só entra na camada 1 (`ple_layer_ids = [2]`, 1-indexado). O plano do verify ganha uma variante "com portão" (`plan::schedule_concurrent_gated`). Nela, todo dispatch que lê o buffer do PLE, ou depende dele por qualquer aresta RAW/WAW/WAR, vai para o fim. A camada 0, o embedding e o resto do prefixo independente vêm antes.
- No laço especulativo greedy, o CB do verify é montado e **comitado logo depois do CB do draft**, antes de o draft terminar. A estrutura do CB é: cópia na GPU dos tokens do draft para as linhas 1..k (`k_idxo_verify_copy_tokens`), prefixo independente, `encodeWaitForEvent(MTLSharedEvent, v)` e sufixo dependente do PLE.
- Enquanto a GPU termina o draft e roda a camada 0, a CPU espera o draft, lê os tokens, faz o gather do PLE, escreve as linhas e sinaliza o evento. Some o CB de ida e volta entre o draft e o verify, e o gather do PLE fica escondido atrás da camada 0.
- Cada kernel lê exatamente os mesmos bytes, então o resultado é bit a bit igual (§4). A IDXk tinha descartado um "portão" feito com spin num buffer shared: a GPU não via a escrita da CPU. O `MTLSharedEvent` é o mecanismo suportado e foi validado com coerência (`idxo_event_probe`, 0 de 200 repetições com dado velho).
- Segurança: um guard sinaliza o evento em qualquer saída (erro ou panic), então nunca fica CB pendurado. Se a fonte de tokens falhar depois do commit, o motor é resetado (exige novo prefill) e o erro sobe. O teste `idxo_chain_abort_paths` cobre esse caminho.
- A espera por polling de status **não** foi implementada. A sonda da IDXk (`wait_mode_probe`) não mostrou ganho (bloqueio 16–17 µs contra spin 19 µs), e o coordenador pediu para não ligar spin sem A/B vencedor.

## 3. A/B pareado no mesmo processo (número principal)

`tests/idxo_decode_paired.rs::idxo_spec_paired`. Dois motores no mesmo processo deixam cada passo ~200 ms mais lento nesta máquina (a residência dos pesos alterna entre eles; medido e descartado). Por isso o teste usa **um motor** e alterna a variante passo a passo, com a chave `set_chained_verify`, de tempo de execução, que não muda a saída. A fase inverte a cada rodada. A razão é tomada entre passos vizinhos com o mesmo número de drafts, o que anula a deriva de clock. 6 rodadas + 1 de aquecimento, 64 tokens. Em todas, os tokens foram idênticos entre rodadas e variantes.

| Caso | Clock | pares | razão por passo novo/base (p50) | ms/token novo / base |
|---|---|---|---|---|
| 1K nonce, k=1 fixo | 1377 | 108 | **0,9856** | 9,548 / 9,725 (0,982) |
| 1K nonce, k=2 fixo | 1146 | 96 | **0,9873** | 10,874 / 10,953 (0,993) |
| 8K nonce, k=1 fixo | 1149 | 108 | **0,9762** | 9,847 / 10,094 (0,976) |
| 32K (`prefill_32k`), k=1 fixo | 1243 | 68 | **0,9826** | 9,958 / 10,184 (0,978) |
| 1K nonce, adaptativo (produção) | 989 | 85 | **0,9816** | ² |
| 1K código, adaptativo | 1050 | 90 | **0,9832** | ² |
| 8K nonce, adaptativo | 1051 | 87 | **0,9849** | ² |
| **A/A** 1K nonce, k=1 | 1377 | 108 | 0,9951 | 9,574 / 9,575 (1,000) |
| **A/A** 8K nonce, adaptativo | 1144 | 81 | 1,0062 | 10,333 / 10,307 (1,003) |

² Com o controlador adaptativo compartilhado entre as variantes, o ms/token agregado por variante depende de quantos passos k=2 caíram de cada lado. Vale só a razão por par com o mesmo k.

**Leitura:** o verify encadeado reduz o custo de parede por passo em **1,3–2,4%** (p50 0,976–0,987) em 1K, 8K e 32K, em k fixo e adaptativo. O controle A/A fica em 0,995–1,006. Na decomposição, o "fora da GPU" cai de ~0,8–1,0 ms para ~0,4–0,6 ms por passo.

## 4. Identidade

| Teste | Esperado | Medido |
|---|---|---|
| `idxk_spec_identity` padrão (encadeado) | `f3fdf74321a79fb7` | `f3fdf74321a79fb7` |
| `idxk_spec_identity` com `LLMH_IDXO_CHAIN=0` | `f3fdf74321a79fb7` | `f3fdf74321a79fb7` |
| `idxk_spec_identity` legado (`LLMH_IDXM_LEGACY_QSA=1`) | `56e71f8c2d52a7a1` | `56e71f8c2d52a7a1` |
| `idxj_verify_identity` padrão | `f33bb1fa13d4e76b` | `f33bb1fa13d4e76b` |
| `idxj_verify_identity` legado | `f04a2a63e7bba900` | `f04a2a63e7bba900` |

## 5. Servidor alternado: base × novo × MTPLX (protocolo comum, porta 8119; MTPLX 8120)

Servidores rodando um por vez, sob `lockf`. Cliente: `run_decode.py --ctx 1k 8k 32k --runs 3 --warmup 1`. O nosso usa `LLMH_SPEC_LOG=1`. O MTPLX é o checkout `/tmp/mtplx-clean-v2` (só leitura), venv `venv-2.13.3`, com os argumentos e o ambiente do LaunchAgent `local.mtplx.qwen4`, exceto: `--model-id qwen4`, porta 8120, `--ssd-session-cache off` (o nonce já impede reuso, e o cache em disco daria vantagem ao TTFT) e cwd em `/tmp/idxo`. Clock: `gpufreq.py … 250` durante toda a sessão; a média é das amostras com GPU > 50% ativa dentro de cada servidor (inclui o prefill).

### Rodada r2 (03:55–04:32, 120 s de pausa entre servidores) — principal

Ordem: base_c → novo_c → mtplx_c → novo_d → base_d → mtplx_d.

| | Clock (MHz) | 1K tok/s | 8K tok/s | 32K tok/s | TTFT 8K | TTFT 32K |
|---|---|---|---|---|---|---|
| base_c | 1100 | 92,0 / 83,5 / 89,4 | 96,9 / 85,3 / 102,4 | 82,9 / 91,3 / 83,3 | | |
| novo_c | 1259 | 90,9 / 97,8 / 96,8 | 102,5 / 112,2 / 93,7 | 98,0 / 96,9 / 104,6 | | |
| mtplx_c | 1211 | 75,6 / 78,2 / 85,7 | 77,3 / 82,6 / 84,0 | 83,9 / 69,1 / 85,5 | | |
| novo_d | 1276 | 98,9 / 103,2 / 99,3 | 97,8 / 100,8 / 106,9 | 92,9 / 95,1 / 95,2 | | |
| base_d | 1268 | 93,1 / 97,2 / 97,5 | 93,8 / 102,5 / 92,7 | 91,8 / 93,8 / 96,0 | | |
| mtplx_d | 1211 | 75,8 / 77,1 / 77,9 | 82,2 / 69,9 / 96,1 | 71,2 / 90,9 / 67,7 | | |
| **mediana das 6, novo** | | **98,37** | **101,68** | **96,08** | 8,05 s | 32,82 s |
| mediana das 6, base | | 92,52 | 95,36 | 91,55 | 8,39 s | 34,63 s |
| mediana das 6, MTPLX | | 77,47 | 82,42 | 77,56 | 6,93 s | 35,80 s |

TTFT 1K: novo 1,06 s, base 1,12 s, MTPLX 0,86 s.

Por servidor (linhas `spec:`, sem o aquecimento), ms/passo e tokens/passo:

| ctx | servidor | ms/passo | ms/token | tok/passo | drafted/passo |
|---|---|---|---|---|---|
| 1K | base_d | 17,35 | 10,29 | 1,658 | 1,05 |
| 1K | novo_d | 16,76 | 10,06 | 1,658 | 1,05 |
| 8K | base_d | 17,67 | 10,66 | 1,658 | 1,08 |
| 8K | novo_d | 17,34 | 9,91 | 1,750 | 1,08 |
| 32K | base_d | 18,13 | 10,65 | 1,703 | 1,05 |
| 32K | novo_c | 17,56 | 10,19 | 1,800 | 1,11 |

### Rodada r1 (02:03–02:24, sem pausas; janela estrangulada)

Ordem: novo_a (1248 MHz) → base_a (948) → mtplx_a (1001) → base_b (1098) → novo_b (1084) → mtplx_b (1033).

| mediana das 6 | 1K | 8K | 32K | TTFT 8K | TTFT 32K |
|---|---|---|---|---|---|
| novo | 93,83 | 92,07 | 92,99 | 8,47 s | 35,51 s |
| base | 94,18 | 86,84 | 86,91 | 9,22 s | 39,85 s |
| MTPLX | 77,56 | 77,03 | 72,06 | 7,93 s | 40,74 s |

### Leitura do servidor

- **Ruído.** O tok/s por request varia ±8% dentro do mesmo servidor, porque o nonce muda o texto e a aceitação (tokens/passo de 1,6 a 2,0). Os clocks também variaram de 948 a 1276 MHz entre servidores. Por isso o número principal é a razão do A/B pareado (§3). No servidor, o efeito esperado (~2%) não se separa do ruído requisição a requisição.
- **Rodada r2, a mais fria (~1,26 GHz):**
  - Alvo de 8K ≥ 95: atingido, mediana 101,7 com N=6 (servidores 102,5 e 100,8).
  - Alvo de 1K ≥ 100: não atingido, mediana 98,4 (servidores 96,8 e 99,3). O base ficou em 92,5 / 95,4 / 91,6 na mesma janela.
- **Rodada r1, estrangulada (~0,95–1,25 GHz):** ninguém atinge os alvos.
- **MTPLX na mesma janela:** decode 16–22% abaixo do nosso em 1K, 8K e 32K nas duas rodadas. TTFT: o MTPLX é mais rápido em 1K (0,86 contra 1,06 s) e em 8K (6,9 contra 8,1 s); o nosso é mais rápido em 32K (32,8 contra 35,8 s em r2; 35,5 contra 40,7 s em r1).

## 6. Comandos

```sh
# servidor alternado (r2): base, novo, MTPLX, 120 s de pausa
COOL=120 /tmp/idxo/ab.sh /tmp/idxo/srv/r2 "1k 8k 32k" 3 "base_c|/tmp/idxo/base/serve|" "new_c|/tmp/idxo/new1/serve|" \
  "mtplx_c|mtplx|" "new_d|/tmp/idxo/new1/serve|" "base_d|/tmp/idxo/base/serve|" "mtplx_d|mtplx|"
python3 /tmp/idxo/agg.py /tmp/idxo/srv/r2
# A/B pareado (A = encadeado, B = desligado; LLMH_IDXO_AA=1 para A/A)
/tmp/idxo/paired.sh ad8k LLMH_IDXO_ADAPTIVE=1 LLMH_IDXO_DEPTH=2 LLMH_IDXO_PROMPT=/tmp/idxo/p8k-nonce.txt LLMH_KV_CAP=10240
# decomposição
/tmp/idxo/run_t.sh /tmp/idxo/prof/decomp_chain idxk_spec_identity spec_step_decomposition \
  LLMH_IDXK_PROMPTS=/tmp/idxk/idxj-p1k-nonce.txt,/tmp/idxo/p8k-nonce.txt LLMH_IDXK_TOKENS=128 LLMH_IDXK_REPS=3
```
