# IDXo — decode no servidor (1K ≥ 100, 8K ≥ 95) e A/B contra o MTPLX na mesma janela

Worker: Claude Opus 5.5 (Orca, task_2647072f915e, dispatch ctx_5b0c6b52d1c5, `claude-opus-5-5`). Base: `666fb42` (`judge-IDXn`). Sem commit, sem push, sem edição de `docs/benchmarks/ratchet.json`. Doc de benchmark: `docs/benchmarks/2026-12-17-idxo-decode.md`. Dados brutos e scripts: `/tmp/idxo/`.

## 1. Resumo

- **Mudança:** verify encadeado (`LLMH_IDXO_CHAIN`, ligado por padrão; `=0` volta ao caminho anterior).
  - O CB do verify é comitado logo depois do CB do draft, antes de o draft terminar.
  - A GPU copia os tokens do draft e roda o prefixo do plano que não depende do PLE (camada 0 e embedding).
  - Antes da camada 1, onde o PLE entra, o CB espera um `MTLSharedEvent`. A CPU sinaliza o evento depois de fazer o gather do PLE.
  - Saem do caminho crítico um CB inteiro de ida e volta e o gather frio do PLE (200–490 µs por passo).
  - O resultado é **bit a bit igual**: todos os hashes de identidade ficam iguais.
- **Número principal (A/B pareado no mesmo processo, razão de parede por passo novo/base, p50):**
  - adaptativo (produção): 0,982 em 1K, 0,985 em 8K e 0,983 em 1K código;
  - k fixo: 0,976–0,987 em 1K, 8K e 32K;
  - controle A/A: 0,995 e 1,006.
  - Ganho de **1,3–2,4% por passo**. O "fora da GPU" cai de ~0,8–1,0 para ~0,4–0,6 ms por passo.
- **Servidor alternado, rodada r2 (~1,26 GHz, com 120 s de pausa; N=6 por lado):**

  | | 1K | 8K | 32K |
  |---|---|---|---|
  | novo | **98,4** | **101,7** | **96,1** |
  | base | 92,5 | 95,4 | 91,6 |
  | MTPLX | 77,5 | 82,4 | 77,6 |

  - **8K ≥ 95: atingido.**
  - **1K ≥ 100: não atingido**, 98,4 (servidores 96,8 e 99,3).
  - Na rodada r1, estrangulada (~0,95–1,25 GHz): novo 93,8 / 92,1 / 93,0; base 94,2 / 86,8 / 86,9; MTPLX 77,6 / 77,0 / 72,1.
  - O ruído requisição a requisição (±8%, pela aceitação com nonce) é maior que o efeito de ~2%. A diferença base × novo no servidor não é atribuível só à mudança; o número que a mede é o pareado.
- **MTPLX na mesma janela:**
  - decode 16–22% abaixo do nosso;
  - TTFT 1K: MTPLX 0,86 s, nosso 1,06 s;
  - TTFT 8K: MTPLX 6,9 s, nosso 8,1 s;
  - TTFT 32K: MTPLX 35,8 s, nosso 32,8 s.

## 2. Arquivos alterados

| Arquivo | Mudança |
|---|---|
| `engine/crates/gpu/src/plan.rs` | `schedule_concurrent_gated(captured, gate)`: mesmo agendador, com os dispatches que dependem (RAW, WAW ou WAR, transitivamente) do buffer-portão ordenados por último. Devolve o índice do primeiro deles e força barreira nele. `schedule_concurrent` vira `schedule_concurrent_impl(captured, None)`, com ordem e barreiras idênticas às de antes. |
| `engine/crates/gpu/src/verify.rs` | `IDXO_KERNEL_SOURCE` com `k_idxo_verify_copy_tokens`, anexado à biblioteca do verify. `idxo_chain_enabled()`. `VerifyState::build_opts(…, chain)` (o `build` antigo chama com a flag) constrói os planos com portão no PLE (1-pass e 2-pass, r = 2..4). `execute_chained(...)`: grava a linha 0 e a RoPE, codifica cópia de tokens + prefixo + espera do evento + sufixo, comita, chama `inputs` (espera o draft e faz o gather do PLE), grava o PLE, sinaliza e espera. Um guard sinaliza o evento em toda saída. Depois confere que os tokens copiados pela GPU são os que o host leu. |
| `engine/crates/gpu/src/metal_engine.rs` (fora do laço de prefill) | `verify_tokens_greedy_chained`; `SharedEvent` e contador por motor; `idxo_chain` lido na abertura; `set_chained_verify` (chave de A/B em tempo de execução). O pós-processamento comum do verify virou `finish_verify_window`, uma extração pura de código. Se o verify encadeado falha depois do commit, o motor é resetado (exige prefill) e o erro sobe. |
| `engine/crates/gpu/src/spec.rs` | No caminho greedy sobreposto, usa o verify encadeado quando ligado; senão, o `verify_tokens_greedy_with` de antes. |
| `engine/crates/backend/Cargo.toml` | **Exceção de posse aprovada pelo coordenador** (msg_b370be85a46a): feature `MTLEvent` do `objc2-metal`. |
| `engine/crates/backend/src/recorder.rs` | **Exceção de posse aprovada pelo coordenador**, só aditiva: `SharedEvent` (`new`, `signal`, `value`), `Recorder::encode_wait_event` e `Recorder::wait_committed`. Nenhum método existente mudou de assinatura ou de comportamento. |
| `engine/crates/backend/src/lib.rs` | 1 linha: reexporta `SharedEvent`. Mesma exceção, necessária para usar o tipo no crate `gpu`. |
| `engine/crates/gpu/tests/idxo_event_probe.rs` (novo) | Sonda sem pack. Confere a coerência do `MTLSharedEvent` (CPU escreve e sinaliza; o CB já enviado lê depois da espera): 0 de 200 repetições com dado velho. Mede latência (economiza 95–155 µs com 300 µs de CPU) e confere que um sinal de "abortar" libera o CB. |
| `engine/crates/gpu/tests/idxo_decode_paired.rs` (novo) | `idxo_spec_paired`: A/B pareado num único motor, com a variante alternada passo a passo, razão entre passos vizinhos com o mesmo k e A/A. `idxo_chain_abort_paths`: fonte de tokens com erro, linha 0 errada ou comprimento errado. A chamada volta em ~20 ms com erro, o motor exige prefill, e depois do prefill os tokens são idênticos à referência. |
| `docs/tasks/TASK-003-artifacts/bench_IDXo.json`, `ratchet_pending/IDXo.json` | Métricas (informativas). |
| `docs/benchmarks/2026-12-17-idxo-decode.md` | Doc de benchmark. |

Nenhum kernel de prefill, `prefill.rs`, `docs/reference/`, `AGENTS.md` ou `ratchet.json` foi tocado.

## 3. Diagnóstico (antes de codar)

- **Decomposição** (`spec_step_decomposition`, base, 1301 MHz):
  - passo de 17,0–18,1 ms;
  - draft GPU 1,06–1,14 ms;
  - verify GPU 14,8–15,9 ms;
  - **0,8–1,4 ms fora da GPU** por passo.
- **Perfil de host no servidor** (`LLMH_HOST_PROF=1`):
  - `vf_ple_gather` de 200–490 µs, entre o fim do draft e o commit do verify. As linhas do sidecar das posições do draft estão frias, e o prefetch da IDXi só cobre `last`.
  - `vf_commit_wait − vf_gpu` de 600–960 µs.
- **Por que o encadeamento é possível:**
  - O PLE só entra na camada 1 (`ple_layer_ids = [2]`).
  - A IDXk tinha descartado um portão com spin num buffer shared, porque a GPU não via a escrita da CPU. O `MTLSharedEvent` resolve isso: a sonda deu coerência em 200 de 200 repetições.
- **Perfil por kernel** (`verify_vs_decode_gpu_profile`, r=2, janela a ~920 MHz):
  - A soma isolada do verify r=2 é praticamente igual à do decode M=1 (18,2 contra 18,0 ms).
  - O acréscimo vem da união de experts do MoE (gate_up +0,6 ms, down +0,5 ms), do router (+0,25 ms) e do checkpoint GDN.
  - O kernel `k_verify_hc_read_down_m2` já é mais rápido que o `k_fused_hc_read_down` do decode.
  - Não achei uma alavanca de kernel bit a bit com ganho > 1% que coubesse nesta fatia. Lista em §8.

## 4. Gates (`/tmp/idxo/gates/status.txt`, AC, `lockf`, `--release`, `--test-threads=1`; clock médio 1170 MHz)

| Gate | Resultado |
|---|---|
| `idxk_spec_identity` padrão (encadeado) | PASS, `f3fdf74321a79fb7` |
| `idxk_spec_identity` com `LLMH_IDXO_CHAIN=0` | PASS, `f3fdf74321a79fb7` |
| `idxk_spec_identity` legado (`LLMH_IDXM_LEGACY_QSA=1`) | PASS, `56e71f8c2d52a7a1` |
| `idxj_verify_identity` padrão / legado | PASS, `f33bb1fa13d4e76b` / `f04a2a63e7bba900` |
| `idxo_event_probe`, `idxo_chain_abort_paths` | PASS |
| `cargo test --workspace` | PASS |
| `idxb_sparse`, `idxc_plan`, `v12_prefill`, `idxm_prefill`, `idxn_prefill_ab` (1K/8K bit a bit) | PASS |
| `v9_e2e`, `v9_bench`, `v11b_fused`, `v13b_mtp`, `idxg_long_mtp` | PASS |
| `v15_spec` | PASS: (a) E1(b) P3 26/256 e decode_1k 41/256, det; (e) spec 101,92 tok/s ≥ 96 (AR 67,1) |
| `v14_verify` | (a), (b), MTP e Det PASS bit a bit. **(d) FAIL por tempo** (1,442 > 1,35); o base também falha na mesma janela (abaixo). |

**v14 (d) e v11b, A/B alternado base × novo na mesma janela** (`/tmp/idxo/gates/ab/`, 1227 MHz). O base é o binário de teste construído de `git archive 666fb42` em `/tmp/idxo/basesrc`.

| Ordem | Binário | razões por processo | mediana | (d) |
|---|---|---|---|---|
| 1 | base | 1,328 / 1,345 / 1,339 | 1,339 | PASS |
| 2 | novo | 1,281 / 1,260 / 1,343 | 1,281 | PASS |
| 5 | base | 1,320 / 1,360 / 1,379 | 1,360 | FAIL |
| 6 | novo | 1,507 / 1,455 / 1,457 | 1,457 | FAIL |

- As faixas se sobrepõem e o critério falha no base nesta janela.
- O caminho do v14 é o verify direto, não o encadeado. Os planos padrão saem do mesmo agendador com ordem idêntica; só foram acrescentados os planos com portão, que o v14 não usa.
- v11b: decode fundido base 63,3 / 64,8, novo 66,7 / 65,4 tok/s. `V11b.e3.qmv_wide_q4_m3_over_m1`: base 0,952 e novo 0,946 na mesma janela, os dois abaixo do best 0,979. É um kernel do verify não tocado.

**Ratchet** (`ratchet.py check` com os artefatos da bateria `gates1`, 1170 MHz):
- Regressões pré-existentes:
  - `V9.metal.peak_rss_gb` 0,2846 (regra ≤ 0,284; o v9_bench não constrói o `VerifyState`, então a mudança não toca esse caminho);
  - `V9.metal.startup_s` 0,054 (≤ 0,081, ok pela regra);
  - `V15.spec.tokens_per_step_thinking` 2,161 (igual ao base);
  - `V12 state_over_mlx_floor` 1,519 (igual).
- Regressões de tempo do caminho de verify direto, que o base reproduz na mesma janela (acima): `V14.verify3_over_decode1`, `V14.verify3_ms`, `V14.rollback_ms` e `V11b.e3.qmv_wide_q4_m3_over_m1`.
- Melhorou: `V13b.mtp_draft_ms` 2,11 contra o best 2,24 (o HEAD tinha 2,30).

**Artefatos:** a bateria rodou abaixo de 1,2 GHz (1170) e o A/B, a 1227 MHz. Conforme a spec, **não regravei** `bench_V*.json`, `compare_V*.json` nem `ratchet_pending/V*.json`: as cópias geradas estão em `/tmp/idxo/gate_artifacts/{new_gates1,new_abgates}/`, e os arquivos do repositório foram devolvidos ao estado do HEAD.

## 5. Medições

Ver o doc de benchmark (§1 decomposição, §3 pareado, §5 servidor com clock por servidor). Janelas:
- servidor r1: 02:03–02:24, 948–1248 MHz;
- servidor r2: 03:55–04:32, 1100–1276 MHz, com 120 s de pausa entre servidores;
- pareados: 989–1377 MHz;
- `pmset` "AC Power" em todos os servidores e testes.

| Métrica | Antes (base) | Depois (novo) |
|---|---|---|
| fora da GPU por passo, 1K (in-process, ~1,3 GHz) | 0,97–1,41 ms | 0,58–1,18 ms |
| ms/token in-process 1K / 8K (~1,3 GHz) | 9,38–9,54 / 9,54–9,86 | 8,70–9,30 / 9,38–9,59 |
| razão pareada por passo, adaptativo 1K / 8K | 1 | 0,982 / 0,985 |
| servidor r2, mediana N=6, 1K / 8K / 32K | 92,5 / 95,4 / 91,6 | 98,4 / 101,7 / 96,1 |
| MTPLX na mesma janela (r2), 1K / 8K / 32K | 77,5 / 82,4 / 77,6 | — |
| TTFT r2 8K / 32K (MTPLX 6,93 / 35,80) | 8,39 / 34,63 s | 8,05 / 32,82 s |

## 6. Desvios

- **Dois motores no mesmo processo** (o método `decode_paired` da IDXm2) deixaram cada passo de espec ~200 ms mais lento nesta máquina, com a GPU ociosa, provavelmente pela alternância de residência dos pesos. Troquei por um motor com a variante alternada passo a passo, chaveada em tempo de execução. A chave não muda a saída: os tokens foram idênticos em todas as rodadas.
- **MTPLX:** rodei o checkout limpo com `--ssd-session-cache off` e `--model-id qwen4`, porta 8120. Os demais argumentos e o ambiente são os do LaunchAgent, que não foi religado.
- **Espera por polling:** não implementada (ver §2 do doc). Fica desligada por ausência de ganho na sonda da IDXk.
- O `v14_verify` (d) falha por tempo, como em IDXj, IDXn e no base na mesma janela.

## 7. Comandos

```sh
lockf -k /tmp/llmh-pack.lock env LLMH_PACK=$HOME/.cache/llm-homelab/pack-aligned \
  cargo test --release -p gpu --test idxk_spec_identity spec_greedy_identity -- --ignored --nocapture --test-threads=1
lockf -k /tmp/llmh-pack.lock env LLMH_KV_CAP=10240 LLMH_IDXO_ADAPTIVE=1 LLMH_IDXO_DEPTH=2 LLMH_IDXO_PROMPT=/tmp/idxo/p8k-nonce.txt \
  cargo test --release -p gpu --test idxo_decode_paired idxo_spec_paired -- --ignored --nocapture --test-threads=1   # LLMH_IDXO_AA=1: A/A
lockf -k /tmp/llmh-pack.lock env LLMH_KV_CAP=4096 cargo test --release -p gpu --test idxo_decode_paired idxo_chain_abort_paths -- --ignored --nocapture --test-threads=1
lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test idxo_event_probe -- --ignored --nocapture
/tmp/idxo/gates.sh ; /tmp/idxo/abgates.sh          # bateria e A/B base × novo de v14/v11b
COOL=120 /tmp/idxo/ab.sh /tmp/idxo/srv/r2 "1k 8k 32k" 3 ...   # servidor alternado com MTPLX (ver doc §6)
```

## 8. O que falta

1. **1K ≥ 100 no servidor:** a mediana ficou em 98,4 na janela fria. Faltam ~0,2 ms por token. Alavancas que restam:
   - O CB de ida e volta entre o fim do verify e o próximo draft, ~0,3–0,4 ms por passo. Para encadear o draft seguinte da mesma forma, a seleção de linha/posição do MTP (`select_mut(pos)` e a quantidade de linhas de histórico, que depende do aceite) teria de ser resolvida na GPU.
   - Custo do verify k=1 contra o decode M=1, ~1,13×: união de experts do MoE (+1,1 ms, inerente), router (+0,25 ms) e checkpoint GDN.
   - Aceitação: o texto com nonce aceita 1,6–1,9 tokens por passo, contra ~2,2 no prompt do bench.
2. O protocolo do servidor com nonce tem ±8% de ruído por requisição. Para separar efeitos de ~2% no servidor seriam precisos ≥ 20 requisições por lado. O número da fatia é o pareado.
3. `v14_verify` (d) e o ratchet V14 continuam dependentes de janela; decisão já pendente com o owner.
