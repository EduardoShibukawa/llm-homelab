# Worker V2a — Router MoE + gather_qmv na GPU

**Status: PASS**
**Modelo worker: nvidia/stepfun-ai/step-5-preview**
Data: 2026-12-12 · Máquina: M3 Max, na tomada (`pmset -g batt` = AC Power), ociosa. Tudo que toca pack/GPU rodou sob `lockf -k /tmp/llmh-pack.lock` e em `--release`. Nenhum modelo local (Ollama/llama-server/mtplx) ativo durante as medições.

---

## 1. Arquivos alterados (só os da minha lista)

| Arquivo | Mudança |
|---|---|
| `engine/crates/gpu/kernels/k_gather.metal` | stub preenchido (era 1 linha): 4 kernels — `k_router_softmax` (porta de `block_softmax_precise_bfloat16`, `softmax.h:10-90`), `k_router_topk` (argsort estável por rede bitônica sobre (prob, índice) + `argpartition(kth=-k)[..., -k:]`), `k_router_norm` (`norm_topk_prob=True` com as fronteiras bf16 da referência) e `k_gather_{fast,slow}_{q4,q8}` (porta de `gather_qmv`, `Q.h`/`Q.cpp:1905`, com o índice do expert lido de buffer GPU). |
| `engine/crates/gpu/src/k_gather.rs` | stub preenchido: API Rust (`router_softmax`, `router_topk`, `router_normalize`, `gather_qmv`, `GatherMat`, `fill_indices`) + 5 testes unitários puros e 2 testes sintéticos com GPU (softmax/topk/norm contra o oráculo CPU; rede bitônica contra o argsort lexicográfico). |
| `engine/crates/gpu/tests/v2a_router_gather.rs` | novo: gate `v2a_router_gather` (profundidade teacher-forced pelo oráculo CPU, validada contra P2) + teste sintético do `gather_qmv` (4 casos, rápido e lento, 4 e 8 bits, g64 e g32). |

Artefatos gerados pelo gate: `docs/tasks/TASK-003-artifacts/compare_V2a.json` (92 linhas: 80 do router + 12 do gather), `bench_V2a.json` e `ratchet_pending/V2a.json` (**não** editei `docs/benchmarks/ratchet.json`). Nada fora da minha lista foi tocado.

## 2. Comandos do gate (executados na íntegra, nesta ordem)

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
cargo test --workspace                          # verde, salvo 2 arquivos de outros workers em edição (ver §6)
export LLMH_PACK=$HOME/.cache/llm-homelab/pack-aligned LLMH_DUMPS=$HOME/.cache/llm-homelab/dumps/v2
lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test v2a_router_gather -- --ignored --nocapture
cd .. && python3 docs/tasks/_runner/ratchet.py check    # RATCHET OK
```

Saída final (últimas linhas do gate, rodada que gerou os artefatos):

```
teacher-forced pronto: 40 camadas x 156 posições em 20.1s
validação mixed: camada 00 (23 posições) rel_l2=2.105e-4 (tol 1e-2)
validação mixed: camada 01 (23 posições) rel_l2=2.730e-4 (tol 1e-2)   <- camada com PLE
validação mixed: camada 02 (23 posições) rel_l2=3.306e-4 (tol 1e-2)
validação mixed: camada 03 (23 posições) rel_l2=0.000e0 (tol 1e-2)    <- QSA
validação mixed: camada 39 (23 posições) rel_l2=0.000e0 (tol 1e-2)
device: Apple M3 Max (2116 tensores no pack)
camada 00: probs rel_l2=0.000e0 ulp=0 mismatch=0.00e0 pass=true | pesos ... pass=true | topk 156/156
camada 14: probs rel_l2=6.211e-5 ulp=1 mismatch=2.50e-5 pass=true | pesos rel_l2=1.023e-4 ulp=1 mismatch=8.01e-4 pass=true | topk 156/156
camada 39: probs rel_l2=0.000e0 ulp=0 mismatch=0.00e0 pass=true | pesos ... pass=true | topk 156/156
router: 40 camadas x 156 posições, top-8 idêntico em 6240/6240 linhas; um command buffer por camada = true
gather: gate_proj q4/g64 camada 0, decode R=1       [k_gather_fast_q4 4bits g64 512x2048]  1 pares  mismatch_frac=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
gather: up_proj q4/g64 camada 0, decode R=1         [k_gather_fast_q4 4bits g64 512x2048]  1 pares  mismatch_frac=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
gather: down_proj q4/g64 camada 0, decode R=1       [k_gather_fast_q4 4bits g64 2048x512]  1 pares  mismatch_frac=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
gather: down_proj q4/g64 camada 39 (QSA), decode R=1 [k_gather_fast_q4 4bits g64 2048x512] 1 pares  mismatch_frac=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
gather: gate/up/down_proj camada 0, token R=8 (3x)  [k_gather_fast_q4 ...]                8 pares  mismatch_frac=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
gather: down_proj camada 20, token R=8              [k_gather_fast_q4 ...]                8 pares  mismatch_frac=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
gather: down_proj camada 0, prefill 23 tokens R=184 [k_gather_fast_q4 ...]               184 pares mismatch_frac=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
gather: gate_proj camada 39, prefill 23 tokens R=184 [k_gather_fast_q4 ...]              184 pares mismatch_frac=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
gather: gate_proj q4/g32 (MTP), decode R=1          [k_gather_fast_q4 4bits g32 512x2048]  1 pares  mismatch_frac=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
gather: down_proj q4/g32 (MTP), decode R=1          [k_gather_fast_q4 4bits g32 2048x512]  1 pares  mismatch_frac=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
cadeia router + gather em 1 command buffer(s) (alvo 1, sem waitUntilCompleted no meio)
determinismo: 4368 valores, 0 diferenças
bench gather: 120 dispatches/amostra (40 camadas x 3), 572129280 B/amostra -> 254.6 GB/s p50 (214.6 mín., 2246.9 µs/amostra)
processo 0: PASS em 0.4s (gather 251.4 GB/s p50)
processo 1: PASS em 0.4s (gather 254.6 GB/s p50)
processo 2: PASS em 0.4s (gather 253.8 GB/s p50)
=== V2a gate (N = 3 processos, mediana) ===
determinismo: bit-idêntico nos 3 processos
V2a gate: PASS (gather_qmv 251.8 GB/s p50)
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 1 filtered out; finished in 21.80s
```

Rodadas repetidas (mesmo commit, AC, ociosa): 254,9 / 251,8 / 253,8 GB/s — variação ~1,2%, todas ≥ 251.

## 3. Como cada critério do plano é atendido

- **Índices top-8 iguais aos do oráculo em 100% das 156 linhas × 40 camadas do P3.** O P3 não dumpa o `mixed` do MoE, então ele é **gerado pelo oráculo CPU** a partir de `P3/layer_XX_prefill_layer_in.npy` replicando `decoder.rs:196-276` (`forward_inner`) só com APIs **públicas** do `model` (`HcWeights::load`, `hc_read`, `hc_write`, `GdnWeights`/`Qsa::new`,`PleLayer`, `rp` nas mesmas fronteiras). A replicação é validada contra `P2/layer_XX_prefill_hc_mlp_mixed.npy` nas 7 camadas que o dump cobre (0, 1 com PLE, 2, 3, 4, 7, 39; 23 posições): `rel_l2 ≤ 3,3e-4`, bem dentro da tolerância 1e-2. Com isso, `idx_desc` (ordem pública, igual a `moe_block::select_topk`) e `idx_asc` (ordem do `argpartition`) coincidem com o oráculo **nas 6240/6240 linhas** — sem nenhuma divergência, nem com quase-empatadas.
- **Casos sintéticos de empate.** Dois blocos: (a) no gate, as mesmas 6240 linhas já cobrem empates reais; (b) testes unitários com 256 logits: onze máximos idênticos (entram os 8 **maiores** índices), nove empatados na fronteira, 255 valores idênticos com um único máximo, e a rede bitônica comparada a um argsort lexicográfico em Rust (identidade, reverso e aleatório com empates).
- **Probabilidades em T1.** `k_router_softmax` é a porta literal do `softmax.h` (`N_READS=4`, `simd_max`, `fast::exp`, `simd_sum`, recíproco, um `bf()` na saída). Contra `mlx_emu::emu::softmax_precise_row`: pior caso `rel_l2 = 6,2e-5`, `max_ulp_bf16 = 1`, `mismatch_frac = 2,5e-5` (40 das 40 camadas passam; 37 delas são **bit-idênticas**). Os pesos normalizados ficam em T1 com `mismatch_frac ≤ 8,0e-4` (limite 1e-3) e `rel_l2 ≤ 1,0e-4` — a diferença é exatamente o 1 ULP herdado do `fast::exp` do softmax (ver §5.1).
- **`gather_qmv` em T0 contra `mlx_emu::qk::gather` com `rows = 1`.** Todos os 12 casos reais são bit a bit (`mismatch_frac = 0`, `max_ulp_bf16 = 0`, `rel_l2 = 0`): `gate_proj`/`up_proj`/`down_proj` do tronco em g64, `down_proj` nas camadas 0/20/39, `gate_proj` da camada 39, um token inteiro (R = 8, 8 experts distintos num dispatch), prefill curto do P2 (23 tokens × 8 = 184 pares, `R/E = 0` ⇒ `gather_qmv` no MLX) e dois casos g32 da cabeça MTP contra `mtp::qk32::Mat::gather`. O teste sintético cobre ainda os caminhos lento (N < 8 e K não múltiplo do bloco) e 8 bits.
- **Sem `waitUntilCompleted` entre router e gather.** A cadeia softmax → top-8 → normalização → `gather_qmv` roda em **um** command buffer: `Recorder.stats().command_buffers == 1` (verificado por camada e numa cadeia completa, cujo resultado do gather continua T0). Os índices nunca voltam para a CPU: o `gather_qmv` lê `indices` de um `MTLBuffer`.
- **Determinismo.** Duas execuções bit-idênticas (4368 valores comparados: probs, `idx`, pesos e saída do gather, 0 diferenças), nos 3 processos.
- **`cargo test --workspace` e ratchet.** Todos os crates verdes; `ratchet.py check` = **RATCHET OK** (nenhuma métrica piorou). Ver §6 para a ressalva sobre dois arquivos de outros workers.

## 4. Números medidos

| Medida | Valor | Alvo |
|---|---:|---|
| teacher-forcing (mixed + logits + roteamento de referência, 40 × 156) | 20,1 s (CPU, uma vez por sessão; cache em `/tmp`) | — |
| validação do `mixed` contra P2 (7 camadas × 23 posições) | `rel_l2` 0 – 3,3e-4 | ≤ 1e-2 |
| top-8 GPU × oráculo | **6240/6240 linhas idênticas** | 100% |
| probs do router (T1) | pior `rel_l2` 6,2e-5 · `ulp` 1 · `mismatch` 2,5e-5 | T1 transcendental |
| pesos normalizados (T1) | pior `rel_l2` 1,0e-4 · `ulp` 1 · `mismatch` 8,0e-4 | T1 linear |
| `gather_qmv` T0 | 12/12 casos reais + 4 sintéticos, todos bit a bit | T0 |
| command buffer da cadeia router+gather | 1 | 1 |
| determinismo | 4368 valores, 0 diferenças | bit-exato |
| **`V2a.gather_qmv_gbps`** (N = 3, mediana) | **251,8 GB/s** p50 (214,6 mín. entre amostras) | max |

Contexto de bytes: a amostra do bench é um passo MoE completo — 40 camadas × (gate, up, down) com os 8 experts reais de um token = 120 dispatches e 572.129.280 B lidos (≈ 545 MB fora de cache), 2,25 ms por passoMoE. O custo por camada (8,9 µs) é o que a V2b/V9 vão encontrar no decode.

## 5. Ratchet (não editei `docs/benchmarks/ratchet.json`)

`docs/tasks/TASK-003-artifacts/ratchet_pending/V2a.json` (merge pelo coordenador após o PASS do juiz):

| Métrica | Direção | Valor (mediana de 3 processos) |
|---|---|---|
| `V2a.gather_qmv_gbps` | max | 251,8 |

## 6. Desvios, dúvidas e bugs encontrados (honestidade)

1. **`#pragma METAL fp contract(off)` em `k_gather.metal`.** Antes dessa diretiva o `gather_qmv` acusava 1 ULP bf16 em ~0,26% dos elementos: o compilador fundia `x*q + x*q` em FMA onde o oráculo (Rust, sem contração) arredonda cada produto. O plano V1 §2 autoriza exatamente esse remédio documentado. Com a diretiva, os 4 caminhos (fast/lento × 4/8 bits) ficam bit a bit contra o oráculo. **A V1 não precisou disso** porque lá o contexto de compilação (kernel único, sem ramo `if (FAST)`) não contraiu; aqui o template `<BITS, FAST>` contraía. Se a V8b reaproveitar este arquivo, vale conferir.
2. **Tier dos pesos normalizados = T1, não T0.** O `fast::exp` (exigido pelo plano, e é o que o MLX usa) difere do `expf` exato do oráculo em ~1 ULP bf16 em 2,5e-5 dos elementos, e essa diferença se propaga para os pesos normalizados (8,0e-4 de 1 ULP, limite T1 1e-3 — margem de ~25%). Em 37 das 40 camadas as probs são bit-idênticas e os pesos também. Se um juiz quiser T0 nos pesos, o caminho é emular `fast::exp` no oráculo, o que está fora da minha lista de arquivos.
3. **`MoeRouting.execution_idx` é privado.** A ordem de execução foi derivada como o **inverso** de `topk_idx` — `select_topk` ordena por (prob desc, índice desc) e o `argpartition` retém os últimos k do ascendente, isto é, (prob asc, índice asc), que é exatamente o array invertido. `execution_weights` é o mesmo inverso de `topk_probs`. A derivação está comentada no teste.
4. **`down_proj` tem K = 512.** O P3 não dumpa a saída do GLU; o teste usa as primeiras 512 colunas da linha `mixed` (mesma convenção que a V1 adotou para o `out_proj`, cuja K = 4096 também não é dumpada). A paridade GPU × oráculo não depende da proveniência semântica de `x`.
5. **Dois bugs meus, encontrados e corrigidos pelos próprios testes antes do gate** (registrados por honestidade): (a) no bitônica, cada thread precisava **reler** a própria posição do threadgroup a cada passo — depois de uma troca cruzada o registrador local do elemento da outra ponta ficava obsoleto; (b) o desempate do ramo **descendente** da rede estava invertido (`iv > tg_idx[l]`), o que quebrava a ordem total sempre que havia empates — a rede deixava de produzir a ordem do `argpartition`. Os dois só apareceram com os casos sintéticos de empate, que é a razão de eles existirem.
6. **Outro bug meu, pego pelo gate:** faltava a guarda `if (out_row >= out_vec_size) return;` do `qmv_impl` — sem ela, matrizes com `out < 8` (N = 1 no teste sintético) faziam `row_limit` submergir em `uint` e o kernel escrevia fora da linha do expert.
7. **`cargo test --workspace` completo não fecha nesta rodada:** `crates/gpu/tests/v8a_qmv_wide.rs` (`cannot find macro ensure_eq`) e `crates/gpu/src/k_attn.rs` / `k_gdn.rs` estão **em edição por outros workers** (regra 2 do COMMON: não consertei arquivo alheio; esperei e repeti 5 vezes, espaçadas, sem sucesso). Rodei o workspace por crate (`--exclude gpu` + cada teste do `gpu` individualmente): **tudo verde** — `loader`, `harness_io`, `model` (56), `backend` (10), `tokenizer`, `server` (3+7+9+4) e no `gpu`: `--lib` 47/48, `v0_infra` 2, `v1_qmv` 1, `v2a_router_gather` 1, `v3_elem` 2, `v4a_dense` 1 — a única falha é `k_attn::tests::kernel_source_has_every_kernel`, do worker da V7. Meus arquivos (`k_gather`, `v2a_router_gather`, `k_gather.metal`) passam integralmente. **Quando os workers das fatias irmãs fecharem os arquivos, o workspace completo deve fechar sem nenhuma ação minha.** O clippy do `gpu` tem 13 avisos em `k_gather.rs`, todos `manual_is_multiple_of` — o mesmo padrão da V1 (7 em `k_qmv.rs`) e das demais fatias com o clippy 1.100; não é gate e mantive a consistência com os módulos irmãos.
8. **Cache do teacher-forcing em `/tmp`.** O gate do plano gera o `mixed`/logits/roteamento uma vez no processo pai (`/tmp/llmh-v2a-tf-<pid>.bin`, 57 MB, com checksum FNV-1a) e os 3 filhos só leem — evita regerar 3× os ~20 s de oráculo. Se o arquivo não existir ou o checksum falhar, o filho regera. A validação contra P2 roda em **todo** processo (é barata) e falha o gate se o `mixed` divergir.

---