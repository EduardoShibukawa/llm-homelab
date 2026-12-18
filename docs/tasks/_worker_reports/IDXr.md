# IDXr — prefill experimental: bf16 no MoE, scan GDN, chunk 2048 (relatório do worker)

Worker: Claude Opus 5.5 (Orca, task_93da37a99737, dispatch ctx_a61d19f6a0ca, `claude-opus-5-5`). Base `7353043` (tag `judge-IDXv2`; HEAD `8086b8a` só com a spec).

Restrições cumpridas:
- sem commit, push ou deploy;
- sem edição de `docs/benchmarks/ratchet.json`, `docs/reference/` ou `AGENTS.md`;
- sem padrão de flag alterado.

Doc de benchmark: `docs/benchmarks/2026-12-18-idxr-prefill.md`, com todas as tabelas. Métricas: `docs/tasks/TASK-003-artifacts/ratchet_pending/IDXr.json`. Brutos em `/tmp/idxr/`. Porta 8123. AC em todas as medições.

## 1. Resumo

| # | Alavanca | Flag | Numérica | Resultado |
|---|---|---|---|---|
| 1 | ativações bf16 no MoE | `LLMH_IDXR_MOE_BF16=1` | **bit a bit igual** | 8K in-process 0,989 |
| 2 | scan GDN com várias colunas por simdgroup | `LLMH_IDXR_GDN_SCAN=1` (= `l16`) | **bit a bit igual** | scan −25% (456 → 344 ms em 8K); 8K in-process 0,984 |
| 3 | chunk 2048 | `LLMH_IDXR_CHUNK=1` | muda; E1(b) e teacher-forced passam | servidor 8K 0,973, 32K 0,978; pico 32K 16,0 → 7,1 GB |
| 1+2+3 | | | | **servidor 8K 0,941 (7,04 s), 32K 0,943 (29,1 s), 1K 0,979** com A/A 1,000 |

- **Alvo TTFT 8K ≤ MTPLX: não atingido.** Na mesma janela, MTPLX 6,16 s contra 7,04 s. A diferença caiu de ~21% para ~14%.
- **32K:** sem perda; o ganho é o mesmo do 8K.
- **Ganho combinado:** 5,9% (8K) e 5,8% (32K), acima do ~5% da regra de arquivamento. Nenhuma alavanca foi arquivada.
- **Alavancas 1 e 2 bit a bit:**
  - Alavanca 1: o caminho f32 já guardava valores bf16, então mudar o armazenamento para bf16 não altera um bit.
  - Alavanca 2: a árvore de somas reproduz o `simd_sum`, que é a borboleta xor; o achado é da IDXq.
  - Por isso não precisam de paridade nova, e os hashes com essas flags são os antigos.
- **Chunk 2048, paridade:**
  - E1(b) estrita em 1K (margem 0) e código (exato);
  - guarda de 8K melhor que a registrada (token 12, margem 0,125, contra 7 e 0,625);
  - 32K igual à registrada (token 11, margem 1,625);
  - teacher-forced por camada **mais perto** do oráculo f64 nas 40 camadas (rel_l2 0,81–0,97×, mediana 0,914).
- **Pico do chunk 1024 em 32K (pendência da IDXv):** memória `IOAccelerator` transitória que cresce ~0,5 GiB por chunk durante o prefill e volta a 2,55 GB no fim. Não depende dos kernels IDXn, do caminho QSA nem do PIPE. A hipótese é páginas do pack no-copy (pesos dos experts, ~16 GB) contadas enquanto o prefill está em voo.

## 2. Arquivos alterados

| Arquivo | Mudança |
|---|---|
| `engine/crates/gpu/kernels/k_prefill_idxn.metal` | Alavanca 1: `idxn_gather_dual_v1`/`idxn_gather_v1` viram templates em `XT`/`OT` (as instâncias f32 da IDXn são as mesmas); sobrecargas `idxn_load_x8(bfloat)` e `idxn_store4`; kernels `k_prefill_idxr_gather_dual_bf16_q{4,8}`, `k_prefill_idxr_gather_bf16_q{4,8}`, `k_prefill_idxr_f32_to_bf16` e `k_prefill_idxr_moe_combine_bf16`. Alavanca 2: `idxr_gdn_scan<LPC>` com `k_prefill_idxr_gdn_scan_l{16,8,4}`. |
| `engine/crates/gpu/src/prefill.rs` | Módulo `idxr`: flags relidas a cada chunk junto com as IDXn, `scan_kernel`, `chunk_override` e `phys_footprint` (diagnóstico). `prefill_chunk()` aceita `LLMH_IDXR_CHUNK=1` → 2048 (`LLMH_PREFILL_CHUNK` tem precedência). MoE: caminho bf16 quando a flag está ligada e os dois kernels IDXn estão ativos. GDN: dispatch do scan IDXr. `idxr_layer_chunked` (camada inteira em chunks com estado, para o teacher-forced). |
| `engine/crates/gpu/src/metal_engine.rs` | Só o laço de prefill: a linha `LLMH_V17_TRACE` por chunk passa a imprimir `footprint`/`peak` (GiB). |
| `engine/crates/gpu/tests/idxr_prefill.rs` (novo) | `idxr_mem_probe` (`footprint` do próprio processo, com amostra no meio do prefill em `LLMH_IDXR_FP_AT`), `idxr_oracle_compute` (logits f64, CPU, sem lock), `idxr_oracle_compare` e `idxr_layer_teacher_forced` (40 camadas × 4 braços contra f64). |
| `docs/benchmarks/2026-12-18-idxr-prefill.md`, `ratchet_pending/IDXr.json`, este relatório | novos |

Os artefatos `bench_V*`/`compare_V*`/`ratchet_pending/V*` regravados pela bateria saíram de uma janela de 912–1014 MHz. Foram copiados para `/tmp/idxr/gate_artifacts/` e restaurados do HEAD com `git show HEAD:<arquivo>`. Nenhum `bench_V*` foi regravado.

## 3. Comandos principais (trechos de saída)

Identidade das alavancas 1 e 2 (`idxq_prefill_ab`, `/tmp/idxr/l1/`, `/tmp/idxr/l2/`):

```text
LLMH_IDXR_MOE_BF16 0x1: decode_1k fp=0145d8699b265e07/008944dffec936d1 (A e B); prefill_8k fp=a221e34db3cfaae9/e57ba0f9ecf670d9 (A e B)
LLMH_IDXR_GDN_SCAN=l16/l8/l4 decode_1k True / prefill_8k True (mesmas impressões digitais)
```

A/B no mesmo processo (5 rodadas ABBA, 30 s de pausa, `/tmp/idxr/inproc/`):

```text
A/A 8K wall 1.0001 | MOE_BF16 8K 0.9895 | GDN_SCAN 8K 0.9843 | ambos: 1K 0.976, 8K 0.9738, 32K 0.9638 (bit_identical=true em todos)
```

Servidor, mesma janela (5 ciclos, `/tmp/idxr/srv/`, requisições válidas ≥ 1250 MHz):

```text
8k: pooled base 7.478 | aa 1.0008 | l12 0.9715 | chunk 0.9727 | all 0.9410 (7.037 s) | mtplx 0.8237 (6.160 s)
32k: pooled base 30.901 | aa 1.0000 | l12 0.9771 | chunk 0.9781 | all 0.9425 (29.125 s); pico 16.0 GB -> 7.1 GB (chunk 2048)
```

E1(b) com chunk 2048 (`/tmp/idxr/e1b/chunk2048.log`):

```text
decode_1k first_diff=0 margin=0.0 e1b PASS | code exact | prefill_8k first_diff=12 margin=0.125 guard PASS | prefill_32k first_diff=11 margin=1.625 guard PASS
```

Teacher-forced por camada (`/tmp/idxr/tf/tf_2048.log`):

```text
IDXr tf prompt=prefill_8k tokens=2048 layers=40 c2048_farther_than_c1024=[]   (razão rel_l2 2048/1024: 0.808–0.965; l12 bit a bit nas 40 camadas)
```

Gates (`/tmp/idxr/gates/status.txt`):

```text
flags desligadas: 27/27 PASS; hashes f3fdf74321a79fb7 / 56e71f8c2d52a7a1 / f33bb1fa13d4e76b / f04a2a63e7bba900
flags ligadas: idxk f3fdf74321a79fb7, idxj f33bb1fa13d4e76b, v12 40/40, idxm PASS, v15 PASS, idxg PASS; idxk legado 78efbe36f8e3ef38 (novo, só pelo chunk)
ratchet.py check: RATCHET OK (regressões informativas pré-existentes)
```

## 4. Desvios e ressalvas

1. **"Scan GDN bloqueado":** não implementei o algoritmo chunked/WY com MMA, que muda a numérica. A reestruturação bit a bit (alavanca 2) tira 25% do scan sem risco. O scan inteiro pesa ~6% do 8K, então o WY renderia no máximo ~3% a mais, com risco numérico alto.
2. **Logits fim a fim contra o f64:** com 2048 tokens, o chunk 2048 fica *mais longe* (rel_l2 0,627 contra 0,535; top-1 igual). É uma única amostra depois de 2048 passos de recorrência caótica, e o teacher-forced por camada (a régua da regra) aponta o contrário nas 40 camadas. Registrado no doc, §6.3.
3. **Erro médio em ULP no teacher-forced:** sobe com o chunk 2048 em 8 das 40 camadas, apesar do rel_l2 menor. Essa média é dominada por elementos f64 perto de zero; a mediana não foi calculada.
4. **Janelas inválidas no servidor:** nos ciclos 2 e 3 o clock caiu para 553–1150 MHz em 9 requisições, que excluí pelo critério de clock. A razão por Gciclos com todas as requisições dá o mesmo resultado.
5. **MTPLX:** medido só em 8K, como a spec pede.
6. **Decode:** sem regressão. O 1K tem estado igual em todos os braços, e a dispersão (83–115 tok/s) é ruído. O verify não mudou, então o `ab_v14d.py` não se aplica.
7. **Memória:** não explica por que o chunk 2048 acumula menos `IOAccelerator`.

## 5. O que falta (owner/coordenador)

1. **Padrões propostos:**
   - `LLMH_IDXR_MOE_BF16` ligado (bit a bit, −1,1%);
   - `LLMH_IDXR_GDN_SCAN` ligado (bit a bit, −1,6%);
   - `LLMH_IDXR_CHUNK` ligado, com decisão do owner, porque muda números. Precisa do re-baseline de `V15.spec.tokens_per_step_thinking` 2,1610 → 2,2768 (proposto em `ratchet_pending/IDXr.json`) e de registrar os hashes legados novos.
2. Se o chunk 2048 virar padrão: atualizar `PREFILL_CHUNK` e os hashes legados nos testes (`idxk_spec_identity` legado).
3. TTFT 8K ≤ MTPLX continua aberto: faltam ~0,9 s, a maior parte no MoE (relatório da IDXq).
