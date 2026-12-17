# Relatório do juiz — fatia IDXn

- Julgante: MiniMax (outra família)
- Cópia NOVO: `/tmp/tidx-judge-n` (tag `judge-IDXn`)
- Cópia BASE: `/tmp/tidx-judge-nbase` (tag `judge-IDXm2`)
- Dados brutos do worker: `/tmp/idxn` (somente leitura)

## Plano de verificação

1. Identidade bit a bit do prefill (`none` versus `all`), com reason por prompt.
2. Hashes de identidade e paridade `idxm_prefill`/`v12_prefill`.
3. Timing controlado `v14_verify`/`v15_spec`, alternando BASE/NOVO/NOVO/BASE.
4. Ratchet, separando pendências preexistentes do owner.
5. Leitura do kernel Metal e do diff entre as tags, sem GPU.
6. Conferência dos três motivos do A/B pareado contra `/tmp/idxn/ab_paired`.

## Registro

- Relatório inicial criado antes das verificações.

### Etapa 1 — identidade bit a bit (`idxn_prefill_ab`)

- Comando: `LLMH_IDXN_PROMPTS=decode_1k,prefill_8k,prefill_32k LLMH_IDXN_ROUNDS=1`, release, ignorado, `--test-threads=1`, sob `lockf`; AC confirmado; relógio coletado durante o teste.
- Resultado do teste: **PASS** (`1 passed; 0 failed`).
- `none` e `all` produziram os mesmos dois componentes de impressão digital em todos os prompts (`bit_identical:true`):
  - `decode_1k`: `0145d8699b265e07/008944dffec936d1`.
  - `prefill_8k`: `a221e34db3cfaae9/e57ba0f9ecf670d9`.
  - `prefill_32k`: `f820802bc99b693f/6f2a34d1b717a0d6`.
- Razão de GPU (`all/none`): **0,743326** (1K), **0,755736** (8K), **0,737011** (32K).
- Log: `/tmp/tidx-judge-n-logs/step1_idxn_prefill_ab.log`; relógio: `/tmp/tidx-judge-n-logs/step1_idxn_prefill_ab.gf.csv`.

### Etapa 2 — hashes e paridade

- `idxk_spec_identity` padrão: **PASS**, `total=f3fdf74321a79fb7` (esperado confirmado).
- `idxk_spec_identity` com `LLMH_IDXM_LEGACY_QSA=1`: **PASS**, `total=56e71f8c2d52a7a1` (esperado confirmado).
- `idxj_verify_identity` padrão: **PASS**, `total=f33bb1fa13d4e76b` (esperado confirmado).
- `idxm_prefill`: **PASS**, 4/4 testes ignorados aprovados.
- `v12_prefill`: **PASS**, 5/5 testes ignorados aprovados.
- A máquina perdeu AC temporariamente entre `idxk` e `idxj`; a checagem bloqueou os comandos GPU até a voltagem CA retornar. Nenhum comando GPU foi iniciado sobre bateria.
- Logs: `/tmp/tidx-judge-n-logs/step2_*.log`; relógios: `/tmp/tidx-judge-n-logs/step2_*.gf.csv`.

### Etapa 3 — timing com controle

Ordem válida e cópias: **BASE → NOVO → NOVO → BASE**. Em cada rodada, `v14_verify` e `v15_spec` foram executados sequencialmente com o mesmo comando release/ignored/`--test-threads=1`, sob `lockf`, com AC e relógio verificados.

| Rodada | Cópia | V14 | Critério (d): verify(3)/decode(1) | Clock médio ativo | V15 | Critério (e): decode off |
|---:|---|---|---:|---:|---|---:|
| 1 | BASE | PASS | 1,3023x (≤ 1,35) | 1363,5 MHz | **FAIL** | 95,41 tok/s (< 96) |
| 2 | NOVO | PASS | 1,2648x (≤ 1,35) | 1377,5 MHz | PASS | 96,28 tok/s (≥ 96) |
| 3 | NOVO | PASS | 1,2852x (≤ 1,35) | 1379,5 MHz | PASS | 101,33 tok/s (≥ 96) |
| 4 | BASE | PASS | 1,2968x (≤ 1,35) | 1378,9 MHz | PASS | 102,99 tok/s (≥ 96) |

- V14 aprobou nas quatro rodadas; não houve reprovação do NOVO nem regressão de V14.
- V15 reprovou somente no BASE da rodada 1 e aprovou nas outras três. Portanto, **não há regressão NOVO atribuível à IDXn**; o V15 do BASE Approved na mesma sequência e janela posterior.
- Clock: média ponderada pela fração ativa da GPU; média geral ponderada pelo tempo, respectivamente: V14 1350,2/1337,4/1368,9/1358,6 MHz; V15 799,5/795,8/938,5/932,5 MHz.
- A primeira tentativa BASE foi descartada como preparação de fixture: a cópia BASE não tinha o symlink `bench` presente no NOVO, e os testes abortaram por `decode_1k.txt` ausente (não por desempenho). O symlink foi restaurado ao mesmo alvo/digest (`7b0b48b7…`) antes da rodada válida 1; nenhum código foi alterado.
- Logs: `/tmp/tidx-judge-n-logs/step3_r{1..4}_*.log`; relógios: arquivos `.gf.csv` correspondentes.

### Etapa 4 — ratchet

- Comando no NOVO: `python3 docs/tasks/_runner/ratchet.py check 2>&1 | tail -30`.
- Resultado global: **FAIL**, com `V9.metal.peak_rss_gb`, `V9.metal.startup_s`, `V13b.mtp_draft_ms`, `V14.rollback_ms` e `V15.spec.tokens_per_step_thinking` marcados `REGRESSION`.
- Controle no BASE com o mesmo script: **o mesmo conjunto exato** de regressões foi observado; não há regressão exclusiva do NOVO.
- Classificação:
  - `V9.metal.peak_rss_gb`, `V9.metal.startup_s`: pré-existentes explicitamente aguardando o owner; também iguais no BASE.
  - `V14.rollback_ms`: pré-existente explicitamente aguardando o owner; também presente no BASE.
  - `V12.batch_vs_decode_logits_over_mlx_floor`: `ok`; `V12.batch_vs_decode_state_over_mlx_floor`: regressão pré-existente da família `V12.batch_vs_decode_*` explicitamente aguardando o owner, e igual no BASE.
  - `V15.spec.tokens_per_step_thinking`: pré-existente explicitamente aguardando o owner; igual no BASE. `V15.spec.decode_tok_s_off` está `improved` no NOVO.
  - `V13b.mtp_draft_ms` (`now=2.3004` versus best `2.23521`): **não** está na lista de pendências do owner, mas é idêntico no BASE (`2.3004`), logo é pré-existente à IDXn e não uma regressão nova atribuível à fatia.
- Conclusão da etapa: **não há regressão NOVA atribuível à IDXn**.

### Etapa 5 — leitura do kernel Metal e do diff (sem GPU)

- Lista de tiles MoE (`engine/crates/gpu/kernels/k_prefill_idxn.metal:18-42`): cada expert produz `ceil(count/BM)` tiles; expert com `count == 0` produz `mine == 0` e nenhum tile. `tile_total[0]` recebe a soma final da varredura. O limite `sum(ceil(c_e/BM)) <= pairs/BM + experts` é refletido na alocação em `engine/crates/gpu/src/prefill.rs:400-403`.
- Tiles MoE parciais: em `k_prefill_idxn.metal:140-146` e `:311-317`, `valid = min(64, count-m0)`; a leitura de token é protegida por `x_ok` (`:161-165`, `:332-336`) e a escrita final por `out_row < valid` (`:245-254`, `:394-403`). Expert vazio não entra na lista; tile final não múltiplo de 64 não lê nem grava linhas de `x`/saída além do expert.
- QMM denso de 128 linhas (`k_prefill_idxn.metal:466-530`): `active`, `x0_ok` e `x1_ok` protegem respectively linhas/partes do tile; a escrita final tem `m < M`. Split-k denso (`:590-637`) também protege carga de `x`, MMA e escrita por `M`.
- Scratch do split-k de `hc.down`: a chamada usa `gates` com `rows*flat = rows*8192` floats (`engine/crates/gpu/src/prefill.rs:842-849`); `hc.down` tem `out=256`. O kernel de matriz densa limita `partitions` a 32 (`engine/crates/gpu/src/k_dense.rs:94`), logo o pior caso é `32*rows*256 = rows*8192`, exatamente o tamanho disponível. Há também guarda explícita `scratch.elements() >= partitions*rows*out` antes do despacho (`engine/crates/gpu/src/prefill.rs:780-787`).
- Fallback: `LLMH_IDXN_KERNELS=none` é convertido em bits zero (`engine/crates/gpu/src/prefill.rs:127-135`) e as flags são relidas por chunk (`engine/crates/gpu/src/metal_engine.rs:1040`). Todos os caminhos IDXn de MoE, QMM, HC, atenção e scan estão condicionados a `idxn::on(...)` (`engine/crates/gpu/src/prefill.rs:783,852,1089,1231,1345,1800-1801,1939,1961`); com `none`, retorna aos ramos V12/IDXm anteriores.
- Escopo: o diff fornecido (`/tmp/tidx-judge-n-logs/step5_gpu_src.diff`) toca somente `engine/crates/gpu/src/prefill.rs` e `engine/crates/gpu/src/metal_engine.rs`. As duas alterações em `metal_engine.rs` são `refresh_flags()` e `record_chunk_gpu(...)`, nas linhas 1040 e 1252 de `prefill_batched_chunk`; o grep do diff não encontrou `decode`, `verify` ou `spec`.

### Etapa 6 — reasons de TTFT do servidor

- Execução de `python3 /tmp/idxn/pairagg.py`; resultado persistido em `/tmp/idxn/ab_paired/agg.json`.
- 1K: mediana BASE `1,904257521 s`, NOVO `1,648065375 s`; mediana das razões pareadas `0,882095843` (`agg.json:45-47`).
- 8K: mediana BASE `12,371427771 s`, NOVO `9,819566396 s`; mediana das razões pareadas `0,795721383` (`agg.json:94-96`).
- 32K: mediana BASE `53,900885334 s`, NOVO `40,920521854 s`; mediana das razões pareadas `0,799780142` (`agg.json:143-145`).
- Portanto, os valores citados `0,882/0,796/0,800` do servidor conferem com os pares brutos, arredondados a três casas.

## Achados por severidade

- **Crítico:** nenhum.
- **Alto:** nenhum.
- **Médio:** nenhum.
- **Baixo:** nenhum.
- **Informativo:** robustez de cauda dos tiles confirmada por inspeção; não há defeito concreto atribuível à IDXn.

VERDICT: PASS
