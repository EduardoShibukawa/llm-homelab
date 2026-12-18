## 1. Flags desligadas por padrão e caminho da base — OK

- `engine/crates/gpu/src/prefill.rs:166-168` define `on_env`: só aceita `1`, `on` ou `true` após `trim()`. Assim, `LLMH_IDXR_MOE_BF16` (`prefill.rs:173-174`) e `LLMH_IDXR_CHUNK` (`prefill.rs:239-240`) não ativam por mera presença nem por `0`. `LLMH_IDXR_GDN_SCAN` (`prefill.rs:176-185`) só ativa com `1/on/true/l16/l8/l4`; qualquer outro valor, inclusive `0` e ausência, deixa o bit desligado.
- Com as flags desligadas, `prefill_chunk()` (`prefill.rs:120-131`) cai em `PREFILL_CHUNK = 1024` (`prefill.rs:112`), igual ao base `judge-IDXv2` (`prefill.rs:113-121` da tag base). No GDN, o ramo IDXr é falso e o `else if idxn::on(idxn::SCAN)` mantém `KERNEL_IDXN_GDN_SCAN` (`prefill.rs:1467-1505`). No MoE, `bf16` é falso e o código chama os mesmos `idxn_gather_qmm_rhs_dual_v1` / `idxn_gather_qmm_rhs_v1` e `moe_combine_key()` da base (`prefill.rs:2000-2067,2086-2090`).
- `git -C /Users/shibuka/Projetos/llm-homelab diff --stat judge-IDXv2 judge-IDXr -- engine/crates/gpu/src` retornou somente `metal_engine.rs` e `prefill.rs`. O diff de `metal_engine.rs` tem um único hunk em `1471-1481`: a linha de trace `V17 ...` ganhou `footprint`/`peak`; não há alteração de caminho computacional.
- Não reproduzi a bateria na GPU (restrição do juiz); a conclusão de off-path é por inspeção do diff e corroborada pelos hashes off medidos no item 6.

## 2. Paridade bit a bit das alavancas 1 e 2 — OK

### Alavanca 1 (`/tmp/idxr/l1/ident.json`)

| prompt | fingerprint A (`MOE_BF16=0`) | fingerprint B (`MOE_BF16=1`) | igual |
|---|---|---|---|
| `decode_1k` | `0145d8699b265e07/008944dffec936d1` | `0145d8699b265e07/008944dffec936d1` | sim |
| `prefill_8k` | `a221e34db3cfaae9/e57ba0f9ecf670d9` | `a221e34db3cfaae9/e57ba0f9ecf670d9` | sim |

O JSON marca `bit_identical: true` nas duas linhas.

### Alavanca 2 (`/tmp/idxr/l2/ident_l*.json`)

Para `l16` (variante proposta), `decode_1k` foi `0145d8699b265e07/008944dffec936d1` em A e B, e `prefill_8k` foi `a221e34db3cfaae9/e57ba0f9ecf670d9` em A e B; ambas com `bit_identical: true`. Os arquivos `ident_l8.json` e `ident_l4.json` também têm exatamente os mesmos fingerprints em A/B para os dois prompts.

### Plausibilidade da explicação do MoE bf16 — SIM

- No caminho f32 da base, `engine/crates/gpu/kernels/k_prefill_idxn.metal:101-109` carrega `x` como `float` e converte cada elemento a `bfloat` antes do MMA. No gate/up, `:235-237` arredonda acumuladores para `bfloat` e calcula `SiLU(gate)·up` com `prefill_round_bf16`; o estágio já é `bfloat`, embora a base o gravasse em buffer `float` (`:243-253`).
- Na versão IDXr, as sobrecargas `idxn_load_x8`/`idxn_store4` (`k_prefill_idxn.metal:101-135`) preservam exatamente essa carga/conversão e apenas trocam o tipo físico do buffer. `k_prefill_idxr_f32_to_bf16` (`:1353-1363`) usa `bfloat(float)` antes da carga bf16, e `k_prefill_idxr_moe_combine_bf16` (`:1365-1391`) lê o valor bf16 já materializado e mantém a mesma aritmética f32/rounding do combine.
- Portanto a hipótese “o caminho f32 já guardava valores bf16, apenas em armazenamento f32” é plausível diretamente pelo kernel, e não apenas inferida do benchmark.

## 3. Chunk 2048 e paridade — OK

Fonte primária: `/tmp/idxr/e1b/chunk2048.json` e `/tmp/idxr/e1b/chunk2048.log` (`IDXm e1b_post_prefill`, execução com `LLMH_PREFILL_CHUNK=2048`, exit 0).

- `decode_1k`, depths 0 e 2: `first_diff=0`, `ref_margin=0.0`, limite estrito `two_ulp_bf16=0.25`, `e1b_pass=true`, `pass=true`. É a E1(b) estrita com margem zero.
- `code` (5365 tokens), depths 0 e 2: `exact=true`, `first_diff=null`, `e1b_pass=true`; portanto código exato.
- `prefill_8k`, depths 0 e 2: `first_diff=12`, `ref_margin=0.125` (1 ULP), `e1b_pass=true`, `pass=true`; também passaria na E1(b) estrita.
- `prefill_32k`, depths 0 e 2: `first_diff=11`, `ref_margin=1.625`, `pass=true` na guarda registrada (`token>=11`, `margem<=1.625`). Aqui `e1b_pass=false`, isto é, não passa na estrita; isso é compatível com a guarda já registrada e não representa alteração de `E1B_ACCEPTED_DIVERGENCE`.

Teacher-forced: `/tmp/idxr/tf/tf_2048.json` tem 40 camadas. Recalculei `c2048_rel_l2 / c1024_rel_l2` em Python: mínimo **0,8082118926**, máximo **0,9653645545**, mediana **0,9119793737** (arredondado: 0,81–0,97, mediana 0,914 na precisão declarada no relatório). `c2048_farther_layers=[]`, e `l12_bit_identical_1024/2048=true` em todas as 40 camadas. Assim, o chunk 2048 está mais perto do oráculo f64 em todas as camadas; as alavancas 1+2 são bit a bit.

## 4. A/B do servidor combinado — números centrais conferem; ressalva de N válido

Refiz a agregação diretamente de `/tmp/idxr/srv/per_request.csv`, sem usar `summary.json` como fonte. Repliquei o filtro do protocolo: clock válido >=1250 MHz em 1K/8K e >=1200 MHz em 32K; denominador = mediana TTFT pooled de `base + aa`; numerador = mediana do braço.

| métrica | base+AA pooled | braço | razão recalculada | declarado |
|---|---:|---:|---:|---:|
| 1K TTFT | 1,179038 s (N=9 válidos) | all 1,154570 s (N=4 válidos) | **0,97924775** | 0,979 |
| 8K TTFT | 7,478173 s (N=8 válidos) | all 7,036968 s (N=4 válidos) | **0,94100098** | 0,941 |
| 32K TTFT | 30,901310 s (N=8 válidos) | all 29,125491 s (N=4 válidos) | **0,94253256** | 0,943 |
| 8K A/A | 7,478173 s | aa 7,483791 s | **1,00075122** | 1,000 |

O MTPLX 8K recalculado foi **6,159743 s**, N=5 válido (`/tmp/idxr/srv/mtplx_*.jsonl`/`per_request.csv`), isto é, 6,16 s. A campanha é a mesma sessão/server alternado (`/tmp/idxr/srv/times.txt`, 01:41–02:45) e os clocks medianos foram ~1370 MHz para o nosso e 1365,94 MHz para o MTPLX; portanto “mesma janela” é sustentado pelos brutos. O alvo TTFT <= MTPLX continua **não atingido**: 7,037 s contra 6,160 s.

Decode, usando as mesmas janelas válidas e o mesmo pooled base+AA: all/base = **0,97165** em 1K, **1,11679** em 8K e **0,99572** em 32K. Não há regressão material (a menor razão, 1K, é -2,84%, dentro da dispersão bruta; 8K e 32K não regridem).

**Ressalva de N:** no arquivo bruto há N=5 requisições por braço e por contexto (`all` tem ciclos 1..5; idem base/aa/chunk/mtplx). Porém, após o filtro de clock, o braço `all` fica com **N=4** em 1K, 8K e 32K (o ciclo 3 caiu abaixo do clock mínimo); o pooled base+AA fica N=9/8/8. Portanto o requisito bruto de N>=5 por braço é atendido, mas o N do braço principal entre janelas válidas é 4. Esta ressalva também está explícita na tabela do doc (`all (N=4)`), que usa a razão por mediana de TTFT válida.

## 5. Memória 32K — OK

- Método comum: `/tmp/idxr/client.py` chama `/usr/bin/footprint -p <pid>` **depois de cada requisição** e extrai `phys_footprint_peak`; `/tmp/idxr/srv1.sh` sobe um servidor novo por braço/ciclo. Em todos os braços a fase é a mesma: warmup 1K e, depois, requisições medidas 1K -> 8K -> 32K (`client.py`, laço `for c in ctxs`).
- Brutos em `/tmp/idxr/srv/{base,aa,chunk,all}_*.jsonl` e consolidados em `per_request.csv`: no braço base/1024, `phys_footprint_peak_mb=16384` após 32K, equivalente a **16,0 GiB**; no braço all/chunk-2048, mediana de pico após 32K **7250 MB = 7,08 GiB**, reportada como **7,1 GB**.
- Recalculei as medianas do pico por braço/contexto diretamente do CSV: base e aa em 32K têm pico mediano 16,0 GiB; chunk e all em 32K têm 7,08 GiB. A queda **16,0 -> 7,1 GB** confere, com o mesmo método `footprint` e a mesma fase acumulada nos dois braços.

## 6. Gates, hashes e proposta de ratchet — OK, com uma ressalva de redação

- Contei diretamente `/tmp/idxr/gates/status.txt`: antes do bloco `idxr_on_*` há **27 execuções, 27 PASS e 0 FAIL**. Os logs confirmam os hashes off pedidos: `idxk_identity.log:57` = `f3fdf74321a79fb7`; `idxk_legacy.log:57` = `56e71f8c2d52a7a1`; `idxj_identity.log:62` = `f33bb1fa13d4e76b`.
- Com as três flags ligadas, os logs mostram `idxk_spec_identity=f3fdf74321a79fb7` e `idxj_verify_identity=f33bb1fa13d4e76b`; o legado `idxk_spec_identity` muda de `56e71f8c2d52a7a1` para **78efbe36f8e3ef38**. O FAIL desse gate é exatamente a asserção de hash legado (`idxr_on_idxk_legacy.log:57-66`), portanto é o FAIL esperado por mudança do chunk, não uma regresso oculta.
- **Ressalva:** se “único hash novo” significar todos os hashes de todos os gates, a afirmação é literalmente incompleta: o legado `idxj_verify_identity` também muda para **b95de5c0ea1713b7** (base `f04a2a63e7bba900`), em `idxr_on_idxj_legacy.log:62`. Entre os três hashes explicitamente nomeados no pedido, sim: o único novo é `78efbe36f8e3ef38`. O próprio relatório/doc registra `b95de5c0ea1713b7`, portanto não há omissão no artefato principal.
- A proposta em `docs/tasks/TASK-003-artifacts/ratchet_pending/IDXr.json` confere com os brutos: `current_best=2.16102`, `proposed_best=2.2767857143`; `/tmp/idxr/gates/v15_spec.log:52` mediu `2.1610169492` (hash `9ab7d051a839be4c`) e `idxr_on_v15_spec.log:52` mediu `2.2767857143` (hash `0521cc96a1684870`). Arredondado: **2,1610 -> 2,2768**.

## Achados por severidade

### Bloqueante

Nenhum.

### Médio — N válido do braço combinado é 4, embora o bruto tenha 5

O pedido da spec de N>=5 por braço é satisfeito pelo **N bruto** (5 ciclos/requisições por braço). Depois do filtro de clock, porém, `all` fica com N=4 em todos os contextos, como o próprio doc de benchmark declara. Recomputei também as medianas com as cinco requisições brutas, sem o filtro: all/base+AA = **0,940748** em 8K e **0,942701** em 32K, que arredondam aos mesmos **0,941/0,943**; a razão por ciclo normalizada por Gciclos com todas as requisições dá **0,943099/0,939710**. Assim, a contagem/razão não altera o claim central. Se o owner interpretar N>=5 como N **após** excluir janelas inválidas, será necessário repetir pelo menos um ciclo `all`; não há, porém, divergência numérica central nem paridade quebrada.

### Baixo — “único hash novo” só é verdadeiro no conjunto de hashes nomeado

Entre os três hashes explicitamente pedidos, o único novo com flags ligadas é `78efbe36f8e3ef38` no legado `idxk_spec_identity`. Literalmente sobre toda a bateria on, há também `b95de5c0ea1713b7` no legado `idxj_verify_identity` (base `f04a2a63e7bba900`). O relatório e o doc registram esse segundo hash, portanto é uma limitação da formulação resumida, não uma evidência escondida.

### Baixo — natureza da memória

O protocolo pedido (mesmo `footprint`, mesma fase 1K->8K->32K) confere. O pico é o footprint acumulado do processo e a causa causal da queda continua não explicada, como o worker declara; a comparação relativa é homogênea, mas não deve ser generalizada como custo isolado de uma requisição 32K.

### Informativo

- O alvo TTFT 8K <= MTPLX não foi atingido (7,04 s contra 6,16 s), precisamente como o worker e o doc informam; isto não é uma discrepância entre relatório e bruto.
- O arquivo de testes `engine/crates/gpu/tests/idxm_prefill.rs` não foi alterado entre `judge-IDXv2` e `judge-IDXr`; a guarda `E1B_ACCEPTED_DIVERGENCE` não foi afrouxada.
- Comparei byte a byte a cópia auditada com a tag `judge-IDXr`: `prefill.rs`, `metal_engine.rs`, `k_prefill_idxn.metal`, `idxr_prefill.rs`, o relatório, o doc de benchmark e `ratchet_pending/IDXr.json` são idênticos.
- Auditoria feita somente com leitura, `git show/diff` e Python leve sobre JSON/CSV; **nenhuma GPU, Cargo ou nova medição** foi usada.

## Conclusão

Os números centrais foram reproduzidos dos brutos: flags default-off preservam o caminho da base; alavancas 1 e 2 são bit a bit; E1(b)/teacher-forced do chunk 2048 conferem; 8K/32K/1K, A/A e MTPLX reproduzem as razões declaradas; memória 16,0->7,1 GB usa método/fase iguais; e gates/hashes/ratchet proposal conferem, ressalvada a literalidade do segundo hash legado novo. Nenhuma das condições de reprovação indicadas foi acionada.

VERDICT: PASS
