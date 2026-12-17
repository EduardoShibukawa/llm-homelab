# Julgamento IDXq

## Escopo / ausência de mudança do motor

- `git -C /Users/shibuka/Projetos/llm-homelab diff --stat judge-IDXp judge-IDXq -- engine/crates/gpu/src engine/crates/backend` retornou **vazio**, como exigido.
- Conferi os 34 arquivos versionados sob `engine/crates/gpu/src` e `engine/crates/backend` na tag `judge-IDXq` contra a cópia `/tmp/tidx-judge-q`: **0 divergências de blob**. A cópia auditada contém o código da tag.
- Na tag, `LLMH_IDXP_PREFILL_PIPE` continua opt-in/default off (`engine/crates/gpu/src/metal_engine.rs:249-254`), coerente com a proposta (não implementação) do relatório.

## 1. Janela fria — CONFERE

- Brutos `/tmp/idxq/srv/cold1/base_{1,2,3}.jsonl`: decode 1K = **100,2164 / 108,2589 / 100,8191 tok/s**; mediana **100,8 tok/s**.
- Os clocks ponderados de `/tmp/idxq/srv/cold1/gf_1797518122.csv`, recalculados por `/tmp/idxq/coldagg.py`, são **1380 MHz** nos três decodes e **1374 / 1374 / 1373 MHz** nos TTFTs 8K base. Logo, “~1370 MHz” confere; o decode ficou a 1380 MHz.
- `/tmp/idxq/srv/cold1/times.txt` e `cold_client.py` mostram AC, servidor separado por lançamento, warmup e **60 s de pausa antes de cada requisição medida**. `new_2` é a janela inválida clocks/atividade (397 MHz no TTFT 1K), e `mtplx_2` é inválida só no 1K; o relatório as exclui corretamente.

## 2. TTFT 8K/32K e PIPE — CONFERE

- Recalculando os JSONL frios: TTFT 8K base/PIPE/MTPLX = **7,631 / 7,457 / 6,151 s**; TTFT 32K = **32,304 / 30,506 / 34,771 s**.
- Razões PIPE/base: **7,457/7,631 = 0,977** em 8K e **30,506/32,304 = 0,944** em 32K.
- Os clocks 8K brutos ficam em 1366–1374 MHz (base), 1373 MHz (PIPE) e 1366–1372 MHz (MTPLX).

## 3. Chunk 2048, greedy e memória — CONFERE COM RESSALVAS

- Ganho de 2048: no servidor, os JSONL de `/tmp/idxq/srv/chunk/` dão 8K **7,991/7,892** (1024) contra **7,476/7,424** (2048), razão de medianas **0,938**; 32K dá **32,973/33,661** contra **31,107/31,167**, razão **0,935**. Nos blocos no mesmo processo (`/tmp/idxq/chunk2/c*.log`), a faixa é ~0,96–0,99 em 8K e ~0,92–0,99 em 32K. O anúncio agregado de **3–7%** é compatível.
- Greedy (`/tmp/idxq/chunk2/greedy_c*.json`): primeiras divergências e margens bf16 no 1024/outro são 8K/2048 = passo 7, **7/3 ULP**; 8K/4096 = passo 11, **4/1 ULP**; 32K/2048 = passo 23, **1/0 ULP**; 32K/4096 = passo 11, **9/2 ULP**. Portanto **3 de 4** têm margem >2 ULP. O máximo do **chunk 2048** é 7 ULP, como anunciado; o resumo que fala de “2048/4096” e diz no máximo 7 ULP **subestima o caso 32K/4096, que é 9 ULP**, embora a própria tabela do benchmark registre 9.
- Memória: `/usr/bin/time -l` nos cinco server logs de `/tmp/idxq/srv/chunk/` registra 1024 = **18,469415664 / 18,465860336 GB**, 2048 = **7,479208784 / 7,479716640 GB**, 4096 = **10,280872640 GB** (arredondando: 18,47/7,48/10,28 GB).
- **Método/fase:** é o mesmo nos três (`/usr/bin/time -l` envolvendo todo o mesmo `serve_base`, AC, warmup 1K + 8K + 32K, 60 s entre requisições). Assim, o número reproduzido do `peak memory footprint` do processo é uma medição comparável. Porém a **atribuição ao chunk é suspeita**: 18,47→7,48 GB é contraintuitivo, 4096 tem só um lançamento, e `phys_footprint`/buffers no-copy do pack não são uma métrica de alocação do motor. O benchmark e o relatório usam a ressalva correta e não devem tratar isso como economia comprovada.

## 4. Perfil contra MTPLX — CONFERE, MAS É APROXIMADO

- `/tmp/idxq/prof/mtplx_diff.py mtplx_prof.server.log`: incremento bruto MTPLX = MoE **2,183 s**, GDN **1,989 s**, QSA **1,394 s**, hc_read/write **0,755/0,155 s**, PLE **0,065 s**, total top-level **6,542 s**.
- `/tmp/idxq/prof/ours_agg.py ours_prof8k.log`: nosso total **7,084 s**, MoE **2,627 s**, GDN **2,219 s**, QSA 1,195 s + indexer 0,059 s = **1,254 s**, hc_read/write **0,825/0,097 s**, PLE **0,060 s**.
- Escalando MTPLX por 6,0/6,54, as diferenças reproduzem **+0,63 MoE, +0,39 GDN, −0,03 QSA, +0,08 hc líquido**. Com o denominador MoE+GDN+hc líquido (1,10 s), resulta **~57% / ~35% / ~8%**, como anunciado.
- Ressalva metodológica: o perfil MTPLX roda a ~1364 MHz e o nosso a ~1306 MHz, sem normalização de clock para o nosso lado, além do escalonamento heurístico das barreiras MLX. A repartição numérica confere, mas deve ser lida como atribuição aproximada, não como apples-to-apples rigoroso.

## 5. Afirmação negativa dos kernels — MÉTODO COMPATÍVEL, EVIDÊNCIA RETIDA INCOMPLETA

- `/tmp/idxq/discarded/prefill_with_idxq.rs:243-266` lista **23 kernels = 7 `abl_*` + 16 variantes normais**, confirmando a correção 16+7 do relatório.
- `/tmp/idxq/discarded/idxq_sparse_bench.rs` compara a saída de cada variante com a original usando `f32::to_bits()` e exige `diffs == 0` para toda variante que não contém `abl`; mede 1 warm-up + 5 amostras, mediana, cada amostra com 4 repetições, com os mesmos buffers/args. Isso é uma comparação bit a bitappropriada. É razoavelmente justo para diferenças grandes, embora sem intercalação de baseline/variantes, sem normalização de clock e com alocação de output diferente por variante.
- Porém o **`engine/crates/gpu/tests/idxq_sparse.rs` retido só contém `idxq_simd_sum_order_probe`** (2.097.152 amostras, comparação `to_bits` e impressão de diffs); ele **não mede nem compara as 16 variantes de atenção**, e nem sequer transforma os diffs esperados em asserção. Seu comentário ainda diz “23 variantes”, número que o relatório corrigiu para 16+7.
- Não há nos brutos um log de saída do micro-bench com `bit_diffs=0` e as razões 1,00–3,9; a faixa numérica só aparece na tabela do doc (máximo **3,901×** para `h8_d` em 32K). Portanto o método do bench descartado sustenta a alegação, mas a tabela e o resultado não são reproduzíveis apenas pelo teste retido nem por log bruto retido.

## Achados por severidade

- **MÉDIO — número central em desacordo com o bruto (reprovador):** o resumo do relatório afirma que a divergência greedy “chega a 7 ULP” para o conjunto 2048/4096 e, na mesma frase, usa a contagem de 3 de 4 casos. Nos JSON brutos, o caso 32K/4096 tem margem de **9 ULP** no baseline. O máximo de 7 ULP vale apenas para o subconjunto **chunk 2048**. A tabela do próprio benchmark registra 9, de modo que há contradição interna entre o resumo do relatório e o doc/bruto. A correção é dizer “até 9 ULP no conjunto; até 7 ULP no chunk 2048”.
- **MÉDIO — evidência do resultado negativo dos kernels não está retida:** o código do bench descartado faz a comparação exata e a contagem 16+7 confere, mas o teste entregue não executa o bench das 16 variantes, não tem asserção sobre os diffs do probe, conserva o comentário obsoleto “23 variantes” e não há log bruto das razões 1,00–3,9. Isso não contradiz os números, mas impede reprodução independente do claim central.
- **MÉDIO — o perfil não é estritamente apples-to-apples:** os clocks brutos diferem (~1306 MHz no nosso perfil contra ~1364 MHz no MTPLX) e a correção 6,0/6,54 é uma hipótese. As porcentagens 57/35/8 reproduzem matematicamente a tabela publicada, mas a causalidade por componente deve ser tratada como aproximada.
- **BAIXO — memória:** o mesmo método e a mesma fase tornam os três números reproduzíveis, porém a associação causal com o tamanho do chunk é suspeita (peak footprint do processo, buffers no-copy, apenas um lançamento para 4096). O doc já exige conferência antes de uso.
- **BAIXO — consistência textual:** o relatório corrige corretamente 16+7, enquanto `idxq_sparse.rs` ainda fala em 23; o resumo de ULP também não explicita que 9 ULP pertence ao 4096.
- **INFORMATIVO — integridade da fatia:** não há mudança de código do motor entre `judge-IDXp` e `judge-IDXq`; a cópia confere com a tag. O checkout compartilhado em `/Users/shibuka/Projetos/llm-homelab` tinha, no momento da auditoria, uma alteração **não commitada e posterior à tag** em `metal_engine.rs` para tornar PIPE default-on; ela está fora da cópia/tag auditada e não foi atribuída a esta fatia.

## Conclusão

Os números de janela fria, TTFT/razões PIPE, ganho do chunk 2048, memória e a tabela do perfil conferem com os brutos disponíveis; não há mudança do motor na fatia. Porém o claim agregado de divergência greedy usa **7 ULP como máximo onde o bruto mostra 9 ULP** (7 somente para 2048). Pelo critério explícito de reprovar um número central que não bate com o bruto, a fatia fica **FAIL**. A recomendação negativa dos kernels permanece plausível, mas deve ser reemitida com “9 ULP no conjunto” e com o log bruto do micro-bench anexado.

VERDICT: FAIL

---

# Rejulgamento IDXq — rodada 2

Reauditoria restrita aos achados reprovadores, sem GPU e sem `cargo`.

## 1. ULP — CORRIGIDO / CONFERE

- `docs/tasks/_worker_reports/IDXq.md` e `docs/benchmarks/2026-12-17-idxq-prefill-kernels.md` distinguem corretamente **até 7 ULP no chunk 2048** e **até 9 ULP no 4096 (32K)**; não há mais contradição com o bruto.
- Recalculando `/tmp/idxq/chunk2/greedy_c*.json` em bf16, a primeira divergência de token e as margens foram: 8K/2048 = passo 7, 7/3 ULP; 8K/4096 = passo 11, 4/1 ULP; 32K/2048 = passo 23, 1/0 ULP; 32K/4096 = passo 11, 9/2 ULP. Isso confirma integralmente a tabela publicada e o máximo de 9 ULP no conjunto.

## 2. Bench retido e comentário — CORRIGIDO / CONFERE

- `docs/tasks/TASK-003-artifacts/idxq_discarded/` contém `prefill_with_idxq.rs`, `idxq_sparse_bench.rs` e `k_prefill_idxq_variants.metal`.
- A tabela de kernels retida contém **16 variantes normais + 7 ablações**; o bench percorre a tabela, compara bits exatos e exige `diffs == 0` para toda variante não-ablação. Os três arquivos são idênticos às cópias originais em `/tmp/idxq/discarded/`.
- `engine/crates/gpu/tests/idxq_sparse.rs` agora diz explicitamente **“As 16 variantes bit a bit (mais 7 ablações)”**.

## 3. Ausência de mudança do motor — CONFERE

- `git -C /Users/shibuka/Projetos/llm-homelab diff --stat judge-IDXq judge-IDXq2 -- engine/crates/gpu/src engine/crates/backend` retornou vazio (exit 0, 0 bytes).
- Os arquivos auditados na cópia `/tmp/tidx-judge-q2` são byte a byte iguais aos da tag `judge-IDXq2`.

## Achados restantes (ressalvas, não reprovadores)

- **MÉDIO:** o código do micro-bench está agora retido, mas ainda não há log bruto de execução que registre todas as 16 razões `1,00–3,9×`; o teste Rust retido continua sendo apenas o probe de `simd_sum`, sem executar o bench completo.
- **MÉDIO:** o perfil MTPLX versus o perfil local continua não sendo estritamente apples-to-apples por causa dos clocks diferentes e do escalonamento heurístico; a atribuição por componente deve permanecer aproximada.
- **BAIXO:** a associação causal entre `peak memory footprint` e o tamanho do chunk continua suspeita (footprint do processo, buffers no-copy e apenas um lançamento para 4096).

Os três achados que motivaram o FAIL anterior foram corrigidos; as ressalvas acima não contradizem os claims corrigidos.

VERDICT: PASS
