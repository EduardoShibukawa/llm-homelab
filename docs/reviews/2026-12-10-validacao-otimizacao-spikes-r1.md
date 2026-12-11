---
id: REV-2026-12-10-OTIMIZACAO-SPIKES-R1
title: "Auditoria independente r1 — otimização/performance dos spikes da Fase −1 (GEMV 4-bit, M3 Max)"
type: review
status: rejected
layer: "7. Reviews, Audits & Model Validations"
updated: 2026-12-10
---

# Auditoria r1: otimização dos spikes da Fase −1

Revisor: Claude Opus 5.5, juiz independente (task `task_91f48856a9d5`). Escrevi só este arquivo e não editei código. As compilações de verificação (`xcrun metal -c` e `cargo check --offline`) gravaram a saída só no scratchpad.

Cenário auditado: Apple M3 Max, Metal, GEMV 4-bit afim (scale + bias por grupo), group = 64, K = N = 4096, 80 kernels encadeados com 80 matrizes distintas.

## Resumo executivo

- **Teto de referência.** O `roofline.json` mede **354,24 GB/s**: `stream_copy` com 1 leitura e 2 escritas, 3·2 GiB / 18 186,8 µs. Os achados S1 e S2 da r3 foram corrigidos: o roofline agora conta 3 streams e grava `actual_sum`. Cada kernel move **9 453 568 B**, e as 80 matrizes somam **756,3 MB**. No teto, as 80 GEMVs levariam **2 135 µs** (26,7 µs por kernel). Para chegar a **70%** (248 GB/s), o orçamento é de **3 050 µs** por avaliação, ou **38,1 µs por kernel**.
- **O único braço perto do teto é o MLX**, e ele roda em Python, não em mlx-c. Faz 278,1 GB/s pela média do tempo de parede (**78,5%**) e 280,3 GB/s pela mediana (79,1%). Isso prova que ≥70% é alcançável neste hardware, com overhead de dispatch incluído.
- **O braço Metal direto mais rápido é o Zig**, com **43,1 GB/s (12,2%)**. O host dele está bem feito. O kernel é o problema:
  - roda 1 thread por saída e faz loads de 1 byte;
  - lança **só 16 threadgroups para uma GPU de 40 cores**, então pelo menos 24 cores ficam ociosos;
  - tem paralelismo de memória insuficiente para saturar a DRAM.
- **O braço Rust Metal direto está a 3,5%** (12,4 GB/s, kernel ingênuo). O "otimizado" (`gemv_opt.rs` + `shared/gemv_4bit.metal`) **não compila em nenhuma das duas metades**: o MSL tem 7+ erros e o Rust tem 36. Não existe kernel otimizado comum.
- **Obj-C e Rust+mlx-c continuam stub e placeholder.** Não há número para auditar.
- **Veredito: rejeitado.** Nenhum braço Metal direto está otimizado. O caminho para ≥70% exige:
  - trocar o layout dos pesos e o mapeamento de threads (estilo `qmv_fast` do MLX);
  - lançar uma grade grande;
  - fazer loads vetoriais de 8 a 16 B por lane;
  - reduzir com `simd_sum`.

  O host do Zig já está quase pronto para isso.

## Tabela por braço

% do roofline sobre 354,24 GB/s. Bytes por kernel = x + w + scales + biases + y = 8 192 + 8 388 608 + 1 048 576 + 8 192.

| Braço | GB/s (fonte) | % roofline | Gargalo principal | Nota 0–10 |
|---|---|---|---|---|
| Zig + Metal direto (`zig/src/gemv_4bit.metal`) | **43,11** (GPU p50 17 543,8 µs, `zig_metal_opt.json:7,10`) | **12,2%** | Kernel com **subocupação** (16 TGs × 256 threads = 4 096 threads em 40 cores) e **MLP baixo** (loads escalares de 1 B, 1 thread por linha). O host não é o gargalo: encode de 51 µs para 80 dispatches | **4** (host 8, kernel 2, protocolo 6) |
| Rust + Metal direto, chained v2 (kernel inline ingênuo) | **12,44** (GPU p50 60 795 µs); o JSON grava 12,35 pela média do CPU | **3,5%** | Kernel ingênuo: loads de 1 B, `x` relido da memória global, 16 TGs, `if` no laço interno. O braço "opt" não compila | **2** |
| Rust + Metal direto, `gemv_opt.rs` + `shared/gemv_4bit.metal` | — (nunca rodou; **não compila**) | — | O MSL não compila (`threadgroup` em escopo de programa, `half2float` inexistente, `.x` em escalar). O Rust tem 36 erros de tipo. Mesmo compilando, o desenho tem o mesmo padrão de acesso do ingênuo | **1** |
| Obj-C (`objc/bench_gemv.m`) | — (stub) | — | Não cria device nem mede nada. O "sha" é o hash de uma string literal | **0** |
| Rust + mlx-c (`mlx_c/src/main.rs`) | — (placeholder, todos os campos 0.0) | — | Não implementado | **0** |
| MLX Python (proxy do braço mlx-c) | **278,1** (média da parede) / **280,3** (mediana 2 698,1 µs) | **78,5% / 79,1%** | Perto do teto. O resíduo provável vem da latência fixa de commit/wait, de 150 a 350 µs por command buffer, e das barreiras entre dispatches dependentes | **8** (como referência de kernel; não vale como braço mlx-c, ver r3 S10) |

## Achados

### 1. Kernel Metal

| ID | Sev. | Achado | Evidência |
|---|---|---|---|
| K1 | **crítica** | **`shared/gemv_4bit.metal` não compila.** O `xcrun metal -c` dá 7+ erros. (a) `threadgroup half tg_x[4096]` está em escopo de programa, o que dá "program scope variable must reside in constant address space": variáveis `threadgroup` têm de ser declaradas dentro do kernel ou passadas como `[[threadgroup(n)]]`. (b) `half2float` não existe em MSL; o certo é `float(h)`. (c) `threadgroup_id.x` é usado num `uint32_t`. Logo, **o "kernel otimizado compartilhado" não existe como artefato executável** | `shared/gemv_4bit.metal:21`, `:25-30`, `:44`, `:50`, `:81-82`, `:156` |
| K2 | **crítica** | **O kernel "simdgroup" do shared é otimização só no comentário.** O cabeçalho promete "1 simdgroup per tile, lanes divide K, simd_sum". O código faz **1 lane = 1 saída** (`out_idx = out_base + lane_id`, `:67`), ignora `simdgroup_id` (`:42`) e não tem nenhum `simd_sum`. O padrão de acesso a `w_quant` é idêntico ao do ingênuo (`(k/2)*N + out_idx`, `:88-91`). Copiar `x` para `tg_x` não ganha nada: `x` já é lido de forma uniforme, em broadcast, e fica no cache. Com mais de 1 simdgroup por TG, todos copiariam o mesmo `tg_x` e calculariam o mesmo tile | `shared/gemv_4bit.metal:2-3,12-13` contra `:59-68,88-91` |
| K3 | **alta** | **O layout contradiz a documentação, e o real impede loads largos.** Os comentários dizem `w_quant: [N, K/2]` e `scales: [N, groups]`, mas a indexação `w[(k/2)*N + n]` e `scales[g*N + n]` é **[K/2, N] (transposta)**. Esse layout coalesce entre threads (32 lanes leem 32 B contíguos), mas cada load por lane é de **1 byte**: 32 B por instrução de simdgroup, contra 256 a 512 B do `qmv_fast` do MLX. Ele também diverge do formato dos checkpoints MLX (`[N, K/8]` uint32, row-major), e por isso exigiria repack em runtime | `zig/src/gemv_4bit.metal:5-8` contra `:46-47,55-58`; idem shared `:5-8` contra `:79-80,88-91` |
| K4 | **crítica** | **Subocupação estrutural.** Com 1 thread por saída e 256 threads/TG, a grade é de `N/256 = 16` threadgroups. Um threadgroup roda num único core, então **16 dos 40 cores trabalham e 24 ficam ociosos** durante todo o kernel. Isso sozinho limita o kernel a ≤40% do chip, mesmo com acesso perfeito. O Rust v2 repete o problema. O `gemv_opt.rs` usa TG de 32 (128 TGs), o que distribui melhor, mas continua com 4 096 threads no total | `zig/src/main.zig:447-449`; `rust/examples/bench_chained_v2.rs:322-325`; `gemv_opt.rs:324-327` |
| K5 | **alta** | **Paralelismo de memória insuficiente (Little's law).** Para sustentar 354 GB/s com latência de DRAM na casa de 500 a 700 ns, é preciso ter da ordem de **~200 KB em voo**. O Zig tem 128 simdgroups, cada um com ~4 loads independentes de 32 B por iteração: ~16 KB em voo. Isso prevê 25 a 45 GB/s, coerente com os **43,1 medidos**. O número de threads e a largura dos loads precisam subir ~10× | estimativa a partir de `zig/src/gemv_4bit.metal:53-58` e `main.zig:447-449`; medida `zig_metal_opt.json:7` |
| K6 | média | **Dequant sem a fatoração do bias.** Cada elemento faz `q*s + b` e depois `*x`, ou seja, 2 FMA mais 1 conversão por nibble. O padrão MLX acumula `s·Σ(q·x) + b·Σx` por grupo, com 1 FMA por elemento mais 2 por grupo, e pré-escala `x` por 1, 1/16, 1/256 e 1/4096 para dispensar shifts. Hoje não pesa, porque o kernel está limitado por memória. Vai pesar perto do teto | `zig/src/gemv_4bit.metal:17-23,60-72` |
| K7 | baixa | **`if` no laço interno do ingênuo.** `if (k_idx + 1 < K)` e `biases ? … : 0` (ponteiro de buffer nunca é nulo) aparecem a cada par. A divergência é nula, porque K é múltiplo de 2, mas eles impedem desenrolar o laço. O `group_len`, o `s` e o `b` do opt Zig não são usados (warnings do compilador). K, N e gs como `constant&` impedem desenrolar o laço. Melhor usar `function_constant` ou template | `bench_chained_v2.rs:108,125-127`; `zig/src/gemv_4bit.metal:44,48-49` (warnings `-Wunused-variable`) |
| K8 | OK | **Precisão adequada.** Pesos e `x` em half, acumulação em float e saída em half: correto para GEMV. bf16 não se aplica (os testes usam f16). O limite de 32 KB de memória threadgroup não é atingido: `tg_x` ocupa 8 KB, mas é inválido como declarado (K1) | `zig/src/gemv_4bit.metal:38,87` |

### 2. Host

| ID | Sev. | Achado | Evidência |
|---|---|---|---|
| H1 | OK (Zig) | **O host do Zig é bom:**<br>• selectors e ponteiros de `objc_msgSend` resolvidos 1 vez;<br>• `setBytes` para as constantes;<br>• 1 `autoreleasePool` por CB;<br>• queue e pipeline reutilizados;<br>• 1 encoder e 1 CB para os 80 dispatches.<br>Encode de 80 dispatches: **50,9 µs p50 (0,64 µs/dispatch)**, ≈0,3% do tempo atual e ≈1,7% do orçamento de 70%. **Não é gargalo** | `zig/src/main.zig:100-144,304-354`; `zig_metal_opt.json:8` |
| H2 | média | **Latência fixa de submit/complete alta e não escondida.** Trivial N=1: commit+wait de **183,9 µs** contra GPU de **12,5 µs**. Single GEMV: 348 µs contra 165,6 µs. Com 3 ms por avaliação, ~170 µs fixos custam ~6%. O MLX paga a mesma latência e chega a 79%, então ela não bloqueia os 70%. Mas tem de ser escondida com pipelining: 2 a 3 CBs em voo e `addCompletedHandler` em vez de `waitUntilCompleted` | `zig_metal_opt.json:12-13,18-19` |
| H3 | média | **240 buffers distintos por CB (80 × w/s/b) mais 80 y.** Com hazard tracking padrão, cada `setBuffer` é rastreado. Um buffer grande com offsets, um `MTLHeap` + `useHeap` ou um `MTLResidencySet` (macOS 15+) reduz residência e tracking. Com `MTLHazardTrackingModeUntracked` + `memoryBarrierWithScope:buffers` explícito, a barreira só é paga onde há dependência real | `zig/src/main.zig:369-376`, `:326-338` |
| H4 | baixa | **Rust v2:** usa 3 `MTLBuffer` para constantes em vez de `setBytes`, cria e solta `Retained` sem `autoreleasepool` explícito e **não mede o encode** separadamente. O impacto em GB/s é desprezível. O `gemv_opt.rs` tentou medir encode e commit/wait (`:362-383`), mas não compila | `bench_chained_v2.rs:315-320,356-379` |
| H5 | baixa | **Sem ICB e sem `function_constant`.** Os 80 dispatches são idênticos, exceto pelos buffers. Um Indirect Command Buffer pré-codificado zera o encode, e ainda dá para especializar K, N e gs em tempo de compilação. Isso é refinamento, porque o encode já é barato (H1) | — |

### 3. Protocolo de benchmark

| ID | Sev. | Achado | Evidência |
|---|---|---|---|
| P1 | OK | **A contagem de bytes é correta e igual nos braços:** x + w + scales + biases + y = 9 453 568 B/kernel. As 80 matrizes distintas somam 756 MB, bem acima do SLC, então medem DRAM | `zig/src/main.zig:543`; `bench_chained_v2.rs:328`; `bench_mlx_c_proper_v2.py:171-176` |
| P2 | média | **Métricas heterogêneas entre braços.**<br>• O Zig reporta GB/s pela **mediana do tempo GPU** (`GPUStart`/`GPUEnd` do CB, o que inclui as lacunas entre dispatches; é a métrica certa).<br>• O Rust v2 grava `chained_avg_gbps` pela **média do commit+wait do CPU**.<br>• O MLX usa a **média da parede** de `mx.eval`, sem tempo GPU nenhum.<br>A comparação precisa de um campo comum (`gbps_gpu_p50` + `gbps_wall_p50`) | `main.zig:544`; `bench_chained_v2.rs:576-580`; `bench_mlx_c_proper_v2.py:166,179` |
| P3 | média | **O "custo marginal" não mede overhead de dispatch.**<br>• O trivial 64×64 de cada thread faz 64 iterações de loads dependentes do `acc`, então os 12,6 µs de "marginal GPU" do Zig misturam latência do próprio kernel com a barreira entre dispatches.<br>• No Rust v2, `marginal_cost_gpu_us` está **hard-coded em 0.0** e o GPU time do trivial é lido e descartado.<br>• O Rust v2 e o MLX usam média em vez de mediana.<br>O certo é medir com um kernel **vazio** (1 thread escreve 1 valor), em serial e em concurrent, para isolar a barreira | `zig_metal_opt.json:20-22`; `bench_chained_v2.rs:529-531,589-590,617` |
| P4 | baixa | **O warmup do Rust v2 é de 10 dispatches de *1* kernel, não da cadeia.** Os primeiros iterados da cadeia pegam páginas ainda frias. O Zig faz 10 cadeias completas, o que está correto | `bench_chained_v2.rs:331-349` contra `main.zig:484` |
| P5 | baixa | **O single-kernel reusa a mesma matriz (9,45 MB) em todo iterado**, que provavelmente cabe no SLC. Isso explica 165,6 µs por kernel isolado contra 219 µs por kernel na cadeia. Não deve ser usado como referência de DRAM | `main.zig:497-506`; `zig_metal_opt.json:10,13` |
| P6 | baixa | **O roofline é 1R:2W, mas a GEMV é ~100% leitura.** O teto mais fiel seria um kernel só de leitura (float4 por lane, `simd_sum`, 1 escrita por TG). A banda de leitura pura pode ficar alguns % acima de 354. Também convém usar float4 por thread no `stream_copy`, que hoje faz 4 B por thread | `rust/examples/roofline.rs:22-32,261` |
| P7 | baixa | **A cadeia diverge numericamente.** Com pesos aleatórios, \|y\| cresce a cada camada, e depois de poucas camadas sai do alcance de half (inf/NaN). Isso não afeta a banda, mas deixa a cadeia sem verificação de correção. O Zig verifica só a 1ª GEMV contra a CPU (`main.zig:453-481`, um avanço desde a r3) e **não grava o erro no JSON**. Os outros braços não verificam nada | `main.zig:478-480` |
| P8 | baixa | **O sha256 continua inconsistente (r3 S3, aberto):**<br>• o Zig embute `zig/src/gemv_4bit.metal` (`e9c34ee7…`), enquanto o shared é `601bcf8c…`;<br>• o cabeçalho de `main.zig:10` diz "shared";<br>• o Rust v2 usa kernel inline e não grava sha | `main.zig:10,205`; `shasum -a 256` |

### 4. Comparação com o roofline (354,24 GB/s)

| Braço | GB/s | % | Tempo por kernel | Lacuna até 70% (38,1 µs/kernel) |
|---|---|---|---|---|
| Teto (100%) | 354,2 | 100% | 26,7 µs | — |
| MLX (parede) | 280,3 | 79,1% | 33,7 µs | já atinge |
| Zig opt (GPU) | 43,1 | 12,2% | 219,3 µs | **5,8× mais lento** |
| Rust v2 (GPU) | 12,4 | 3,5% | 759,9 µs | 20× mais lento |

**Diagnóstico do Zig.** O kernel limita, e a ordem de prioridade é:
1. subocupação (K4);
2. MLP e largura de load (K5, K3).

O overhead de dispatch e o encode no host não são o problema dominante (H1). A barreira entre dispatches pode consumir parte do orçamento, mas o MLX fecha a 33,7 µs por kernel com tudo incluído, o que limita esse custo a ≲7 µs por dispatch.

## Recomendações priorizadas (meta: ≥70% no braço Metal direto)

### P0 (sem estes itens, ≥70% é inalcançável)

1. **Novo kernel estilo `qmv_fast`, com layout row-major `[N, K/8]` uint32 (formato MLX).**
   - **Mapeamento.** TG de 64 threads (2 simdgroups). Cada simdgroup calcula **4 linhas**, então são **512 TGs** para N = 4096: 32 768 threads, 8× o atual, cobrindo os 40 cores com folga.
   - **Laço.** Cada lane processa **16 valores por passo**: 8 B de pesos por linha, com load `uint2` ou 2×`uint32`. O passo cobre um bloco de 512 elementos de K, então K = 4096 leva 8 passos.
   - **Uso de `x`.** O `x` vai para registradores uma vez por bloco e é reutilizado nas 4 linhas. Fatorar o bias (`s·Σqx + b·Σx`) e pré-escalar `x` para dispensar shifts.
   - **Redução.** `simd_sum` por linha; a lane 0 escreve.
   - *Tradeoff:* exige um conversor de layout no harness (os dados de teste são aleatórios, então basta gerar já no layout novo) e casa com os pesos reais do pack MLX sem repack.
   - *Alternativa:* manter `[K/2, N]` com cada thread calculando 4 a 8 saídas adjacentes via `uint`/`uint2`, com K dividido entre simdgroups e redução em threadgroup memory. É mais complexa e diverge do formato dos checkpoints.
2. **Consertar a compilação e unificar a fonte.**
   - Corrigir `shared/gemv_4bit.metal` (K1), ou substituí-lo pelo kernel do item 1.
   - Apagar `zig/src/gemv_4bit.metal` e embutir o shared.
   - Corrigir os 36 erros de `gemv_opt.rs`.
   - Todos os braços gravam `kernel_sha256` do conteúdo e `max_rel_err` contra a CPU f32.
3. **Usar o protocolo comum.**
   - Gravar `gbps_gpu_p50` (`GPUStart`/`GPUEnd` do CB) e `gbps_wall_p50` com as mesmas fórmulas de bytes.
   - Fazer warmup com a cadeia completa.
   - Medir o overhead de dispatch com um kernel vazio, em serial e em concurrent.
   - Rodar o roofline só de leitura como segunda referência.

### P1 (depois do kernel novo, para passar de ~60% para ≥70%)

4. **Esconder a latência de submit (H2).** Pipeline de 2 a 3 CBs em voo com `addCompletedHandler`/`MTLSharedEvent`. *Tradeoff:* mais complexidade de sincronização, que é irrelevante para decode real com dependência token a token, mas útil para medir throughput puro.
5. **Reduzir residência e tracking (H3).**
   - Um único `MTLBuffer` (ou `MTLHeap`) com offsets para todos os pesos.
   - `MTLResidencySet` (macOS 15+) e `HazardTrackingModeUntracked` + `memoryBarrier(scope: .buffers)` explícito entre dispatches dependentes.
   - *Tradeoff:* com tracking manual, um erro vira corrida silenciosa. Exige teste de correção na cadeia, com dados escalados para não divergir (P7).
6. **Especializar com `function_constant`** (K, N, group_size, bits) para desenrolar o laço e eliminar divisões.

### P2 (refinamentos e engine real)

7. **ICB** para pré-codificar a cadeia, zerando o encode. Hoje o ganho é pequeno (H1), mas é relevante se o kernel cair para ~30 µs e houver centenas de dispatches por token.
8. **Fusão e dispatch concurrent** no modelo real: q/k/v e gate/up como uma GEMV de N concatenado, ou dispatches concurrent sem barreira entre projeções independentes. Isso reduz o número de barreiras por token.
9. **Ajuste de forma.** Varrer as linhas por simdgroup (2, 4, 8) e o tamanho do TG (32, 64, 128) com `threadExecutionWidth` e `maxTotalThreadsPerThreadgroup` do PSO. Conferir no Xcode GPU Capture (Metal System Trace) se as métricas *Memory Read Bandwidth* e *Occupancy* confirmam a saturação.
10. **Braços Obj-C e mlx-c.** Implementar de verdade (o Obj-C pode reusar o host do Zig 1:1) ou retirá-los da comparação. Sem isso, a decisão de linguagem do ADR-002 se apoia em um só braço Metal direto otimizado.

## Conclusão

**Nenhum braço Metal direto está otimizado.** O melhor (Zig) chega a 12% do teto por causa do kernel, não da linguagem nem do host. Como os três braços diretos usariam o mesmo MSL, **a escolha de linguagem não é discriminada por estes números**. O ranking atual reflete só qual kernel cada braço compilou. O MLX mostra que ~79% é alcançável com o mesmo hardware e o mesmo protocolo. Implementar o P0.1 no host do Zig (o braço mais maduro) é o caminho mais curto para validar ≥70%, e depois portar o mesmo `.metal` para Rust e Obj-C para que a comparação seja apples-to-apples.
