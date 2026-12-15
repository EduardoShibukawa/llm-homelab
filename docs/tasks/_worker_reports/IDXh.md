# IDXh — dispatches abaixo de 500 com paridade

## Resultado

Separei as sete fusões profundas IDXf em flags independentes para medir sua
contribuição de dispatches e paridade contra `LegacySerial`. A configuração de
produção continua com as fusões IDXf desligadas: 946 dispatches/token com
indexer, `rel_l2=2.865e-7`; o plano V9 denso mede 896 dispatches/token.

A ablação encontrou dois erros individuais que excedem o limite: QSA prep-all
(`rel_l2=2.957e-2`) e QMV Q8 + HC write (`3.127e-2`). Cada uma das outras cinco
fusões profundas isoladas ficou em `2.865e-7`. A combinação de todas reduz para
606 dispatches, mas falha com `rel_l2=2.065e-2`. Removendo as duas fusões que
falham isoladamente, o menor plano medido com paridade fica em **736
dispatches**, `rel_l2=2.865e-7`. Não encontrei configuração provada abaixo de
500; não relaxei o limite de `2e-2`.

## Arquivos alterados

- `engine/crates/gpu/src/k_fused.rs`: flags independentes para cada fusão
  profunda; `all_enabled()` mantém todas desligadas.
- `engine/crates/gpu/src/plan.rs`: associa cada transformação ao próprio flag.
- `engine/crates/gpu/tests/idxc_plan.rs`: diagnóstico das sete fusões isoladas,
  todas juntas e candidato sem as duas problemáticas; mantém os asserts
  originais de produção.
- `docs/benchmarks/2026-12-15-idxh-deep-fusion-perf.md`: medidas de decode,
  paridade, dispatches e gates.

## Evidências

- `lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test idxc_plan -- --ignored --nocapture --test-threads=1`:
  produção 946 dispatches, unfused `bit_diffs=0`, fused `rel_l2=2.865e-7`;
  candidato 736 dispatches `rel_l2=2.865e-7`; deep total 606 e `2.065e-2`.
- `lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test idxb_sparse -- --nocapture`:
  `rel_l2=3.633e-3`, pooling `3.987e-6`.
- `lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test v9_e2e -- --ignored --nocapture --test-threads=1`:
  PASS.
- `lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test v9_bench -- --ignored --nocapture --test-threads=1`:
  PASS, N=3, 896 dispatches; decode 68.038/66.569/66.492 tok/s (mediana
  66.569); RSS 0.282 GB; startup mediana 0.081 s.
- `lockf -k /tmp/llmh-pack.lock cargo test --workspace`: exit 0.
- `python3 docs/tasks/_runner/ratchet.py check`: FAIL nos dois itens já
  reprovados no checkpoint: V9 RSS (0.282 vs 0.265 GB) e startup (mediana
  0.081 vs teto 0.052 s). O ratchet JSON não foi editado.
- Decode padrão IDXh, N=3 + warmup: 1K 48.892/55.303/60.638 (mediana 55.303),
  8K 46.330/49.169/55.430 (mediana 49.169), 32K 52.508/55.428/57.091
  (mediana 55.428) tok/s. Todos os requests completaram sem erro.

O benchmark anterior IDXf usou outro cliente; os valores anteriores e atuais
estão lado a lado no documento de benchmark, sem atribuir diferenças a esta
fatia. Não houve mudança na configuração de fusões de produção.

## Pendências

O alvo `<500` segue aberto. O bloqueio observado é qualidade numérica nas
fusões QSA prep-all e QMV Q8 + HC write; a combinação das restantes chega a 736
dispatches com paridade provada. O ratchet ainda aguarda a decisão do owner
sobre o baseline de V9. O `cargo test --workspace` inicial, executado sem o
lock por engano, falhou no teste de custo de `k_index` (BF16 647.2 µs vs f32
425.7 µs); a repetição obrigatória sob lock concluiu com exit 0.

## Rodada 2

### Produção e A/B in-process

A configuração de 736 dispatches foi ligada em `FusionConfig::all_enabled()` e
o gate `idxc_plan` agora imprime e asserta tanto a configuração de produção
quanto a contagem. Resultado de produção no gate: 736 dispatches/token,
`rel_l2=2.865e-7`; unfused permanece `bit_diffs=0`. A medição alternou cinco
pares 946→736, com prefill fora do timer e 64 tokens por replay:

| Configuração | Dispatches | Wall mediana (µs/token) | GPU mediana (µs/token) |
|---|---:|---:|---:|
| V11b | 946 | 15.037,8 | 14.142,7 |
| candidata de produção | 736 | 14.761,2 | 13.988,0 |

A mediana wall caiu 1,84%; GPU caiu 1,09%. A ordem foi alternada 946→736 cinco
vezes. Nenhum decode foi medido pelo servidor nesta rodada.

### Causa raiz das fusões isoladas

O gate comparando `PlanSerial` com `LegacySerial` reproduziu as duas falhas
isoladas: QSA prep-all `2.957e-2` e QMV Q8 + HC write `3.127e-2`. O rastreio QSA
reexecutou prefixo fundido e segmento serial com a mesma entrada na fronteira
pos0=3. As camadas 0–7 e 9 foram bit-exatas nos tensores QMV, split/gate/norm,
RoPE, caches KV e buffers de index. A primeira diferença foi `q_proj` da camada
8, elemento 2255 (`serial=-0.00093460083`, `fused=-0.00093078613`), propagando-se
a um elemento de `q_post`; os caches e tensores de index permaneceram iguais.
Oráculo f64: `-9.327548905276e-4`, BF16 arredondado `-0.00093460083`; erro
absoluto serial `1.84594e-6`, fundido `1.96876e-6`. A soma f32 do QMV caiu em
lados diferentes do limiar de arredondamento BF16; o valor fundido é um pouco
mais distante do f64. Não há indício de stride, offset ou escrita fora de ordem.

No QMV Q8 + HC write, camadas 0–14 e 16–39 foram bit-exatas. A primeira diferença
foi QMV na camada 15 (`in=4096`, `out=2048`, `group_size=64`), elemento 86:
serial `-0.10839844`, fundido `-0.10888672`; HC herdou a diferença nos três
streams 0–2 no mesmo elemento. Oráculo f64 `-1.086425913927e-1`; ambos os
resultados ficam praticamente no meio entre BF16 vizinhos, e o valor fundido é
marginalmente mais próximo (`2.44127e-4` vs `2.44154e-4` de erro absoluto). A
causa é arredondamento de acumulação f32 ao converter o QMV para BF16, não índice,
stride ou WAR. Em ambos os casos essa diferença mínima é amplificada pela
recorrência e não atende paridade end-to-end; as duas fusões seguem desligadas.

### Re-medição combinada e gates

`idxc_plan` mediu novamente a combinação profunda completa em 606 dispatches e
`rel_l2=2.065e-2`, acima do limite; excluindo ambas as fusões problemáticas, a
candidata de produção ficou em 736 e `2.865e-7`. Nenhuma combinação abaixo de 500
com paridade foi encontrada; portanto 736 é a menor configuração aprovada desta
rodada. `idxc_plan` e os dois rastreios isolados terminaram com exit 0 sob
`lockf`; não foi iniciada medição decode pelo servidor. A métrica integrada
servidor/decode fica para a coordenação após IDXg.

O `ratchet.py check` passivo executado enquanto IDXg editava o workspace mostrou
os dois itens V9 já conhecidos (RSS 0.282329 GB e startup 0.080721 s) e também
`V12.batch_vs_decode_state_over_mlx_floor=1.51914` contra baseline 1.1996. Como
V12 pertence à IDXg e essa medição foi lida durante a edição concorrente, não
atribuo a regressão à IDXh nem alterei artefatos de ratchet; o check precisa ser
repetido quando a IDXg estabilizar o estado compartilhado.

## Nota da coordenação (Opus, 2026-12-15) — após juiz FAIL

O juiz (MiniMax, `docs/tasks/_judge_reports/IDXh.md`) mostrou que a candidata de 736 reprova o gate P3 de `v11b_fused` (rel_l2 6,199e-2, limite 5e-3), que não estava entre os gates rodados, e não reproduziu o ganho de A/B (−0,20% wall, dentro do ruído). A coordenação voltou a produção (`FusionConfig::all_enabled`) ao conjunto V11b validado: **946 dispatches/token com indexer, 896 no V9 denso**. Reverificado: `v11b_fused --ignored` exit 0 (all_fused rel_l2 0); `idxc_plan --ignored` exit 0 (946, unfused bit_diffs=0, fused 2,865e-7). Os números de 736 e "produção 736" acima valem só como histórico da rodada 2. As flags de ablação e os diagnósticos continuam no código. A meta < 500 vai para decisão do owner (DECISIONS.md, entrada IDXh).
