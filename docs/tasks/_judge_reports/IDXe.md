# Juízo da fatia IDXe

Modelo juiz: nvidia/minimaxai/minimax-m3.1-flash

## Escopo lido

- `docs/tasks/_judge_specs/COMMON.md`.
- `docs/tasks/_worker_specs/IDXe.md` e `docs/tasks/_worker_specs/COMMON.md`.
- `docs/specs/SPEC-003-context-long-and-perf.md`.
- `docs/tasks/_worker_reports/IDXe.md`.
- `docs/benchmarks/2026-12-14-idxe-context-32k.md` e os quatro JSON `decode_bench_20261214T*_8k-sparse.json` presentes na árvore.
- Código alterado da trilha T-IDX em `engine/crates/gpu/` e `engine/crates/server/src/engine_thread.rs`.
- `docs/tasks/_runner/DECISIONS.md` (em especial a decisão do owner de que reduzir o workspace do MoE é opcional para T-IDX) e a Emenda E7.3.

O plano J1 de 2026-12-10 não contém uma seção/linha `IDXe`; para esta fatia, a especificação executável é `docs/tasks/_worker_specs/IDXe.md`, que remete ao SPEC-003. A tag obrigatória `pre-IDXe` **não existe** nesta árvore, portanto a atribuição exata do diff foi limitada à evidência local disponível (diff contra `HEAD=970978b`, nomes dos arquivos e mtimes); ver problema de processo abaixo.

## Ambiente e comandos executados pelo juiz

A máquina estava em AC (`pmset -g batt`), com `ollama ps` sem modelo carregado. Nenhum `ollama serve`, `llama-server` ou MTPLX foi usado como oráculo nesta auditoria. Os testes que abriram o pack usaram `lockf -k /tmp/llmh-pack.lock` e `--release`.

### 1. Workspace

```bash
cd engine && cargo test --workspace
```

Saída resumida:

```text
79 grupos "test result"
279 passed; 0 failed; 68 ignored
all_ok=True
```

O sampler aleatório foi o teste mais demorado, mas terminou verde:

```text
test unfiltered_sampling_matches_softmax_chi_square ... ok
test result: ok. 16 passed; 0 failed; ... finished in 83.67s
```

### 2. Ratchet

```bash
python3 docs/tasks/_runner/ratchet.py check
```

Saída final:

```text
machine 05f31e0b530b Apple M3 Max 48GB P12/E4 GPU40 macOS27 power=AC
V12.batch_vs_decode_state_over_mlx_floor best=1.1996 now=1.51914 REGRESSION
...
RATCHET OK
RATCHET_EXIT=0
```

A linha `REGRESSION` acima é a métrica explicitamente marcada `informational: true` na **Emenda E7.3**, cuja redação é que ela “não bloqueia”; o próprio `ratchet.py` não a contou no exit code e retornou `RATCHET OK`/0. Não há regressão bloqueante.

### 3. Gate `idxb_sparse`

```bash
cd engine && LLMH_PACK="$HOME/.cache/llm-homelab/pack-aligned" \
  lockf -k /tmp/llmh-pack.lock \
  cargo test --release -p gpu --test idxb_sparse -- --nocapture
```

Saída:

```text
96 passos, cap 256: esparsa×densa rel_l2=3.632e-3; cursor do indexer 96
pooling incremental (24 blocos) GPU×CPU rel_l2=3.987e-6
test sparse_attention_matches_dense_on_a_short_context ... ok
test result: ok. 1 passed; 0 failed; 1 ignored
```

`3.632e-3 <= 3.633e-3`: o gate numérico da IDXe foi atingido.

### 4. Gate `idxc_plan`

```bash
cd engine && LLMH_PACK="$HOME/.cache/llm-homelab/pack-aligned" \
  lockf -k /tmp/llmh-pack.lock \
  cargo test --release -p gpu --test idxc_plan \
  -- --ignored --nocapture --test-threads=1
```

Saída:

```text
IDXc DecodePlan summary: dispatches_1pass=946 waves=683 barriers=682 qsa_layers=10 ...
PlanConcurrent(unfused) vs LegacySerial (40 tokens): rel_l2=0.000e0 bit_diffs=0
PlanConcurrent(fused) vs LegacySerial (40 tokens): rel_l2=1.626e-6 top1_fused=261 top1_serial=261
test result: ok. 2 passed; 0 failed; 0 ignored; 1 filtered out
```

O requisito “bit-exato” do plano concorrente sem fusões foi comprovado por `bit_diffs=0`; o caminho fundido manteve o mesmo top-1 e `rel_l2=1.626e-6`.

### 5. Reprodução independente do prefill/decode 8K e 32K

O binário release do servidor foi recompilado e a medição foi feita com o servidor real, o pack realinhado e cliente SSE, tudo dentro do mesmo `lockf`:

```bash
cd engine && cargo build --release -p server --bin serve

lockf -k /tmp/llmh-pack.lock zsh -c '
  LLMH_BACKEND=metal LLMH_MTP_DEPTH=0 \
  LLMH_QSA_INDEXER=1 LLMH_KV_CAP=32768 \
  LLMH_PACK=$HOME/.cache/llm-homelab/pack-aligned \
  LLMH_BIND=127.0.0.1:18011 \
  ./engine/target/release/serve &
  # cliente SSE: temperature=0, enable_thinking=false,
  # prompts versionados prefill_8k.txt/prefill_32k.txt, max_tokens=64,
  # /usr/bin/footprint -p <pid> após cada requisição
'
```

Resultados do juiz:

```text
health: context_limit=32768, kv_cap_requested=32768,
        indexer=true, indexer_block_topk=512

prefill_8k:
  prompt_tokens=8080, completion_tokens=64
  ttft=107.032108 s, decode=59.659976 tok/s
  contains_nan=false, error=null, finish_reason=length
  phys_footprint_peak=1883.0 MB = 1.838867 GiB
  conteúdo coerente: "It looks like you've pasted the same 14-line block many times over ..."

prefill_32k:
  prompt_tokens=32253, completion_tokens=64
  ttft=541.378067 s, decode=58.238781 tok/s
  contains_nan=false, error=null, finish_reason=length
  phys_footprint_peak=1885.0 MB = 1.840820 GiB
  conteúdo coerente: "It looks like you've pasted the same 14-line block many times over. Here's that block, deduplicated ..."
```

O conteúdo foi inspecionado: a resposta em 32K não contém `NaN`, termina com `finish_reason=length` e descreve de forma coerente o prompt repetido. O teto de memória tem folga de **0,659 GiB** em relação a 2,5 GiB.

### 6. Integridade do diff

```bash
git diff --check
# sem saída, exit 0

git rev-parse --verify refs/tags/pre-IDXe
# fatal: Needed a single revision
```

O `git status` ao final do julgamento mostra 11 arquivos Rust modificados, o benchmark Markdown, quatro JSONs de benchmark e o relatório do worker. Não houve alteração de `docs/benchmarks/ratchet.json`.

## Critérios de aceite, um a um

| Critério | Resultado | Evidência medida pelo juiz |
|---|---|---|
| `cargo test --workspace` verde | **OK** | 79 grupos; 279 passed; 0 failed; 68 ignored. |
| `ratchet.py check` OK | **OK** | exit 0 e `RATCHET OK`; a única linha rotulada `REGRESSION` é informativa por E7.3. |
| `idxb_sparse` com `rel_l2 <= 3.633e-3` | **OK** | `3.632e-3`, pooling GPU×CPU `3.987e-6`. |
| `idxc_plan` verde/bit-exato | **OK** | `PlanConcurrent(unfused)`: `rel_l2=0`, `bit_diffs=0`; fundido: `rel_l2=1.626e-6`, mesmo top-1. |
| `LONG_CONTEXT = 32768` | **OK** | `engine/crates/gpu/src/metal_engine.rs:78`; `/health` retornou `context_limit=32768`. |
| `MAX_KV_CAP = 32768` | **OK** | `engine/crates/gpu/src/k_attn.rs:90`; alocação do cache KV real aceitou 32K. |
| Indexer com `top_k=512`, `ratio=4` e 8192 blocos no máximo de 32K | **OK** | `IndexerConfig::block_topk() = budget/ratio = 2048/4 = 512`; o caso `pos0=32767` do `idxc_plan` mediu 8192 blocos/256 grupos e passou. |
| Prefill 32K sem NaN e com texto coerente | **OK** | 32.253 tokens de prompt + 64 gerados; resposta real sem `NaN`, sem erro e coerente. |
| Decode 32K medido | **OK** | 58,238781 tok/s pelo juiz (42,97 tok/s no relatório do worker); ambos são medições, não valores copiados. |
| `phys_footprint_peak < 2,5 GiB` com 8K | **OK** | 1883 MB = 1,838867 GiB; margem de 0,661133 GiB. |
| Otimização de memória do MoE | **OK quanto à meta numérica** | O design já existente é no-copy e o decode toca top-8; o footprint real ficou abaixo do orçamento. A decisão do owner em `DECISIONS.md` registra que uma redução adicional do workspace do MoE é opcional, não pré-requisito. |
| Sem trapaça detectável | **OK** | Testes reais com pack/Metal; sem `#[ignore]` indevido novo, sem stub, sem `+1` em norm, sem peso f32 materializado >64 MiB e sem cópia da referência como saída. O delta próprio da IDXe altera caps/testes, não a fórmula do indexer. |

A meta global de >=95 tok/s em 1K/8K da seção “Critérios de sucesso” do SPEC-003 continua uma meta de desempenho da trilha (Etapa C), e não um gate da spec executável da IDXe: o gate da IDXe exige decode 32K **medido**, não >=95 tok/s. O valor medido em 8K nesta auditoria foi 59,66 tok/s.

## Fidelidade à referência MTPLX e procurar trapaças

- A referência read-only indicada em `/tmp/mtplx-clean-v2/mtplx` **não existe nesta máquina** (`No such file or directory`); não foi usada a árvore proibida em `/Users/shibuka/Projetos/mtplx`.
- O delta próprio atribuído à IDXe muda `8192 -> 32768` em `LONG_CONTEXT`/`MAX_KV_CAP` e ajusta o teste do plano/cap; ele não introduz nem copia uma fórmula MTPLX.
- Os pontos relevantes da tabela de arquitetura foram verificados pelos artefatos executáveis: `top_k=512`, `ratio=4`, regime denso-esparso preservado nos testes do oráculo CPU, 8192 blocos no caso máximo e paridade esparsa×densa no pack real (`3.632e-3`).
- O teste de 32K foi end-to-end no motor real: não é cópia da referência, não é um stub e não retorna uma saída hard-coded.
- O maior scratch f32 novo analisado é pequeno em relação a 64 MiB; KV e pesos permanecem BF16/no-copy.

## Problemas encontrados e correções recomendadas

| Severidade | Arquivo:linha | Problema | Correção recomendada |
|---|---|---|---|
| **Média, não bloqueante** | `git refs/tags/pre-IDXe` (ausente); `docs/tasks/_worker_reports/IDXe.md:28` | A tag de checkpoint exigida pelo COMMON não existe. Assim, `git diff pre-IDXe` não pode atribuir formalmente cada arquivo ao worker; o relatório afirma “Meu diff é só o acima”, enquanto a árvore contém também quatro JSONs de tentativas criados depois do relatório. | Antes do próximo worker, criar `pre-<FATIA>`; nesta fatia, anexar ao commit um manifesto explícito dos cinco arquivos atribuídos ao worker e separar/remover as tentativas alheias. |
| **Baixa** | `docs/tasks/_worker_reports/IDXe.md:9,50`; `docs/benchmarks/2026-12-14-idxe-context-32k.md:15,18` | Unidade incorreta: “1.887 MB (1,84 GiB)”. O valor medido é **1.887 MB = 1,843 GiB**; “1.887 MB” não pode equivaler a “1,84 GiB”. | Trocar a unidade para MB e registrar explicitamente a conversão `1.887 / 1024 = 1,8428 GiB`. |
| **Baixa** | `docs/tasks/_worker_reports/IDXe.md:43-50`; `docs/benchmarks/2026-12-14-idxe-context-32k.md:7-18` | O protocolo publicado não fixa `max_tokens` nem preserva a saída bruta bem-sucedida. O juiz usou 64 tokens e mediu 58,24 tok/s em 32K, diferente dos 42,97 tok/s do worker; isso é plausível por Window/overhead, mas impede reprodução exata. | Informar `max_tokens`, SSE e o comando exato; anexar um JSON de sucesso com TTFT, tempos dos deltas, usage, PID e `phys_footprint_peak`. |
| **Baixa** | `docs/benchmarks/decode_bench_20261214T181127Z_8k-sparse.json`; `...181206Z...`; `...181953Z...`; `...182649Z...` | São quatro tentativas **todas malsucedidas** (connection refused, URL 404, `FastMtp history update exceeds KV cache capacity`, timeout/429 e HTTP 400 em 32K) e não estão listadas no relatório. Não foram usadas como evidência de sucesso, mas não devem ser promovidas como artefato do gate. | Removê-las do conjunto a versionar ou marcá-las explicitamente como tentativas falhas; não usá-las como benchmark 32K. |
| **Baixa** | `engine/crates/gpu/tests/idxb_sparse.rs:138` | A asserção do teste é `l2 < 1e-2`, mais larga que o gate específico da IDXe (`3.633e-3`). O limiar não foi relaxado pela IDXe e o valor efetivamente medido foi 3,632e-3, portanto não viola o aceite; ainda assim o comando sozinho não protegeria o piso. | Em manutenção futura, tornar a asserção do gate coerente com `3.633e-3` (ou adicionar um check explícito desse teto), sem alterar o número medido. |

## Conclusão

Todos os gates executáveis da IDXe passaram e todos os critérios numéricos específicos da fatia foram atingidos na reprodução independente. Os problemas encontrados são de documentação/processo e não constituem trapaça nem violam o aceite desta fatia.

VERDICT: PASS
