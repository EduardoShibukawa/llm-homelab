# Juiz da fatia V0b — Infra Metal

**Modelo juiz: nvidia/minimaxai/minimax-m3.1-flash**

Data: 2026-12-12  
Raiz: `/Users/shibuka/Projetos/llm-homelab`  
Autoridades lidas: `docs/tasks/_judge_specs/COMMON.md`, `docs/reviews/2026-12-12-plano-v1-fatias.md` (§2, V0b e §4), `docs/reviews/2026-12-12-juiz-plano-v1.md` (P1/P2/P4), `docs/tasks/_worker_specs/{V0b,COMMON}.md`, `docs/tasks/_worker_reports/V0b.md`, `docs/tasks/_judge_reports/V0b.attempt2.prev.md` e as Emendas E1/E2.

## 1. Resumo

A rodada de correção addresses os três achados do veredito anterior:

- **P1 (alta):** o lifetime do `mmap` agora acompanha o handle no-copy publicado por `GpuTensor` (`BufferHandle` + `Arc<RegionInner>`), com teste unitário e prova real de leitura CPU/GPU depois do drop do pack.
- **P2 (média):** falha ao mapear qualquer shard obrigatório agora é fatal; somente o sidecar explicitamente CPU-only pode ser pulado. O gate afirma completude e alinhamento do pack.
- **P3 (baixa):** `ratchet_pending/V0b.json` contém exatamente as três métricas rastreadas; `V0.mapped_pack_bytes` ficou informativa em `bench_V0b.json`, como declarado no relatório do worker.

Eu rodei novamente o workspace, o gate real com pack/GPU sob `lockf`, em `--release`, e o ratchet. Todos passaram. Os critérios numéricos foram medidos no meu run, e o `ratchet_pending/V0b.json` gerado pelo gate coincide com as medições. Não encontrei trapaça nem violação de escopo atribuível à V0b.

## 2. Comandos executados pelo juiz

### 2.1 Pré-condições

```bash
ollama ps
pmset -g batt
```

Saídas relevantes:

```text
NAME    ID    SIZE    PROCESSOR    CONTEXT    RUNNER    UNTIL
Now drawing from 'AC Power'
```

Não havia modelo local carregado; a máquina estava na tomada.

### 2.2 Workspace

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
cargo test --workspace
```

Exit status: **0**. Trechos:

```text
Running unittests src/lib.rs (.../backend-.../out/backend-...)
test result: ok. 10 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out

Running unittests src/lib.rs (.../gpu-.../out/gpu-...)
test result: ok. 14 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out

Running tests/v0_infra.rs (.../gpu-.../out/v0_infra-...)
test result: ok. 2 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out

Running unittests src/lib.rs (.../model-.../out/model-...)
test result: ok. 56 passed; 0 failed; 5 ignored; 0 measured; 0 filtered out

Running tests/sampler.rs (.../model-.../out/sampler-...)
test result: ok. 16 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out

Doc-tests backend ... ok
Doc-tests gpu ... ok
Doc-tests harness_io ... ok
Doc-tests loader ... ok
Doc-tests model ... ok
Doc-tests server ... ok
Doc-tests tokenizer ... ok
```

O único `ignored` do crate `gpu` é `v0_infra_gate`, o gate real que exige pack/GPU/dumps; ele foi executado explicitamente abaixo. Os testes sintéticos e unitários da V0b rodaram no workspace.

### 2.3 Gate real da V0b, com pack/GPU sob lock

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
export LLMH_PACK="$HOME/.cache/llm-homelab/pack-aligned" \
       LLMH_DUMPS="$HOME/.cache/llm-homelab/dumps/v2"
lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu \
  --test v0_infra -- --ignored --nocapture
```

Exit status: **0**. Saída final medida pelo próprio juiz:

```text
=== V0b gate (N = 3 processos, mediana) ===
encode  0.207 µs/dispatch (alvo 5 µs, gate 10 µs)
GEMV    341.8 GB/s p50 (27.64 µs/dispatch, alvo 250 GB/s)
no-copy Δ RSS 32768 B (limite 52428800 B)
determinismo bit-idêntico: true
lifetime: tensor mtp.layers.0.self_attn.q_proj.weight sobrevive ao drop do dono do mmap (8388608 B, bytes == arquivo, leitura GPU ok)
artefatos: .../docs/tasks/TASK-003-artifacts/compare_V0b.json .../bench_V0b.json .../ratchet_pending/V0b.json
V0b gate: PASS (encode 0.207 µs/dispatch, GEMV 341.8 GB/s p50, Δ RSS 32768 B)
test v0_infra_gate ... ok

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 2 filtered out
```

Evidências por processo:

```text
device: Apple M3 Max maxBufferLength=28753 MiB recommendedMaxWorkingSetSize=38338 MiB unified=true
no-copy probe: model-00002-of-00005.safetensors (4294885376 B)
no-copy RSS: before=12 MiB after=12 MiB delta=32 KiB (limite 51200 KiB) -> OK
residency set: 21652324352 B alocados (20.17 GiB de pack residente)
pack map: 6 arquivos, 2116 tensores, 21652324352 B mapeados, 2116 offsets % 256 == 0, 1 pulados
pack completo: 2058 tensores no índice, 2116 mapeados, 0 faltando, 1 pulado(s) só de CPU
lifetime: tensor mtp.layers.0.self_attn.q_proj.weight sobreviveu ao drop do pack (bytes == arquivo: true, 8388608 B)
paridade: mtp.layers.0.self_attn.q_proj (g32, dono do mmap destruído antes do dispatch) tier=T1 mismatch_frac=1.221e-4 max_ulp_bf16=1 rel_l2=1.639e-7 pass=true
determinismo: A vs B (buffers distintos) = 0 diferenças, A vs C (mesmo buffer) = 0 diferenças, de 245760 valores
```

### 2.4 Ratchet

```bash
cd /Users/shibuka/Projetos/llm-homelab
python3 docs/tasks/_runner/ratchet.py check
```

Exit status: **0**. Trecho final:

```text
S8.F32.decode_tok_s                  best=2.05598        now=2.05598        ok
S8.F32.prefill_tok_s_P3              best=2.27662        now=2.27662        ok
S8.F32.startup_s                     best=0.0066165     now=0.0066165     ok
S8.F32.peak_rss_gb                   best=13.8125        now=13.8125        ok
RATCHET OK
```

### 2.5 Escopo, artefatos e referência

- `git diff --name-status pre-V0b` e `git diff --stat pre-V0b` foram inspecionados em modo leitura.
- As mudanças de código atribuíveis à rodada de correção da V0b ficam em `engine/crates/backend/src/{lib,nocopy}.rs`, `engine/crates/gpu/src/{lib,pack}.rs` e `engine/crates/gpu/tests/v0_infra.rs`, todos na lista editável da V0b; os três artefatos e o relatório do worker também foram atualizados.
- As mudanças em `engine/crates/model/**`, `capture_mtp/**`, `compare_S3b/S5a/S5b/S9.json` e as três métricas S9 em `docs/benchmarks/ratchet.json` pertencem às fatias paralelas S9/V13a, conforme o escopo dos planos. A V0b não editou `docs/benchmarks/ratchet.json`.
- Não houve commit/reset/checkout/stash/rebase/clean, `cargo clean` ou escrita em `/Users/shibuka/Projetos/mtplx`.

## 3. Critérios e aceite, medidos pelo juiz

| Critério | Limiar/contrato | Medido pelo juiz | Status |
|---|---:|---:|---|
| `MetalContext.maxBufferLength` | ≥ maior shard (4.294.885.376 B) | 30.150.672.384 B | **OK** |
| `recommendedMaxWorkingSetSize` / unified memory | registrar e exigir memória unificada | 40.200.896.512 B; `unified=true` | **OK** |
| Buffer no-copy de ~4,3 GB, sem cópia | Δ RSS < 52.428.800 B | 32.768 B | **OK** |
| Mmap permanece vivo enquanto o `MTLBuffer` publicado existir | obrigatório pelo objetivo da V0b | `BufferHandle` contém o `Arc<RegionInner>`; `RegionInner` contém `buffer` antes de `mmap`; handle/tensor escaparam do pack e continuaram legíveis na CPU e na GPU | **OK** |
| `MTLResidencySet` com todos os buffers de peso | alocados ≥ bytes mapeados | 21.652.324.352 B alocados = 21.652.324.352 B mapeados | **OK** |
| Pack no-copy por arquivo | 6 arquivos GPU | 6 arquivos: cinco shards do tronco + `mtp.safetensors` | **OK** |
| Completude do pack | 2.058 tensores do índice + 58 MTP; nenhum peso faltando | 2.058 no índice, 2.116 mapeados, 0 faltando | **OK** |
| Offsets dos tensores | todos alinhados | 2.116/2.116 com offset % 256 = 0 | **OK** |
| Skip de shard | apenas CPU-only | somente `ngram-table.safetensors`; `skipped_non_cpu_only=[]` | **OK** |
| `PipelineCache` | mesma chave compila uma vez; constants distintas geram pipelines distintos | teste unitário passou; mesma chave 1× e três chaves distintas em três pipelines | **OK** |
| `Recorder` | command buffer por passo, encoder reutilizado, `setBytes`, timestamps GPU | APIs presentes; 1.000 dispatches medidos por passo | **OK** |
| Arena/harness | BF16/F32 shared, reset sem liberar memória; métricas T0/T1/T2 | testes unitários passaram | **OK** |
| Encode de CPU | ≤ 5 µs/dispatch; escape ≤ 10 µs apenas com causa no relatório | mediana de 3 processos: **0,206993 µs/dispatch** | **OK** |
| GEMV real × `QLinear::forward` | T1: mismatch ≤ 1e-3, ULP BF16 ≤ 1, rel_l2 ≤ 3e-3 | mismatch=0; ULP=0; rel_l2=1,161642e-7 | **OK** |
| GEMV real, banda | ≥ 250 GB/s GPU p50 | 341,759446 GB/s p50 | **OK** |
| Determinismo | execuções bit-idênticas | 0 diferenças em 245.760 valores, nos 3 processos | **OK** |
| Workspace | `cargo test --workspace` verde | exit 0 | **OK** |
| Ratchet | nenhuma REGRESSION | `RATCHET OK` | **OK** |
| Métricas novas pendentes | existir em `ratchet_pending/V0b.json` e bater com o medido | encode=0,206993; GEMV=341,759446; RSS=32768 | **OK** |

## 4. Fidelidade à referência

A linha da V0b na §4 do plano aponta para o kernel GEMV do spike (`spike/phase_minus_1/shared/gemv_4bit.metal`), e o V0b não tem uma linha MTPLX específica na §4. Comparei a implementação com o kernel indicado: foram preservados 2 simdgroups por threadgroup, 4 linhas por simdgroup, 16 valores de K por lane, bloco de 512, pré-escalamento de `x`, fatoração `s·Σ(q·x) + b·Σx`, redução `simd_sum` por todas as lanes e escrita somente pela lane 0.

A adaptação ao pack real usa `x/y` f32 e escalas/viés BF16 no layout empacotado do checkpoint. A validação primária é contra `QLinear::forward`, como exigido; a saída GPU não é uma cópia da referência. O tensor de prova da MTP usa grupo 32 e também passou em T1.

## 5. Caça a trapaças

- **Testes vazios/stubs:** não encontrei no escopo da V0b. Os módulos das irmãs são stubs claramente marcados; `v0_infra`, `pack`, `arena`, `harness`, `nocopy`, `pipeline` e `recorder` têm implementação real.
- **Limiares relaxados:** os limites efetivamente aplicados são 5/10 µs, 250 GB/s, 50 MB e T1 do plano; todos foram medidos contra o pack real.
- **Referência copiada:** a GPU escreve em buffer da arena e o resultado é comparado ao `QLinear::forward` calculado separadamente.
- **`#[ignore]` indevido:** apenas o gate que exige pack/GPU real é ignorado no workspace e foi executado explicitamente sob lock.
- **Peso materializado em f32:** não encontrado; o peso real continua `uint32` no buffer no-copy. O f32 é usado apenas para ativação/saída e pela referência CPU, sem materialização >64 MB.
- **Atomics/redução não determinística:** não encontrados; o kernel usa `simd_sum` e o teste mede zero diferenças.
- **`+1` em norms:** não aplicável à V0b; nenhum kernel de norm foi implementado.
- **Valores hard-coded para mascarar resultado:** o gate deriva shapes, bytes, RSS, banda e paridade dos objetos reais; as constantes hard-coded são apenas limites e nomes de tensor/shape previstos no plano.
- **Escopo de arquivos:** nenhuma alteração de fonte fora do escopo atribuível à V0b foi encontrada no diff contra `pre-V0b`; mudanças alheias foram atribuídas às fatias paralelas.

## 6. Achados da rodada anterior

| Achado anterior | Verificação nesta rodada | Status |
|---|---|---|
| P1 — lifetime do mmap não acompanhava o `MTLBuffer` | `BufferHandle`/`Arc<RegionInner>` corrigem o caminho publicado por `GpuTensor`; `published_handle_outlives_the_region`, `cloned_tensor_outlives_the_pack` e o gate real pós-drop passaram | **CORRIGIDO** |
| P2 — shard GPU omitido silenciosamente | shard obrigatório falho aborta; skip limitado a `ngram-table.safetensors`; teste `required_shard_failure_is_fatal` e asserções de completude passaram | **CORRIGIDO** |
| P3 — relatório × ratchet pendente divergentes | pendente contém as três métricas rastreadas; bytes mapeados é informativa no bench | **CORRIGIDO** |

## 7. Problemas encontrados

Nenhum problema bloqueante ou violação de aceite atribuível à V0b foi encontrado. Não há correção exigida para esta rodada.

## 8. Conclusão

Todos os gates foram executados pelo juiz e passaram, todos os critérios numéricos foram medidos e atingidos, o ratchet não contém REGRESSION, as correções P1/P2/P3 foram verificadas no código e em testes, e não foi encontrada trapaça. A fatia V0b pode ser aprovada.

VERDICT: PASS
