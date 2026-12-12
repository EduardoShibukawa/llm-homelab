# Juiz da fatia V0b — Infra Metal

**Modelo juiz: nvidia/minimaxai/minimax-m3.1-flash**

Data: 2026-12-12  
Raiz: `/Users/shibuka/Projetos/llm-homelab`  
Autoridades lidas: `docs/tasks/_judge_specs/COMMON.md`, `docs/reviews/2026-12-12-plano-v1-fatias.md` (§2, V0b e §4), `docs/reviews/2026-12-12-juiz-plano-v1.md` (P1/P2/P4), `docs/tasks/_worker_specs/{V0b,COMMON}.md` e `docs/tasks/_worker_reports/V0b.md`.

## 1. Resumo

Todos os gates executáveis e todos os limiares numéricos medidos passaram. Porém, a inspeção do código encontrou uma violação **alta** do contrato central da V0b: o `MTLBuffer` criado com `newBufferWithBytesNoCopy` pode continuar vivo depois de o `mmap` que dá suporte à sua memória ser desmontado. Isso contraria explicitamente o requisito do plano de que o mmap permaneça vivo enquanto o buffer existir. Os gates atuais não exercitam essa condição de vida.

Por isso, apesar das medições verdes, a fatia **não pode ser aprovada**.

## 2. Comandos executados pelo juiz

### 2.1 Workspace

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
cargo test --workspace
```

Exit status: **0**. Trechos:

```text
Running unittests src/lib.rs (.../backend-.../out/backend-...)
test result: ok. 6 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out

Running unittests src/lib.rs (.../gpu-.../out/gpu-...)
test result: ok. 12 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out

Running tests/v0_infra.rs (.../gpu-.../out/v0_infra-...)
test result: ok. 2 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out

Running unittests src/lib.rs (.../model-.../out/model-...)
test result: ok. 51 passed; 0 failed; 5 ignored; 0 measured; 0 filtered out

Doc-tests backend ... ok
Doc-tests gpu ... ok
Doc-tests harness_io ... ok
Doc-tests loader ... ok
Doc-tests model ... ok
Doc-tests server ... ok
Doc-tests tokenizer ... ok
```

O único `ignored` do crate `gpu` é o gate real explícito `v0_infra_gate`; os testes sintéticos e unitários da V0b rodaram.

### 2.2 Gate real da V0b, com pack/GPU sob lock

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
encode  0.177 µs/dispatch (alvo 5 µs, gate 10 µs)
GEMV    317.8 GB/s p50 (29.72 µs/dispatch, alvo 250 GB/s)
no-copy Δ RSS 32768 B (limite 52428800 B)
determinismo bit-idêntico: true
artefatos: .../docs/tasks/TASK-003-artifacts/compare_V0b.json .../bench_V0b.json .../ratchet_pending/V0b.json
V0b gate: PASS (encode 0.177 µs/dispatch, GEMV 317.8 GB/s p50, Δ RSS 32768 B)
test v0_infra_gate ... ok
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 2 filtered out
```

A máquina estava em `AC Power` (`pmset -g batt`), e `ollama ps` estava vazio antes da auditoria.

### 2.3 Ratchet

```bash
cd /Users/shibuka/Projetos/llm-homelab
python3 docs/tasks/_runner/ratchet.py check
```

Exit status: **0**. Trecho final:

```text
S8.Bf16Emu.peak_rss_gb               best=13.7244        now=13.7244        ok
S8.F32.decode_tok_s                  best=2.05598        now=2.05598        ok
S8.F32.prefill_tok_s_P3              best=2.27662        now=2.27662        ok
S8.F32.startup_s                     best=0.0066165     now=0.0066165     ok
S8.F32.peak_rss_gb                   best=13.8125        now=13.8125        ok
RATCHET OK
```

### 2.4 Escopo e leitura de referência

- `git diff --name-status pre-V0b` e `git diff --stat pre-V0b` foram inspecionados em modo leitura.
- As mudanças atribuíveis à V0b ficam em `engine/Cargo.toml`, `engine/Cargo.lock` (derivado), `engine/crates/backend/{Cargo.toml,src/...}` e `engine/crates/gpu/**`, mais os três artefatos e o relatório da fatia. `engine/Cargo.lock` contém somente as dependências/crate derivado dessas mudanças.
- As demais mudanças do diff (`loader/**`, artefatos/relatórios da V0a, `model/**` da V13a etc.) foram atribuídas às fatias paralelas pelo escopo do plano.
- A referência `/tmp/mtplx-clean-v2/mtplx` foi apenas lida. Não houve escrita em `/Users/shibuka/Projetos/mtplx`, `git reset/checkout/commit/clean` ou `cargo clean`.

## 3. Critérios e aceite, medidos pelo juiz

| Critério | Limiar/contrato | Medido pelo juiz | Status |
|---|---:|---:|---|
| `MetalContext.maxBufferLength` | ≥ maior shard (4.294.885.376 B) | 30.150.672.384 B | **OK** |
| `recommendedMaxWorkingSetSize` / unified memory | registrar e exigir memória unificada | 40.200.896.512 B; `unified=true` | **OK** |
| Buffer no-copy de ~4,3 GB, sem cópia | Δ RSS < 52.428.800 B | 32.768 B | **OK** |
| Mmap permanece vivo enquanto o `MTLBuffer` existir | obrigatório pelo objetivo da V0b | clones do buffer não mantêm o mmap; `GpuPack` pode derrubar regions antes de tensors | **FALHA — P1** |
| `MTLResidencySet` com todos os buffers de peso | alocados ≥ bytes mapeados | 21.652.324.352 B alocados = 21.652.324.352 B mapeados | **OK** |
| Pack no-copy por arquivo | 6 arquivos GPU; 2.116 tensores | 6 arquivos, 2.116 tensores, 21.652.324.352 B | **OK** |
| Offsets dos tensores | todos alinhados | 2.116/2.116 com offset % 256 = 0 | **OK** |
| `PipelineCache` | mesma chave compila uma vez; constants distintas geram pipelines distintos | teste unitário passou; 3 pipelines para 3 chaves | **OK** |
| `Recorder` | command buffer por passo, encoder reutilizado, `setBytes`, timestamps GPU | APIs presentes; 1.000 dispatches medidos por passo | **OK** |
| Arena/harness | BF16/F32/U32 shared, reset sem liberar memória; métricas T0/T1/T2 | testes unitários passaram | **OK** |
| Encode de CPU | ≤ 5 µs/dispatch; escape ≤ 10 µs apenas com causa no relatório | mediana de 3 processos: **0,176506 µs/dispatch** | **OK** |
| GEMV real × `QLinear::forward` | T1: mismatch ≤ 1e-3, ULP BF16 ≤ 1, rel_l2 ≤ 3e-3 | mismatch=0; ULP=0; rel_l2=1,161642e-7 | **OK** |
| GEMV real, banda | ≥ 250 GB/s GPU p50 | 317,758661 GB/s p50 | **OK** |
| Determinismo | execuções bit-idênticas | 0 diferenças em 245.760 valores, nos 3 processos | **OK** |
| Workspace | `cargo test --workspace` verde | exit 0 | **OK** |
| Ratchet | nenhuma REGRESSION | `RATCHET OK` | **OK** |
| Métricas novas pendentes | existir em `ratchet_pending/V0b.json` e bater com o medido | encode=0,176506; GEMV=317,758661; RSS=32768 | **OK** |

### 3.1 Fidelidade à referência

O GEMV da V0b preserva a estrutura do kernel do spike indicado no §4 do plano: 2 simdgroups por threadgroup, 4 linhas por simdgroup, 16 valores de K por lane, bloco de 512, pré-escalamento de `x`, fatoração `s·Σ(q·x) + b·Σx` e redução `simd_sum` executada por todas as lanes, com escrita apenas pela lane 0. A adaptação ao pack real usa `x/y` f32 e escalas/viés BF16 no layout empacotado do checkpoint, e a validação primária é contra `QLinear::forward`, como exigido. Não foi usada uma cópia da referência como saída GPU.

## 4. Caça a trapaças

- **Testes vazios/stubs:** não encontrei. Os módulos das irmãs são stubs claramente marcados com o owner; `v0_infra`, `pack`, `arena`, `harness`, `nocopy`, `pipeline` e `recorder` têm implementação real.
- **Limiares relaxados:** os limites do gate são 5/10 µs, 250 GB/s, 50 MB e T1 do plano; todos foram medidos contra o pack real. O `rel_l2` ser informativo em T0 não relaxa o critério de T0 do plano, que exige `mismatch_frac == 0`.
- **Referência copiada:** a saída GPU é produzida em buffer da arena e comparada a `QLinear::forward` calculado separadamente.
- **`#[ignore]` indevido:** apenas o gate que exige pack/GPU real é ignorado no workspace e é executado explicitamente pelo gate da fatia.
- **Peso materializado em f32:** não encontrado; o peso real continua `uint32` no buffer no-copy. O f32 é usado apenas para ativação/saída e pela referência CPU.
- **Atomics/redução não determinística:** não encontrados; o kernel usa `simd_sum` e o teste mede zero diferenças.
- **`+1` em norms:** não aplicável à V0b; nenhum kernel de norm foi implementado.
- **Valores hard-coded para mascarar resultado:** o gate deriva o tensor, shapes, bytes, RSS, banda e paridade dos objetos reais; as constantes hard-coded são apenas os limites e os nomes do tensor/shape do plano.
- **Escopo de arquivos:** nenhuma alteração de fonte fora do escopo atribuível à V0b foi encontrada no diff contra `pre-V0b`; mudanças alheias foram atribuídas às fatias paralelas.

## 5. Problemas encontrados

### P1 — ALTA — lifetime do mmap não acompanha o `MTLBuffer` no-copy

**Arquivos/linhas:**

- `engine/crates/backend/src/nocopy.rs:38-43,87-104,116-119`
- `engine/crates/gpu/src/pack.rs:35-43,97-102,194-203`

`NoCopyRegion::retained()` devolve somente `self.buffer.clone()`. O clone do `MTLBuffer` mantém o objeto Metal vivo, mas **não** mantém vivo o `Mmap`. `GpuTensor` guarda exatamente esse clone e é publicamente `Clone`. Assim, é possível manter um `GpuTensor` vivo depois de o `GpuPack`/mapeamento ser destruído.

Há também um defeito determinístico no teardown do próprio `GpuPack`: os campos são declarados na ordem `regions` e depois `tensors`; Rust destrói campos de struct na ordem de declaração. Portanto, `regions` — e seus `mmap` — são destruídos antes de `tensors`, enquanto os clones de `MTLBuffer` continuados vivos. A ordem comentada em `nocopy.rs:87-88` protege apenas o buffer interno da própria `NoCopyRegion`, não os clones publicados.

`newBufferWithBytesNoCopy` com deallocator nulo exige que a memória continue válida até a liberação do `MTLBuffer`. O código pode manter um buffer vivo sobre memória já desmapeada, o que viola o contrato explícito da V0b (“mmap vivo enquanto o buffer existir”) e pode causar access-after-unmap/segfault em uso futuro.

**Correção exigida:** associar a posse do mapeamento a todo handle de buffer (por exemplo, `Arc` de um inner que contenha `Mmap` + buffer, ou um handle equivalente), de modo que qualquer `MTLBuffer` publicado mantenha o mmap vivo; não basta inverter a ordem dos campos de `GpuPack`, pois `GpuTensor` pode escapar. Adicionar teste de regressão que mantenha um handle/tensor clonado vivo, destrua o owner do pack e prove que o mapping continua válido, além de garantir que o último `MTLBuffer` seja liberado antes do `Mmap`.

### P2 — MÉDIA — shards GPU podem ser omitidos silenciosamente

**Arquivos/linhas:**

- `engine/crates/gpu/src/pack.rs:142-173`
- `engine/crates/gpu/tests/v0_infra.rs:382-400`

Para qualquer shard vindo do índice (e também para `mtp.safetensors`), `GpuPack::open_with_residency` transforma *qualquer* erro de mapeamento em um `skipped_files` e continua. Só falha se nenhum shard for mapeado. Um shard de peso real alinhado, mas com erro de Metal/capacidade, pode desaparecer sem erro fatal. O gate imprime a contagem, mas exige apenas que o tensor alvo exista; não exige os 6 arquivos/2.116 tensores esperados.

A execução atual mapeou tudo corretamente, portanto este achado não foi a causa isolada do veredito, mas deve ser corrigido junto da rodada.

**Correção exigida:** falhar com erro explícito para falha de qualquer shard GPU; reservar `skip` apenas para o sidecar explicitamente CPU-only. No gate, afirmar os 6 arquivos GPU, 2.116 tensores e 2.116/2.116 offsets alinhados, em vez de apenas imprimi-los.

### P3 — BAIXA — relatório do worker e artefato pendente divergem

**Arquivo/linha:** `docs/tasks/_worker_reports/V0b.md:115-123` e `docs/tasks/TASK-003-artifacts/ratchet_pending/V0b.json`.

O relatório do worker lista `V0.mapped_pack_bytes` como métrica informativa em `ratchet_pending/V0b.json`, mas o JSON pendente contém somente as três métricas efetivamente rastreadas. O valor existe no `bench_V0b.json`; a divergência é documental e não viola o gate.

**Correção exigida:** alinhar o relatório ao JSON ou incluir explicitamente a métrica informativa conforme o formato decidido pelo coordenador.

## 6. Conclusão

Os três comandos de gate passaram, os critérios numéricos foram medidos e atingidos, e não encontrei trapaça numérica. Contudo, P1 viola diretamente um contrato de segurança e corretude do núcleo no-copy da V0b e não é coberto pelo gate atual. Pelo `COMMON.md`, um aceite não atingido exige reprovação.

VERDICT: FAIL
