# Worker V0b — Infra Metal: device, buffers no-copy, pipeline cache, recorder, harness GPU × CPU

**Status: PASS**
**Modelo worker: nvidia/stepfun-ai/step-5-preview**
Data: 2026-12-12 · Máquina: M3 Max, na tomada (AC), ociosa. Tudo que toca pack/GPU rodou sob `lockf -k /tmp/llmh-pack.lock` e em `--release`.

---

## 1. Escopo entregue (plano V1, fatia V0b)

### 1.1 `engine/crates/backend` — novos módulos

| Arquivo | Conteúdo |
|---|---|
| `src/metal.rs` (alterado) | `MetalContext` com `max_buffer_length`, `recommended_max_working_set_size`, `has_unified_memory`, `ensure_buffer_capacity` (falha cedo e com mensagem clara em vez de estourar dentro do Metal), `new_residency_set`, `command_buffer`, `buffer_zeros_private`, `DispatchShape` (grade/threadgroup explícitos). Mantidas as APIs antigas (`buffer_from_bytes`, `compile_library`, `Pipeline`). |
| `src/nocopy.rs` (novo) | `NoCopyRegion`: mmap do shard + `newBufferWithBytesNoCopy` (um buffer **por arquivo**, `deallocator` nulo, `StorageModeShared`), com o mmap vivo enquanto o buffer existe (ordem de drop: buffer antes do mmap). Valida alinhamento de ponteiro e tamanho (múltiplos da página, 16 KiB), `maxBufferLength` e devolve erro descritivo quando o arquivo não está alinhado — é o caso do `ngram-table.safetensors`, que fica só na CPU. `retained()` para views que sobrevivem ao borrow. |
| `src/pipeline.rs` (novo) | `PipelineCache`: MSL compilado **uma vez por processo** em um único `MTLLibrary`; `MTLComputePipelineState` cacheado por `(função, function constants)`. `ConstValue::{U32,I32,Bool}` com `setConstantValue:type:withName:`; `compiled_count()` para auditar. Teste unitário prova que a mesma chave compila 1× e que cada conjunto de constants vira um pipeline distinto. |
| `src/recorder.rs` (novo) | `Recorder`: **um command buffer por passo, um encoder reaproveitado**, `setBytes` para parâmetros pequenos, `dispatch()` que amarra `(buffer, offset)` + params + grade, `commit`/`wait`, `finish_encoding`, e `RecorderStats` (dispatches, `encode_ns`, `set_buffer/set_bytes`, `command_buffers`) + `encode_us_per_dispatch()`. `gpu_seconds()` lê `GPUStartTime`/`GPUEndTime` depois do `wait`, separando custo de host de custo de GPU. `begin_step()` recusa começar um passo com o anterior não completado. |
| `src/lib.rs` (alterado) | `pub mod metal/nocopy/pipeline/recorder` + reexports. |
| `Cargo.toml` (alterado) | `libc`, `memmap2`, features de `objc2-metal`: `MTLResidencySet`, `MTLAllocation`, `MTLFunctionConstantValues`, `MTLDataType`. |

### 1.2 `engine/crates/gpu` — crate novo inteiro

- `src/lib.rs`: **todas** as linhas `pub mod` já reservadas (correção P1 do juiz JV1): as 17 fatias irmãs + `k_qmv_wide` (V8a), `prefill` (V12) e `k_fused` (V11b), cada stub com o dono no comentário; `kernels/<mesmo nome>.metal` vazios correspondentes. Nenhuma fatia irmã precisa editar `lib.rs`.
- `src/pack.rs`: `GpuPack`/`GpuTensor` — nome do tensor → `(buffer, offset, shape, dtype)`; um `NoCopyRegion` por arquivo, `mtp.safetensors` incluído fora do índice, `ngram-table.safetensors` tratado como CPU-only e **ignorado** com aviso (não é múltiplo da página). Cabeçalhos lidos com `pread` (o pack é mapeado só uma vez, sem o mmap duplicado do `loader::Pack`). Helpers: `tensor`, `tensor_names`, `tensors`, `region`, `regions`, `files`, `skipped_files`, `mapped_bytes`, `first_unaligned_error(alignment)`, `largest_mappable_shard`.
- `src/arena.rs`: `Arena` de ativações (`bf16`/`f32`/`u32`, `StorageModeShared`) com alocação *bump* alinhada a 256 B, `reset()` sem devolver memória à GPU, e `BufView` (offset/elementos/leituras e escritas tipadas).
- `src/harness.rs`: `Tier` (`T0`, `T1`, `T1_TRANSCENDENTAL`, `T2(limite)`), `compare()` e `metrics()` produzindo exatamente as linhas JSON do plano (`{"test","tensor","tier","mismatch_frac","max_ulp_bf16","rel_l2","max_abs","pass"}`), `bf16_bits`/`bf16_to_f32`/`ulp_distance`, `all_pass`, `write_compare_json`/`write_json`.
- `src/v0_infra.rs` + `kernels/v0_infra.metal`: `v0_noop` (custo marginal de encode), `v0_scale_f32` (T0), `v0_gemv_4bit` (o GEMV 4-bit do spike, adaptado ao pack: ativação f32, escalas/viés BF16 lidos como pares de `uint32` — sem cópia e sem conversão — e saída f32) e `v0_gemv_naive` (caminho de referência lento, um thread por linha). Wrappers recebem `&BufView` e `&GpuTensor` de propósito: são eles que sabem o offset no buffer.
- `tests/v0_infra.rs`: o gate (detalhe no §3).

### 1.3 Esqueleto

`engine/Cargo.toml` passa a ter `crates/gpu` como membro; `engine/crates/gpu/src/{blk_*,k_*,metal_engine,mtp,prefill,spec,verify}.rs` e os `.metal` correspondentes são stubs com o dono.

---

## 2. Comandos do gate (executados na íntegra)

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
cargo test --workspace                                   # 132 passed, 0 failed
export LLMH_PACK=$HOME/.cache/llm-homelab/pack-aligned LLMH_DUMPS=$HOME/.cache/llm-homelab/dumps/v2
lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test v0_infra -- --ignored --nocapture
cd .. && python3 docs/tasks/_runner/ratchet.py check     # RATCHET OK
```

Saída final (últimas linhas):

```
=== V0b gate (N = 3 processos, mediana) ===
encode  0.203 µs/dispatch (alvo 5 µs, gate 10 µs)
GEMV    332.6 GB/s p50 (28.40 µs/dispatch, alvo 250 GB/s)
no-copy Δ RSS 32768 B (limite 52428800 B)
determinismo bit-idêntico: true
V0b gate: PASS (encode 0.203 µs/dispatch, GEMV 332.6 GB/s p50, Δ RSS 32768 B)
test v0_infra_gate ... ok
```

Por processo (`bench_V0b.json` → `runs`), mediana dos 3:

| proc | encode µs/dispatch | GEMV GB/s p50 |
|---|---:|---:|
| 0 | 0,203 | 332,6 |
| 1 | 0,211 | 342,4 |
| 2 | 0,185 | 319,5 |
| **mediana** | **0,203** | **332,6** |

Detalhe de um dos processos (os três são equivalentes):

```
no-copy probe: model-00002-of-00005.safetensors (4294885376 B)
no-copy RSS: before=12 MiB after=12 MiB delta=32 KiB (limite 51200 KiB) -> OK
residency set: 21652324352 B alocados (20.17 GiB de pack residente)
pack map: 6 arquivos, 2116 tensores, 21652324352 B mapeados, 2116 offsets % 256 == 0, 1 pulados
encode (a) trivial: 1000 dispatches, 0.203 µs/dispatch, GPU 2.765 µs/dispatch
encode (b) GEMV 8 args: 0.347 µs/dispatch, GPU 9.999 µs/dispatch
GEMV cadeia (30 tensores x 21 reps): 0.852 ms/cadeia, 28.40 µs/dispatch, 332.6 GB/s p50 (317.6 mín.)
GEMV 1 tensor x 1000: 17.03 µs/dispatch, 554.6 GB/s
determinismo: A vs B (buffers distintos) = 0 diferenças, A vs C (mesmo buffer) = 0 diferenças, de 245760 valores
paridade: ...in_proj_qkv (N=8192, K=2048, q4/g64) tier=T1 mismatch_frac=0.000e0 max_ulp_bf16=0 rel_l2=1.162e-7 pass=true
paridade: ...in_proj_qkv (N=8192, K=2048, q4/g64) — caminho lento tier=T0 mismatch_frac=0.000e0 max_ulp_bf16=0 rel_l2=4.145e-8 pass=true
paridade: activation tier=T0 mismatch_frac=0.000e0 max_ulp_bf16=0 rel_l2=0.000e0 pass=true
```

---

## 3. O que o teste verifica

1. `MetalContext`: `maxBufferLength = 30.150.672.384 B` (28,1 GiB) ≥ maior shard (4.294.885.376 B); `recommendedMaxWorkingSetSize = 40.200.896.512 B`; memória unificada.
2. **No-copy sem cópia**: probe no maior shard mapeável (4,29 GB), `ru_maxrss` antes/depois da chamada do Metal — Δ **32–48 KiB** para um buffer de 4,29 GB (limite 50 MB). Só os primeiros 64 bytes são lidos (comparados com o arquivo) para provar que o mapeamento é o arquivo.
3. **Pack mapeado**: 6 arquivos, **2.116 tensores** (2.058 do tronco + 58 da MTP — bate com a errata P4 do juiz), 21.652.324.352 B (20,17 GiB) mapeados, **2.116/2.116 offsets % 256 == 0**, 1 pulado (`ngram-table.safetensors`, CPU-only).
4. **`MTLResidencySet`**: criado e `requestResidency`+`commit`; `allocatedSize() = 21.652.324.352 B`, ou seja, todos os buffers de peso foram adicionados e ficaram residentes.
5. **Encode de host**: 1.000 dispatches de kernel trivial em um command buffer → **0,203 µs/dispatch** (alvo 5 µs do marco V-M0; gate de 10 µs do juiz JV1 P2) — 106× melhor que os 21,5 µs/dispatch do spike. Com os 8 argumentos reais do GEMV e grade mínima: 0,343 µs/dispatch. GPU por dispatch (trivial): 2,77 µs — piso do timestamp, não do kernel.
6. **GEMV real**: cadeia de 30 tensores `linear_attn.in_proj_qkv` (só as camadas GDN têm esse tensor), dados distintos, ~283 MB de footprint, 21 cadeias cronometradas por processo + 2 de aquecimento. **332,6 GB/s p50** (mín. 317,6; alvo 250 GB/s). Um único tensor repetido 1.000×: 16,9 µs/dispatch, 559,0 GB/s (limite superior, cache-friendly).
7. **Paridade GPU × oráculo CPU** (`QLinear::forward`, entrada real do P3):
   - GEMV do spike, tier **T1**: `mismatch_frac = 0`, `max_ulp_bf16 = 0`, `rel_l2 = 1,16e-7` — bit-idêntico em BF16;
   - caminho lento, tier **T0**: `mismatch_frac = 0`, `max_ulp_bf16 = 0`, `rel_l2 = 4,14e-8`;
   - `scale_f32`, tier **T0**: exato.
8. **Determinismo**: três corridas (A e C no mesmo buffer, B em outro): 0 diferenças bit a bit em 245.760 valores.

---

## 4. Protocolo de tempo e por que ele não é decoração

A primeira medição, com o pack frio no page cache, deu **246 GB/s**; com o pack quente, **335 GB/s**. O gate passou a usar o protocolo do plano V1 §2 (**N = 3 processos, mediana**): o processo pai sobe 3 filhos, cada um com 2 cadeias de aquecimento e 21 cronometradas, e a mediana é o que vale. Cada filho escreve um JSON em `/tmp` (`llmh-v0b-<pid>-<rep>.json`, removido depois). O pior δ de RSS entre processos é o usado no limite. O artefato guarda as três amostras em `runs`.

## 5. Três bugs encontrados e corrigidos (todos pegados por testes, não por leitura)

1. **`simd_sum` dentro de `if (lane == 0)`** — redução coletiva executada por uma única lane: resultado era só a contribuição dessa lane. Foi o que fez a paridade da V0b falhar com 3,45e31 de "saída". Corrigido: `simd_sum` corre em todas as lanes, só a *escrita* é condicionada. Comentário no MSL para ninguém repetir.
2. **`GpuPack` somava o offset errado** — os `data_offsets` do safetensors são relativos à área de dados (`8 + len(header)`); eu usava o valor cru, e todo tensor era lido deslocado. Detectado pelo par A/B com o caminho lento (certo) × spike (errado) sobre o **mesmo** tensor.
3. **API de offsets** — dois dispatches passeavam `offset = 0` no meio dos argumentos e sobrescreviam a ativação de entrada. Daí a decisão de os wrappers receberem `&BufView`/`&GpuTensor`: o offset é obtido do dono do buffer, não do call site. Um teste sintético de GEMV (64 × 512, sem pack) foi incluído para que esse tipo de regressão seja pego sem depender do pack.

## 6. Ratchet (não editei `docs/benchmarks/ratchet.json`)

`docs/tasks/TASK-003-artifacts/ratchet_pending/V0b.json` (merge pelo coordenador após o PASS do juiz):

| Métrica | Direção | Valor |
|---|---|---|
| `V0.dispatch_encode_us` | min | 0,203496 |
| `V0.gemv_spike_real_gbps` | max | 332,5674 |
| `V0.nocopy_rss_delta_bytes` | min | 32768 |
| `V0.mapped_pack_bytes` | (informativo) | 21.652.324.352 |

## 7. Desvios, dúvidas e notas para as fatias seguintes

- **TB/s vs. GB/s e a fórmula de banda**: GB/s conta bytes lidos por dispatch (peso + escalas + viés + ativação) divididos pelo tempo de GPU do command buffer inteiro (`GPUEndTime − GPUStartTime`), sobre a cadeia de 30 tensores. Está documentado em `bench_V0b.json`.
- **T0 × `rel_l2`**: defini `T0` como *idêntico depois de arredondar a BF16* (`mismatch_frac == 0` e `max_ulp_bf16 == 0`), com `rel_l2` apenas informativo. O plano escreve "mismatch_frac == 0", e exigir `rel_l2 == 0` reprovaria até o caminho que só difere por contração FMA (4e-8). Se o juiz preferir o critério estrito, é uma linha em `gpu/src/harness.rs`.
- **Ativação de entrada**: uso `P3/global_prefill_embed_out.npy[0]` (estado **estreito**, 2048). Os `layer_*_prefill_layer_in` são o estado **alargado** (8192 = 4 substreams × 2048) e não servem de entrada para `in_proj_qkv` — anotado no teste para a V5b/V7 não repetirem o erro.
- **Arena**: `BufView` é `Clone` e carrega `Retained<MTLBuffer>`; views apontam para o mesmo buffer com offsets diferentes. `Arena::reset()` só volta os cursores — a memória da GPU continua alocada.
- **Contrato exposto para as irmãs**: `backend::{MetalContext, NoCopyRegion, PipelineCache, PipelineKey, Recorder, DispatchShape, ConstValue}`, `gpu::{GpuPack, GpuTensor, Arena, BufView, harness::{Tier, compare, all_pass, bf16_bits, bf16_to_f32, ulp_distance}, pack, arena}`. `gpu::v0_infra` é da V0b; cada fatia inclui seu kernel com `include_str!("../kernels/<nome>.metal")`.
- **Para a V11a** (dono do `recorder.rs`): o caminho de encode já está em 0,18 µs/dispatch; o que sobra é argumento pré-resolvido por camada e `MTLIndirectCommandBuffer`, não refactor estrutura.
- **`ngram-table.safetensors`**: fica de fora do `GpuPack` (12.800.287.096 B, não múltiplo da página). A V6 continua lendo o sidecar pela CPU, como manda o plano — se um dia ele precisar de buffer de GPU, precisa de padding na V0a.
- Nada fora da minha lista foi editado (o `loader`/`model`/`server` que aparecem modificados no `git status` são de V0a e V13a, rodando em paralelo).