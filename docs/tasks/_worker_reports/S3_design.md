# S3 Design (Read-Only) — Asymmetric `u8` KV Quant (`GROUP=16`, `1.25 B/elem`) → `kl_mean <= 0.005`

Slice de design. Nenhum arquivo de código foi editado; nada foi compilado; GPU/`serve` intocados.

## 0. Estado atual confirmado (HEAD `80e354c` / `bb7eeed`)

Dois caminhos de KV int8 coexistem:

| Caminho | Tipo | Grupo | Escala | Footprint | Uso |
|---|---|---|---|---|---|
| **Verify / token-a-token** | `KvCacheInt8` (`k_attn.rs:1215`) | **8** | `max_abs/127` f16, `rint` | **1.25 B/elem** | decode single-session (`8K int8 = 92.4 tok/s`) |
| **Batch / paged** | `PagedKvInt8Layer` (`paged_kv.rs:567`) | **32** | `max_abs/127` f16 (`quantize_i8_group32_f16`) | 1.0625 B/elem | multi-agente (`LLMH_PAGED_KV=1`) |

- `kl_mean = 0.0129` é medido no caminho verify (symmetric i8 group-8, escala f16).
- Kernels verify: `k_kv_append_i8`, `k_sdpa_vector_i8`, `k_attn_sparse_2pass_1_i8` (`k_attn.metal:1615–2057`), com `KVI8_GROUP = 8`, `KVI8_DIMS_PER_LANE = 8`, 32 lanes/cabeça.
- `KvCacheInt8.keys/values` já são `loader::DType::U8` (`k_attn.rs:1262,1270`) — os `i8` assinados são reinterpretados como bytes `u8`; só as escalas são `F16`.

---

## 1. Asymmetric `u8` `GROUP=16` — matemática exata

### 1.1 Quantização (idêntica CPU `kv_quant.rs` ↔ GPU `k_attn.metal`)

Por grupo de 16 elementos:

```
vmin   = min(x[0..15])
vmax   = max(x[0..15])
scale  = (vmax - vmin) / 255.0            // armazenado f16
min    = vmin                              // armazenado f16
q_u8[i] = rint((x[i] - vmin) / scale)      // round-ties-even (Metal `rint`), clamp [0,255]
x_hat[i] = scale * q_u8[i] + min           // dequant
```

### 1.2 Dot product — decomposição e a observação que elimina o `min` de K

```
q · K_hat = Σ_g [ scale_g · (q_g · K_u8_g) + min_g · sum(q_g) ]
          onde  sum(q_g) = Σ_{d∈g} q[d]   (16 termos, pré-computado 1× por (cabeça, grupo) ANTES do loop de tokens)
```

**Observação chave:** o termo `Σ_g min_g · sum(q_g)` **não depende do token t** (depende só de `q` e do `min` por grupo de K). Ele soma uma **constante C** a todo `score(t)`. Sob softmax — inclusive o online-softmax com `running_max` — uma constante some exatamente (`exp(score + C − (max+C)) = exp(score − max)`). Logo **o `min` do lado K é descartado**:

```
score = Σ_g scale_g · (q_g · K_u8_g)     // estrutura idêntica ao kernel simétrico atual
```

A única mudança no inner loop de K é: `scale = (vmax−vmin)/255` (em vez de `max_abs/127`) e ler `uchar4`/`uint2` (0..255) em vez de `char4`.

### 1.3 Lado V (o `min` NÃO cancela)

```
out[d] = Σ_t w_t · V_hat[t,d] / Σ_t w_t
       = scale_v,g · (Σ_t w_t · V_u8[t,d]) / running_sum  +  min_v,g
```

Inner loop de V acumula **cru** (`acc[d] += weight · V_u8[t,d]`), e **após** o loop:

```
out[d] = round_bf16( scale_v,g · (acc[d] · inv_sum) + min_v,g )
```

Isso **remove** um `FMUL` por elemento por token do inner loop de V (o `* v_scale` atual) e adiciona um `FMUL`+`FADD` por elemento de saída (256/cabeça) fora do loop — saldo **mais rápido**, não mais lento.

### 1.4 Footprint e layout de lanes

- Footprint K+V = `u8` (1 B) + `scale` f16 (2 B) + `min` f16 (2 B) por 16 elementos = `1 + 4/16` = **1.25 B/elem** — igual ao group-8 simétrico atual. ✓
- Lane layout **inalterado** (8 dims/lane, 32 lanes/cabeça). Com `GROUP=16`, `group_idx = dim0/16 = lane/2`: duas lanes vizinhas leem a **mesma** scale/min. Nenhuma redução cross-lane extra é necessária (o `simd_sum` de 32 lanes já forma o dot da cabeça inteira).

---

## 1b. Alternativa K-BF16 / V-i8 (fallback documentado, S3 §3 line 94)

- K permanece **BF16** (2 B/elem, exato — remove a fonte dominante de erro dos logits de atenção).
- V assimétrico `u8` `GROUP=16` (1.25 B/elem).
- Footprint = `(2 + 1.25)/2` = **1.625 B/elem** (vs 2.0 → só 1.23×, **falha** a meta de 1.25 B/elem).
- `kl_mean` esperado: bem abaixo de `0.0129` (K é o driver do KL; erro de V é amortecido pelo softmax). Estimativa realista **~0.001–0.003**, mas **precisa ser medido** com `scripts/quality_gate.py`.
- Trade-off: K continua ocupando metade do cache em BF16 (economia só ~23%), e a eliminação de dual-write só se aplica a V.

**Recomendação:** tentar o assimétrico `u8` `GROUP=16` (meta 1.25 B/elem) primeiro; se `kl_mean > 0.005`, cair para K-BF16/V-u8 e documentar o trade-off exato (como o plano S3 já prevê).

---

## 2. Eliminar dual-write é seguro agora? **NÃO** (isoladamente)

Confirmado por leitura do código:

1. `prefill.rs` grava **só BF16**: linhas `2610` e `2714` chamam `cache.append(...)` = `KvCacheGpu::append`; **nenhum** `KvCacheInt8::append` em `prefill.rs`. ✓
2. `MetalEngine::prefill()` (`metal_engine.rs:2841-2845`) chama `sync_qsa_cache_lengths()` (`:2802`), que — quando `ci8.len() != len` — lê `snapshot_kv_bytes(len)` do cache BF16 e re-quantiza o **prefixo inteiro** via `restore_from_bf16_bytes` (`:2807-2813`).
3. Decode (`blk_qsa.rs:524-528`) faz o **dual-write**: `self.cache.append` (BF16) **e** `ci8.append` (`k_kv_append_i8`) a cada token.
4. O cache BF16 é a **fonte de verdade portátil** para:
   - `capture_prefix_snapshot(include_kv=true)` → `snapshot_kv_bytes` (`metal_engine.rs:1133-1136`) — usada por `PREFIX_CACHE=exact` (overlap 95–98% em turno quente) e import/export de batch;
   - a re-quantização pós-prefill em `sync_qsa_cache_lengths`;
   - o restore de prompt divergente (`restore_prefix_snapshot` → `restore_from_bf16_bytes`, `metal_engine.rs:1189-1191`).

Portanto, remover **só** o write BF16 de decode deixaria o BF16 desatualizado para o próximo `snapshot_kv_bytes`/`restore_from_bf16_bytes`, corrompendo prefix reuse e a re-quant pós-prefill. **Não é seguro como mudança isolada.**

Para eliminar o dual-write com segurança, escolher **uma** de:
- **(A)** Tornar o cache `u8` autoritativo em modo quantizado: snapshot/restore do layout `u8` diretamente (`u8` K/V + scale + min — ainda mais compacto: 1.25 B/elem vs 2.0 do snapshot BF16), trocando `capture_prefix_snapshot`/`restore_prefix_snapshot` para snapshot nativo `u8` quando `LLMH_KV_DTYPE=u8`; então remover o append BF16 de decode. **Risco médio** (formato de snapshot + determinismo cross-prompt), mas encolhe o snapshot.
- **(B)** Manter BF16 como fonte de verdade de snapshot, mas gravar `u8` direto no prefill (`k_kv_append_u8`) para que `sync_qsa_cache_lengths` não re-quantize o prefixo inteiro (vira só `set_len`). Não elimina o BF16 de verdade (snapshots ainda precisam dele), só move a re-quant. **Valor baixo.**

**Recomendação:** desacoplar. Fazer o fix de **qualidade** (assimétrico `u8`) primeiro; adiar a remoção de dual-write para um passo seguinte como **(A)**. O append BF16 por token é barato (2 B/elem) e **não** é o gargalo — o R3 já alcançou `92.4 tok/s` **com** o dual-write ativo.

---

## 3. Lista mínima de mudanças (caminho mais rápido e de menor risco)

### Caminho primário — verify (assimétrico `u8` `GROUP=16`)

**`engine/crates/gpu/src/kv_quant.rs`**
- Adicionar `pub const KV_INT8_G16: usize = 16;`
- Adicionar `pub fn quantize_u8_group16_asym(input: &[f32]) -> (Vec<u8>, Vec<u16>, Vec<u16>)` → `(quants u8, scales f16-bits, mins f16-bits)`, `scale=(vmax−vmin)/255`, `min=vmin`, `q=rint((x−vmin)/scale).clamp(0,255)` (espelha `quantize_i8_group8_f16`, `:136-169`).
- Adicionar `dequantize_u8_group16_asym` + testes de roundtrip (espelham `:257-310`): zero-group, all-equal-group (vmax==vmin → scale 0, min vmin, q=0), outlier.
- Manter `KV_INT8_G8`/`quantize_i8_group8_f16` (fallback BF16-restore / testes existentes) até a migração do paged.

**`engine/crates/gpu/src/k_attn.rs`** (`KvCacheInt8`, `:1215-1526`)
- `:1237-1240` assert `head_dim % KV_INT8_G16 == 0`; `:1242` `groups = head_dim / KV_INT8_G16`.
- `:1200-1203` `kv_int8_bytes` → `2*values + 4*(values/G16)*2` (= `2.5*values`, 1.25 B/elem total).
- Adicionar campos `k_mins`/`v_mins` (`GpuTensor`, `F16`) + alocação (`:1272-1287`).
- `restore_from_bf16_bytes` (`:1357-1425`): trocar `quantize_i8_group8_f16` (`:1392-1393`) por `quantize_u8_group16_asym`; gravar `u8` + scale + min.
- `append` (`:1434-1478`): adicionar buffers `k_mins`/`v_mins` ao dispatch (buffers `[6]`/`[7]`, sem novos escalares); threads = `rows*kv_heads*groups` com `groups = head_dim/16`.
- `sdpa_vector` (`:1483-1525`): adicionar buffers `k_mins`/`v_mins` ao dispatch.

**`engine/crates/gpu/kernels/k_attn.metal`** (`:1581-2057`)
- `:1581` `KVI8_GROUP = 8u` → `16u` (`KVI8_DIMS_PER_LANE` continua `8u`; `group_idx = dim0/16 = lane/2`).
- `kvi8_quantize_group` (`:1587-1607`) → `kvi8_quantize_group_u8`: computa vmin/vmax, grava `uchar` 0..255, escreve `scale` f16 **e** `min` f16 (saída dupla).
- `k_kv_append_i8` (`:1615-1647`): adicionar `k_mins`/`v_mins` (`buffer(6)`/`(7)`, deslocando `kv_heads`/`token0`/`rows`/`groups`); gravar `min` por grupo.
- `k_sdpa_vector_i8` (`:1656-1745`): ler `uchar4`/`uint2` (não `char4`); score K = `Σ q_lane[j]·(float)k.x` então `· k_scale` (**sem min**); V acumula cru `acc[j] += weight·(float)v.x`, e após o loop `out[d] = round_bf16(scale_v·(acc[j]·inv_sum) + min_v)`. Adicionar buffer mins.
- `kvi8_dot_lane` (`:1773-1785`): `char4`→`uchar4`, `as_type<char4>`→`as_type<uchar4>`; mantém `p * k_scale` (sem min).
- `kvi8_acc_v_lane` (`:1787-1798`): `char4`→`uchar4`; **remover** o `ws` (acumular `u8` cru); scale+min aplicados na escrita final.
- `k_attn_sparse_2pass_1_i8` (`:1800-2057`): adicionar buffers mins; staging (`:1880-1883`) adiciona `vmin_sh[8][32]` (K-min não é stagado — descartado); branches tail/else (`:2025-2046`) usam `kvi8_dot_lane` (sem min) e `kvi8_acc_v_lane` (cru); escrita final (`:2054-2056`) aplica `scale_v·acc + min_v`.

**`engine/crates/gpu/src/config.rs`**
- `parse_kv_dtype` (`:75-80`): aceitar `u8` → `KvDtype::Int8` (ou adicionar variante `U8`), para `LLMH_KV_DTYPE=u8`.

### Caminho secundário — batch/paged (consistência; S3 lista `paged_kv_i8.metal`)
- `paged_kv.rs` (`PagedKvInt8Layer`, `:567-686`): migrar de `KV_INT8_GROUP=32` para `GROUP=16` assimétrico `u8` (adicionar `k_mins`/`v_mins`), espelhando o verify. `paged_kv_i8.metal` idem. Prioridade menor (só multi-agente).

### `blk_qsa.rs`
- **Sem mudança estrutural para qualidade** (o append/sdpa já despacham via `KvCacheInt8`). Dual-write (`:525-528`) fica por ora (§2).

---

## 4. Evidência de conclusão (não executar nesta slice)

1. `scripts/quality_gate.py` → `kl_mean <= 0.005` (meta Nibbler; hoje `0.0129`).
2. Paridade GPU: testes `k_attn.rs:2033+` (`gpu_kv_cache_int8_matches_bf16`, `#[ignore]`) sob `lockf -k /tmp/llmh-pack.lock`, `--test-threads=1`.
3. `5/5` needle-in-a-haystack até `7.5K+`.
4. `bench_coding_agent.py` `32K→40K`: memória menor e decode `>= 92.4 tok/s` (R3).
5. Fallback: se `kl_mean > 0.005`, K-BF16/V-u8 (1.625 B/elem) + trade-off documentado.
