# Task S9 — Fusão GDN `recurrence → norm+gate` no Verify (opt-in para A/B)

**Motivação:**
S1 (`norm+gate+out_proj`) foi NO-GO porque `out_proj` tem 512 TGs. Já a fusão **`k_verify_gdn_recurrence_ckpt` → `k_verify_gdn_norm_gate`** (`verify.metal:661-764`) é `1×` compute, `0×` recompute e elimina **30 dispatches + 30 barreiras + 30 round-trips de `y`** por passo de verify (`T=0` e `T>0`).

**Risco conhecido (por isso é opt-in):**
`k_verify_gdn_recurrence_ckpt` usa `4,096` TGs × `32` threads; fundido usa **`32` TGs (`1` por `value_head`) × `512` threads (`16` simdgroups, `8` linhas `dv`/simdgroup)**. No M3 Max (`40` cores), `32` TGs ocupa `32/40` cores — então precisa ficar atrás de env **`LLMH_VERIFY_GDN_FUSE=1`** (default **off**) para fazermos A/B real antes de promover.

## Arquivos permitidos
- `engine/crates/gpu/src/verify/verify.metal`
- `engine/crates/gpu/src/verify/kernels.rs`
- `engine/crates/gpu/src/verify/state.rs`
- `engine/crates/gpu/src/verify/state/execute.rs`
- `engine/crates/gpu/src/plan.rs`

*(Não editar outros arquivos; não commitar/push; não reiniciar `serve` nem rodar testes GPU.)*

## Contrato e Invariantes

1. **Kernel `k_verify_gdn_recurrence_norm_gate` em `engine/crates/gpu/src/verify/verify.metal`:**
   - Grid: **`32` TGs (`V14_GDN_VALUE_HEADS`)** de **`512` threads (`16` simdgroups)** (`simdgroup_id = tid / 32`, `lane = tid % 32`).
   - Cada simdgroup é dono de **`8` linhas `dv`** (`dv = simdgroup_id * 8 + d`, `d in 0..8`), mantendo `float4 sv[8]` em registradores (exatamente o mesmo estado `float4` de `k_verify_gdn_recurrence_ckpt:686`).
   - Mesma matemática **bit-exact** (sem `fast math`, usar `fma`, `v14_round_bf16`, `simd_sum` na mesma ordem):
     - Se `keep_slot0 != 0u`, gravar slot 0 em `ckpt4[ckpt_conv4 + state_vec]`.
     - Para cada `row in 0..rows`:
       1. Atualizar `sv[d]` e calcular `y_dv = v14_round_bf16(simd_sum(out))` para cada `d in 0..8`.
       2. Se `row + 1u < rows`, gravar `ckpt4[(row + 1u) * ckpt_stride4 + ckpt_conv4 + state_vec] = sv[d]`.
       3. Gravar `y_dv` em `threadgroup float sh_y[V14_GDN_HEAD_DIM]` (apenas `lane == 0` grava `sh_y[dv] = y_dv`, ou guardar em `sh_y[dv]`).
       4. `threadgroup_barrier(mem_flags::mem_threadgroup)`.
       5. **`RMSNorm + sigmoid gate` em `sh_y[0..128]`** (mesma fórmula de `k_verify_gdn_norm_gate:747-763`!):
          - Usar **`simdgroup_id == 0`** (32 threads, `lane` lê `sh_y[lane*4 + 0..3]`, exatamente como `k_verify_gdn_norm_gate`!) para reduzir `simd_sum(acc)`, calcular `inv`, `scaled`, `normed`, `sig` e gravar `gated_out[row * V14_GDN_VALUE_DIM + head * V14_GDN_HEAD_DIM + start + i]`.
       6. `threadgroup_barrier(mem_flags::mem_threadgroup)` antes da próxima linha (para proteger `sh_y`).
     - No final do loop, gravar `state4[state_vec] = sv[d]` para `d in 0..8`.
   - `y` intermediário (`buffer(6)`) **não precisa ser escrito** (economiza write-back de `y`!).
   - Buffers:
     - `0`: `q`, `1`: `k`, `2`: `v`, `3`: `g`, `4`: `beta`, `5`: `state` (rw), `6`: `z`, `7`: `norm_w`, `8`: `ckpt` (rw), `9`: `gated_out` (w)
     - `constant`: `10`: `rows`, `11`: `ckpt_stride`, `12`: `keep_slot0`, `13`: `eps`.
   - Nota de `keep_slot0`: `params[2]` continua sendo `keep_slot0` para compatibilidade total com `execute.rs`!

2. **Registro em `kernels.rs` e `plan.rs`:**
   - Em `verify/kernels.rs`: adicionar `pub const KERNEL_GDN_RECURRENCE_NORM_GATE: &str = "k_verify_gdn_recurrence_norm_gate";` e incluir no `pipeline_cache` (linha `519`).
   - Em `plan.rs`: registrar a máscara `(read_mask, write_mask)` de `verify::KERNEL_GDN_RECURRENCE_NORM_GATE` logo abaixo de `verify::KERNEL_GDN_NORM_GATE` (`plan.rs:335-336`):
     - Buffers `0..=9`: lê `0..=8` (exceto? Na verdade `state`=`5` é rw, `ckpt`=`8` é rw, `gated_out`=`9` é w) → `read_mask = 0b0001_1111_1111` (buffers `0..=8`), `write_mask = 0b0011_0010_0000` (buffers `5, 8, 9`). Confirme os bits!

3. **Wiring opt-in em `verify/state.rs` e `verify/state/execute.rs`:**
   - Em `verify/state.rs:512-541`: checar `std::env::var("LLMH_VERIFY_GDN_FUSE").as_deref() == Ok("1")` (pode ser helper local `fn verify_gdn_fuse_enabled() -> bool`).
     - Se `true`: despachar **apenas** `KERNEL_GDN_RECURRENCE_NORM_GATE` com `DispatchShape::linear(GDN_VALUE_HEADS, 512)`.
     - Se `false` (default): manter os 2 dispatches antigos intactos.
   - Em `verify/state/execute.rs`: nos 2 loops que patcham `keep_slot0` (`params[2]`, linhas ~`98` e ~`253`), aceitar `name == KERNEL_GDN_RECURRENCE_CKPT || name == KERNEL_GDN_RECURRENCE_NORM_GATE`.

4. **Teste de paridade sintético (CPU-only aqui, `#[ignore]` se usar Metal):**
   - Adicionar um teste `#[ignore]` em `verify/kernels.rs` (`synthetic_gdn_rec_norm_gate_matches_separate`) que cria tensores sintéticos (`rows=4`, `keep_slot0=1` e `0`), roda o par separado (`k_verify_gdn_recurrence_ckpt` + `k_verify_gdn_norm_gate`) vs o fundido (`k_verify_gdn_recurrence_norm_gate`) e exige **`max_abs == 0.0` (bit-exact)** em `gated_out`, `state` e `ckpt` (quando `keep_slot0 == 1`, ou slots `1..rows` quando `keep_slot0 == 0`).

## Verificação obrigatória (CPU-only)
1. `cd engine && cargo check --release --workspace --tests`
2. `cd engine && cargo test --release -p gpu --lib -- --skip ignored`
3. `cd engine && cargo test --release -p server --lib`

Reporte o resultado exato dos 3 comandos e o `git diff --stat`.
