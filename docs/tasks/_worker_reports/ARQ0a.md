# ARQ0a — Toolchain fixo e motivos nos `#[ignore]`

## Resumo

- Criei `engine/rust-toolchain.toml` fixando o Rust `1.100.0` e solicitando `rustfmt` + `clippy`.
- Troquei os **32 atributos `#[ignore]` sem motivo** por `#[ignore = "<motivo>"]`, sem alterar a seleção nem a execução dos testes.
- A especificação cita 33 ocorrências porque o `grep` também encontra uma menção em comentário de documentação; esse não é um atributo e foi preservado, conforme a posse limitada à linha do atributo.

## Arquivos alterados

- `engine/rust-toolchain.toml` (novo).
- `engine/crates/gpu/tests/v11b_fused.rs`.
- `engine/crates/loader/src/lib.rs`.
- `engine/crates/model/src/lib.rs`.
- `engine/crates/model/src/real_forward.rs`.
- `engine/crates/model/tests/bf16emu_chain_diag.rs`.
- `engine/crates/model/tests/bf16emu_elementwise.rs`.
- `engine/crates/model/tests/bf16emu_gdn_stages.rs`.
- `engine/crates/model/tests/bf16emu_hc_stages.rs`.
- `engine/crates/model/tests/bf16emu_layer_stages.rs`.
- `engine/crates/model/tests/bf16emu_moe_stages.rs`.
- `engine/crates/model/tests/bf16emu_ple_stages.rs`.
- `engine/crates/model/tests/bf16emu_qsa_stages.rs`.
- `engine/crates/model/tests/parity_s1_top_head.rs`.
- `engine/crates/model/tests/parity_s3a_hc.rs`.
- `engine/crates/model/tests/parity_s3b_moe.rs`.
- `engine/crates/model/tests/parity_s3c_gdn.rs`.
- `engine/crates/model/tests/parity_s3d_layer0.rs`.
- `engine/crates/model/tests/parity_s4a_ple.rs`.
- `engine/crates/model/tests/parity_s4b_qsa.rs`.
- `engine/crates/model/tests/parity_s4c_layers04.rs`.
- `engine/crates/model/tests/parity_s5a_full.rs`.
- `engine/crates/model/tests/parity_s9_oracle64.rs`.
- `engine/crates/model/tests/s0_foundation.rs`.
- `engine/crates/server/tests/api_real.rs`.
- `engine/crates/server/tests/toolcalls_real.rs`.
- `engine/crates/tokenizer/tests/golden_encoder.rs`.
- `engine/crates/tokenizer/tests/golden_tokenizer.rs`.
- `engine/crates/tokenizer/tests/golden_toolcall.rs`.

Nos arquivos Rust, somente a linha do atributo foi alterada.

## Toolchain

Antes da alteração:

```text
$ rustc --version
rustc 1.100.0 (0ef1bc386 2026-11-09)
```

Arquivo criado:

```toml
[toolchain]
channel = "1.100.0"
components = ["rustfmt", "clippy"]
```

Verificação dentro de `engine/`:

```text
$ rustc --version
rustc 1.100.0 (0ef1bc386 2026-11-09)
$ cargo --version
cargo 1.100.0 (3acc79c0c8 2026-11-05)
$ rustfmt --version
rustfmt 1.11.0-stable (0ef1bc3860 2026-11-09)
$ cargo clippy --version
clippy 0.1.100 (0ef1bc3860 2026-11-09)
```

O `rustup` já tinha a mesma versão `1.100.0` instalada pelo canal `stable`; ao ativar o canal exato do arquivo, o `rustup` criou o alias `1.100.0` com o mesmo commit (`0ef1bc386`), sem atualizar para outra versão.

## Verificação dos atributos

```text
$ grep -rn '^[[:space:]]*#\[ignore\][[:space:]]*$' engine/crates --include='*.rs' | wc -l
0
```

O grep textual da especificação retorna uma única linha restante:

```text
engine/crates/model/tests/bf16emu_moe_stages.rs:7://! pulado (é `#[ignore]` de qualquer forma).
```

Essa linha é comentário de documentação, não um atributo Rust; ela foi deixada intacta para respeitar a posse da linha do atributo.

## Gates

### G-build

```text
$ cd engine && cargo test --workspace --release
...
test result: ok. 286 passed; 0 failed; 105 ignored (somando os 94 blocos `test result`)
```

Resultado: **PASS**, exit 0, nenhuma falha.

### Lista de testes ignorados antes/depois

Listas normalizadas pela mesma regra nos dois lados:

```bash
cd engine
cargo test -- --list --ignored 2>&1 | tee /tmp/arq0a-before.txt
grep ': test$' /tmp/arq0a-before.txt > /tmp/arq0a-before-tests.txt

# após a alteração
cargo test -- --list --ignored 2>&1 | tee /tmp/arq0a-after.txt
grep ': test$' /tmp/arq0a-after.txt > /tmp/arq0a-after-tests.txt
diff -u /tmp/arq0a-before-tests.txt /tmp/arq0a-after-tests.txt \
  > /tmp/arq0a-ignored-list.diff
```

```text
before=105 after=105 diff_lines=0
DIFF EMPTY
```

O diff anexado das listas é vazio, como exigido.

### Higiene do diff

```text
$ git diff --check
```

Resultado: **PASS**, sem saída.

## Desvios e pendências

- A contagem da spec (33) inclui um comentário de documentação; há 32 atributos reais sem motivo, todos convertidos.
- `cargo fmt --all -- --check` falha por drift de formatação preexistente em vários arquivos do workspace. O comando `--check` não alterou arquivos, e o diff Git contém somente as 32 linhas de atributo e o novo `rust-toolchain.toml`; não reformatei arquivos fora da posse.
- Nenhuma pendência funcional; não houve mudança de comportamento, número, threshold ou gate de GPU.
