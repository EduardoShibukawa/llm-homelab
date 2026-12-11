# Worker report — S7a

Modelo worker: nvidia/moonshotai/kimi-k3.1-pro

**Status: PASS.** Parser de tool-call por IDs de controle implementado e 100% dos goldens aprovados.

## Arquivos criados/alterados

- `engine/crates/tokenizer/src/toolcall.rs` — `ToolCallTokenizer`, implementação para o `Tokenizer` real, `AssistantResponse`/`ParsedToolCall`, parser por IDs e `_parse_parameters` equivalente.
- `engine/crates/tokenizer/src/lib.rs` — somente `pub mod toolcall;`.
- `engine/crates/tokenizer/tests/golden_toolcall.rs` — teste golden ignorado, sem acesso ao pack.
- `docs/tasks/TASK-002-artifacts/generate_toolcall_goldens.py` — gerador CPU que importa `encoding_qwen4.py` diretamente por caminho, sem modelo/MLX.
- `docs/tasks/TASK-002-artifacts/goldens/toolcall_parser.json` — 51 casos gerados pela referência: 42 resultados e 9 erros esperados.
- `docs/tasks/_worker_reports/S7a.md` — este relatório.

Os goldens usam uma fixture determinística e lossless: bytes UTF-8 nos IDs 0–255 e os cinco controles nos IDs 256–260. Isso exercita as fronteiras por IDs sem carregar BPE, pack ou modelo no teste Rust. O corpus cobre texto puro, thinking, uma e múltiplas chamadas, JSON aninhado, strings com fallback, newlines/CRLF, unicode, terminal opcional/truncamento e markup inválido/incompleto.

## Gate da fatia

Comandos executados:

```bash
cd /Users/shibuka/Projetos/llm-homelab && PYTHONPATH=/tmp/mtplx-clean-v2 /Users/shibuka/Projetos/mtplx/.venv/bin/python docs/tasks/TASK-002-artifacts/generate_toolcall_goldens.py
cd engine && cargo test --release -p tokenizer --test golden_toolcall -- --ignored --nocapture
```

Saída relevante final:

```text
Wrote /Users/shibuka/Projetos/llm-homelab/docs/tasks/TASK-002-artifacts/goldens/toolcall_parser.json (51 cases; 9 expected errors)
running 1 test
tool-call goldens passed: 51/51 (9 expected errors)
test golden_toolcall_parser ... ok

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s
```

**Aceite medido:** 51/51 = **100%**, incluindo igualdade de `reasoning_content`, `content`, nomes e argumentos JSON, além dos 9 casos que devem falhar.

## Gate comum do workspace

Comando:

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine && cargo test --workspace
```

Resultado: todos os suites e doc-tests passaram, sem `--ignored`; **47 passed, 0 failed, 11 ignored**. Trechos finais:

```text
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
   Doc-tests tokenizer
running 0 tests
test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
```

## Verificação adicional e desvios

- `rustfmt --edition 2024 --check` nos dois arquivos Rust novos: **PASS**.
- `cargo fmt --all -- --check` foi tentado antes, mas aponta diferenças em arquivos fora da lista editável, incluindo `model/src/sampler.rs`, `server/src/lib.rs` e arquivos preexistentes do tokenizer. Nenhum arquivo alheio foi formatado ou corrigido.
- Permanecem warnings preexistentes, como o import não usado `BTreeMap` em `tokenizer/src/chat.rs`; não pertencem à S7a.
- Não houve rodada de correção: `docs/tasks/_judge_reports/S7a.md` não existia.
