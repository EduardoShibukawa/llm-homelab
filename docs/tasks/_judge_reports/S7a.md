# Relatório do Juiz — Fatia S7a (Parser de tool-call + goldens)

- **Modelo juiz:** opencode-go/gemini-4-argon
- **Fatia avaliada:** S7a — Parser de tool-call + goldens
- **Data:** 2026-12-11

---

## 1. Comandos rodados e saídas

### 1.1. Geração dos goldens (referência Python CPU)
```bash
cd /Users/shibuka/Projetos/llm-homelab && PYTHONPATH=/tmp/mtplx-clean-v2 /Users/shibuka/Projetos/mtplx/.venv/bin/python docs/tasks/TASK-002-artifacts/generate_toolcall_goldens.py
```
Saída:
```text
Wrote /Users/shibuka/Projetos/llm-homelab/docs/tasks/TASK-002-artifacts/goldens/toolcall_parser.json (51 cases; 9 expected errors)
```

### 1.2. Gate de paridade do parser (Rust `--release --ignored`)
```bash
cd /Users/shibuka/Projetos/llm-homelab/engine && cargo test --release -p tokenizer --test golden_toolcall -- --ignored --nocapture
```
Saída:
```text
    Finished `release` profile [optimized] target(s) in 0.10s
     Running tests/golden_toolcall.rs (target/release/build/tokenizer/11ae421ec3f7ad6b/out/golden_toolcall-11ae421ec3f7ad6b)

running 1 test
tool-call goldens passed: 51/51 (9 expected errors)
test golden_toolcall_parser ... ok

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s
```

### 1.3. Suite completa do workspace (`cargo test --workspace`)
```bash
cd /Users/shibuka/Projetos/llm-homelab/engine && cargo test --workspace
```
Saída (resumo dos resultados):
```text
backend:      1 passed; 0 failed; 0 ignored
harness-io:  11 passed; 0 failed; 0 ignored
loader:       1 passed; 0 failed; 2 ignored
model:       24 passed; 0 failed; 5 ignored
s0_foundation:5 passed; 0 failed; 1 ignored
sampler:     16 passed; 0 failed; 0 ignored
server:       2 passed; 0 failed; 0 ignored
tokenizer:    1 passed; 0 failed; 0 ignored (3 golden tests ignored as expected)
doc-tests:    0 passed; 0 failed; 0 ignored
```
Total: **61 passed, 0 failed, 11 ignored**.

---

## 2. Tabela de critérios de aceite e verificação

| Critério | Status | Evidência verificada pelo juiz |
|---|---|---|
| Porte fiel de `parse_assistant_response_ids` + `_parse_parameters` (`$PACK/encoding_qwen4.py:720-814`) | **OK** | Verificado em `engine/crates/tokenizer/src/toolcall.rs`: delimitação estrita por token IDs de controle (`<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<\|im_end\|>`), truncamento no primeiro `<\|im_end\|>`, regexes equivalentes com non-greedy (`.*?`) e `\r?\n`, parse de parâmetros com `serde_json::from_str` e fallback para `Value::String`. |
| Gerador de goldens em Python (só CPU, sem carregar modelo/MLX) com ≥ 30 casos | **OK** | `docs/tasks/TASK-002-artifacts/generate_toolcall_goldens.py` importa `encoding_qwen4.py` diretamente via `importlib.util` sem importar MLX nem carregar pesos. Gera **51 casos** (42 sucessos + 9 erros esperados), cobrindo texto puro, thinking + texto, 1 e N tool calls, parâmetros JSON (int, float, bool, null, string escapada, objeto aninhado, array), multiline, CRLF, markup literal no texto (anti-injeção por IDs), `<\|im_end\|>` terminal opcional e 9 casos de markup inválido/bloco incompleto. |
| 100% dos goldens aprovados (`reasoning_content`, `content`, `tool_calls[].name/arguments` e erros nos mesmos casos) | **OK** | Medido pelo juiz: `tool-call goldens passed: 51/51 (9 expected errors)` em 0.01s (`golden_toolcall.rs`). |
| Padrão de localização de goldens compatível com `golden_tokenizer.rs` e `golden_encoder.rs` | **OK** | Usa `repo_root()` baseado em `CARGO_MANIFEST_DIR` e `#[ignore]` exatamente como os demais testes golden do crate `tokenizer`. |
| Restrição de arquivos editáveis respeitada | **OK** | Apenas `engine/crates/tokenizer/src/toolcall.rs`, `engine/crates/tokenizer/src/lib.rs` (`pub mod toolcall;`), `engine/crates/tokenizer/tests/golden_toolcall.rs`, `docs/tasks/TASK-002-artifacts/generate_toolcall_goldens.py` e `docs/tasks/TASK-002-artifacts/goldens/toolcall_parser.json` foram tocados pela fatia. |
| Verificação anti-trapaça | **OK** | Sem valores hard-coded no parser, sem limiares relaxados, sem `unwrap` em caminhos de erro de entrada, e `ToolCallTokenizer` implementado tanto para `crate::Tokenizer` real quanto para a fixture lossless de IDs. |

---

## 3. Problemas encontrados

Nenhum problema bloqueante ou violação de escopo foi encontrado.

- **Recomendação menor (informativa para S7b):** Em `engine/crates/tokenizer/src/toolcall.rs`, as expressões regulares `parameter_re` (linha 43) e `toolcall_re` (linha 131) são compiladas a cada chamada. Embora o custo seja desprezível (~0.01s para 51 casos), usar `std::sync::LazyLock` pode evitar recompilação repetida quando integrado ao servidor na S7b.

VERDICT: PASS
