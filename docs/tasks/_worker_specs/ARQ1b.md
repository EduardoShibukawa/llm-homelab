# ARQ1b — Convenções numéricas e de kernel, `AGENTS.md` por crate, templates

Leia `ARQ-COMMON.md`. Recurso: **só documentação**. Depende de ARQ1.

## Alvo
1. **`docs/reference/numeric-conventions.md`**, consolidado a partir das emendas (E1, E9, etc.), specs e testes:
   - tolerâncias por gate (rel_l2, ULP, E1(b));
   - onde se acumula em f32 e onde se armazena em bf16;
   - quais reduções precisam ser determinísticas;
   - como interpretar divergência caótica.
2. **`docs/reference/kernel-conventions.md`:**
   - nome `k_<op>_<dtype>_<variante>`;
   - tamanhos de threadgroup como constantes nomeadas;
   - onde mora a fonte MSL;
   - qual teste de paridade cada família de kernel tem (tabela).
3. **`engine/crates/gpu/AGENTS.md` e `engine/crates/server/AGENTS.md`** (curtos): como testar o crate, o que não pode quebrar e a quais docs ir.
4. **Templates** em `docs/tasks/_templates/`: `spec.md`, `worker-report.md`, `judge-report.md`, tirados do que funcionou na T-IDX.

## Posse
Os arquivos novos acima.

## Gates
G-doc.
