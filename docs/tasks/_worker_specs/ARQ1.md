# ARQ1 — `engine/ARCHITECTURE.md`

Leia `ARQ-COMMON.md`. Recurso: **só documentação** (pode rodar em paralelo com a T-IDX; não compila nem usa GPU).

## Alvo
`engine/ARCHITECTURE.md` no formato do matklad (rust-analyzer):
1. **Visão geral:** o que o engine faz, em 10 linhas.
2. **Codemap:**
   - cada crate e cada arquivo de `gpu/src` com camada (ADR 006), responsabilidade em uma linha e principais tipos;
   - "onde mora": verify esparso, MTP, DepthController, FRSpec, rollback GDN, sidecar PLE, servidor SSE.
3. **Invariantes**, inclusive as de ausência (ADR 006), marcando quais o código viola hoje (com `arquivo:linha`).
4. **Preocupações transversais:** paridade (onde estão os limiares, E1(b)), ratchet, lock da GPU, determinismo.
5. **Tabela das variáveis `LLMH_*`:**
   - levante com `grep -rhoE '"LLMH_[A-Z0-9_]+"' engine/crates`;
   - colunas: nome, arquivo, função, efeito, padrão, e se é produção, diagnóstico ou A/B;
   - marque as candidatas a remoção.
6. **Mapa teste → o que prova.**

Não explique o óbvio nem liste detalhes que mudam toda semana.

## Posse
`engine/ARCHITECTURE.md` (novo). Nenhum arquivo de código.

## Gates
G-doc. O coordenador confere 10 afirmações por amostragem.
