---
id: AUDIT-QWEN38
title: "Auditoria — docs/analise-thread-original.md"
type: review
status: archived
layer: "7. Reviews, Audits & Model Validations"
updated: 2026-11-18
---

# Auditoria — `docs/analise-thread-original.md`

Data: 2026-11-18 · Método: leitura + execução real (curl Ollama, `docker info`, `find`, leitura de docs).
Escopo: apenas este arquivo. O artefato não foi alterado.

---

## Veredictos por check

### 1. `research_notes/` — "4 arquivos" → **ERRADO (são 5)**
`find research_notes -name '*.md' -type f` = **5** arquivos:
- `Comunidade oMLX MLX quant/comunidade.md`
- `Modelos locais SLMs e fine tuning/community_models.md`
- `Modelos locais SLMs e fine tuning/inference_and_benchmarks.md`
- `Modelos locais SLMs e fine tuning/local_training.md`
- `Modelos locais SLMs e fine tuning/small_language_models.md`

O artefato misturou 2 categorias de topo com os 4 sub-itens. Contagem real de `.md` = 5, não 4.

### 2. `context_length` do Ollama — 32768 → **ERRADO (desatualizado; atual = 65536)**
`curl localhost:11434/api/ps` (modelo carregado agora, `qwen3.8:27b`): `"context_length":65536`.
Os próprios docs dizem que o cap foi fixado em **64k (65536)** em 18/11 ("era 32k"). 32768 é o valor
antigo. **Não atualizado.**

### 3. "Fase 2 já tem docs, mas falta validação runtime" → **ERRADO / incoerente**
Os dois docs da Fase 2 **já trazem evidência de execução real**:
- `orca-local-models.md`: receipts `ok:true` de launch `--surface terminal` e `--surface chat`
  (§3–4), resposta real `LOCAL-OK` com métricas (TTFT 19–36 s, tokens), e GPU 100% Metal via
  `/api/ps` `size_vram=27,4 GB` (§5).
- `t3-local-models.md`: GPU confirmada por `/api/ps` `size_vram≈25,2 GB`, `runner:llamacpp` (§2),
  tool-call com saída estruturada (§3) e latência medida por `/api/chat` (§5).
A validação runtime **já existe** nos artefatos — a afirmação de que "falta" é contradita pela
própria evidência. (Nota: T3 tem GPU/tool-call/latência; o launch ponta-a-ponta documentado
é o do Orca, com receipts inteiros.)

### 4. Docker "incapaz de rodar 18–20 GB nos 48 GB" → **IMPRECISO (limitação vem da VM, ~7,75 GiB)**
`docker info` → `Total Memory: 7.747GiB`, `Architecture: aarch64`, `OS: Docker Desktop`.
A memória real exposta ao Docker é **~7,75 GiB (VM de ~8 GB)**. O gargalo é o **teto da VM**,
não os 48 GB do host. Atribuir a limitação "aos 48 GB" está **errado no alvo da causa**.

### 5. `bench/REPORT.md` — 59 / 57 / 56 → **CONFIRMADO**
Tabela "Code (Run A /60)": `qwen2.5-coder:14b 59`, `qwen3-coder:30b 57`, `ornith-1.5:35b 56`.
Os três batem.

### 6. `ornith-1.5:35b` = `qwen35moe` / `Q4_K_M` → **CONFIRMADO**
`orca-local-models.md` §5 (`/api/ps`): `"family":"qwen35moe"`, `"quantization_level":"Q4_K_M"`,
`parameter_size 35.5B`. Batem.

---

## Nota e erros mais graves

**Nota: 6/10.**

De 6 checks, 2 CONFIRMADOS (5, 6), 1 IMPRECISO (4) e 3 ERRADOS (1, 2, 3). As falhas se
concentram em **estado atualizado** (contexto, contagem, runtime) e não no núcleo de decisão.

**Dois erros mais graves:**
1. **"falta validação runtime" (check 3)** — a mais grave: os docs da Fase 2 já contêm receipts
   de launch `ok:true` (terminal e chat), respostas `LOCAL-OK` com métricas e GPU via `/api/ps`.
   Afirmar que falta validação runtime é contradito pela evidência e induz a refazer trabalho concluído.
2. **Docker "nos 48 GB" (check 4)** — a causa real é o teto da VM (~7,75 GiB), não os 48 GB do
   host. Erro de atribuição de causa que distorce a decisão "nunca por Docker".

*(Erros secundários: count `research_notes` 4→5; `context_length` 32768→65536 desatualizado.)*
