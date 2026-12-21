# Task S10a — Acelerar `VisionEncoder::attn` usando `cblas_sgemm` (Apple Accelerate)

**Motivação:**
Em `greenfield_visual.py`, um screenshot `1280×800` leva **`51–65s`** no `VisionEncoder` em CPU.
`linear()` (`vision.rs:238-296`) já usa `cblas_sgemm` (Accelerate/AMX), mas `VisionEncoder::attn` (`vision.rs:697-737`) faz um loop escalar `O(N² × H × D)` com `dot` e `exp` escalares (`~10^12` FLOPs em `n = 4,000` patches × `27` camadas!).

Trocar `scores = (Q @ K^T) * scale` e `out = P @ V` para **`cblas_sgemm`** (em `#[cfg(target_os = "macos")]`, mantendo o fallback escalar para não-macOS!) deve derrubar o tempo de **`51–65s → ~2–4s/img`** em 1 único arquivo, sem novos shaders nem dependências.

## Arquivo permitido (apenas este 1)
- `engine/crates/model/src/vision.rs`

*(Não editar outros arquivos; não commitar/push; não reiniciar `serve` nem rodar testes GPU.)*

## Contrato e Invariantes

1. **`VisionEncoder::attn` (`engine/crates/model/src/vision.rs:696-737`):**
   - No `#[cfg(target_os = "macos")]`:
     - Para cada cabeça `hh in 0..h` (pode paralelizar com `rayon::par_chunks_mut` ou rodar sequencial pois `cblas_sgemm` já usa threads/AMX — escolha a opção sem oversubscription; sequencial por cabeça ou `par_chunks_mut` no softmax por linha costuma ser ótimo!):
       1. `scores[n, n] = (qh[n, hd] @ kh[n, hd]^T) * scale` via `cblas_sgemm(CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, CBLAS_TRANS, n, n, hd, scale, qh.as_ptr(), hd, kh.as_ptr(), hd, 0.0, scores.as_mut_ptr(), n)`.
       2. Para cada linha `i in 0..n` de `scores[n, n]` (`par_chunks_mut(n)`): softmax estável (`maxs`, `exp(s - maxs)`, divide por `sum`).
       3. `out_head[n, hd] = scores[n, n] @ vh[n, hd]` via `cblas_sgemm(CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, CBLAS_NO_TRANS, n, hd, n, 1.0, scores.as_ptr(), n, vh.as_ptr(), hd, 0.0, out_head.as_mut_ptr(), hd)`.
     - **Atenção à memória:** para `n = 4,000`, `scores` por cabeça ocupa `4000 × 4000 × 4 B = 64 MB`. Se alocar `scores` 1× por bloco (fora do loop `hh in 0..h`) em vez de `h = 16` vezes em paralelo, o pico de RAM é **`64 MB`** em vez de `1 GB`!
     - **Fallback não-macOS:** manter o loop escalar original sob `#[cfg(not(target_os = "macos"))]`.
   - Opcional (se simples e seguro): manter `const CBLAS_*` compartilhado no módulo (sem duplicar dentro de `linear` e `attn`).

2. **Teste de paridade unitário (CPU-only) em `vision.rs`:**
   - Adicionar um teste unitário comparando `attn` (com `cblas_sgemm`) vs uma função oráculo escalar de referência (com `h=2, n=17, hd=8`, pesos e `rope_cos/sin` determinísticos) exigindo **`max_abs <= 1e-5`**.

## Verificação obrigatória (CPU-only)
1. `cd engine && cargo check --release --workspace --tests`
2. `cd engine && cargo test --release -p model --lib vision`

Reporte o resultado exato dos 2 comandos e o `git diff --stat`.
