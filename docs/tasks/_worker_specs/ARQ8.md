# ARQ8 — (Opcional) separar `gpu` em crates

Só abrir se, depois da ARQ3, as camadas voltarem a se misturar em revisões. Proposta: `gpu-kernels` (k_* + fonte MSL), `gpu-blocks`, `gpu-runtime` (planos, estratégias, `metal_engine`). Exige LTO ou `#[inline]` nas funções pequenas entre crates; G-perf obrigatório. Decisão do owner antes de abrir.
