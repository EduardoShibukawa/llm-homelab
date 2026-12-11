# Worker S4b — QSA denso + RoPE parcial + KV cache

Leia primeiro `docs/tasks/_worker_specs/COMMON.md` (e siga) e depois implemente a fatia **S4b** do plano do juiz (`docs/reviews/2026-12-10-juiz-j1-plano-fatias-mvp.md`, seção "### S4b") por inteiro, mais a linha da fatia na tabela da seção 3 (detalhes arquiteturais, com caminhos em `/tmp/mtplx-clean-v2/mtplx`).

Fundação disponível (S0): `harness_io` (npy/métricas/ParityReport), `model::qlinear` (QLinear/DenseBf16, rayon), `model::precision`, `model::engine_api`. Reuse-os; não reinvente dequant. Stubs de módulos já existem em `engine/crates/model/src/` com `pub mod` em lib.rs — edite SÓ os seus arquivos listados na seção da fatia.

Outros workers editam outras fatias em paralelo no mesmo crate. Você é o único dono de `kvcache.rs`.

Gate: exatamente o da seção da fatia, mais `cd engine && cargo test --workspace` verde. Grave `docs/tasks/TASK-002-artifacts/dumps/v2/compare_S4b.json` quando a fatia for de paridade.

## Rodada de correção (12-11, coordenador)
Falha única: `qsa_out` camada 7 prefill rel_l2 0.0110 (>1e-2). q/k pós-RoPE OK. Pistas a verificar COM EVIDÊNCIA (um probe por hipótese, gravando números no relatório):
1. Qual kernel a referência usou no prefill de P2 (S=23): `mx.fast.scaled_dot_product_attention` com q/k/v **bf16** usa o kernel "steel attention" (S>8) — ele acumula scores em f32, mas faz `exp(s - max)` e **converte P para bf16 antes de P·V**, normalizando pela soma f32 no fim; o caminho "vector" (S≤8, decode) é diferente. Emule exatamente isso no modo `Bf16Emu` só para o prefill (S>8). Leia o código Metal do MLX instalado no venv (`/Users/shibuka/Projetos/mtplx/.venv/lib/python3.13/site-packages/mlx/`, procure `steel_attention`/`sdpa`) ou rode probe MLX isolado (com lockf) comparando variantes contra `layer_07` do dump.
2. Arredondamento bf16 de v, de `o` antes do gate e do produto `o·sigmoid(gate)` antes do `o_proj`.
3. Verifique se a referência passou por `_verify_sdpa`/head-chunking (S2 registrou head-chunking em P2/P3) e reproduza a mesma ordem de redução.
NÃO relaxe o limiar nem altere o teste. Se após esgotar as hipóteses o residual persistir, documente qual hipótese reduz quanto (tabela) — isso alimenta a decisão do coordenador.
4. Princípio geral (vale para todos os itens): no modo `Bf16Emu`, arredonde para bf16 em TODA fronteira onde o MLX materializa tensor bf16 (saída de cada qmm, norms, RoPE, scores/probs conforme o kernel, saída do SDPA, gate sigmoid, produto, o_proj). Valores pré-arredondamento quase idênticos → arredondamento emulado tende a bater bit a bit. O gate aceita a fatia se `Bf16Emu` atingir os aceites; F32 fica informativo.

## CAUSA RAIZ CONFIRMADA pelo coordenador (12-11 06:40) — leia antes de tudo
`mlx/include/mlx/backend/metal/kernels/quantized.h:486-500, 580-650` (venv mtplx): no caminho **qmm** (matmul quantizado com várias linhas = PREFILL, inclusive `gather_qmm` dos experts), o `QuantizedBlockLoader` desquantiza os pesos para **`T` = bf16**: `w = bf16( float(scale)*q + float(bias) )`, grava em threadgroup bf16 e o matmul steel usa operandos bf16 (x bf16) com acumulação f32 e saída arredondada para bf16. No caminho **qmv** (poucas linhas = DECODE) a desquantização é em float, sem arredondar w. Por isso as falhas aparecem só no prefill.
Implemente no modo `Bf16Emu`: para chamadas com `rows` acima do limiar de vetor do MLX (descubra o limiar em `mlx/backend/metal/quantized.cpp` do MLX se disponível, ou empiricamente com probe MLX sob lockf: compare `mx.quantized_matmul` com M=1..32 contra as duas emulações), use pesos desquantizados e arredondados para bf16 + x arredondado para bf16 + acumulação f32 + saída round_bf16. Implemente isso no SEU arquivo (wrapper local sobre os bytes do QLinear ou função própria), sem editar `qlinear.rs`. Valide primeiro em probe numpy (a saída de UM qmm deve bater com o dump bit a bit na maioria dos elementos), depois porte.
