# Worker S3b — Bloco MoE

Leia primeiro `docs/tasks/_worker_specs/COMMON.md` (e siga) e depois implemente a fatia **S3b** do plano do juiz (`docs/reviews/2026-12-10-juiz-j1-plano-fatias-mvp.md`, seção "### S3b") por inteiro, mais a linha da fatia na tabela da seção 3 (detalhes arquiteturais, com caminhos em `/tmp/mtplx-clean-v2/mtplx`).

Fundação disponível (S0): `harness_io` (npy/métricas/ParityReport), `model::qlinear` (QLinear/DenseBf16, rayon), `model::precision`, `model::engine_api`. Reuse-os; não reinvente dequant. Stubs de módulos já existem em `engine/crates/model/src/` com `pub mod` em lib.rs — edite SÓ os seus arquivos listados na seção da fatia.

Outros workers editam outras fatias em paralelo no mesmo crate. 

Gate: exatamente o da seção da fatia, mais `cd engine && cargo test --workspace` verde. Grave `docs/tasks/TASK-002-artifacts/dumps/v2/compare_S3b.json` quando a fatia for de paridade.

## Rodada de correção (12-11, coordenador)
Falha: camada 3 prefill `moe_out` forçado 1.069e-2 e próprio 1.081e-2 (>1e-2). O piso medido (cadeia escalar f32 com pesos da ref) é ~9.2e-3: o erro vem dos ARREDONDAMENTOS bf16 intermediários que a referência MLX faz e nós não. Caminho exigido (dentro de `moe_block.rs`, sem editar `qlinear.rs` e sem relaxar o limiar):
- No modo `Precision::Bf16Emu`, aplique `round_bf16` em TODA fronteira onde o MLX materializa um tensor bf16: x de entrada; saída de cada qmm (gate_e x, up_e x — o kernel acumula em f32 e grava bf16); silu(gate) (silu em bf16: `gate*sigmoid(gate)` com resultado arredondado; verifique se o MLX usa `nn.silu` composto → arredonde sigmoid e o produto separadamente); produto `silu⊙up`; saída do down; `w_e` (scores) no dtype que o `qwen3_next.py` usa (confira se `scores` vira bf16 antes do `(y*scores).sum`); cada termo e a soma; o shared expert (gate/up/silu/prod/down, `sigmoid(shared_gate)` e o produto); a soma final.
- Leia `$V/switch_layers.py` (SwitchGLU / `gather_qmm`) e `$V/qwen3_next.py:327-353` para a ordem exata. Faça um probe numpy que reproduza a referência com esses arredondamentos usando os tensores do dump; o probe deve cair para ≪1e-2 (idealmente ≤3e-3). Depois porte ao Rust.
- O gate aceita a fatia se o modo `Bf16Emu` atingir os aceites; registre também os números F32 como informativos.

## CAUSA RAIZ CONFIRMADA pelo coordenador (12-11 06:40) — leia antes de tudo
`mlx/include/mlx/backend/metal/kernels/quantized.h:486-500, 580-650` (venv mtplx): no caminho **qmm** (matmul quantizado com várias linhas = PREFILL, inclusive `gather_qmm` dos experts), o `QuantizedBlockLoader` desquantiza os pesos para **`T` = bf16**: `w = bf16( float(scale)*q + float(bias) )`, grava em threadgroup bf16 e o matmul steel usa operandos bf16 (x bf16) com acumulação f32 e saída arredondada para bf16. No caminho **qmv** (poucas linhas = DECODE) a desquantização é em float, sem arredondar w. Por isso as falhas aparecem só no prefill.
Implemente no modo `Bf16Emu`: para chamadas com `rows` acima do limiar de vetor do MLX (descubra o limiar em `mlx/backend/metal/quantized.cpp` do MLX se disponível, ou empiricamente com probe MLX sob lockf: compare `mx.quantized_matmul` com M=1..32 contra as duas emulações), use pesos desquantizados e arredondados para bf16 + x arredondado para bf16 + acumulação f32 + saída round_bf16. Implemente isso no SEU arquivo (wrapper local sobre os bytes do QLinear ou função própria), sem editar `qlinear.rs`. Valide primeiro em probe numpy (a saída de UM qmm deve bater com o dump bit a bit na maioria dos elementos), depois porte.
