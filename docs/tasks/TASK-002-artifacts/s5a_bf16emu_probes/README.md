# Probes S5a Bf16Emu (MLX 0.32.2, M3 Max)

Todos sob `lockf -k /tmp/llmh-pack.lock` com `/Users/shibuka/Projetos/mtplx/.venv/bin/python`.
Os probes gravam intermediários MLX em um diretório de saída (variável `OUT` no topo;
originalmente o scratchpad da sessão) e os testes `engine/crates/model/tests/bf16emu_*.rs`
os comparam bit a bit com a emulação Rust:

| Probe | Teste Rust | Variável de ambiente |
|---|---|---|
| `moe_probe.py` (P2/P3; `p1_*` = mesmo com P1) | `bf16emu_moe_stages` | `S5A_MOE_STAGES` |
| `hc_probe.py` | `bf16emu_hc_stages` | `S5A_HC_STAGES` |
| `gdn_probe.py` | `bf16emu_gdn_stages` | `S5A_GDN_STAGES` |
| `ple_probe.py` | `bf16emu_ple_stages` | `S5A_PLE_STAGES` |
| `qsa_probe.py` | `bf16emu_qsa_stages` | `S5A_QSA_STAGES` |
| `silu_tab.py` (tabelas exaustivas BF16) | `bf16emu_elementwise` | `S5A_ELEM` |
| `cap_p1.py` (captura completa P1, 40 camadas) | `bf16emu_chain_diag`, `bf16emu_layer_stages` | `S5A_REF`, `S5A_PROMPT` |

Entradas de referência P2/P3 de 40 camadas: `/tmp/s5a-ref-all`, `/tmp/s5a-ref-p3`
(capturas da rodada anterior, `/tmp/s5a-probes/`).

`floor.py`: experimento de piso — roda o forward MLX de referência em P3 trocando
apenas as transcendentais f32 do Metal por versões corretamente arredondadas e mede
KL/top-1 contra o dump oficial. `mk.py`, `hyp.py`, `ex2*.py`, `rope.py`: caracterização
de `exp`/`exp2`/`cos`/`sin` do Metal (não correctly-rounded; ver relatório S5a).
