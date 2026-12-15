# Worker IDXi — overhead de host no caminho de decode do servidor (1K ≥ 100 tok/s)

Leia primeiro `docs/tasks/_worker_specs/TIDX-COMMON.md`.

## Alvo
- **decode 1K ≥ 100 tok/s** no servidor (protocolo comum; hoje 95,9 com MTP depth 2) sem tocar na matemática dos kernels.
- Explicar e reduzir a diferença entre tempo de GPU e tempo de parede por token no servidor.

## Fatos úteis (não prescritivos)
- Servidor AR (depth 0) em 1K: 45,5 tok/s ≈ 22 ms/token. Perfil de kernels em 8K soma ~12,4 ms/token de GPU (as ondas rodam em paralelo). O bench `v9_bench` (denso, prompt curto, AR) dá 66,7 tok/s ≈ 15 ms/token. Há vários ms por token que não são kernel: descubra onde (commit/wait de command buffers, readback/sync por token, sampler/policy em CPU, detokenização/SSE, encode de planos, cópias, `spec_step` serializando draft→verify, etc.). Meça antes de mudar (timestamps de CPU e de GPU por etapa).
- Caminho: `engine/crates/server/src/engine_thread.rs` (`generate_spec`), `engine/crates/gpu/src/spec.rs` (`spec_step`), `metal_engine.rs`, `plan.rs` (encode/commit do plano).
- Fatias paralelas: IDXh (fusões em `k_fused.rs`/`plan.rs` — não mexa nos kernels/fusões) e IDXg (MTP em contexto longo em `spec.rs`/`blk_qsa.rs` — coordene mudanças em `spec.rs` mantendo-as pequenas e localizadas no fluxo de host).
- Ganhos também valem para AR (depth 0): reporte 1K depth 0 e depth 2 antes/depois.

## Gate próprio (além do comum)
- Tabela de decomposição do tempo por token (antes/depois) com o método de medição.
- Saída greedy idêntica antes/depois (mesmo prompt, depth 0 e depth 2, ≥ 64 tokens).
- Decode 1K (depth 0 e 2) e 8K (fallback atual) pelo protocolo comum.
