# Worker IDXh — dispatches/token < 500 com paridade

Leia primeiro `docs/tasks/_worker_specs/TIDX-COMMON.md`.

## Alvo
- `idxc_plan` (decode com indexer ligado) com **< 500 dispatches/token**, fused rel_l2 **< 2e-2** contra o serial e unfused bit-exato. Hoje: 946 com paridade; a variante `idxf_deep` chega a 486 mas dá rel_l2 6,081e-2 (606 → 2,065e-2).
- Ganho de decode medido (protocolo comum, 1K e 8K) — reporte antes/depois.

## Fatos úteis (não prescritivos)
- rel_l2 de 6e-2 com top1 igual é grande demais para ser só ordem de soma em f32; trate como provável bug numa fusão até provar o contrário. Bisecte: ligue as fusões profundas uma a uma e meça rel_l2 por fusão/camada contra o serial. Quantifique o piso de arredondamento legítimo (ex.: mesma fusão em f32 vs ordem alternativa) antes de aceitar qualquer erro.
- O código das fusões profundas já existe (não commitado na IDXf, agora no checkpoint): `engine/crates/gpu/src/k_fused.rs`, `plan.rs` (`idxf_deep`, `SRC_IDXF_STRICT`, `SRC_IDXF_QMV`), `kernels/`.
- Menos dispatches só importa se virar tok/s: se uma fusão reduz contagem mas não reduz tempo (A/B), registre e prefira as que reduzem tempo.
- Uma fatia paralela (IDXg) mexe em `spec.rs`/`blk_qsa.rs`/indexer para MTP; evite mexer nesses arquivos.
- Se ao fim o piso com paridade for > 500, entregue o menor número com paridade provada e a análise do que bloqueia (com rel_l2 por fusão) — não relaxe o 2e-2.

## Gate próprio (além do comum)
- `idxc_plan` mostrando a contagem de dispatches e rel_l2 da configuração de produção (a que o servidor usa).
- Contagem de dispatches V9 (denso) também reportada; V9 E2E PASS.
