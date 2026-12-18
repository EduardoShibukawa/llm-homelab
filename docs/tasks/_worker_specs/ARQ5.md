# ARQ5 — A/B do perfil de release

Leia `ARQ-COMMON.md`. Recurso: GPU quieta. Depende de ARQ0a e ARQ0b.

## Alvo
Medir `[profile.release]` com `lto = "fat"` e `codegen-units = 1` (e `lto = "thin"` como alternativa) contra o padrão atual:
- servidor 1K/8K/32K, A/B alternado N=3;
- `v9_bench` (startup e decode);
- tempo de build limpo.

`panic = "abort"` fica **fora** (precisa de decisão do owner).

## Decisão
Adotar só com ganho além do ruído em pelo menos uma métrica e sem regressão em outra. Se não houver ganho, reporte e não altere o `Cargo.toml`.

## Posse
`engine/Cargo.toml` (só a seção de profile).

## Gates
G-build, G-ident, G-pack, G-perf, ratchet.

## Adendo do coordenador (2026-12-18)
- Base: commit da ARQ2 (`judge-ARQ2`). `panic = "abort"` está fora por decisão do owner (DECISIONS 2026-12-17, item 6). Sem commit; o coordenador integra.
- Os braços são builds diferentes do mesmo código: use `CARGO_TARGET_DIR` separado por perfil (`/tmp/arq5/target-<perfil>`) e alterne servidores (`make ab` não serve para perfis; adapte com um wrapper em `/tmp/arq5/` que reuse `docs/tasks/_runner/arq0c.py`). N ≥ 5 por braço, alternado, A/A ≤ 1% (se não fechar, normalize por ciclos como na IDXv e grave o CSV de clock por requisição). Inclua TTFT 8K/32K além do decode, e o `ab-v14d`-like em processo se útil.
- Hashes intactos (`f3fdf74321a79fb7`, `f33bb1fa13d4e76b`, `78efbe36f8e3ef38`, `b95de5c0ea1713b7`) no perfil escolhido.
- Relatório `docs/tasks/_worker_reports/ARQ5.md`, brutos em `/tmp/arq5/`. Não regrave `bench_V*.json` em janela < 1,2 GHz.
