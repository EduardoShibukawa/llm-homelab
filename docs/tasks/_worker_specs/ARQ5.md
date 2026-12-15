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
