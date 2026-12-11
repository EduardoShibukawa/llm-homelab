# Smoke vs Paridade Real (Fase 0.1)

## Smoke (o que este estágio prova)
- Scaffold Rust compila e `cargo test` passa.
- Loader abre o pack real por mmap/header e enxerga tensors (inclui U32/BF16/I64; PLE I64 presente).
- Manifest gerado do pack com contagens por kind/role e mapeamento PLE 1-indexed.
- Tokenizer Rust (BPE + pat_str + especiais) passa **55/55** goldens (reverificado 2026-12-11) byte-a-byte gerados do MTPLX limpo (`TokenizerWrapper/Qwen4Tokenizer`).
- Encoder Rust passa **12/12** goldens (reverificado 2026-12-11) de segmentos/ids na matriz atual.
- Goldens gerados com extração limpa `mtplx@3e6782b2` e manifest registra env/versões/sha256.

## NÃO é paridade real (ainda bloqueado)
- Sem forward do modelo em Rust.
- Sem dumps teacher-forced de logits/hidden states/estados GDN/QSA/PLE contra o modelo carregado com pack weights reais.
- Sem comparação KL/top-1/erro-rel por camada (bloqueadores 5/6 do VALIDATION_REPORT).
- Sem tool-result reorder completo, parser de saída, nem corpus de borda exaustivo.
- Sem medição mlx-c (rota padrão ainda não validada por dado).

## Critério para "pronto por bloco" (Fase 0.2+)
- Dump de referência do MTPLX limpo no mesmo pack/prompt/config.
- Erro relativo por camada < 1e-2 (bf16) / tolerância fp32 separada (<=1e-4 a definir).
- KL(p_mtplx||p_rust) < 1e-3; top-1 >= 99.5%.
- Greedy decode idêntico até quase-empate (ε ULP bf16, logado).
