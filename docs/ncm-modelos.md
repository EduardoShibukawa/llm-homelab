---
id: RES-NCM-MODELOS
title: "Modelos NCM (Next-Concept Modeling) — pesquisa e viabilidade no homelab"
type: research
status: active
layer: "10. Research, Explorations & Tooling References"
updated: 2026-12-10
---

# Modelos NCM (Next-Concept Modeling) — pesquisa e viabilidade no homelab

_Pesquisa feita em 21/11/2026. FONTES consultadas diretamente via APIs do arxiv, HuggingFace e GitHub (a busca textual genérica do websearch não indexa bem o tema)._

> **Status: pesquisa arquivada — NÃO aplicável ao homelab.** O stack é todo Ollama (porta 8090); o NCM usa arquitetura custom (RVQ + planner + decoder em `safetensors`) que não roda no Ollama/llama.cpp e não converte para GGUF. Decisão (21/11/2026): **não** instalar `torch`, **não** baixar o checkpoint, **não** integrar ao bench. O valor do documento é registrarpaper/arquitetura como ideia, não como candidato a teste local.

## 1. O que é NCM

**Paper:** arXiv:2610.14162v1 — _"Next-Concept Modeling: Fast, Parallel Coarse-to-Fine Text Generation"_ (Hermann Kumbong, Ishan S. Khare, Iddah Mlauzi, Andrew Woen, Charles Ding, E. Kelly Buchanan, Simran Arora, Azalia Mirhoseini, Christopher Ré). Submetido 09/10/2026.

Ideia central: em vez de gerar token por token (autorregressivo) ou fazer denoising iterativo do comprimento inteiro (DLMs), o NCM usa um **esquema coarse-to-fine em duas etapas**:

1. Um **RVQ-VAE multiescala** (residual vector quantization) comprime texto numa hierarquia de códigos discretos — vários níveis de "conceito", do mais grotesco ao mais fino.
2. Um **transformer gera um nível por vez**, predizendo **todos os códigos daquele nível em paralelo** (semi-autorregressivo entre níveis, paralelo dentro do nível).

Resultados relatados (paper, em escalas de parâmetros pareadas):
- **LM1B**: melhor perplexidade generativa que o melhor baseline DLM, **~21× mais rápido**.
- **OpenWebText**: competitivo com o melhor DLM, **~10× mais rápido**.
- **XSum**: mesmo ROUGE-L do melhor DLM, **~31× mais rápido**.
- **Sudoku** (raciocínio): supera baselines autorregressivos e de difusão em todas as dificuldades, com menos avaliações de função.

**A vantagem real é em uma única requisição (single-request), não em batch.** O prompt é reprocessado a cada passagem de nível, e a saída tem tamanho fixo.

## 2. Modelo público disponível (é o único que achei)

**HuggingFace:** `Kanz4kii/Next-Concept-Modeling` — licença **MIT**, não-gated, criado em 28/10/2026. ~90 downloads, 1 like. É um **NCM v2 "100M SFT"**, **não é o checkpoint oficial do paper da Stanford** — é uma implementação/reprodução independente.

| Item | Valor |
|---|---|
| Parâmetros | 145.239.040 F32 (total), ~101.88M "ativos" declarados no README |
| Peso no HF | `model.safetensors`, ~582 MB (F32) |
| Arquitetura | 5 camadas ConceptPlanner (`D_c=384`) + 5 camadas SurfaceDecoder (`D=768`) |
| RVQ | 4 codebooks (`num_quantizers=4`), `r=4` tokens por conceito → 16× menos pares de atenção de alto nível |
| Vocabulário | 50.304 (BPE estilo GPT-2) |
| Contexto | `max_seq_len=1024` |
| Pré-treino | 1B tokens de `HuggingFaceFW/fineweb-edu` |
| SFT | 10.000 diálogos de `yahma/alpaca-cleaned` |
| Pipeline | `text-generation`, `pytorch`, `safetensors` |

**Código:** https://github.com/Kanz4kii/Next-Concept-Modeling — implementação completa (`model.py`, `planner.py`, `decoder.py`, `vq_tokenizer.py`, `generate.py`, `train.py`, `sft_train.py`), MIT. `generate.py` já resolve checkpoint via Hub e tem fallback de device **CUDA → MPS → CPU**.

Benchmark do autor (RTX 5050 8GB, bf16, vs GPT-2 124M):
- Inferência single-stream (B=1, 128 tok): **122,4 tok/s** vs 67,1 tok/s do GPT-2 (**1,82×**).
- Inferência high-batch (B=64, 8192 tok): **7.357 tok/s** vs 3.840 (**1,92×**).
- Treino B=8: 27.652 tok/s vs 455 (**60,8×**, sem VRAM spillover).

_Nota: são números do próprio autor, em GPU NVIDIA, bf16 + FlashAttention. Não são comparáveis diretamente aos nossos tok/s de FP4 dequant em M3 Max._

## 3. Viabilidade no M3 Max (48 GB, arm64)

**Tecnicamente viável e barato.** O modelo é ~145M parâmetros — cabe em memória com folga, mesmo em F32. O `generate.py` detecta `torch.backends.mps.is_available()` e roda no GPU da Apple. Não há dependência de CUDA.

**Porém, o ambiente atual não está pronto:**
- O `.venv` do homelab **não tem `torch`** (tem `transformers 5.22.1` e `safetensors`).
- `requirements.txt` do repo pede `torch>=2.4`, `vector-quantize-pytorch>=1.20`, `transformers`, `datasets`, `safetensors`, `bitsandbytes`, `wandb`, `tqdm`. No macOS, `bitsandbytes` e `wandb` não são necessários para inferência — dá para instalar só `torch`, `vector-quantize-pytorch`, `transformers`, `safetensors`, `tqdm`.

**Plano de teste sugerido (isolado do `.venv` do bench):**
1. Criar venv dedicado: `python3 -m venv tools/ncm-venv` (ou `uv venv tools/ncm-venv`).
2. `pip install torch vector-quantize-pytorch transformers safetensors tqdm` (wheel arm64 do torch para macOS; ~1 GB).
3. `git clone https://github.com/Kanz4kii/Next-Concept-Modeling.git tools/ncm` (ou só baixar os `.py` + tokenizer).
4. `python generate.py --hf-repo Kanz4kii/Next-Concept-Modeling --chat --prompt "... " --max-new-tokens 128 --token-temperature 0.5 --min-p 0.05 --repetition-penalty 1.25`.
5. Medir tok/s no M3 Max em MPS e em CPU, comparar com nossos ~28 tok/s (Inkling FP4) e 149,7 tok/s (deepseek-coder-v2:16b).
6. Rodar os 4 prompts de exemplo do README da model card + um teste em português (o modelo é `en`).

Custo estimado: download ~582 MB + instalação do torch (~1 GB). Tempo: minutos.

## 4. O que NCM **não** é — limitações para o bench

- **Não é compatível com Ollama / llama.cpp.** Arquitetura custom (RVQ + planner + decoder), `safetensors` puro. Não dá para servir na porta 8090 via `llama-server` nem converter para GGUF.
- **Escala pequena demais para comparar com o bench.** É um modelo de ~100M (classe GPT-2 124M). HumanEval+ com ele deve dar ~0% — não é uma comparação justa com nossos 20B+ (91–93%). O valor é **arquitetural/exploratório**, não de qualidade de código.
- **Saída de tamanho fixo** (`--max-new-tokens`), sem streaming real (gera nível por nível).
- **Sem ferramentas, sem visão, sem JSON mode, sem thinking.** Não substitui nenhum dos modelos do bench.
- Paper/artigo apontam **erros com nomes e números** e qualidade mista vs autorregressivo em tarefas de conhecimento factual. Implementação de terceiros, não oficial do paper.

**Recomendação:** fazer o smoke test (item 3 acima) e documentar em `docs/`, medindo tok/s no M3 Max. **Não integrar ao score de qualidade do bench** — integrar apenas como "prova de conceito NCM" com nota de que não é comparável.

## 5. Fontes

- Paper: https://arxiv.org/abs/2610.14162v1 · PDF: https://arxiv.org/pdf/2610.14162v1
- Checkpoint: https://huggingface.co/Kanz4kii/Next-Concept-Modeling (MIT)
- Código: https://github.com/Kanz4kii/Next-Concept-Modeling
- Artigo explicativo: https://www.mindstudio.ai/blog/next-concept-models-ncm-explained
