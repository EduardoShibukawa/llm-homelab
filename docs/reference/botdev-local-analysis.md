# bot.dev `/local` (48 GB) + botdevhq/mlx-serve — análise para llm-homelab (Rust+Metal)

Data da análise: 2026-12-22
Referência pedida: https://bot.dev/local#tab-local-48 (aba 48 GB da "Local AI Hardware Guide")
Runtime: https://github.com/botdevhq/mlx-serve (fork Apache-2.0/MIT de `ddalcu/mlx-serve`, Zig + MLX + llama.cpp)
Página completa para agentes: https://bot.dev/llms-full.txt (seção 7, atualizada 2026-12-21 — já descreve v4/botdev.12; a aba HTML ainda mostra números v2/botdev.8–9)

## TL;DR (o que mais importa para nós)

O pick de 48 GB do bot.dev é o **Mistral 5 Nano 95B A7B** (MoE, 512 experts roteados, 3-step MTP nativo, visão Pixtral 3,11 GiB carregada sob demanda) em **MLX safetensors** com compressão **BG4v3 trellis 2,0/2,0 bpw** só nos experts roteados. O runtime é MLX (não Metal direto) e tudo roda em RAM, sem SSD offload.

Números na aba 48 GB (v2, `botdev.8/9`, M4 Pro 64 GB limitado a 36 GiB / M5 Ultra):
- Pesos de texto **31,0 GiB** (34,1 GiB com visão), **34,6 GiB** wired peak com MTP em 32K, 0 swapouts.
- Decode **32,5–39,3 tok/s** (MTP on) vs **25,3 tok/s** (MTP off); 4 requisições somam 58,8 tok/s (MTP ocioso em batch).
- Leitura de prompt: 409/403 tok/s a 4K/32K (M4 Pro, botdev.9) — o gargalo deles era prefill; botdev.7/botdev.9 atacaram exatamente isso.
- Qualidade vs Lossless: KL 0,1065, top-5 96,96% (v1 0,1665 → v2 −36%); 48/49 visão.
- `llms-full.txt` (v4, `botdev.12`): 29,7 GiB carregados, **42,3 tok/s** em código 4K, **350 tok/s** prefill 13K frio, **0,24 s** 13K em cache, KL 0,0601, 20/20 extração, 4/8 PRs reais, licença Mistral 5 Ecosystem Open-Weight (não é Apache).

Nosso `llmh` já está à frente em decode (137–151 tok/s single, 180,9 tok/s B=8) e prefill (~1,1K tok/s a 8K), mas atrás em: **peso carregado** (35B q4 vs 29,7 GiB), **cache de prompt em disco/prefix 13K em 0,24 s**, **visão sob demanda com descarregamento**, e **gate adaptativo de especulação**.

## 1) Pesos e quantização

- **BG4v3 trellis uniforme 2,0/2,0 bpw nos 512 experts roteados** (código trellis 256 estados MSB-first, rotação RHT-256 na entrada, escalas FP16 por linha, 28 shards roteados + 8 shards nativos). Spine MXFP8 (atenção + shared experts), GDP linear attention, embeddings/head, routers e cabeça MTP 3-step ficam em precisão nativa. Zero calibração, zero poda de experts.
- Nomes que aparecem na página: **BG4v3** (formato trellis), **MXFP8** (spine), **MXFP4** (base).
- Ideia portável: comprimir **só experts roteados** com codec trellis ~2 bpw e manter o resto (attention/head/router/MTP) nativo. É ortogonal ao nosso `u8 group-16` (S3). Para o nosso Qwen4 35B (256 experts top-8), experts são o grosso do working set; 2 bit/expert cortaria ~30–40% dos bytes lidos por token (bandwidth-bound). Custo: decodificar trellis no kernel de GEMV (pesado em MSL) e risco numérico; precisaria de gate KL/top1 próprio.

## 2) Prefill / leitura de prompt

- `botdev.7` adicionou **kernel de leitura de prompt para GPUs M1–M4** (mesmo code path barato dos mais novos): M4 Pro subiu de 92 → 391 tok/s (4K) e 91 → 365 tok/s (32K). Antes o prefill era o gargalo declarado.
- **Int8 Q/K prefill attention (NAX/M5)**: quantiza Q por 64 linhas e K por 32 chaves, subtraindo a média de cada head antes; P e V ficam half. Decode e larguras <64 linhas usam kernel normal. Só caminho causal head-dim 256; modelos com attention esparsa própria (`qwen4_exp`, >2.048 tok) não usam a rota.
- **Int8 prefill projections (NAX/M5, com DFlash drafter)**: projeções relaid-out para os kernels de verify do drafter, ativações int8 acima de 128 linhas; lossy, atrás de toggle `int8_prefill`. Qwen3.8-27B: prefill +27–34%, KLD ~0,0013, top-1 97,5–98%.
- **Sliding-window trim**: modelos de janela deslizante cortam toda leitura de atenção para a janela, inclusive em chunks de prompt e passos especulativos.
- Aplicação: já temos `k_attn_sparse_2pass_1_i8` (nossa rota int8 é parecida com a deles, e cobre Q/K/V). O que falta é o equivalente ao **int8 nas projeções de prefill** (trunk + verify) atrás de toggle — ganho citado de +27–34%.

## 3) Speculative decoding (4 sabores, todos exact/greedy-equivalent)

- **Native MTP** (Qwen 3.5/3.6/3.8): controller **auto-ajusta a profundidade por requisição**; sidecars MoE suportados; auto-load.
- **PLD (Prompt Lookup Decoding)**: n-gram em `prompt + generated_tokens`, default-on, vence em loop de agente/code edit/RAG.
- **DFlash draft companions**: drafter block-draft por pasta `drafter/`, tamanho adaptado à RAM; ~2× em Muse-Glimmer.
- **Gemma 4 assistant drafter**: cross-attention no KV do target (não duplica pesos).
- **Gate adaptativo por prompt (3-gram repetition score)**: desliga especulação em conteúdo novo (criação/Q&A one-shot) para não pagar verify; **gate de aceitação em runtime**: desliga no meio do decode se aceitação por draft cair abaixo do break-even, sticky até o fim da requisição. Vale para as 4 APIs, streaming e tools.
- Aplicação direta: temos MTP adaptativo (`LLMH_MTP_ADAPTIVE=1`) e lookup draft. O que não temos é o **gate de saída** (desligar quando aceitação < break-even) e o gate por novidade do prompt. Também confirmam que **em B>1 MTP fica ocioso** (igual ao que medimos: batch rende mais que MTP).

## 4) Memória, cache e runtime

- **Teto de GPU explícito**: `--gpu-ceiling-gib 36` reproduz um Mac 48 GB num M4 Pro 64 GB; `--ctx-size 32768 --max-concurrent 2` é o ponto seguro; `sysctl iogpu.wired_limit_mb=40960` só em Mac dedicado.
- **Visão lazy**: torre de 3,11 GiB só carrega na primeira imagem; em 48 GB, o servidor reduz screenshots grandes e descarrega a torre antes do modelo ler o prompt; em Macs maiores fica quente e descarrega após 60 s idle. `--no-vision` serve só texto. (Nossa `vision.rs` roda em CPU f32 e leva ~51–65 s por imagem; a deles é GPU e lazy.)
- **Prefix cache** on por default, `--prefix-cache-entries/-mem`, também **em disco** (`--prefix-cache-disk`, `--prefix-cache-mem 1GB` no 64 GB cortou latência de prompt 13K em cache ~143×, até 0,24 s). Um load com `int8 prefill` mantém cache SSD sob raiz própria.
- **Contínuo batching** default 1; ~1,6× total a 4-way em modelos densos.
- **KV quant**: `--kv-quant` off default; 8-bit/4-bit economiza 2×/4× KV ao custo de ~10% decode (2–4K) e ~18% a 42K com leituras packed fundidas (auto ≥8K).
- **Fast decode para atenção bf16** (`--no-decode-attn-quant`): cópia quantizada só para decode, prefill fica denso; −23% tempo/token em modelos com atenção bf16.
- **CLI/config**: `pi`, T3, Claude Code, Codex, Cursor via `http://127.0.0.1:8080/v1`; `/v1/chat/completions` e `/v1/completions`; `/v1/messages`/`/v1/responses` só em builds novos com validação (Mistral 5 validado em Messages a partir do botdev.12).

## 5) O que não se aplica / limites

- **Licença do modelo** (Mistral 5 Ecosystem Open-Weight, não Apache) e do pack BG4v3 — a licença cobre uso do modelo derivado; o runtime é MIT/Apache.
- **Números de 48 GB não foram medidos em Mac 48 GB físico** (a própria página diz: rodou num M4 Pro 64 GB com teto de 36 GiB). Não usar como promessa para o nosso M3 Max 48 GB.
- **MLX vs nosso Metal direto**: os ganhos de kernel deles (NAX/M5 int8, prompt kernel M1–M4) não são copiáveis como código; o que copia é a **ideia** (quantizar projeções de prefill, trim de janela, cache de prompt em disco, gate de especulação).
- **Modelo diferente**: Mistral 5 Nano 95B A7B vs nosso Qwen4-35B-A3B; A7B (7B ativos) lê muito menos por token, por isso 32–42 tok/s deles vs 100–150 nossos não são comparáveis diretamente.
- **Nosso foco continua prefill/TTFT e contexto longo** (32K ~34 s, TTFT 8K ~7,4 s): é exatamente onde eles investiram (kernel M1–M4, int8 Q/K prefill, prefix cache em disco).

## Fontes consultadas

- https://bot.dev/local#tab-local-48 (texto da página, 2026-12-22)
- https://bot.dev/llms-full.txt (seção 7, atualizada 2026-12-21; v4/botdev.12)
- https://huggingface.co/botdevhq/Mistral-5-Nano-95B-MLX-48GB (model card: BG4v3, benchmarks, qualidade, licença, flags de 48 GB)
- https://github.com/botdevhq/mlx-serve (README) e `docs/performance.md` (speculative decoding, int8 prefill, tuning)
