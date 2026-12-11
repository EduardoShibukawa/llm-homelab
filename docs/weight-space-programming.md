---
id: RES-WEIGHT-SPACE
title: "Weight-Space Programming — leitura e conexão com o homelab"
type: research
status: active
layer: "10. Research, Explorations & Tooling References"
updated: 2026-12-10
---

# Weight-Space Programming — leitura e conexão com o homelab

_Leitura feita em 21/11/2026. Fonte: post de blog do MIT CSAIL (não é paper de método)._

> **Status: leitura registrada — ZERO ações pendentes.** Nada aqui muda decisões já
> tomadas no projeto (NCM arquivado, veredito do inkling, baselines). O valor deste
> doc é (a) registrar o conceito e os resultados e (b) nomear a relação entre o
> achado do artigo e o workaround de thinking que aplicamos no `inkling-2-mini`.

## 1. O que é

**Fonte:** Rikiya Takehi, Jayden Teoh, Alex Zhang, Omar Khattab (MIT CSAIL),
_"Sparks of Weight-Space Programming: LLMs can natively read & write neural
network weights"_, 02/11/2026 (resposta a comentários em 12/11).
https://rikiyat.github.io/blog/weight-space-programming/

**Tese:** tratar os pesos de uma rede como um **programa** que pode ser lido e
editado diretamente por um LLM que raciocina sobre eles, em vez de deixá-los só ao
otimizador (Adam/Muon). O "programador" é um modelo frontier (GPT-6 "Astra"),
usando linguagem natural, sem gradiente e sem loop de treino; às vezes com um
kernel Python como ferramenta, às vezes só com os pesos crus como texto.

Os autores são explícitos: **não é um método**, é o nome de um conceito / uma
capacidade emergente. Não propõe algoritmo de edição nem competiu com
interpretabilidade humana. Logs completos: https://github.com/RikiyaT/lm_understand-logs

## 2. Experimentos

Todos com GPT-6 "Astra".

| # | Tarefa | Resultado |
|---|--------|-----------|
| 1 | Identificar o jogo (Breakout/Pong/Pac-Man/Freeway) só dos 17.253 pesos de um MLP | acertou os 4 |
| 2 | Dizer qual forma (círculo/triângulo/quadrado) gera um DDPM, só dos pesos | acertou |
| 3 | Identificar idioma (Python/romaji/inglês) e heads de cópia, só dos blocos middle de um LM 7,2M | acertou; heads bateram com a medição real |
| 4 | Consertar policy de carrinho que trava na rampa, editando 3,5% dos pesos | 0% → 100% em 1.024 episódios |
| 5 | Escrever pesos do zero para 3 MinAtar | bateu PPO com 100M passos |
| 6 | Escrever rede de Go 9×9 (1,48M pesos) com orçamento de forward passes | bateu PPO equal-sized treinado em 20M jogos |
| 7 | Detectar qual de dois Gemma 3 270M é bajulador | **falhou** com pesos sozinhos; conseguiu só com attention patterns |
| 8 | Melhorar Qwen3.5-0.8B em matemática editando 0,016% dos pesos | MATH-500 7,9%→48,1%; GSM8K 13,8%→67,1%; IFEval 21%→62,3% |

**Achado central (Exp. 8):** o modelo pequeno entra em *loop* de pensamento — 93%
das respostas batem no limite de 32.768 tokens. Astra rastreou o loop a uma
direção escrita pelos MLPs das camadas 15 e 19 e subtraiu essa direção de 64
colunas de saída (131.072 pesos = 0,016% do modelo), sem gradiente e sem treino.
O efeito generalizou para fora de matemática (IFEval 3×), porque loops não são
específicos de math.

**Contraponto importante (experimento adicional):** com Gemma 3 270M, que quase
não dá loop (8,5% batem no limite, vs 93% do Qwen), Astra **não conseguiu**
melhorar (MATH-500 6,8% → 7,0–7,7%, ganho reportado como "não estabelecido").
Conclusão dos autores: editar pesos pode **remover um obstáculo que esconde uma
habilidade**, mas não **criar habilidade que o modelo não tem**. O Exp. 7 (falha)
reforça o limite: "ler intenção dos pesos" ainda é falho em escala maior.

## 3. O que muda (e o que não muda) no homelab

### Não muda nada das decisões tomadas
- O stack continua Ollama-only na porta 8090; NCM já arquivado (ver
  `docs/ncm-modelos.md`); veredito do inkling e baselines intactos.
- O artigo usa modelos frontier indisponíveis localmente e edita arquiteturas
  pequenas / safetensors — originalmente sem GGUF.

### Existe modelo público que "usa" isso? Sim — mas é artefato de pesquisa
Confirmado nas fontes oficiais em 21/11/2026:
- **Checkpoint editado (Exp. 8):** `RikiyaT/Qwen3.5-0.8B-weight-space-programming`
  (Apache 2.0, 0,9B, BF16). Só **dois tensores** diferem do base: `down_proj`
  das camadas 15 e 19; o diff é bit-exact e publicado em `lm_understand-logs`.
  Re-run independente no H200 deu **51,0% no MATH-500** (vs 7,9% base).
- **GGUFs já existem** (comunidade, não oficiais), então tecnicamente dá para
  carregar no Ollama/llama.cpp: `NotCherry/...-GGUF` e `Aflah012/...-gguf`,
  além de ONNX, LiteRT e 4 finetunes. São conversões do checkpoint, não um
  "modelo com weight-space programming embutido".
- É um **Qwen3.5-0.8B** modificado — modelo minúsculo, fraco para o nosso uso.
  Mesmo com o edit, 31,6% das respostas ainda batem no limite de tokens. A
  edição removeu o loop, não criou habilidade (ver §2). Para os nossos
  baselines (92–93% HumanEval+) é irrelevante; o ganho é específico de
  "destravar" um modelo que quase não respondia.
- Réplicas/extensões da comunidade existem (citadas na resposta a comentários
  do post) e o próprio post anuncia um benchmark/harness em construção —
  a busca web genérica estava indisponível, então o estado completo da
  comunidade não foi verificado além destas fontes primárias.

### Conexão direta com o nosso caso do Inkling
O paralelo é conceitual e vale registrar:

| Artigo (Exp. 8) | Nosso caso (`docs/inkling-2-mini.md`, §5) |
|---|---|
| Qwen3.5-0.8B com thinking entra em loop, consome o orçamento e quase nunca responde | Inkling com `think:true` (= `high`) gera loop de 8192 tokens de `thinking` e deixa `content` vazio (`finish=length`) |
| Identificar a direção responsável e removê-la dos pesos (0,016%) | Diagnosticar o modo de falha e contorná-lo **via decoding**: `think:low` produz código limpo, 7 tarefas vazias regeneradas → 92,7% |
| Editar pesos remove um obstáculo, não cria habilidade | `think:low` só libera o que o modelo já sabe: 2 das 7 (132, 145) seguem esgotando 8192 — não há gain de capacidade, só de acesso |

Ou seja: fizemos, no nível de **inferência**, o análogo ao que o artigo faz no
nível de **pesos** — remover um comportamento (loop) que escondia uma habilidade
já presente, sem treino e sem tocar no modelo. A diferença é de camada: eles
editam o weight space; nós ajustamos o controle de raciocínio na API.

### Lição de metodologia
O Exp. 7 e o experimento com Gemma são bons lembretes do porquê **medimos
comportamento** (HumanEval+, seeds, Wilson CI) em vez de inferir capacidade a
partir da estrutura do modelo — exatamente o que nos levou a retractar o 91,5%
para 92,7% quando descobrimos que as saídas vazias eram configuração, não falha.

## 4. Referências

- Artigo: https://rikiyat.github.io/blog/weight-space-programming/
- Logs de todos os experimentos: https://github.com/RikiyaT/lm_understand-logs
- Modelo Qwen3.5-0.8B editado (Exp. 8): https://huggingface.co/RikiyaT/Qwen3.5-0.8B-weight-space-programming
- Citação: Takehi, Teoh, Zhang & Khattab, "Sparks of Weight-Space Programming",
  nov/2026. BibTeX no fim do post.
