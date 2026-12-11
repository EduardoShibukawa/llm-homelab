---
id: SPEC-001
title: "SPEC-001: API OpenAI-Compatible"
type: spec
status: approved
layer: "5. Technical Specifications (Specs)"
updated: 2026-12-10
---

# SPEC-001: API OpenAI-Compatible

## Endpoints

### POST /v1/chat/completions
- Request: OpenAI chat completions format
- Response: SSE stream (stream=true) ou JSON (stream=false)
- Campos suportados: model, messages, temperature, top_p, top_k, min_p, presence_penalty, repetition_penalty, seed, max_tokens, stream, tools, tool_choice, thinking, thinking_budget, thinking_token_budget, min_thinking_tokens, reasoning_effort, enable_thinking, chat_template_kwargs, reasoning, depth (ignorado), frequency_penalty (ignorado)

### GET /v1/models
- Response: lista de modelos disponíveis

### GET /health
- Response: { ok: true, model: string }

## Sampling parameters

Defaults de produção (mtplx_runtime.json): temp 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, seed null.
Config de teste do gate: ver ASR-001 › Comparabilidade (temp 0.3, seeds distintas por run, a mesma lista nos dois braços).

- temperature: 1.0
- top_p: 0.95
- top_k: 20
- min_p: 0.0
- presence_penalty: 0.0
- repetition_penalty: 1.0
- seed: null (aleatório)

## Thinking parameters

- reasoning_effort: aceito como campo direto (OpenAI format). A presença no topo ou em chat_template_kwargs decide on/off ("minimal"/"none"/"off"/"disable(d)" → off; outros → on); o nível é lido só do topo e só com thinking ligado. Mapeamento: "medium" → "low"; valor inválido → 400
- enable_thinking: bool (topo do request, OpenAI-compatible; MTPLX lê este depois do reasoning_effort)
- chat_template_kwargs.enable_thinking: aceito (OpenAI format)
- thinking: "off" | "low" | "high" | "xhigh" (extensão própria, mapeada para enable_thinking + reasoning_effort; abaixo do reasoning_effort na precedência)
  - "off" → enable_thinking=false
  - outros → enable_thinking=true + reasoning_effort
- Precedência (on/off): reasoning_effort (topo, depois chat_template_kwargs) > thinking (extensão) > enable_thinking (topo) > chat_template_kwargs.enable_thinking > padrão do servidor
- Teto: thinking_budget > thinking_token_budget > reasoning.max_tokens > chat_template_kwargs.thinking_budget > padrão do servidor (teto por effort só com `--agent-thinking-budget auto` e requests com tools; ASR-001) (só inteiro positivo conta; "0" não desliga)
- thinking_budget: null | int (teto de tokens de raciocínio, convenção de mercado)
- thinking_token_budget: aceito (OpenAI format)
- chat_template_kwargs.thinking_budget: aceito (OpenAI format)
- reasoning.max_tokens: aceito (OpenAI format)
- min_thinking_tokens: null | int (mínimo, experimental, desligado por padrão)
- min_thinking_mode: "soft" | "hard" (default: "soft") — apenas para min_thinking_tokens

## Campos de configuração de carga (não por request)

Estes parâmetros afetam o KV cache ou o perfil de carga e não podem mudar por request (prefix cache já rotacionado):
- rope_scaling: "none" | "yarn" (default: "none") — apenas "none" e "yarn" estático
- context_window_size: int | null (default: null, usa padrão do engine: 65.536, alinhado à janela do servidor no protocolo do ASR-001; configurável na carga)
- num_experts_per_token: int (default: 8) — perfil de modelo, não campo de request
- indexer_budget: int (default: 2048) — perfil de carga, não campo de request (seleção por query, não invalida cache; parâmetro de request no MTPLX, mas o engine fixa na carga por simplicidade). Ver PRD-004 › Critérios de aceite

## Formato da resposta

### Non-streaming
- choices[0].message.content: texto gerado
- choices[0].message.reasoning_content: texto de raciocínio (se thinking != off)
- choices[0].message.tool_calls: array de tool calls (se aplicável)
- usage.completion_tokens: total de tokens gerados
- usage.completion_tokens_details.reasoning_tokens: tokens de raciocínio

### Streaming (SSE)
- data: { choices: [{ delta: { content: "..." } }] }
- data: { choices: [{ delta: { reasoning_content: "..." } }] }
- data: { choices: [{ delta: { tool_calls: [{ index, id, function: { name, arguments } }] } }] }
- data: { usage: { ... } } (se stream_options.include_usage)
- data: [DONE]

### Campos de resposta
- finish_reason: "stop" | "length" | "tool_calls"
- usage.completion_tokens: total de tokens gerados
- usage.completion_tokens_details.reasoning_tokens: tokens de raciocínio
- usage.prompt_tokens: tokens do prompt

### Erros
- 400: parâmetro inválido (ex: reasoning_effort inválido)
- 422: request malformado

## Tool-calling

- tools: array de tool definitions (OpenAI format)
- tool_choice: "auto" | "none" | { type: "function", function: { name: string } }
- Response inclui tool_calls quando o modelo decide usar tools
- Parser: 100% em golden set (determinístico)
- End-to-end: não inferioridade da taxa de sucesso contra MTPLX (ver ASR-001: N ≥ 36, margem δ = 20 pp, Newcombe 90%)

## Removidos (não aplicáveis)

- ~~attention_sink~~ (no-op com KV completo)
- ~~chunked attention~~ (mudança de arquitetura, precisa de treino)
- ~~expert_load_balancing: aux_loss~~ (termo de treinamento)
- ~~expert_routing_strategy: top_p/adaptive~~ (pesquisa, não feature)
- ~~context_attention_mode~~ (modelo é esparsa acima de 2048, densa abaixo)
- ~~num_experts_per_token por request~~ (perfil de carga)
- ~~rope_scaling por request~~ (invalida prefix cache)