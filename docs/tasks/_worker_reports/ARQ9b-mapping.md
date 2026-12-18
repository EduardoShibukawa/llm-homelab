# ARQ9b — Mapeamento HF (Qwen4-35B-A3B) → pack runtime

## Fonte observada (pack alinhado atual)
Prefixo: `language_model.model.*` (pack MTPLX alinhado, 5 shards).

### Tensors por bloco (ex.: layer 0, GDN)
- `...layers.0.attn_hyper_connection.{block_inject_weight.weight,hc_norm.weight,input_mix_weight_down.weight,input_mix_weight_up.weight}`
- `...layers.0.linear_attn.{A_log,conv1d.weight,dt_bias,norm.weight}`
- `...layers.0.linear_attn.in_proj_{a,b,qkv,z}.{weight,scales,biases}` (quantizado)
- `...layers.0.linear_attn.out_proj.{weight,scales,biases}`
- `...layers.0.mlp_hyper_connection.*` (mesma estrutura HC)
- `...layers.0.mlp.gate.{weight,scales,biases}`
- `...layers.0.mlp.shared_expert.{gate_proj,up_proj,down_proj}.{weight,scales,biases}`
- `...layers.0.mlp.shared_expert_gate.{weight,scales,biases}`
- `...layers.0.mlp.switch_mlp.{down_proj,gate_proj,up_proj}.*` (experts)

### Camada QSA (full_attention)
- `...layers.N.self_attn.{q_proj,k_proj,v_proj,o_proj}.{weight,scales,biases}`
- `...layers.N.self_attn.{q_norm,k_norm}.weight`
- indexer: `...layers.N.self_attn.indexer.*` (k_norm, q_norm, wqkv proj) — presente no pack.

### Topo/embeddings
- `language_model.model.embed_tokens.{weight,scales,biases}`
- `language_model.model.norm.weight`
- `language_model.lm_head.{weight,scales,biases}` (ou tied)
- PLE: `language_model.model.ple.*` (token_count, gate_down/gate_up, pos_embeds, proj, norm, rope, ffn, routed biases/scales)

## Mapeamento HF → pack (a confirmar no config.json/safetensors oficiais)
HF típico: `model.layers.{i}.linear_attn.*`, `model.layers.{i}.self_attn.*`, `model.embed_tokens.weight`, `model.norm.weight`, `lm_head.weight`.

Regras:
1. Prefixo: `model.` (HF) -> `language_model.model.` (pack). `lm_head` -> `language_model.lm_head`.
2. Pesos densos/lineares HF BF16/FP8 -> quantizar para `{weight,scales,biases}` (q4/q8) conforme grupo esperado pelo kernel (`qmv`/`qmm`).
3. Normas/conv/A_log/dt_bias/HC weights permanecem BF16/F32 conforme dtype do pack.
4. MoE experts: HF `experts.{e}.{gate,up,down}_proj` -> `switch_mlp.*` layout empacotado (verificar ordem/packing no loader).
5. Indexer QSA: confirmar presença no HF oficial (MTPLX pack inclui; oficial pode diferir) — fallback = sem indexer.

## Esqueleto importador (ARQ9b)
CLI: `engine/target/release/hf2pack --hf <dir|repo> --out <pack_dir> --quant q4 --group 64`
Passos:
1. Ler `config.json` + safetensors shards (HF).
2. Construir profile (`model_profile.json`) a partir do config.
3. Mapear nomes + dequant FP8/BF16 -> f32 intermediário.
4. Quantizar por tensor (q4/q8) e escrever safetensors alinhados (compat `pack_align`).
5. Copiar tokenizer/chat_template/generation_config.
6. Validar: load no server + smoke `/v1/models` + geração greedy curta.

## Riscos
- Diferença de nomes entre release HF e pack MTPLX (indexer/PLE).
- FP8 scale format (per-tensor vs block) precisa casar com dequant.
- Empacotamento MoE (switch_mlp) é específico do runtime.
