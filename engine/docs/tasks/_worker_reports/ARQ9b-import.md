# ARQ9b — HF import (hf2pack.rs)

Implementado em `engine/crates/server/src/bin/hf2pack.rs`:

- `map_hf_name(name)`: `model.` -> `language_model.model.`, `lm_head.` -> `language_model.lm_head.`; resto mantido igual.
- `parse_shard`: lê o header de cada `.safetensors` no dir `--hf` (sem carregar data), valida `data_offsets`, ordena tensores por offset e detecta sobreposição.
- `merge_shards`: consolida todos os shards em **um único safetensors de saída** (`model.safetensors`): header JSON com nomes remapeados e `data_offsets` renumerados sequencialmente, padding de espaços para alinhamento de 8 bytes, e bytes raw copiados verbatim tensor a tensor via seek/copy (sem quantização).
- `is_quantized_weight(name, dtype, shape) -> bool`: `true` se `name` termina com `.weight`, `shape.len() == 2` e o nome não contém `norm`/`conv1d`/`embed_tokens`/`lm_head`/`rotary`. `dtype` ainda não é usado (reservado para a etapa futura de quantização).
- No loop de cópia de `merge_shards`, tensores identificados por `is_quantized_weight` são logados com `TODO quant: <name> (dtype ..., shape ...) — copying raw for now`; por enquanto todos os tensores (quantizáveis ou não) são copiados raw, verbatim.
- Colisões de nome mapeado e shards vazios são rejeitados com erro.
- `model_profile.json` continua sendo escrito no dir de saída.

Verificação: `cargo check -p server --release` passa sem erros.