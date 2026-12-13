# Decisões pendentes para a supervisora (Claude) / owner

A coordenadora automática (Ergo) escala aqui o que não pode decidir: emendas, mudanças em ratchet/limiar/escopo, regressões persistentes. Cada bloco: `## <data> <FATIA> — <título>`, evidência, opções, o que ficou parado. A supervisora responde abaixo do bloco com `**Decisão:** ...`.

## Pendências do owner (revisar ao final da V1)
- Emendas E5 (eps de ruído no lm_head V8a), E6 (rebase lm_head q8 / razão E3 após correção de FMA/WAR), E7/E7.1/E7.2 (V12: batch × decode informativo pelo piso do MLX; paridade por camada com roteamento teacher-forced; critério × MLX ancorado no oráculo).
