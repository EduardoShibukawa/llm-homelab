# intents/ — fila de trabalho do llm-homelab

O formato (INTENT, SPEC, DRAFT, estados, aprovação sempre humana e `spec_hash`), o fluxo do
executor e os modelos têm uma cópia só, no agent-harness:

- [Formato e aprovação](https://github.com/EduardoShibukawa/agent-harness/blob/main/intents/README.md)
- [Executor](https://github.com/EduardoShibukawa/agent-harness/blob/main/intents/EXECUTOR.md)
- [Modelos](https://github.com/EduardoShibukawa/agent-harness/tree/main/intents/_templates)

O que é deste repo:

- **Intent geral:** [`docs/INTENT.md`](../docs/INTENT.md) (direção, merge, `pause`, segredos).
  Um INTENT daqui que o contradiga para e vira pergunta ao owner.
- **Ids:** `LH-I<nnn>` para INTENT, `LH-I<nnn>-S<nn>` para SPEC; pasta
  `intents/AAAA-MM-DD-<slug>/`.
- **SPECs:** ficam aqui mesmo; as de `docs/specs/` continuam como referência.
- **Runner do Mac:** [`docs/ci-self-hosted-runner.md`](../docs/ci-self-hosted-runner.md).

Comando do `spec_hash` (sha256 do texto da SPEC e do DRAFT abaixo do bloco do topo):

```
python3 -c 'import hashlib,sys;print(hashlib.sha256(b"".join(open(f,"rb").read().split(b"\n---\n",1)[1] for f in sys.argv[1:])).hexdigest())' Snn-x.spec.md Snn-x.draft.md
```
