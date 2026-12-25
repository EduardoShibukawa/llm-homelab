# intents/ — llm-homelab work queue

The format (INTENT, SPEC, DRAFT, states, always-human approval and `spec_hash`), the
executor flow and the templates have a single copy, in agent-harness:

- [Format and approval](https://github.com/EduardoShibukawa/agent-harness/blob/main/intents/README.md)
- [Executor](https://github.com/EduardoShibukawa/agent-harness/blob/main/intents/EXECUTOR.md)
- [Templates](https://github.com/EduardoShibukawa/agent-harness/tree/main/intents/_templates)

## What belongs to this repo

- **General intent:** [`docs/INTENT.md`](../docs/INTENT.md) (direction, merge, `pause`, secrets).
  An INTENT here that contradicts it stops and becomes a question to the owner.
- **Ids:** `LH-I<nnn>` for an INTENT, `LH-I<nnn>-S<nn>` for a SPEC; folder
  `intents/YYYY-MM-DD-<slug>/`.
- **Approval:** `owner_only` here follows the "Autonomy" section of
  [`docs/INTENT.md`](../docs/INTENT.md).
- **SPECs:** live here; the ones in `docs/specs/` stay as reference.
- **Mac runner:** [`docs/ci-self-hosted-runner.md`](../docs/ci-self-hosted-runner.md).

## Hash

`spec_hash` command (sha256 of the SPEC and DRAFT text below the top block):

```
python3 -c 'import hashlib,sys;print(hashlib.sha256(b"".join(open(f,"rb").read().split(b"\n---\n",1)[1] for f in sys.argv[1:])).hexdigest())' Snn-x.spec.md Snn-x.draft.md
```
