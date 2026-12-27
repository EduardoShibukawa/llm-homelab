---
kind: spec
id: LH-I005-S01
title: "Ports, Doppler adapter, local vault adapter and migration"
state: approved      # draft | questions | judging | aligned | approved | running | blocked | done | dropped
intent: LH-I005
milestone: M1
priority: 3
author: "owner chat, 2026-12-26"
updated: 2026-12-27
depends_on: []
needs_mac: false
owner_only: true
exec: duet
judge:
  verdict: ready_with_caveats
  owner_decision: architecture
  family: openai
  model: gpt-6-luna
  rubric: "RUBRIC v3 §C"
  spec_hash: eb8c656031aca5490b056990f3889b5068dc4851f7343bae16f8b22567be6d2d
  at: 2026-12-27T05:24:54.572Z
  findings: local codex run (gpt-6-luna), 2026-12-27; no GitHub Actions run
approval:
  by: owner
  at: 2026-12-27T06:00:00Z
  spec_hash: eb8c656031aca5490b056990f3889b5068dc4851f7343bae16f8b22567be6d2d
draft: S01-secrets-port-adapters.draft.md
pr: https://github.com/EduardoShibukawa/llm-homelab/pull/70
---

# LH-I005-S01 — Ports, Doppler adapter, local vault adapter and migration

## Why

Covers the first SPEC of [LH-I005](INTENT.md) and its done criteria: manage llm-homelab's
secrets behind our own ports, with Doppler through its official SDK while the student plan is
free and a local vault as the exit path when the plan ends. It serves the "Secrets and
infrastructure" invariant of [`docs/INTENT.md`](../../docs/INTENT.md) and does not compete
with the "Priority now" fronts: it uses no GPU and no Mac runner queue. The owner's words:
“o doppler deveria ter um comando para migrar de x para y tambem”. Doppler has no native
migrate command (its docs copy between configs with `doppler secrets download` +
`doppler secrets upload`; the GitHub sync is one-way), so the migrate command is ours.

## Scope

In:

1. **Package.** `tools/secrets/`, its own Bun package (owner answer Q1): `package.json`
   (bin `secrets`), `tsconfig.json`, `bun.lock`, `src/`, `test/` and `README.md`; `!/tools/`
   added to `.gitignore` so the allowlist tracks it. TypeScript (Bun); no `.sh` files. The
   only runtime dependency is `@dopplerhq/node-sdk` 1.3.0; the Doppler CLI is not installed
   or called. `README.md` documents the keychain items, the environment variables and the
   owner gates.
2. **Ports and core.** `src/ports.ts`: `SecretStore` (`names`, `get`, `load`),
   `SecretWriter` (`put`), `KeyProvider` (`getKey`), `DopplerClient` (`listSecrets`,
   `putSecret`) and `Provider` (both store and writer, plus `id` and `doctor()`).
   `src/core.ts` exports:
   - `list(store): Promise<string[]>`: sorted names.
   - `exportEnv(store, outPath, repoRoot?): Promise<void>`: sorted `NAME=value` lines, mode
     0600; throws when `outPath` is inside `repoRoot` (default: the git top level of the
     current directory).
   - `run(store, cmd, args): Promise<number>`: spawns `cmd` with `{ ...process.env, ...secrets }`
     and returns its exit code.
   - `migrate(from, to, providers): Promise<string[]>`: copies `load()` from `providers[from]`
     into `put` of `providers[to]`; rejects `from === to`; returns the sorted names copied;
     refuses more than 1,000 secrets before writing any.
   - `doctor(descriptor): Promise<{ usable: boolean; id: string; tokenPresent: boolean;
     missing: string[] }>`: `usable` is false when `tokenPresent` is false, `missing` is not
     empty or `descriptor.check()` throws.
   `src/config.ts` exports `resolveConfig(env): Promise<{ provider: "doppler" | "local";
   project?: string; config?: string }>`: `provider` from `LLMH_SECRETS_PROVIDER` (default
   `local`, an unknown value throws); `project` and `config` from `DOPPLER_PROJECT` and
   `DOPPLER_CONFIG`, else `~/.config/llmh/config.json` under `env.HOME`; env wins. The core
   imports no SDK; tests use an in-memory adapter.
3. **Local vault adapter.** `src/local-vault.ts`: `LocalVault` implements `Provider` over one
   AES-256-GCM encrypted file at `{path}` (default `~/.config/llmh/secrets.vault`), mode
   0600, key from `KeyProvider.getKey("llmh-vault-key")`; the constructor takes
   `{ path, keyProvider }` so tests use a temp file and a fake key; a write is atomic (temp
   file + rename) and refuses more than 1 MiB before touching the file; `doctor()` reports
   the key presence and its `check` decrypts the file when it exists. `src/keychain.ts`
   implements `KeyProvider` with the macOS `security` command.
4. **Doppler adapter.** `src/doppler.ts`: `DopplerSecrets` implements `Provider` with the
   constructor `{ createClient, tokenProvider, project, config }`; it reads the service token
   from `KeyProvider.getKey("llmh-doppler-token")`, builds the client with
   `createClient(token)`, and maps the SDK secrets to `names`, `get`, `load` and `put`; its
   `doctor()` reports the token, project and config presence and its `check` calls
   `names()`; `sdkClient(token)` wraps `@dopplerhq/node-sdk`; it never prints a value; the
   interface (command names and flags) is ours.
5. **CLI.** `src/cli.ts` exports `main(argv, io): Promise<number>` with `io = { env, providers,
   repoRoot?, out, err }` (injected so tests run without a real keychain), and a `bun`
   entrypoint that builds the real providers from `src/config.ts`, the keychain and the
   adapters. Commands: `list` prints names only; `run -- <cmd...>` runs the child and returns
   its code; `export --out <path>` writes the `.env` file, prints only the path and refuses a
   path inside the repository; `migrate --from <provider> --to <provider>` copies and prints
   names only; `doctor` prints the active provider, token presence and missing items, never a
   value, and exits 0 only when usable; an error returns non-zero.
6. **Exit path.** With the local vault holding the secrets, `run` works with Doppler
   unavailable; when Doppler returns, `migrate --from local --to doppler` copies them back.
   The owner gates in the Verifier prove it.

Out:

- Datadog, telemetry or any observability tool; MongoDB; 1Password for repo secrets.
- Moving the CI secret (`OPENAI_API_KEY` in `openai-integration`) or syncing Doppler to
  GitHub Secrets; both may be later SPECs of LH-I005.
- Installing or depending on the Doppler CLI.
- Changing how the engine or the UI read secrets; they keep reading ordinary environment
  variables and do not import the SDK.
- A forced first real consumer of `secrets run` (owner answer Q3).

## Done when

- [ ] **AC-1** `tools/secrets/` is a Bun package tracked by git (`!/tools/` in
      `.gitignore`) with `package.json`, `tsconfig.json`, `bun.lock`, `src/`, `test/` and
      `README.md`; no `.sh` files; `src/ports.ts` exports `SecretStore`, `SecretWriter`,
      `KeyProvider`, `DopplerClient` and `Provider`; `src/core.ts` exports `list`, `exportEnv`,
      `run`, `migrate` and `doctor`; `src/ports.ts` and `src/core.ts` import no SDK; the README
      documents `llmh-doppler-token`, `llmh-vault-key`, `LLMH_SECRETS_PROVIDER` and the owner
      gates.
- [ ] **AC-2** `DopplerSecrets` (`src/doppler.ts`) implements `Provider` over an injected
      `DopplerClient`, gets the service token from `KeyProvider` under `llmh-doppler-token`,
      passes the Verifier's direct check and the contract suite, and never returns a value;
      `sdkClient` wraps `@dopplerhq/node-sdk` 1.3.0 and the owner real-Doppler gate exercises
      it.
- [ ] **AC-3** `LocalVault` (`src/local-vault.ts`) stores every secret in one AES-256-GCM
      file at `{path}` (default `~/.config/llmh/secrets.vault`) with mode 0600 and the key
      from `KeyProvider` under `llmh-vault-key`; it passes the Verifier's direct check
      (round-trip, 0600, a tampered file rejected) and the contract suite.
- [ ] **AC-4** `migrate(from, to, providers)` copies every secret (`load` → `put`), refuses
      `from === to`, returns only the sorted names copied and leaves the destination equal
      on a second run.
- [ ] **AC-5** `doctor(descriptor)` returns `usable` false when `tokenPresent` is false,
      `missing` is not empty or `check()` throws; `resolveConfig` reads
      `LLMH_SECRETS_PROVIDER`, `DOPPLER_PROJECT`, `DOPPLER_CONFIG` and
      `~/.config/llmh/config.json` (env wins, default `local`); the CLI `doctor` prints the
      provider, token presence and missing items, never a value, and exits 0 only when usable.
- [ ] **AC-6** The CLI exports `main(argv, io)` and implements `list`, `run -- <cmd...>`,
      `export --out <path>`, `migrate` and `doctor`: `run` executes a real child process with
      every secret in its env and returns its code; `list` prints names only; `export` writes
      sorted `NAME=value` lines with mode 0600 and refuses a path inside the repository;
      `migrate` prints names only and refuses the same provider.
- [ ] **AC-7** `bun test` in `tools/secrets` reports 0 failures and 0 skipped and every named
      test in the Verifier passes; `bunx tsc --noEmit` exits 0.
- [ ] **BC-1** Cloud boundary: the cloud Verifier exits 0 (direct checks over the core, the
      CLI, the config, the real child-process and filesystem boundaries, the named tests and
      types) and the `secret-scan` (gitleaks) check passes on the PR head.

## Verifier

Run from the repo root in bash. Every command must exit 0.

```sh
set -euo pipefail
export TMPDIR="$(mktemp -d)"
trap 'rm -rf "$TMPDIR"' EXIT
# AC-1: package tracked, no shell script, files exist, ports exported, README documents the setup
! git check-ignore -q tools/secrets/package.json
test "$(find tools/secrets -name '*.sh' | wc -l)" -eq 0
for f in package.json tsconfig.json bun.lock README.md src/ports.ts src/core.ts src/config.ts \
  src/keychain.ts src/local-vault.ts src/doppler.ts src/cli.ts; do test -f "tools/secrets/$f"; done
for i in SecretStore SecretWriter KeyProvider DopplerClient Provider; do
  grep -Eq "export (interface|type) $i" tools/secrets/src/ports.ts
done
! grep -R -n '@dopplerhq' tools/secrets/src/ports.ts tools/secrets/src/core.ts
for k in llmh-doppler-token llmh-vault-key LLMH_SECRETS_PROVIDER; do grep -q -- "$k" tools/secrets/README.md; done
# AC-2: SDK pinned and used; AC-3 and AC-5: keychain item names and provider config
grep -q '"@dopplerhq/node-sdk": "1.3.0"' tools/secrets/package.json
grep -Rq '@dopplerhq/node-sdk' tools/secrets/src/doppler.ts
grep -Rq 'llmh-doppler-token' tools/secrets/src
grep -Rq 'llmh-vault-key' tools/secrets/src
grep -q 'LLMH_SECRETS_PROVIDER' tools/secrets/src/config.ts
# AC-1 .. AC-6 and BC-1: direct checks of the contracts over real files and a real child process
(
  cd tools/secrets
  bun - <<'TS'
import { strict as assert } from "node:assert";
import { chmod, mkdir, mkdtemp, readFile, stat, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import * as core from "./src/core.ts";
import * as cli from "./src/cli.ts";
import * as config from "./src/config.ts";
import { DopplerSecrets } from "./src/doppler.ts";
import { LocalVault } from "./src/local-vault.ts";

function memory(init: Record<string, string> = {}) {
  const m = new Map(Object.entries(init));
  return {
    names: async () => [...m.keys()].sort(),
    get: async (name: string) => m.get(name),
    load: async () => Object.fromEntries(m),
    put: async (name: string, value: string) => { m.set(name, value); },
  };
}

// AC-1: the core, CLI and config export the functions the ACs name
for (const f of ["list", "exportEnv", "run", "migrate", "doctor"]) {
  assert.equal(typeof (core as Record<string, unknown>)[f], "function", "core export " + f);
}
assert.equal(typeof cli.main, "function");
assert.equal(typeof config.resolveConfig, "function");

// AC-1 core list; AC-4 migrate: copy, sorted names only, idempotent, source kept, same provider refused
{
  const src = memory({ B: "fake-b", A: "fake-a" });
  const dst = memory();
  const providers = { doppler: src, local: dst };
  assert.deepEqual(await core.list(src), ["A", "B"]);
  assert.deepEqual(await core.migrate("doppler", "local", providers), ["A", "B"]);
  assert.deepEqual(await dst.load(), { A: "fake-a", B: "fake-b" });
  const before = JSON.stringify(await dst.load());
  assert.deepEqual(await core.migrate("doppler", "local", providers), ["A", "B"]);
  assert.equal(JSON.stringify(await dst.load()), before);
  assert.deepEqual(await src.load(), { A: "fake-a", B: "fake-b" });
  await assert.rejects(core.migrate("local", "local", providers));
}

// AC-5 config: env and ~/.config/llmh/config.json, env wins, default local, unknown provider fails
{
  const home = await mkdtemp(join(tmpdir(), "home-"));
  await mkdir(join(home, ".config/llmh"), { recursive: true });
  await writeFile(join(home, ".config/llmh/config.json"), JSON.stringify({ provider: "doppler", project: "p2", config: "dev2" }));
  assert.deepEqual(await config.resolveConfig({ HOME: home }), { provider: "doppler", project: "p2", config: "dev2" });
  assert.deepEqual(await config.resolveConfig({ HOME: home, LLMH_SECRETS_PROVIDER: "local", DOPPLER_PROJECT: "p3", DOPPLER_CONFIG: "dev3" }), { provider: "local", project: "p3", config: "dev3" });
  assert.deepEqual(await config.resolveConfig({ HOME: home, LLMH_SECRETS_PROVIDER: "local" }), { provider: "local", project: "p2", config: "dev2" });
  await assert.rejects(async () => config.resolveConfig({ HOME: home, LLMH_SECRETS_PROVIDER: "nope" }));
}

// AC-6 export: sorted NAME=value lines, mode 0600, refuses a path inside the repository
{
  const store = memory({ B: "fake-b", A: "fake-a" });
  const repo = await mkdtemp(join(tmpdir(), "export-repo-"));
  const outDir = await mkdtemp(join(tmpdir(), "export-out-"));
  const out = join(outDir, ".env");
  await core.exportEnv(store, out, repo);
  assert.equal(await readFile(out, "utf8"), "A=fake-a\nB=fake-b\n");
  assert.equal((await stat(out)).mode & 0o777, 0o600);
  await assert.rejects(core.exportEnv(store, join(repo, ".env"), repo));
}

// AC-6 run and BC-1: a real child process gets the secrets and returns its exit code
{
  const store = memory({ SMOKE: "fake-smoke-value" });
  const code = await core.run(store, "bun", ["-e", 'process.exit(process.env.SMOKE === "fake-smoke-value" ? 0 : 1)']);
  assert.equal(code, 0);
}

// AC-5 doctor: usable, unusable and missing items; no secret value in the result
{
  const good = await core.doctor({ id: "local", tokenPresent: true, missing: [], check: async () => {} });
  assert.deepEqual(good, { usable: true, id: "local", tokenPresent: true, missing: [] });
  const down = await core.doctor({ id: "doppler", tokenPresent: true, missing: [], check: async () => { throw new Error("down"); } });
  assert.equal(down.usable, false);
  const noKey = await core.doctor({ id: "local", tokenPresent: false, missing: ["llmh-vault-key"], check: async () => {} });
  assert.deepEqual(noKey, { usable: false, id: "local", tokenPresent: false, missing: ["llmh-vault-key"] });
}

// AC-3 local vault: round trip, mode 0600, tampered file rejected
{
  const dir = await mkdtemp(join(tmpdir(), "vault-"));
  const path = join(dir, "secrets.vault");
  const key = Buffer.alloc(32, 7).toString("base64");
  const vault = new LocalVault({ path, keyProvider: { getKey: async () => key } });
  await vault.put("A", "fake-a");
  await vault.put("B", "fake-b");
  assert.deepEqual(await vault.names(), ["A", "B"]);
  assert.deepEqual(await vault.load(), { A: "fake-a", B: "fake-b" });
  assert.equal((await stat(path)).mode & 0o777, 0o600);
  const tampered = Buffer.from(await readFile(path));
  tampered[Math.floor(tampered.length / 2)] ^= 0xff;
  await writeFile(path, tampered);
  await chmod(path, 0o600);
  await assert.rejects(vault.load());
}

// AC-2 Doppler adapter: contract through the SDK client port; token from the keychain port
{
  const rows: Record<string, string> = {};
  const client = {
    listSecrets: async (_project: string, _config: string) => ({ ...rows }),
    putSecret: async (_project: string, _config: string, name: string, value: string) => { rows[name] = value; },
  };
  let asked: string | null = null;
  let seenToken: string | null = null;
  const doppler = new DopplerSecrets({
    createClient: (token: string) => { seenToken = token; return client; },
    tokenProvider: { getKey: async (name: string) => { asked = name; return "fake-token"; } },
    project: "project",
    config: "dev",
  });
  await doppler.put("A", "fake-a");
  assert.deepEqual(await doppler.names(), ["A"]);
  assert.deepEqual(await doppler.load(), { A: "fake-a" });
  assert.equal(await doppler.get("A"), "fake-a");
  assert.equal(asked, "llmh-doppler-token");
  assert.equal(seenToken, "fake-token");
}

// AC-5 and AC-6 CLI: list, run, export, migrate and doctor with injected providers and captured output
{
  const provider = (id: string, rows: Record<string, string>, ok: boolean) => ({
    id,
    ...memory(rows),
    doctor: async () => ({ tokenPresent: ok, missing: ok ? [] : ["llmh-doppler-token"], check: async () => { if (!ok) throw new Error("unavailable"); } }),
  });
  const makeIo = (providers: Record<string, unknown>, env: Record<string, string> = { LLMH_SECRETS_PROVIDER: "local" }) => {
    const out: string[] = [];
    const err: string[] = [];
    return { out, err, io: { env, providers, out: (s: string) => out.push(s), err: (s: string) => err.push(s) } };
  };
  // list prints names only
  {
    const { out, io } = makeIo({ local: provider("local", { B: "fake-b", A: "fake-a" }, true) });
    assert.equal(await cli.main(["list"], io), 0);
    assert.deepEqual(out, ["A", "B"]);
  }
  // run executes a real child process and prints no value
  {
    const { out, err, io } = makeIo({ local: provider("local", { SMOKE: "fake-smoke-value" }, true) });
    const code = await cli.main(["run", "--", "bun", "-e", 'process.exit(process.env.SMOKE === "fake-smoke-value" ? 0 : 1)'], io);
    assert.equal(code, 0);
    assert.equal(out.join(""), "");
    assert.equal(err.join(""), "");
  }
  // export writes the file and refuses a path inside the repo
  {
    const rows = { B: "fake-b", A: "fake-a" };
    const repo = await mkdtemp(join(tmpdir(), "cli-repo-"));
    const outDir = await mkdtemp(join(tmpdir(), "cli-out-"));
    const file = join(outDir, ".env");
    const { out, err, io } = makeIo({ local: provider("local", rows, true) });
    assert.equal(await cli.main(["export", "--out", file], { ...io, repoRoot: repo }), 0);
    assert.equal(await readFile(file, "utf8"), "A=fake-a\nB=fake-b\n");
    assert.ok(!out.join("").includes("fake-a") && !err.join("").includes("fake-a"));
    assert.notEqual(await cli.main(["export", "--out", join(repo, ".env")], { ...io, repoRoot: repo }), 0);
  }
  // migrate copies and refuses the same provider
  {
    const local = provider("local", { A: "fake-a" }, true);
    const doppler = provider("doppler", {}, true);
    const { out, err, io } = makeIo({ local, doppler });
    assert.equal(await cli.main(["migrate", "--from", "local", "--to", "doppler"], io), 0);
    assert.deepEqual(await doppler.load(), { A: "fake-a" });
    assert.ok(!out.join("").includes("fake-a") && !err.join("").includes("fake-a"));
    assert.notEqual(await cli.main(["migrate", "--from", "local", "--to", "local"], io), 0);
  }
  // doctor exits 0 when usable and non-zero when not, with provider, token and missing
  {
    const good = makeIo({ local: provider("local", { A: "fake-a" }, true) });
    assert.equal(await cli.main(["doctor"], good.io), 0);
    assert.ok(good.out.join(" ").includes("local"));
    const bad = makeIo({ doppler: provider("doppler", {}, false) }, { LLMH_SECRETS_PROVIDER: "doppler" });
    assert.notEqual(await cli.main(["doctor"], bad.io), 0);
    assert.ok(bad.out.join(" ").includes("doppler") && bad.out.join(" ").includes("llmh-doppler-token"));
    assert.ok(!bad.out.join("").includes("fake-a"));
  }
}
TS
  # AC-7: every named test runs and passes; none skipped or missing; types clean
  out="$(bun test 2>&1)" || { echo "$out"; exit 1; }
  echo "$out"
  grep -Eq '^ *0 fail' <<<"$out"
  ! grep -Eq '\(skip\)|\(todo\)' <<<"$out"
  for t in \
    "in-memory adapter passes the contract suite" \
    "list returns sorted names only" \
    "export writes sorted NAME=value lines with mode 0600" \
    "export refuses a path inside the repository" \
    "run injects every secret into a real child process" \
    "run keeps secret values out of stdout and stderr" \
    "migrate copies every secret and is idempotent" \
    "migrate returns names only" \
    "migrate refuses the same source and destination" \
    "doctor reports the active provider, token presence and missing items" \
    "doctor returns unusable when the provider check fails" \
    "doctor never returns a secret value" \
    "local vault round-trips every secret" \
    "local vault rejects a tampered file" \
    "local vault writes the file with mode 0600" \
    "local vault passes the contract suite" \
    "doppler adapter passes the contract suite with a fake SDK client" \
    "doppler adapter reads the token from the keychain provider" \
    "doppler adapter never returns a secret value" \
    "cli run executes a real child process and prints no secret value" \
    "cli list prints names only" \
    "cli doctor exits non-zero when doppler is unavailable"; do
    grep -qF "(pass) $t" <<<"$out" || { echo "missing or failed test: $t"; exit 1; }
  done
  bunx tsc --noEmit
)
# BC-1: no secret in the package files (the repo rules)
mise x gitleaks@8.28.0 -- gitleaks dir tools/secrets --config .github/gitleaks.toml \
  --no-banner --redact --exit-code 3
```

Owner gates (manual, not run by cloud CI) with the real keychain and Doppler token. Put
`LLMH_SMOKE` in the Doppler config and create both keychain items first. The real `sdkClient`
wrapper is exercised here.

```sh
set -euo pipefail
cd tools/secrets
export LLMH_SECRETS_PROVIDER=doppler
# setup: copy the Doppler secrets to the local vault
bun run src/cli.ts migrate --from doppler --to local
# real Doppler use
bun run src/cli.ts doctor
bun run src/cli.ts run -- bun -e 'process.exit(process.env.LLMH_SMOKE ? 0 : 1)'
# exit path: with Doppler unavailable (network off), the local vault serves run
LLMH_SECRETS_PROVIDER=local bun run src/cli.ts run -- bun -e 'process.exit(process.env.LLMH_SMOKE ? 0 : 1)'
# restore Doppler; migrate back and run from Doppler again
bun run src/cli.ts migrate --from local --to doppler
bun run src/cli.ts run -- bun -e 'process.exit(process.env.LLMH_SMOKE ? 0 : 1)'
```

## Gates

| Gate | Command or job | Where | Passes when |
|---|---|---|---|
| Verifier | the cloud block above, on the PR head | cloud | exit 0 |
| Tests | `cd tools/secrets && bun test` | cloud | 0 failures, 0 skipped |
| Types | `cd tools/secrets && bunx tsc --noEmit` | cloud | exit 0 |
| No secrets | `secret-scan` (gitleaks) on the PR | cloud | pass |
| Real Doppler use (manual, owner) | `doctor` and `run` with the real `sdkClient`, token and `LLMH_SMOKE` | local (owner) | exit 0, no value printed |
| Exit test (manual, owner) | the owner block above: local vault serves `run` with Doppler unavailable, then migrate back | local (owner) | exit 0, no value printed |

## Dependencies and order

Front matter: depends_on: none; needs_mac: false; priority: 3.

- `depends_on: []`: no SPEC must be `done` first; this is the first SPEC of LH-I005.
- Open PRs: #26 (LH-I002-S01) touches `intents/2026-12-22-qwen4-colab-t4/**`,
  `.github/workflows/**`, `docs/**` and `scripts/**`; it does not touch `tools/secrets/`,
  `.gitignore` or this SPEC's files. #70 carries this SPEC. Order: independent.
- `needs_mac: false`: the executor's gates run in the cloud (Bun tests, `tsc`,
  `secret-scan`); no gate uses the Mac GPU runner. The two owner gates are run by the owner on
  their Mac because they use the keychain and a real Doppler token; they are not part of the
  executor's run.
- Order inside S01: slices 1 → 2 → 3 → 4 in the DRAFT; slice 4 needs both adapters.
- After S01: a later SPEC only if the owner opens one.

## Size and risk

- Risk class: **high** (a new package, a new secret store and a provider dependency; the
  owner creates the real secrets and keychain items by hand).
- 4 slices, the largest about 270 diff lines (limit 300, tests included).

Touch files:

- `.gitignore`
- `tools/secrets/package.json`
- `tools/secrets/tsconfig.json`
- `tools/secrets/bun.lock`
- `tools/secrets/src/ports.ts`
- `tools/secrets/src/core.ts`
- `tools/secrets/src/config.ts`
- `tools/secrets/src/keychain.ts`
- `tools/secrets/src/local-vault.ts`
- `tools/secrets/src/doppler.ts`
- `tools/secrets/src/cli.ts`
- `tools/secrets/test/contract.test.ts`
- `tools/secrets/test/core.test.ts`
- `tools/secrets/test/vault.test.ts`
- `tools/secrets/test/doppler.test.ts`
- `tools/secrets/test/cli.test.ts`
- `tools/secrets/README.md`

## Risks and rollback

| Risk | Limit and mitigation |
|---|---|
| A secret value leaks into stdout, stderr, a log or an artifact | 0 values in any output: the CLI prints names, counts or paths only; the tests assert the child output and the returned values hold no secret; `secret-scan` must exit 0 on every PR; test fixtures use `fake-*` values |
| A wrong vault key, wrong file permissions or a tampered vault file | AES-256-GCM authentication rejects any changed byte; the file is at most 1 MiB, written atomically (temp + rename) with mode 0600; the key stays in the keychain and is never printed; `doctor` exits non-zero when the key is missing |
| `migrate` writes partial data or changes the destination on a second run | A migration reads at most 1,000 secrets (above that, exit 1 before any write); it reads one `load()` snapshot, refuses `from === to`, and stops at the first failed `put`; it never deletes destination keys or the source; a second run leaves the destination equal (tested) |
| Doppler API or student plan changes, or Doppler is unavailable | The adapter sits behind `SecretStore`/`SecretWriter`; the local vault is the exit path; the owner gate proves `run` with Doppler unavailable; `doctor` exits 1 when the API check fails |
| The owner's Mac keychain is unavailable on a CI runner | 0 unit tests touch the real keychain: the tests inject a fake `KeyProvider` and a fake Doppler client; the real keychain runs only in the owner gates |
| Real secrets are created or moved by hand | `owner_only: true`: creating the Doppler project, the token, `LLMH_SMOKE` and the keychain items are owner steps; approving a SPEC never approves them |

Rollback: revert the PR; `tools/secrets/` and the `!/tools/` line disappear, and the engine
and the UI are untouched. The vault file and the Doppler project live outside git; the owner
removes them by hand. `migrate` never deletes the source, so the owner keeps the working
provider until the exit gate passes. For a partially changed destination: the local vault is
atomic (temp + rename) and is never partial; a Doppler destination is completed by re-running
the idempotent `migrate`, or the keys it reports as written are removed by name.

## Questions for the owner

None. Q1 to Q3 of LH-I005 were answered on 2026-12-26 and are in Scope (package path, vault
format and no forced first consumer).
