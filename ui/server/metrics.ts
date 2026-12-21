/**
 * metrics.ts — pure parsers for llm-homelab `serve` log lines.
 *
 * Log shapes produced by the Rust engine (see /tmp/llmh_serve.log):
 *   spec_prof: steps=109 emitted=247 ... decode_tok_s=68.83 rollbacks=34 fallback_ar=0
 *   ttft_prof: queue_wait_ms=77480.64 queue_depth=2
 *   ttft_prof: prefix_cache=extend_hit prefix_tokens=18843 delta_tokens=1430 prefill_ms=3029.32
 *   ttft_prof: prefix_cache=store prefix_tokens=11763 slots=11 has_kv=true cache_mb=5728.2
 *   ttft_prof: prefill_ms=8798.99 prompt_tokens=7724
 *   aviso: ... / erro: ...
 *
 * No I/O here: every function is a pure string -> data transform so it is
 * trivially unit-testable with `bun test`.
 */

export const DEFAULT_MAX_CACHE_MB = 6144;
export const CACHE_CLIFF_RATIO = 0.8;
export const SPEC_RING_CAP = 40;

export interface SpecProfEntry {
  steps: number;
  emitted: number;
  drafted: number;
  accepted: number;
  acceptRate: number;
  tokPerStep: number;
  draftMs: number;
  verifyMs: number;
  acceptHostMs: number;
  commitMs: number;
  totalStepMs: number;
  decodeTokS: number;
  rollbacks: number;
  fallbackAr: number;
}

export interface TtftProfEntry {
  queueWaitMs: number | null;
  queueDepth: number | null;
  prefixCache: string | null;
  prefixTokens: number | null;
  deltaTokens: number | null;
  prefillMs: number | null;
  cacheMb: number | null;
  promptTokens: number | null;
  engineSlot: string | null;
  cachePolicy: string | null;
  /** Current SSD cold-tier size in MB (`disk_mb=…` on prefix_cache_policy/disk_hit/disk_spill lines). */
  diskMb: number | null;
  /** True when this line reports a disk-tier hit (`prefix_cache=disk_hit`). */
  diskHit: boolean;
  /** True when this line reports a RAM→disk spill (`prefix_cache=disk_spill`). */
  diskSpill: boolean;
}

export type ParsedLine =
  | { kind: "spec_prof"; data: SpecProfEntry }
  | { kind: "ttft_prof"; data: TtftProfEntry }
  | { kind: "aviso"; text: string }
  | { kind: "erro"; text: string };

const KV_RE = /([A-Za-z_][A-Za-z0-9_]*)=([^\s]+)/g;

/** Extract `key=value` pairs from the payload after the `prefix:` marker. */
function parseKvs(line: string, prefix: string): Record<string, string> {
  const body = line.slice(prefix.length);
  const kvs: Record<string, string> = {};
  for (const match of body.matchAll(KV_RE)) {
    kvs[match[1]] = match[2];
  }
  return kvs;
}

function num(kvs: Record<string, string>, key: string): number | null {
  const raw = kvs[key];
  if (raw === undefined) return null;
  const n = Number(raw);
  return Number.isFinite(n) ? n : null;
}

/** Parse a `spec_prof:` line. Returns null when malformed (missing core fields). */
export function parseSpecProf(line: string): SpecProfEntry | null {
  if (!line.startsWith("spec_prof:")) return null;
  const kvs = parseKvs(line, "spec_prof:");
  const steps = num(kvs, "steps");
  const decodeTokS = num(kvs, "decode_tok_s");
  // A spec_prof line without steps/decode_tok_s carries no usable KPIs.
  if (steps === null || decodeTokS === null) return null;
  return {
    steps,
    emitted: num(kvs, "emitted") ?? 0,
    drafted: num(kvs, "drafted") ?? 0,
    accepted: num(kvs, "accepted") ?? 0,
    acceptRate: num(kvs, "accept_rate") ?? 0,
    tokPerStep: num(kvs, "tok_per_step") ?? 0,
    draftMs: num(kvs, "draft_ms") ?? 0,
    verifyMs: num(kvs, "verify_ms") ?? 0,
    acceptHostMs: num(kvs, "accept_host_ms") ?? 0,
    commitMs: num(kvs, "commit_ms") ?? 0,
    totalStepMs: num(kvs, "total_step_ms") ?? 0,
    decodeTokS,
    rollbacks: num(kvs, "rollbacks") ?? 0,
    fallbackAr: num(kvs, "fallback_ar") ?? 0,
  };
}

/** Parse a `ttft_prof:` line. Returns null when it carries no recognized keys. */
export function parseTtftProf(line: string): TtftProfEntry | null {
  if (!line.startsWith("ttft_prof:")) return null;
  const kvs = parseKvs(line, "ttft_prof:");
  const known = [
    "queue_wait_ms", "queue_depth", "prefix_cache", "prefix_tokens",
    "delta_tokens", "prefill_ms", "cache_mb", "prompt_tokens",
    "engine_slot", "prefix_cache_policy", "disk_mb",
  ];
  if (!known.some((k) => k in kvs)) return null;
  const prefixCache = kvs["prefix_cache"] ?? null;
  return {
    queueWaitMs: num(kvs, "queue_wait_ms"),
    queueDepth: num(kvs, "queue_depth"),
    prefixCache,
    prefixTokens: num(kvs, "prefix_tokens"),
    deltaTokens: num(kvs, "delta_tokens"),
    prefillMs: num(kvs, "prefill_ms"),
    cacheMb: num(kvs, "cache_mb"),
    promptTokens: num(kvs, "prompt_tokens"),
    engineSlot: kvs["engine_slot"] ?? null,
    cachePolicy: kvs["prefix_cache_policy"] ?? null,
    diskMb: num(kvs, "disk_mb"),
    diskHit: prefixCache === "disk_hit",
    diskSpill: prefixCache === "disk_spill",
  };
}

/** Classify any log line. Returns null for lines the dashboard does not track. */
export function parseLogLine(line: string): ParsedLine | null {
  if (line.startsWith("spec_prof:")) {
    const data = parseSpecProf(line);
    return data ? { kind: "spec_prof", data } : null;
  }
  if (line.startsWith("ttft_prof:")) {
    const data = parseTtftProf(line);
    return data ? { kind: "ttft_prof", data } : null;
  }
  if (line.startsWith("aviso:")) return { kind: "aviso", text: line.slice("aviso:".length).trim() };
  if (line.startsWith("erro:")) return { kind: "erro", text: line.slice("erro:".length).trim() };
  return null;
}

export interface MetricsSnapshot {
  /** Last SPEC_RING_CAP spec_prof entries, oldest first. */
  spec: SpecProfEntry[];
  latestCacheMb: number | null;
  latestPrefillMs: number | null;
  latestQueueWaitMs: number | null;
  cacheCliff: boolean;
  cachePct: number;
  maxMb: number;
  /** Current SSD cold-tier size in MB (null until a disk_mb line is seen). */
  latestDiskMb: number | null;
  /** Cumulative disk_hit events seen in the ingested window. */
  diskHits: number;
  /** Cumulative disk_spill events seen in the ingested window. */
  diskSpills: number;
  /** True once the SSD cold tier has reported any disk_mb value. */
  diskActive: boolean;
}

/**
 * Stateful aggregator over log lines: capped ring buffer of spec_prof
 * entries plus the latest ttft_prof KPIs and the cache-cliff alert.
 */
export class MetricsCollector {
  private ring: SpecProfEntry[] = [];
  private latestCacheMb: number | null = null;
  private latestPrefillMs: number | null = null;
  private latestQueueWaitMs: number | null = null;
  private latestDiskMb: number | null = null;
  private diskHits = 0;
  private diskSpills = 0;
  private cacheCliff = false;
  readonly maxMb: number;
  readonly cap: number;

  constructor(maxMb: number = DEFAULT_MAX_CACHE_MB, cap: number = SPEC_RING_CAP) {
    this.maxMb = maxMb;
    this.cap = cap;
  }

  /** Ingest one raw log line. Returns true when it changed the snapshot. */
  ingest(line: string): boolean {
    const parsed = parseLogLine(line);
    if (!parsed) return false;
    if (parsed.kind === "spec_prof") {
      this.ring.push(parsed.data);
      if (this.ring.length > this.cap) this.ring.splice(0, this.ring.length - this.cap);
      return true;
    }
    if (parsed.kind === "ttft_prof") {
      const d = parsed.data;
      let changed = false;
      if (d.cacheMb !== null) {
        this.latestCacheMb = d.cacheMb;
        this.cacheCliff = d.cacheMb >= CACHE_CLIFF_RATIO * this.maxMb;
        changed = true;
      }
      if (d.prefillMs !== null) {
        this.latestPrefillMs = d.prefillMs;
        changed = true;
      }
      if (d.queueWaitMs !== null) {
        this.latestQueueWaitMs = d.queueWaitMs;
        changed = true;
      }
      if (d.diskMb !== null) {
        this.latestDiskMb = d.diskMb;
        changed = true;
      }
      if (d.diskHit) {
        this.diskHits++;
        changed = true;
      }
      if (d.diskSpill) {
        this.diskSpills++;
        changed = true;
      }
      return changed;
    }
    return false;
  }

  /** Ingest many lines (e.g. a tail of the log file). */
  ingestAll(lines: Iterable<string>): void {
    for (const line of lines) this.ingest(line);
  }

  snapshot(): MetricsSnapshot {
    const cachePct =
      this.latestCacheMb === null ? 0 : Math.min(100, (this.latestCacheMb / this.maxMb) * 100);
    return {
      spec: [...this.ring],
      latestCacheMb: this.latestCacheMb,
      latestPrefillMs: this.latestPrefillMs,
      latestQueueWaitMs: this.latestQueueWaitMs,
      cacheCliff: this.cacheCliff,
      cachePct,
      maxMb: this.maxMb,
      latestDiskMb: this.latestDiskMb,
      diskHits: this.diskHits,
      diskSpills: this.diskSpills,
      diskActive: this.latestDiskMb !== null,
    };
  }
}
