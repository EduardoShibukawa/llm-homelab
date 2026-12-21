import { describe, expect, test } from "bun:test";
import {
  CACHE_CLIFF_RATIO,
  DEFAULT_MAX_CACHE_MB,
  MetricsCollector,
  SPEC_RING_CAP,
  parseLogLine,
  parseSpecProf,
  parseTtftProf,
} from "./metrics";

const SPEC_LINE =
  "spec_prof: steps=109 emitted=247 drafted=189 accepted=138 accept_rate=0.730 " +
  "tok_per_step=2.266 draft_ms=707.02 verify_ms=2879.43 accept_host_ms=0.53 " +
  "commit_ms=1.37 total_step_ms=3588.73 decode_tok_s=68.83 rollbacks=34 fallback_ar=0";

const TTFT_QUEUE = "ttft_prof: queue_wait_ms=77480.64 queue_depth=2";
const TTFT_PREFILL =
  "ttft_prof: prefix_cache=extend_hit prefix_tokens=18843 delta_tokens=1430 prefill_ms=3029.32";
const TTFT_CACHE =
  "ttft_prof: prefix_cache=store prefix_tokens=11763 slots=11 has_kv=true cache_mb=5728.2";
const TTFT_PLAIN = "ttft_prof: prefill_ms=8798.99 prompt_tokens=7724";
const TTFT_DISK_SPILL =
  "ttft_prof: prefix_cache=disk_spill prefix_tokens=69168 disk_mb=1879.7";
const TTFT_DISK_HIT =
  "ttft_prof: prefix_cache=disk_hit prefix_tokens=21543 disk_mb=1879.7";
const TTFT_POLICY_WITH_DISK =
  "ttft_prof: prefix_cache_policy=Exact slots=3 cache_mb=1209.7 disk_mb=1879.7";

describe("parseSpecProf", () => {
  test("parses a valid spec_prof line", () => {
    const p = parseSpecProf(SPEC_LINE);
    expect(p).not.toBeNull();
    expect(p!.steps).toBe(109);
    expect(p!.acceptRate).toBe(0.73);
    expect(p!.decodeTokS).toBe(68.83);
    expect(p!.verifyMs).toBe(2879.43);
    expect(p!.rollbacks).toBe(34);
  });

  test("rejects malformed spec_prof lines", () => {
    expect(parseSpecProf("")).toBeNull();
    expect(parseSpecProf("spec_prof:")).toBeNull();
    expect(parseSpecProf("spec_prof: garbage with no kvs")).toBeNull();
    // Missing decode_tok_s -> not usable.
    expect(parseSpecProf("spec_prof: steps=10 accept_rate=0.5")).toBeNull();
    // Non-numeric decode_tok_s -> not usable.
    expect(parseSpecProf("spec_prof: steps=10 decode_tok_s=abc")).toBeNull();
    // Wrong prefix.
    expect(parseSpecProf("ttft_prof: steps=10 decode_tok_s=1")).toBeNull();
  });
});

describe("parseTtftProf", () => {
  test("parses queue/prefill/cache variants", () => {
    expect(parseTtftProf(TTFT_QUEUE)?.queueWaitMs).toBe(77480.64);
    expect(parseTtftProf(TTFT_QUEUE)?.queueDepth).toBe(2);
    expect(parseTtftProf(TTFT_PREFILL)?.prefillMs).toBe(3029.32);
    expect(parseTtftProf(TTFT_PREFILL)?.deltaTokens).toBe(1430);
    expect(parseTtftProf(TTFT_CACHE)?.cacheMb).toBe(5728.2);
    expect(parseTtftProf(TTFT_PLAIN)?.promptTokens).toBe(7724);
  });

  test("rejects malformed ttft_prof lines", () => {
    expect(parseTtftProf("")).toBeNull();
    expect(parseTtftProf("ttft_prof:")).toBeNull();
    expect(parseTtftProf("ttft_prof: nothing_recognized_here=1")).toBeNull();
    expect(parseSpecProf(TTFT_QUEUE)).toBeNull();
  });

  test("parses disk spill / hit / mb fields", () => {
    const spill = parseTtftProf(TTFT_DISK_SPILL);
    expect(spill?.diskSpill).toBe(true);
    expect(spill?.diskHit).toBe(false);
    expect(spill?.diskMb).toBe(1879.7);
    expect(spill?.prefixCache).toBe("disk_spill");

    const hit = parseTtftProf(TTFT_DISK_HIT);
    expect(hit?.diskHit).toBe(true);
    expect(hit?.diskSpill).toBe(false);
    expect(hit?.diskMb).toBe(1879.7);

    // disk_mb is also reported on the policy line, without a hit/spill flag.
    const policy = parseTtftProf(TTFT_POLICY_WITH_DISK);
    expect(policy?.diskMb).toBe(1879.7);
    expect(policy?.diskHit).toBe(false);
    expect(policy?.diskSpill).toBe(false);

    // Lines without disk_mb leave the tier size untouched (null).
    expect(parseTtftProf(TTFT_PREFILL)?.diskMb).toBeNull();
  });
});

describe("parseLogLine", () => {
  test("classifies known prefixes", () => {
    expect(parseLogLine(SPEC_LINE)?.kind).toBe("spec_prof");
    expect(parseLogLine(TTFT_QUEUE)?.kind).toBe("ttft_prof");
    expect(parseLogLine("aviso: max_tokens=262144 clamped to 238825")).toEqual({
      kind: "aviso",
      text: "max_tokens=262144 clamped to 238825",
    });
    expect(parseLogLine("erro: cuda oom")).toEqual({ kind: "erro", text: "cuda oom" });
  });

  test("returns null for untracked lines", () => {
    expect(parseLogLine("warmup: done")).toBeNull();
    expect(parseLogLine("random log noise")).toBeNull();
  });
});

describe("MetricsCollector", () => {
  test("ring buffer caps at SPEC_RING_CAP entries (oldest dropped)", () => {
    const c = new MetricsCollector();
    for (let i = 0; i < SPEC_RING_CAP + 10; i++) {
      c.ingest(`spec_prof: steps=${i} decode_tok_s=${10 + i}`);
    }
    const snap = c.snapshot();
    expect(snap.spec.length).toBe(SPEC_RING_CAP);
    // Last 40 entries survive, in order, oldest first.
    expect(snap.spec[0].steps).toBe(10);
    expect(snap.spec[snap.spec.length - 1].steps).toBe(SPEC_RING_CAP + 9);
    expect(c.cap).toBe(SPEC_RING_CAP);
  });

  test("tracks latest cache_mb / prefill_ms / queue_wait_ms", () => {
    const c = new MetricsCollector();
    c.ingestAll([TTFT_QUEUE, TTFT_PREFILL, TTFT_CACHE]);
    const snap = c.snapshot();
    expect(snap.latestQueueWaitMs).toBe(77480.64);
    expect(snap.latestPrefillMs).toBe(3029.32);
    expect(snap.latestCacheMb).toBe(5728.2);
    // 5728.2 / 6144 = 93.2% >= 80% threshold, so cliff alert is active.
    expect(snap.cacheCliff).toBe(true);
  });

  test("tracks SSD cold-tier disk_mb / disk_hit / disk_spill", () => {
    const c = new MetricsCollector();
    const empty = c.snapshot();
    expect(empty.latestDiskMb).toBeNull();
    expect(empty.diskActive).toBe(false);
    expect(empty.diskHits).toBe(0);
    expect(empty.diskSpills).toBe(0);

    c.ingest(TTFT_POLICY_WITH_DISK);
    expect(c.snapshot().latestDiskMb).toBe(1879.7);
    expect(c.snapshot().diskActive).toBe(true);

    c.ingest(TTFT_DISK_SPILL);
    c.ingest(TTFT_DISK_HIT);
    c.ingest(TTFT_DISK_HIT);
    const snap = c.snapshot();
    expect(snap.diskSpills).toBe(1);
    expect(snap.diskHits).toBe(2);
    expect(snap.latestDiskMb).toBe(1879.7);
  });

  test("cache cliff alert fires at >= 80% of max_mb (default 6144)", () => {
    const c = new MetricsCollector();
    expect(c.maxMb).toBe(DEFAULT_MAX_CACHE_MB);
    const threshold = CACHE_CLIFF_RATIO * DEFAULT_MAX_CACHE_MB;

    c.ingest("ttft_prof: prefix_cache=store cache_mb=4915.1");
    expect(c.snapshot().cacheCliff).toBe(false);

    c.ingest(`ttft_prof: prefix_cache=store cache_mb=${threshold}`);
    expect(c.snapshot().cacheCliff).toBe(true);

    c.ingest("ttft_prof: prefix_cache=store cache_mb=6144");
    expect(c.snapshot().cacheCliff).toBe(true);

    // Back below the threshold clears the alert.
    c.ingest("ttft_prof: prefix_cache=store cache_mb=1000");
    expect(c.snapshot().cacheCliff).toBe(false);
  });

  test("custom max_mb changes the cliff threshold", () => {
    const c = new MetricsCollector(1000);
    c.ingest("ttft_prof: cache_mb=799");
    expect(c.snapshot().cacheCliff).toBe(false);
    c.ingest("ttft_prof: cache_mb=800");
    expect(c.snapshot().cacheCliff).toBe(true);
    expect(c.snapshot().cachePct).toBeCloseTo(80, 5);
  });

  test("malformed and untracked lines never mutate state", () => {
    const c = new MetricsCollector();
    const before = c.snapshot();
    c.ingest("garbage");
    c.ingest("spec_prof: nope");
    c.ingest("ttft_prof: nope");
    expect(c.snapshot()).toEqual(before);
  });
});
