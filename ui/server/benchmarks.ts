/**
 * benchmarks.ts — pure summarizers for the benchmark JSON files the dashboard
 * aggregates. No I/O here (file discovery lives in server/index.ts) so these
 * transforms are unit-testable and safe to re-export into the browser bundle.
 *
 * Two families are read from /tmp:
 *   bench_coding_agent_*.json  -> coding (mode "session" or "quality")
 *   greenfield_suite_*.json    -> greenfield (judged coding tasks)
 */

export interface BenchRow {
  file: string;
  label: string;
  kind: "coding" | "greenfield";
  mode: string;
  /** Representative TTFT in milliseconds (cold t1 for sessions, mean otherwise). */
  ttftMs: number | null;
  /** Representative decode throughput in tokens/second (median/mean). */
  decodeTokS: number | null;
  /** Prefix-cache hit ratio in [0,1], or null when unavailable. */
  cacheHit: number | null;
  pass: boolean | null;
  score: string | null;
  count: number;
}

type Obj = Record<string, unknown>;

function isObj(v: unknown): v is Obj {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function num(v: unknown): number | null {
  if (typeof v === "number") return Number.isFinite(v) ? v : null;
  if (typeof v === "string") {
    const n = Number(v);
    return Number.isFinite(n) ? n : null;
  }
  return null;
}

function str(v: unknown): string | null {
  return typeof v === "string" ? v : null;
}

function numAt(o: unknown, key: string): number | null {
  return isObj(o) ? num(o[key]) : null;
}

function mean(vals: Array<number | null>): number | null {
  let sum = 0;
  let n = 0;
  for (const v of vals) {
    if (v !== null) {
      sum += v;
      n++;
    }
  }
  return n === 0 ? null : sum / n;
}

/** Summarize a bench_coding_agent_*.json run. Returns null when not a coding bench. */
export function summarizeCodingBench(file: string, raw: unknown): BenchRow | null {
  if (!isObj(raw)) return null;
  const cfg = raw["config"];
  if (!isObj(cfg)) return null;
  const label = str(raw["label"]) ?? file;
  const mode = str(cfg["mode"]) ?? "unknown";
  const row: BenchRow = {
    file,
    label,
    kind: "coding",
    mode,
    ttftMs: null,
    decodeTokS: null,
    cacheHit: null,
    pass: raw["status"] === "ok",
    score: null,
    count: 0,
  };

  const session = raw["session"];
  const quality = raw["quality"];
  const batch = raw["batch"];
  if (isObj(session)) {
    const summary = isObj(session["summary"]) ? session["summary"] : null;
    const ttft = numAt(summary, "cold_t1_ttft_s");
    if (ttft !== null) row.ttftMs = ttft * 1000;
    row.decodeTokS = numAt(summary, "decode_tok_s_median");
    row.cacheHit = numAt(summary, "cache_hit_ratio_mean");
    row.count = Array.isArray(session["turns"]) ? session["turns"].length : 0;
  } else if (isObj(quality)) {
    const results = Array.isArray(quality["results"])
      ? quality["results"].filter(isObj)
      : [];
    row.count = results.length;
    const ttft = mean(results.map((r) => num(r["ttft_s"])));
    if (ttft !== null) row.ttftMs = ttft * 1000;
    row.decodeTokS = mean(results.map((r) => num(r["decode_tok_s"])));
    const passed = num(quality["passed"]);
    const total = num(quality["total"]);
    if (passed !== null && total !== null) row.pass = passed >= total;
    row.score = str(quality["score"]);
  } else if (isObj(batch)) {
    const results = Array.isArray(batch["per_request"])
      ? batch["per_request"].filter(isObj)
      : [];
    row.count = results.length;
    const ttft = mean(results.map((r) => num(r["ttft_s"])));
    if (ttft !== null) row.ttftMs = ttft * 1000;
    row.decodeTokS = mean(results.map((r) => num(r["decode_tok_s"])));
    row.cacheHit = mean(results.map((r) => num(r["cache_hit_ratio"])));
    const successes = num(batch["successes"]);
    const errors = num(batch["errors"]);
    if (successes !== null && errors !== null) {
      row.score = `${successes}/${successes + errors}`;
      row.pass = errors === 0;
    }
  }
  return row;
}

/** Summarize a greenfield_suite_*.json run. Returns null when not a greenfield suite. */
export function summarizeGreenfieldBench(file: string, raw: unknown): BenchRow | null {
  if (!isObj(raw)) return null;
  const meta = raw["meta"];
  const results = Array.isArray(raw["results"]) ? raw["results"].filter(isObj) : [];
  if (!isObj(meta) || results.length === 0) return null;

  const row: BenchRow = {
    file,
    label: str(meta["suite"]) ?? file,
    kind: "greenfield",
    mode: str(meta["harness"]) ?? "suite",
    ttftMs: null,
    decodeTokS: null,
    cacheHit: null,
    pass: null,
    score: null,
    count: results.length,
  };

  const ttft = mean(
    results.map((r) => (isObj(r["generation"]) ? num(r["generation"]["ttft_s"]) : null)),
  );
  if (ttft !== null) row.ttftMs = ttft * 1000;
  row.decodeTokS = mean(
    results.map((r) => (isObj(r["generation"]) ? num(r["generation"]["tok_s"]) : null)),
  );

  // Cache-hit ratio from OpenAI-style usage.prompt_tokens_details.cached_tokens.
  row.cacheHit = mean(
    results.map((r) => {
      const gen = isObj(r["generation"]) ? r["generation"] : null;
      const usage = gen && isObj(gen["usage"]) ? gen["usage"] : null;
      const prompt = numAt(usage, "prompt_tokens");
      const details =
        usage && isObj(usage["prompt_tokens_details"])
          ? usage["prompt_tokens_details"]
          : null;
      const cached = numAt(details, "cached_tokens");
      if (prompt !== null && cached !== null && prompt > 0) return cached / prompt;
      return null;
    }),
  );

  const passes = results.map((r) => {
    const pass = isObj(r["pass"]) ? r["pass"] : null;
    const verification = isObj(r["verification"]) ? r["verification"] : null;
    const judge = isObj(r["judge"]) ? r["judge"] : null;
    const judgeParsed = judge && isObj(judge["parsed"]) ? judge["parsed"] : null;
    const det = pass ? pass["deterministic"] : verification?.["pass"];
    const jdg = pass ? pass["judge"] : judgeParsed?.["pass"];
    return det === true && (jdg === true || jdg == null);
  });
  row.pass = passes.every(Boolean);

  const scores = results.map((r) => {
    const judge = isObj(r["judge"]) ? r["judge"] : null;
    const parsed = judge && isObj(judge["parsed"]) ? judge["parsed"] : null;
    return numAt(parsed, "score");
  });
  const avgScore = mean(scores);
  if (avgScore !== null) row.score = `${avgScore.toFixed(1)}/10`;

  return row;
}

/** Dispatch a JSON file to the right summarizer by its shape. */
export function summarizeBenchmarkFile(file: string, raw: unknown): BenchRow | null {
  if (!isObj(raw)) return null;
  if (isObj(raw["meta"]) && Array.isArray(raw["results"])) {
    return summarizeGreenfieldBench(file, raw);
  }
  if (isObj(raw["config"])) {
    return summarizeCodingBench(file, raw);
  }
  return null;
}
