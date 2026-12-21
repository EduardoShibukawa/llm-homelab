/**
 * playground.ts — pure helpers for the Playground tab.
 *
 * The dashboard proxies POST /api/playground to the engine's
 * `/v1/chat/completions` with `reasoning_effort` (`effort: off|low|high|xhigh`),
 * `temperature` and `max_tokens`, then normalizes the OpenAI-style response so
 * the UI can show `reasoning_tokens`, `content_tokens`, `tok/s`, `wall_s`, and
 * the raw payload. No I/O here (the fetch lives in server/index.ts) so the
 * transforms are unit-testable and safe to re-export into the browser bundle.
 */

export type Effort = "off" | "low" | "high" | "xhigh";
export const EFFORTS: readonly Effort[] = ["off", "low", "high", "xhigh"];

export interface PlaygroundRequest {
  prompt: string;
  system: string;
  effort: Effort;
  temperature: number;
  maxTokens: number;
}

export interface PlaygroundResult {
  ok: boolean;
  content: string | null;
  reasoningContent: string | null;
  finishReason: string | null;
  promptTokens: number | null;
  completionTokens: number | null;
  reasoningTokens: number | null;
  contentTokens: number | null;
  cachedTokens: number | null;
  tokPerSec: number | null;
  wallS: number;
  raw: unknown;
  error: string | null;
}

function isObj(v: unknown): v is Record<string, unknown> {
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

/**
 * Build the outgoing `/v1/chat/completions` payload from a playground request.
 * `effort` maps 1:1 to the engine's `reasoning_effort` field.
 */
export function buildPlaygroundPayload(req: PlaygroundRequest): Record<string, unknown> {
  const messages: Array<Record<string, unknown>> = [];
  if (req.system.trim() !== "") messages.push({ role: "system", content: req.system });
  messages.push({ role: "user", content: req.prompt });
  return {
    model: "qwen4_moe",
    messages,
    stream: false,
    reasoning_effort: req.effort,
    temperature: req.temperature,
    max_tokens: req.maxTokens,
  };
}

/** Clamp/coerce untrusted playground form fields into a sane request. */
export function normalizePlaygroundRequest(body: unknown): PlaygroundRequest | null {
  if (!isObj(body)) return null;
  const prompt = str(body["prompt"])?.trim();
  if (!prompt) return null;
  const effortRaw = str(body["effort"])?.toLowerCase();
  const effort = (EFFORTS as readonly string[]).includes(effortRaw ?? "")
    ? (effortRaw as Effort)
    : "high";
  let temperature = num(body["temperature"]);
  if (temperature === null || temperature < 0 || temperature > 2) temperature = 0.7;
  let maxTokens = num(body["max_tokens"]);
  if (maxTokens === null || maxTokens < 1) maxTokens = 512;
  return {
    prompt,
    system: str(body["system"]) ?? "",
    effort,
    temperature,
    maxTokens: Math.min(8192, Math.floor(maxTokens)),
  };
}

/**
 * Normalize an OpenAI-style non-stream completion plus the wall-clock elapsed
 * time into the PlaygroundResult shape the UI renders.
 */
export function parsePlaygroundResult(raw: unknown, wallMs: number): PlaygroundResult {
  const wallS = Math.max(0, wallMs) / 1000;
  const base: PlaygroundResult = {
    ok: false,
    content: null,
    reasoningContent: null,
    finishReason: null,
    promptTokens: null,
    completionTokens: null,
    reasoningTokens: null,
    contentTokens: null,
    cachedTokens: null,
    tokPerSec: null,
    wallS,
    raw,
    error: null,
  };
  if (!isObj(raw)) return { ...base, error: "empty response" };

  const choices = Array.isArray(raw["choices"]) ? raw["choices"] : [];
  const first = isObj(choices[0]) ? choices[0] : null;
  const message = first && isObj(first["message"]) ? first["message"] : null;
  const usage = isObj(raw["usage"]) ? raw["usage"] : null;

  if (first && str(first["finish_reason"]) === null && !message) {
    return { ...base, error: "unrecognized response shape" };
  }

  const content = message ? str(message["content"]) : null;
  const reasoningContent = message ? str(message["reasoning_content"]) : null;
  const finishReason = first ? str(first["finish_reason"]) : null;

  const promptTokens = usage ? num(usage["prompt_tokens"]) : null;
  const completionTokens = usage ? num(usage["completion_tokens"]) : null;
  const details = usage && isObj(usage["completion_tokens_details"])
    ? usage["completion_tokens_details"]
    : null;
  const reasoningTokens = details ? num(details["reasoning_tokens"]) : null;
  const promptDetails = usage && isObj(usage["prompt_tokens_details"])
    ? usage["prompt_tokens_details"]
    : null;
  const cachedTokens = promptDetails ? num(promptDetails["cached_tokens"]) : null;

  const contentTokens =
    completionTokens !== null
      ? Math.max(0, completionTokens - (reasoningTokens ?? 0))
      : null;
  const tokPerSec =
    completionTokens !== null && wallS > 0 ? completionTokens / wallS : null;

  return {
    ...base,
    ok: content !== null || finishReason !== null,
    content,
    reasoningContent,
    finishReason,
    promptTokens,
    completionTokens,
    reasoningTokens,
    contentTokens,
    cachedTokens,
    tokPerSec,
  };
}
