/**
 * messages.ts — pure mapper from an agentsview session-messages payload to
 * the slim shape the transcript viewer renders. No I/O here so it is
 * unit-testable and safe to re-export into the Vite browser bundle.
 *
 * agentsview returns e.g.:
 *   {"messages":[{"id":433954,"session_id":"...","ordinal":0,"role":"user","content":"..."}]}
 * where `content` may be a plain string or an array of content parts
 * ({"type":"text","text":"..."} / OpenAI-style blocks).
 */

export interface SessionMessage {
  id: number | string | null;
  ordinal: number | null;
  role: string;
  content: string;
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

/** Flatten a string or content-parts array into plain text. */
export function flattenContent(content: unknown): string {
  if (typeof content === "string") return content;
  if (Array.isArray(content)) {
    const parts: string[] = [];
    for (const part of content) {
      if (typeof part === "string") {
        parts.push(part);
      } else if (isObj(part)) {
        const text = part["text"];
        if (typeof text === "string") parts.push(text);
        else if (part["type"] === "tool_result" && isObj(part["content"])) {
          parts.push(flattenContent(part["content"]));
        }
      }
    }
    return parts.join("\n");
  }
  if (content === null || content === undefined) return "";
  return String(content);
}

/** Map one agentsview message JSON object to a SessionMessage, or null if malformed. */
export function mapMessage(raw: unknown): SessionMessage | null {
  if (!isObj(raw)) return null;
  const role = typeof raw["role"] === "string" ? raw["role"] : "";
  const content = flattenContent(raw["content"]);
  if (!role && !content) return null;
  const id =
    typeof raw["id"] === "number" || typeof raw["id"] === "string" ? raw["id"] : null;
  return {
    id,
    ordinal: num(raw["ordinal"]),
    role: role || "unknown",
    content,
  };
}

/** Map an agentsview messages payload to a list; null when the shape is unexpected. */
export function mapMessages(raw: unknown): SessionMessage[] | null {
  if (!isObj(raw)) return null;
  const list = raw["messages"];
  if (!Array.isArray(list)) return null;
  const out: SessionMessage[] = [];
  for (const item of list) {
    const m = mapMessage(item);
    if (m) out.push(m);
  }
  return out;
}
