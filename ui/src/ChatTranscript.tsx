import { useMemo, useState } from "react";
import type { SessionMessage } from "./sessions";

interface Props {
  messages: SessionMessage[];
  emptyText?: string;
}

function extractArtifacts(messages: SessionMessage[]): { label: string; content: string; kind: "html" | "code" }[] {
  const out: { label: string; content: string; kind: "html" | "code" }[] = [];
  messages.forEach((m, mi) => {
    const text = m.content || "";
    // fenced blocks
    const fenceRe = /```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g;
    let match: RegExpExecArray | null;
    let bi = 0;
    while ((match = fenceRe.exec(text))) {
      const lang = (match[1] || "").toLowerCase();
      const body = match[2] || "";
      if (lang === "html" || (lang === "" && /<!doctype html|<html/i.test(body))) {
        out.push({ label: `msg ${m.ordinal ?? mi} · bloco ${bi + 1} (html)`, content: body, kind: "html" });
      } else if (lang && body.trim().length > 40) {
        out.push({ label: `msg ${m.ordinal ?? mi} · bloco ${bi + 1} (${lang})`, content: body, kind: "code" });
      }
      bi++;
    }
    // whole-message HTML
    if (out.length === 0 && /<!doctype html|<html[\s>]/i.test(text) && text.length > 40) {
      out.push({ label: `msg ${m.ordinal ?? mi} (html)`, content: text, kind: "html" });
    }
  });
  return out.slice(0, 12);
}

export function ChatTranscript({ messages, emptyText }: Props) {
  const [expanded, setExpanded] = useState<Set<number>>(new Set());
  const [showArtifacts, setShowArtifacts] = useState(true);

  const artifacts = useMemo(() => extractArtifacts(messages), [messages]);

  const toggle = (i: number) => {
    setExpanded((prev) => {
      const next = new Set(prev);
      if (next.has(i)) next.delete(i);
      else next.add(i);
      return next;
    });
  };

  if (messages.length === 0) {
    return <p className="dim">{emptyText ?? "sem mensagens"}</p>;
  }

  return (
    <div className="chat-transcript">
      {artifacts.length > 0 && (
        <div className="artifacts-block">
          <div className="artifacts-head">
            <h4>Artefatos detectados ({artifacts.length})</h4>
            <button className="btn" onClick={() => setShowArtifacts((v) => !v)}>
              {showArtifacts ? "ocultar" : "mostrar"}
            </button>
          </div>
          {showArtifacts && (
            <div className="artifacts-list">
              {artifacts.map((a, i) => (
                <details key={i} className="artifact-item">
                  <summary className="dim">{a.label}</summary>
                  {a.kind === "html" ? (
                    <iframe className="artifact-frame" sandbox="" srcDoc={a.content} title={a.label} />
                  ) : (
                    <pre className="msg-content">{a.content.slice(0, 6000)}</pre>
                  )}
                </details>
              ))}
            </div>
          )}
        </div>
      )}

      <div className="msgs">
        {messages.map((m, i) => {
          const content = m.content ?? "";
          const long = content.length > 1200;
          const isOpen = expanded.has(i);
          const shown = long && !isOpen ? `${content.slice(0, 1200)}…` : content;
          return (
            <div key={m.id ?? i} className={`msg msg-${m.role}`}>
              <div className="msg-head">
                <span className="msg-role">{m.role}</span>
                {m.ordinal !== null && <span className="dim">#{m.ordinal}</span>}
                <span className="dim msg-len">{content.length} chars</span>
              </div>
              <pre className="msg-content">{shown || <span className="dim">(vazio)</span>}</pre>
              {long && (
                <button className="btn link" onClick={() => toggle(i)}>
                  {isOpen ? "mostrar menos" : `mostrar mais (${content.length - 1200} chars)`}
                </button>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
