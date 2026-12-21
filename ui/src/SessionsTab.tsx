import { useCallback, useEffect, useState } from "react";
import { fmtDate } from "./format";
import type { SessionMessage, SessionRow } from "./sessions";

/** Recent `llm_homelab` sessions proxied from agentsview (GET /api/sessions). */
export function SessionsTab() {
  const [sessions, setSessions] = useState<SessionRow[]>([]);
  const [online, setOnline] = useState<boolean | null>(null);
  const [total, setTotal] = useState<number | null>(null);
  const [selected, setSelected] = useState<SessionRow | null>(null);
  const [messages, setMessages] = useState<SessionMessage[] | null>(null);
  const [msgError, setMsgError] = useState<string | null>(null);
  const [loadingMsgs, setLoadingMsgs] = useState(false);
  const [expanded, setExpanded] = useState<Set<number>>(new Set());

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const res = await fetch("/api/sessions");
        const data = (await res.json()) as {
          ok?: boolean;
          sessions?: SessionRow[];
          total?: number;
        };
        if (cancelled) return;
        setOnline(data.ok === true);
        setSessions(data.sessions ?? []);
        setTotal(typeof data.total === "number" ? data.total : null);
      } catch {
        if (!cancelled) setOnline(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  const openTranscript = useCallback(async (s: SessionRow) => {
    setSelected(s);
    setMessages(null);
    setMsgError(null);
    setExpanded(new Set());
    setLoadingMsgs(true);
    try {
      const res = await fetch(`/api/sessions/${encodeURIComponent(s.id)}/messages`);
      const data = (await res.json()) as {
        ok?: boolean;
        messages?: SessionMessage[];
        error?: string;
      };
      setMessages(data.messages ?? []);
      if (!data.ok) setMsgError(data.error ?? "transcript indisponível");
    } catch {
      setMessages([]);
      setMsgError("agentsview offline");
    } finally {
      setLoadingMsgs(false);
    }
  }, []);

  const closeTranscript = useCallback(() => {
    setSelected(null);
    setMessages(null);
    setMsgError(null);
  }, []);

  const toggleExpanded = useCallback((i: number) => {
    setExpanded((prev) => {
      const next = new Set(prev);
      if (next.has(i)) next.delete(i);
      else next.add(i);
      return next;
    });
  }, []);

  return (
    <div className="panel">
      <div className="logs-head">
        <h2>
          Sessões <span className="dim">(llm_homelab · agentsview)</span>
        </h2>
        {total !== null && <span className="dim">{total} total</span>}
      </div>
      {online === false && <p className="dim">agentsview offline — no session data</p>}
      {sessions.length === 0 && online !== false ? (
        <p className="dim">no sessions yet</p>
      ) : (
        <table className="table">
          <thead>
            <tr>
              <th>session</th>
              <th>agent</th>
              <th>started</th>
              <th className="num">messages</th>
              <th className="num">out tok</th>
              <th>health</th>
              <th>outcome</th>
            </tr>
          </thead>
          <tbody>
            {sessions.map((s) => (
              <tr
                key={s.id}
                className={`clickable-row ${selected?.id === s.id ? "selected-row" : ""}`}
                onClick={() => void openTranscript(s)}
                title="clique para ver o transcript"
              >
                <td className="table-title" title={s.id}>
                  {s.display_name}
                </td>
                <td>{s.agent}</td>
                <td>{fmtDate(s.started_at)}</td>
                <td className="num">{s.message_count ?? "—"}</td>
                <td className="num">
                  {s.total_output_tokens !== null
                    ? s.total_output_tokens.toLocaleString()
                    : "—"}
                </td>
                <td>{s.health_grade ?? "—"}</td>
                <td>{s.outcome ?? "—"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}

      {selected && (
        <div className="drawer-backdrop" onClick={closeTranscript}>
          <div className="drawer" onClick={(e) => e.stopPropagation()}>
            <div className="drawer-head">
              <div>
                <h3>{selected.display_name}</h3>
                <span className="dim">
                  {selected.agent} · {fmtDate(selected.started_at)} · {selected.id}
                </span>
              </div>
              <button className="btn" onClick={closeTranscript}>
                fechar
              </button>
            </div>
            <div className="drawer-body">
              {loadingMsgs && <p className="dim">carregando transcript…</p>}
              {!loadingMsgs && msgError && (
                <p className="dim">
                  transcript indisponível ({msgError}) — agentsview offline ou endpoint
                  diferente
                </p>
              )}
              {!loadingMsgs && !msgError && (messages?.length ?? 0) === 0 && (
                <p className="dim">sem mensagens nesta sessão</p>
              )}
              {!loadingMsgs &&
                (messages ?? []).map((m, i) => {
                  const long = m.content.length > 1200;
                  const isOpen = expanded.has(i);
                  const shown = long && !isOpen ? `${m.content.slice(0, 1200)}…` : m.content;
                  return (
                    <div key={m.id ?? i} className={`msg msg-${m.role}`}>
                      <div className="msg-head">
                        <span className="msg-role">{m.role}</span>
                        {m.ordinal !== null && <span className="dim">#{m.ordinal}</span>}
                      </div>
                      <pre className="msg-content">{shown}</pre>
                      {long && (
                        <button className="btn link" onClick={() => toggleExpanded(i)}>
                          {isOpen ? "mostrar menos" : "mostrar mais"}
                        </button>
                      )}
                    </div>
                  );
                })}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
