import { useCallback, useEffect, useState } from "react";
import { ChatTranscript } from "./ChatTranscript";
import { fmtDate } from "./format";
import type { SessionMessage, SessionRow } from "./sessions";

const POLL_MS = 5000;

/** Sessões llm_homelab (fonte: agentsview) com drill-down de transcript. */
export function SessionsTab() {
  const [sessions, setSessions] = useState<SessionRow[]>([]);
  const [online, setOnline] = useState<boolean | null>(null);
  const [total, setTotal] = useState<number | null>(null);
  const [selected, setSelected] = useState<SessionRow | null>(null);
  const [messages, setMessages] = useState<SessionMessage[] | null>(null);
  const [msgError, setMsgError] = useState<string | null>(null);
  const [loadingMsgs, setLoadingMsgs] = useState(false);
  const [autoRefresh, setAutoRefresh] = useState(false);
  const [lastLoaded, setLastLoaded] = useState<number | null>(null);

  const loadSessions = useCallback(async () => {
    try {
      const res = await fetch("/api/sessions");
      const data = (await res.json()) as {
        ok?: boolean;
        sessions?: SessionRow[];
        total?: number;
      };
      setOnline(data.ok === true);
      setSessions(data.sessions ?? []);
      setTotal(typeof data.total === "number" ? data.total : null);
    } catch {
      setOnline(false);
    }
  }, []);

  useEffect(() => {
    void loadSessions();
  }, [loadSessions]);

  const loadMessages = useCallback(async (id: string, silent = false) => {
    if (!silent) setLoadingMsgs(true);
    try {
      const res = await fetch(`/api/sessions/${encodeURIComponent(id)}/messages`);
      const data = (await res.json()) as {
        ok?: boolean;
        messages?: SessionMessage[];
        error?: string;
      };
      setMessages(data.messages ?? []);
      setMsgError(data.ok ? null : (data.error ?? "transcript indisponível"));
      setLastLoaded(Date.now());
    } catch {
      if (!silent) {
        setMessages([]);
        setMsgError("agentsview offline");
      }
    } finally {
      if (!silent) setLoadingMsgs(false);
    }
  }, []);

  const openTranscript = useCallback(async (s: SessionRow) => {
    setSelected(s);
    setMessages(null);
    setMsgError(null);
    setLastLoaded(null);
    await loadMessages(s.id);
  }, [loadMessages]);

  const closeTranscript = useCallback(() => {
    setSelected(null);
    setMessages(null);
    setMsgError(null);
    setAutoRefresh(false);
  }, []);

  // Deep-link simples para screenshots/review: ?tab=sessions&open=first
  useEffect(() => {
    if (sessions.length === 0 || selected) return;
    const p = new URLSearchParams(window.location.search);
    if (p.get("open") === "first") void openTranscript(sessions[0]);
  }, [sessions, selected, openTranscript]);

  // Auto-refresh transcript while drawer is open (realtime leve por polling).
  useEffect(() => {
    if (!autoRefresh || !selected) return;
    const t = setInterval(() => void loadMessages(selected.id, true), POLL_MS);
    return () => clearInterval(t);
  }, [autoRefresh, selected, loadMessages]);

  return (
    <div className="panel">
      <div className="logs-head">
        <h2>
          Sessões <span className="dim">(llm_homelab)</span>
        </h2>
        <div className="logs-controls">
          {total !== null && <span className="dim">{total} total</span>}
          <button className="chip" onClick={() => void loadSessions()}>atualizar</button>
        </div>
      </div>
      <p className="panel-hint dim">
        Lista via agentsview. Clique numa sessão para drill-down (transcript + artefatos). Métricas/logs por sessão dependem do M2.
      </p>
      {online === false && <p className="dim">fonte de sessões offline — sem dados</p>}
      {sessions.length === 0 && online !== false ? (
        <p className="dim">nenhuma sessão ainda</p>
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
                title="clique para ver o drill-down"
              >
                <td className="table-title" title={s.id}>{s.display_name}</td>
                <td>{s.agent}</td>
                <td>{fmtDate(s.started_at)}</td>
                <td className="num">{s.message_count ?? "—"}</td>
                <td className="num">{s.total_output_tokens !== null ? s.total_output_tokens.toLocaleString() : "—"}</td>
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
                <span className="dim">{selected.agent} · {fmtDate(selected.started_at)} · {selected.id}</span>
              </div>
              <div className="logs-controls">
                <button className={`chip ${autoRefresh ? "active" : ""}`} onClick={() => setAutoRefresh((v) => !v)}>
                  {autoRefresh ? "auto-refresh on" : "auto-refresh"}
                </button>
                <button className="btn" onClick={() => void loadMessages(selected.id)}>atualizar</button>
                <button className="btn" onClick={closeTranscript}>fechar</button>
              </div>
            </div>

            <div className="drawer-body">
              <div className="session-metrics">
                <div className="session-metric"><span className="kpi-label">messages</span><span className="health-value">{selected.message_count ?? "—"}</span></div>
                <div className="session-metric"><span className="kpi-label">output tokens</span><span className="health-value">{selected.total_output_tokens !== null ? selected.total_output_tokens.toLocaleString() : "—"}</span></div>
                <div className="session-metric"><span className="kpi-label">health</span><span className="health-value">{selected.health_grade ?? "—"}</span></div>
                <div className="session-metric"><span className="kpi-label">outcome</span><span className="health-value">{selected.outcome ?? "—"}</span></div>
              </div>

              <p className="panel-hint dim">
                Métricas/logs por sessão (TTFT, TPOT, cache hit, filtro de log) ficam disponíveis quando o M2 expuser <code>x-llmh-session</code> + <code>/metrics/sessions</code>.
                {lastLoaded ? ` Transcript carregado: ${new Date(lastLoaded).toLocaleTimeString()}.` : ""}
              </p>

              {loadingMsgs && <p className="dim">carregando transcript…</p>}
              {!loadingMsgs && msgError && (
                <p className="dim">transcript indisponível ({msgError})</p>
              )}
              {!loadingMsgs && !msgError && messages && (
                <ChatTranscript messages={messages} emptyText="sem mensagens nesta sessão" />
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
