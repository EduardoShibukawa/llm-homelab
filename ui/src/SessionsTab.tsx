import { useCallback, useEffect, useState } from "react";
import { ChatTranscript } from "./ChatTranscript";
import { fmtDate } from "./format";
import type { SessionMessage, SessionRow } from "./sessions";

const POLL_MS = 5000;

/** Sessões llm_homelab (fonte: agentsview) com drill-down de transcript. */
export function SessionsTab() {
  const [sessions, setSessions] = useState<any[]>([]);
  const [online, setOnline] = useState<boolean | null>(null);
  const [total, setTotal] = useState<number | null>(null);
  const [selected, setSelected] = useState<any | null>(null);
  const [messages, setMessages] = useState<SessionMessage[] | null>(null);
  const [msgError, setMsgError] = useState<string | null>(null);
  const [msgNote, setMsgNote] = useState<string | null>(null);
  const [loadingMsgs, setLoadingMsgs] = useState(false);
  const [autoRefresh, setAutoRefresh] = useState(false);
  const [lastLoaded, setLastLoaded] = useState<number | null>(null);
  const [sessionLogs, setSessionLogs] = useState<string[]>([]);

  const loadSessions = useCallback(async () => {
    try {
      const res = await fetch("/api/sessions");
      const data = (await res.json()) as { ok?: boolean; sessions?: any[]; total?: number; source?: string };
      setOnline(data.ok === true);
      setSessions(data.sessions ?? []);
      setTotal(typeof data.total === "number" ? data.total : null);
    } catch {
      setOnline(false);
    }
  }, []);

  useEffect(() => { void loadSessions(); }, [loadSessions]);

  const loadSessionLogs = useCallback(async (id: string) => {
    try {
      const res = await fetch("/api/logs/snapshot");
      const data = (await res.json()) as { lines?: string[] };
      const lines = data.lines ?? [];
      const filtered = lines.filter((l) => l.includes(id));
      setSessionLogs(filtered.length > 0 ? filtered.slice(-120) : lines.slice(-40));
    } catch {
      setSessionLogs([]);
    }
  }, []);

  const loadMessages = useCallback(async (s: any, silent = false) => {
    if (!silent) setLoadingMsgs(true);
    try {
      const isEngine = s?.source === "engine" || /^anon-/.test(String(s?.id ?? ""));
      const url = `/api/sessions/${encodeURIComponent(String(s.id))}/messages${isEngine ? "?source=engine" : ""}`;
      const res = await fetch(url);
      const data = (await res.json()) as { ok?: boolean; messages?: SessionMessage[]; error?: string; note?: string; source?: string };
      setMessages(data.messages ?? []);
      setMsgNote(data.note ?? null);
      setMsgError(data.ok ? null : (data.error ?? "transcript indisponível"));
      setLastLoaded(Date.now());
      if (isEngine) await loadSessionLogs(String(s.id));
    } catch {
      if (!silent) { setMessages([]); setMsgError("falha ao carregar"); }
    } finally {
      if (!silent) setLoadingMsgs(false);
    }
  }, [loadSessionLogs]);

  const openTranscript = useCallback(async (s: any) => {
    setSelected(s);
    setMessages(null);
    setMsgError(null);
    setMsgNote(null);
    setSessionLogs([]);
    setLastLoaded(null);
    await loadMessages(s);
  }, [loadMessages]);

  const closeTranscript = useCallback(() => {
    setSelected(null);
    setMessages(null);
    setMsgError(null);
    setMsgNote(null);
    setSessionLogs([]);
    setAutoRefresh(false);
  }, []);

  useEffect(() => {
    if (sessions.length === 0 || selected) return;
    const p = new URLSearchParams(window.location.search);
    if (p.get("open") === "first") void openTranscript(sessions[0]);
  }, [sessions, selected, openTranscript]);

  useEffect(() => {
    if (!autoRefresh || !selected) return;
    const t = setInterval(() => void loadMessages(selected, true), POLL_MS);
    return () => clearInterval(t);
  }, [autoRefresh, selected, loadMessages]);

  const source = (sessions[0] as any)?.source === 'engine' ? 'engine :8011' : 'llm_homelab';
  const isEngineSelected = selected?.source === "engine" || /^anon-/.test(String(selected?.id ?? ""));

  return (
    <div className="panel">
      <div className="logs-head">
        <h2>Sessions <span className="dim">({source})</span></h2>
        <div className="logs-controls">
          {total !== null && <span className="dim">{total} total</span>}
          <button className="chip" onClick={() => void loadSessions()}>atualizar</button>
        </div>
      </div>
      <p className="panel-hint dim">
        Fonte principal: <code>/metrics/sessions</code> do engine (:8011). agentsview só como fallback opcional. Clique para drill-down.
      </p>
      {online === false && <p className="dim">fonte de sessões offline — sem dados</p>}
      {sessions.length === 0 && online !== false ? (
        <p className="dim">nenhuma sessão ainda</p>
      ) : (
        <div className="table-wrap">
          <table className="table">
            <thead>
              <tr>
                <th>session</th>
                <th>model/agent</th>
                <th>status</th>
                <th className="num">TTFT</th>
                <th className="num">tok/s</th>
                <th className="num">reqs</th>
                <th className="num">cached</th>
                <th>atualizado</th>
              </tr>
            </thead>
            <tbody>
              {sessions.map((s: any) => (
                <tr key={s.id} className={`clickable-row ${selected?.id === s.id ? "selected-row" : ""}`} onClick={() => void openTranscript(s)} title="clique para ver o drill-down">
                  <td className="table-title" title={s.id}>{s.display_name || s.id}</td>
                  <td>{s.model || s.agent || '—'}</td>
                  <td>{s.status || s.outcome || '—'}</td>
                  <td className="num">{s.last_ttft_ms != null ? `${Math.round(s.last_ttft_ms)} ms` : '—'}</td>
                  <td className="num">{s.last_decode_tok_s != null ? Number(s.last_decode_tok_s).toFixed(1) : '—'}</td>
                  <td className="num">{s.requests_total ?? s.message_count ?? '—'}</td>
                  <td className="num">{s.last_cached_tokens != null ? Number(s.last_cached_tokens).toLocaleString() : '—'}</td>
                  <td>{fmtDate(s.ended_at || s.started_at)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {selected && (
        <div className="drawer-backdrop" onClick={closeTranscript}>
          <div className="drawer" onClick={(e) => e.stopPropagation()}>
            <div className="drawer-head">
              <div style={{ minWidth: 0 }}>
                <h3 style={{ overflowWrap: 'anywhere' }}>{selected.display_name || selected.id}</h3>
                <span className="dim" style={{ overflowWrap: 'anywhere' }}>{selected.model || selected.agent || '—'} · {fmtDate(selected.ended_at || selected.started_at)} · {selected.id}</span>
              </div>
              <div className="logs-controls">
                <button className={`chip ${autoRefresh ? "active" : ""}`} onClick={() => setAutoRefresh((v) => !v)}>{autoRefresh ? "auto-refresh on" : "auto-refresh"}</button>
                <button className="btn" onClick={() => void loadMessages(selected)}>atualizar</button>
                <button className="btn" onClick={closeTranscript}>fechar</button>
              </div>
            </div>

            <div className="drawer-body">
              <div className="session-metrics">
                <div className="session-metric"><span className="kpi-label">status</span><span className="health-value">{selected.status || selected.outcome || "—"}</span></div>
                <div className="session-metric"><span className="kpi-label">TTFT</span><span className="health-value">{selected.last_ttft_ms != null ? `${Math.round(selected.last_ttft_ms)} ms` : "—"}</span></div>
                <div className="session-metric"><span className="kpi-label">decode tok/s</span><span className="health-value">{selected.last_decode_tok_s != null ? Number(selected.last_decode_tok_s).toFixed(1) : "—"}</span></div>
                <div className="session-metric"><span className="kpi-label">cached tokens</span><span className="health-value">{selected.last_cached_tokens != null ? Number(selected.last_cached_tokens).toLocaleString() : "—"}</span></div>
                <div className="session-metric"><span className="kpi-label">prompt / out</span><span className="health-value">{selected.last_prompt_tokens ?? "—"} / {selected.last_completion_tokens ?? selected.total_output_tokens ?? "—"}</span></div>
                <div className="session-metric"><span className="kpi-label">requests</span><span className="health-value">{selected.requests_total ?? selected.message_count ?? "—"}</span></div>
              </div>

              <p className="panel-hint dim">
                Fonte: engine <code>/metrics/sessions</code> (M2b).
                {lastLoaded ? ` Atualizado: ${new Date(lastLoaded).toLocaleTimeString()}.` : ""}
              </p>

              {loadingMsgs && <p className="dim">carregando…</p>}
              {!loadingMsgs && msgError && <p className="dim">transcript indisponível ({msgError})</p>}

              {!loadingMsgs && !msgError && isEngineSelected && (
                <div className="panel subtle-panel">
                  <h4 style={{ margin: '0 0 6px' }}>Conversa / artefatos</h4>
                  <p className="dim" style={{ margin: 0 }}>
                    {msgNote || "Sessão do engine sem transcript de chat no agentsview. IDs anon-* não se correlacionam com o histórico agentsview."}
                  </p>
                </div>
              )}

              {!loadingMsgs && !msgError && !isEngineSelected && messages && (
                <ChatTranscript messages={messages} emptyText="sem mensagens nesta sessão" />
              )}

              {!loadingMsgs && !msgError && isEngineSelected && (
                <div className="panel subtle-panel">
                  <h4 style={{ margin: '0 0 6px' }}>Logs do serve (best-effort)</h4>
                  <p className="dim" style={{ marginTop: 0 }}>Mostra linhas que citam o id da sessão; se não houver, mostra as últimas linhas do log.</p>
                  <div className="log-view log-view-small">
                    {sessionLogs.length === 0 ? <div className="dim">sem logs</div> : sessionLogs.map((l, i) => <div key={i} className="log-line">{l}</div>)}
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
