import { useEffect, useState } from "react";
import type { SessionRow } from "./sessions";
import { fmtDate } from "./format";

/** Recent `llm_homelab` sessions proxied from agentsview (GET /api/sessions). */
export function SessionsTab() {
  const [sessions, setSessions] = useState<SessionRow[]>([]);
  const [online, setOnline] = useState<boolean | null>(null);
  const [total, setTotal] = useState<number | null>(null);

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
              <tr key={s.id}>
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
    </div>
  );
}
