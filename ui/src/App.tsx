import { useCallback, useEffect, useRef, useState } from "react";
import { BenchmarksTab } from "./BenchmarksTab";
import { fmt } from "./format";
import { SessionsTab } from "./SessionsTab";
import { Sparkline } from "./Sparkline";
import { SystemHealth } from "./SystemHealth";
import {
  MetricsCollector,
  type MetricsSnapshot,
  type SpecProfEntry,
} from "./metrics";

const MAX_LOG_LINES = 500;
const HEALTH_POLL_MS = 3000;

type LogFilter = "all" | "spec_prof" | "ttft_prof" | "aviso" | "erro";
type ControlAction = "start" | "stop" | "restart";
type Tab = "overview" | "sessions" | "benchmarks";

const LOG_FILTERS: { id: LogFilter; label: string }[] = [
  { id: "all", label: "all" },
  { id: "spec_prof", label: "spec_prof" },
  { id: "ttft_prof", label: "ttft_prof" },
  { id: "aviso", label: "aviso" },
  { id: "erro", label: "erro" },
];

const TABS: { id: Tab; label: string }[] = [
  { id: "overview", label: "Overview" },
  { id: "sessions", label: "Sessões" },
  { id: "benchmarks", label: "Benchmarks" },
];

function matchesFilter(line: string, filter: LogFilter): boolean {
  if (filter === "all") return true;
  return line.startsWith(`${filter}:`);
}

function lineClass(line: string): string {
  if (line.startsWith("erro:")) return "erro";
  if (line.startsWith("aviso:")) return "aviso";
  if (line.startsWith("spec_prof:")) return "spec";
  if (line.startsWith("ttft_prof:")) return "ttft";
  return "";
}

export default function App() {
  const [collector] = useState(() => new MetricsCollector());
  const [snap, setSnap] = useState<MetricsSnapshot>(() => collector.snapshot());
  const [logs, setLogs] = useState<string[]>([]);
  const [filter, setFilter] = useState<LogFilter>("all");
  const [online, setOnline] = useState<boolean | null>(null);
  const [busy, setBusy] = useState<ControlAction | null>(null);
  const [controlMsg, setControlMsg] = useState<string | null>(null);
  const [tab, setTab] = useState<Tab>("overview");
  const logViewRef = useRef<HTMLDivElement | null>(null);

  const ingest = useCallback(
    (line: string) => {
      if (!line) return;
      collector.ingest(line);
      setSnap(collector.snapshot());
      setLogs((prev) => {
        const next = [...prev, line];
        return next.length > MAX_LOG_LINES ? next.slice(next.length - MAX_LOG_LINES) : next;
      });
    },
    [collector],
  );

  useEffect(() => {
    let cancelled = false;
    let es: EventSource | null = null;

    (async () => {
      try {
        const res = await fetch("/api/logs/snapshot");
        if (res.ok) {
          const data = (await res.json()) as { lines?: string[] };
          for (const line of data.lines ?? []) {
            if (cancelled) return;
            ingest(line);
          }
        }
      } catch {
        // backend offline — the dashboard stays graceful/empty
      }
      if (cancelled) return;
      es = new EventSource("/api/logs/stream");
      es.onmessage = (ev) => ingest(String(ev.data));
    })();

    const pollHealth = async () => {
      try {
        const res = await fetch("/api/health");
        setOnline(res.ok);
      } catch {
        setOnline(false);
      }
    };
    void pollHealth();
    const hTimer = setInterval(pollHealth, HEALTH_POLL_MS);

    return () => {
      cancelled = true;
      es?.close();
      clearInterval(hTimer);
    };
  }, [ingest]);

  useEffect(() => {
    const el = logViewRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [logs, filter]);

  const runControl = async (action: ControlAction) => {
    if (busy) return;
    let confirm = false;
    if (action === "stop" || action === "restart") {
      const ok = window.confirm(`Stop the inference server? This will ${action} it.`);
      if (!ok) return;
      confirm = true;
    }
    setBusy(action);
    setControlMsg(null);
    try {
      const res = await fetch("/api/control", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ action, confirm }),
      });
      const data = (await res.json()) as {
        ok?: boolean;
        error?: string;
        exitCode?: number;
      };
      setControlMsg(
        data.ok
          ? `${action} ok (exit ${data.exitCode ?? "?"})`
          : `${action} failed — ${data.error ?? `exit ${data.exitCode}`}`,
      );
    } catch {
      setControlMsg(`${action} failed — request error`);
    } finally {
      setBusy(null);
    }
  };

  const latest: SpecProfEntry | undefined = snap.spec[snap.spec.length - 1];
  const spark = snap.spec.map((s) => s.decodeTokS);
  const filteredLogs = logs.filter((l) => matchesFilter(l, filter));
  const cachePct = Math.min(100, snap.cachePct);
  const cacheLevel = cachePct >= 95 ? "critical" : cachePct >= 80 ? "alert" : "";

  return (
    <div className="app">
      <header className="topbar">
        <h1>llm-homelab</h1>
        <span className={`status-pill ${online ? "ok" : "down"}`}>
          {online === null ? "…" : online ? "online" : "offline"}
        </span>
      </header>

      <nav className="tabs">
        {TABS.map((t) => (
          <button
            key={t.id}
            className={`tab ${tab === t.id ? "active" : ""}`}
            onClick={() => setTab(t.id)}
          >
            {t.label}
          </button>
        ))}
      </nav>

      {tab === "overview" && (
        <>
          <section className="grid">
            <div className="panel">
              <h2>Status</h2>
              <div className="status-row">
                <span>Engine</span>
                <span className={online ? "ok" : "down"}>
                  {online === null ? "…" : online ? "healthy" : "unreachable"}
                </span>
              </div>
              <div className="controls">
                {(["start", "stop", "restart"] as ControlAction[]).map((a) => (
                  <button
                    key={a}
                    className="btn"
                    disabled={busy !== null}
                    onClick={() => void runControl(a)}
                  >
                    {busy === a ? "…" : a}
                  </button>
                ))}
              </div>
              {controlMsg && <p className="control-msg dim">{controlMsg}</p>}
            </div>

            <div className="panel kpis">
              <div className="kpi">
                <span className="kpi-label">decode_tok_s</span>
                <span className="kpi-value">{fmt(latest?.decodeTokS)}</span>
                <Sparkline data={spark} />
              </div>
              <div className="kpi">
                <span className="kpi-label">accept_rate</span>
                <span className="kpi-value">
                  {latest ? `${(latest.acceptRate * 100).toFixed(1)}%` : "—"}
                </span>
              </div>
              <div className="kpi">
                <span className="kpi-label">tok_per_step</span>
                <span className="kpi-value">{fmt(latest?.tokPerStep)}</span>
              </div>
            </div>
          </section>

          <section className="grid">
            <div className="panel">
              <h2>Latency breakdown <span className="dim">(last spec_prof)</span></h2>
              <div className="latency">
                {(
                  [
                    ["draft", latest?.draftMs],
                    ["verify", latest?.verifyMs],
                    ["accept_host", latest?.acceptHostMs],
                    ["commit", latest?.commitMs],
                  ] as const
                ).map(([label, val]) => (
                  <div key={label} className="latency-item">
                    <span className="kpi-label">{label}</span>
                    <span className="kpi-value">{fmt(val, 2)} ms</span>
                  </div>
                ))}
              </div>
            </div>

            <div className="panel">
              <h2>Prefix cache</h2>
              <div className={`cache-bar ${cacheLevel}`}>
                <div
                  className="cache-fill"
                  style={{ width: `${cachePct}%` }}
                />
              </div>
              <div className="cache-meta">
                <span>
                  {fmt(snap.latestCacheMb, 1)} / {snap.maxMb} MB ({snap.cachePct.toFixed(0)}%)
                </span>
                {snap.cacheCliff && (
                  <span className="badge warn">≥80% — re-prefill cliff risk</span>
                )}
              </div>
              {snap.latestPrefillMs !== null && (
                <div className="cache-meta dim">
                  last prefill: {fmt(snap.latestPrefillMs, 1)} ms
                </div>
              )}
            </div>
          </section>

          <SystemHealth />

          <section className="panel logs">
            <div className="logs-head">
              <h2>Logs</h2>
              <div className="filters">
                {LOG_FILTERS.map((f) => (
                  <button
                    key={f.id}
                    className={`chip ${filter === f.id ? "active" : ""}`}
                    onClick={() => setFilter(f.id)}
                  >
                    {f.label}
                  </button>
                ))}
              </div>
            </div>
            <div className="log-view" ref={logViewRef}>
              {filteredLogs.length === 0 ? (
                <div className="dim">no lines yet — start the engine or wait for output</div>
              ) : (
                filteredLogs.map((l, i) => (
                  <div key={i} className={`log-line ${lineClass(l)}`}>
                    {l}
                  </div>
                ))
              )}
            </div>
          </section>
        </>
      )}

      {tab === "sessions" && <SessionsTab />}
      {tab === "benchmarks" && <BenchmarksTab />}
    </div>
  );
}
