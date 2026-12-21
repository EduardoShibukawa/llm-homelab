import { useEffect, useState } from "react";
import { formatUptime, swapRatio, type EngineMetrics } from "./engine";
import { fmtMb } from "./format";

const POLL_MS = 3000;

/** Compact System Health & Counters card fed by GET /api/engine-metrics. */
export function SystemHealth() {
  const [metrics, setMetrics] = useState<EngineMetrics | null>(null);
  const [online, setOnline] = useState<boolean | null>(null);

  useEffect(() => {
    let cancelled = false;
    const load = async () => {
      try {
        const res = await fetch("/api/engine-metrics");
        if (!res.ok) {
          if (!cancelled) {
            setOnline(false);
            setMetrics(null);
          }
          return;
        }
        const data = (await res.json()) as {
          ok?: boolean;
          metrics?: EngineMetrics | null;
        };
        if (cancelled) return;
        setOnline(data.ok === true && data.metrics != null);
        setMetrics(data.metrics ?? null);
      } catch {
        if (!cancelled) {
          setOnline(false);
          setMetrics(null);
        }
      }
    };
    void load();
    const timer = setInterval(load, POLL_MS);
    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, []);

  const ratio = metrics ? swapRatio(metrics) : null;
  const warnProcesses = (metrics?.serve_process_count ?? 0) > 1;
  const warnOom = (metrics?.gpu_oom_errors ?? 0) > 0;
  const warnSwap = ratio !== null && ratio > 0.8;

  return (
    <div className="panel">
      <h2>System health &amp; counters</h2>
      {online === false && <p className="dim">engine metrics offline</p>}
      {metrics && (
        <>
          <div className="health-grid">
            <div className="health-item">
              <span className="kpi-label">uptime</span>
              <span className="health-value">{formatUptime(metrics.uptime_s)}</span>
            </div>
            <div className="health-item">
              <span className="kpi-label">serve processes</span>
              <span className={`health-value ${warnProcesses ? "warn" : ""}`}>
                {metrics.serve_process_count ?? "—"}
              </span>
            </div>
            <div className="health-item">
              <span className="kpi-label">swap</span>
              <span className={`health-value ${warnSwap ? "warn" : ""}`}>
                {fmtMb(metrics.swap_used_mb)} / {fmtMb(metrics.swap_total_mb)}
              </span>
            </div>
            <div className="health-item">
              <span className="kpi-label">requests</span>
              <span className="health-value">{metrics.requests_total ?? "—"}</span>
            </div>
            <div className="health-item">
              <span className="kpi-label">ok / err</span>
              <span className="health-value">
                {metrics.requests_ok ?? "—"} / {metrics.requests_err ?? "—"}
              </span>
            </div>
            <div className="health-item">
              <span className="kpi-label">gpu oom</span>
              <span className={`health-value ${warnOom ? "bad" : ""}`}>
                {metrics.gpu_oom_errors ?? "—"}
              </span>
            </div>
          </div>
          {(warnProcesses || warnOom || warnSwap) && (
            <div className="health-warnings">
              {warnProcesses && <span className="badge warn">serve_process_count &gt; 1</span>}
              {warnOom && <span className="badge bad">gpu_oom_errors &gt; 0</span>}
              {warnSwap && <span className="badge warn">swap &gt; 80%</span>}
            </div>
          )}
        </>
      )}
    </div>
  );
}
