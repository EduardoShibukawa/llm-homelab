import { useEffect, useState } from "react";
import type { BenchRow } from "./benchmarks";
import { fmtMs } from "./format";

/** Benchmark summary table read from /tmp (GET /api/benchmarks). */
export function BenchmarksTab() {
  const [rows, setRows] = useState<BenchRow[]>([]);
  const [online, setOnline] = useState<boolean | null>(null);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const res = await fetch("/api/benchmarks");
        const data = (await res.json()) as { ok?: boolean; rows?: BenchRow[] };
        if (cancelled) return;
        setOnline(data.ok === true);
        setRows(data.rows ?? []);
      } catch {
        if (!cancelled) setOnline(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  const resultClass = (pass: boolean | null): string =>
    pass === true ? "ok" : pass === false ? "down" : "";

  return (
    <div className="panel">
      <h2>
        Benchmarks <span className="dim">(/tmp)</span>
      </h2>
      {online === false && <p className="dim">benchmark scan failed</p>}
      {rows.length === 0 ? (
        <p className="dim">no benchmark runs found in /tmp</p>
      ) : (
        <table className="table">
          <thead>
            <tr>
              <th>run</th>
              <th>kind</th>
              <th>TTFT</th>
              <th className="num">decode tok/s</th>
              <th className="num">cache hit</th>
              <th>score / pass</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.file}>
                <td className="table-title" title={r.file}>
                  {r.label}
                </td>
                <td>
                  {r.kind}
                  {r.mode ? ` · ${r.mode}` : ""}
                </td>
                <td>{fmtMs(r.ttftMs)}</td>
                <td className="num">
                  {r.decodeTokS !== null ? r.decodeTokS.toFixed(1) : "—"}
                </td>
                <td className="num">
                  {r.cacheHit !== null ? `${(r.cacheHit * 100).toFixed(1)}%` : "—"}
                </td>
                <td className={resultClass(r.pass)}>
                  {r.score ??
                    (r.pass === true ? "pass" : r.pass === false ? "fail" : "—")}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
}
