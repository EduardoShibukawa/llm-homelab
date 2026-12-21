import { useEffect, useState } from "react";

interface ArtifactList {
  ok?: boolean;
  reference: string[];
  candidates: string[];
}

/** Safe artifact URL: `encodeURIComponent` maps `suite/screenshot.png` to a
 *  single URL segment that the allowlist resolves without path traversal. */
function artUrl(name: string): string {
  return `/api/artifact/${encodeURIComponent(name)}`;
}

/** Side-by-side reference vs greenfield-candidate screenshot comparator. */
export function VisualTab() {
  const [reference, setReference] = useState<string[]>([]);
  const [candidates, setCandidates] = useState<string[]>([]);
  const [ref, setRef] = useState<string>("");
  const [cand, setCand] = useState<string>("");
  const [online, setOnline] = useState<boolean | null>(null);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const res = await fetch("/api/artifacts");
        const data = (await res.json()) as ArtifactList;
        if (cancelled) return;
        setOnline(data.ok === true);
        const refs = data.reference ?? [];
        const cands = data.candidates ?? [];
        setReference(refs);
        setCandidates(cands);
        setRef((prev) => prev || refs.find((r) => r.includes("pomodoro")) || refs[0] || "");
        setCand((prev) => prev || cands[0] || "");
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
          Visual comparator{" "}
          <span className="dim">(ref vs greenfield candidate)</span>
        </h2>
        {online === false && <span className="dim">artifact scan failed</span>}
      </div>

      {reference.length === 0 && candidates.length === 0 ? (
        <p className="dim">
          no reference images or candidate screenshots found — run a greenfield
          suite first
        </p>
      ) : (
        <>
          <div className="visual-controls">
            <label className="pg-field">
              <span className="kpi-label">reference</span>
              <select
                className="pg-input"
                value={ref}
                onChange={(e) => setRef(e.target.value)}
              >
                {reference.map((r) => (
                  <option key={r} value={r}>
                    {r}
                  </option>
                ))}
              </select>
            </label>
            <label className="pg-field">
              <span className="kpi-label">candidate</span>
              <select
                className="pg-input"
                value={cand}
                onChange={(e) => setCand(e.target.value)}
              >
                {candidates.map((c) => (
                  <option key={c} value={c}>
                    {c.replace("/screenshot.png", "")}
                  </option>
                ))}
              </select>
            </label>
          </div>

          <div className="visual-compare">
            <figure className="visual-fig">
              <img src={ref ? artUrl(ref) : undefined} alt={ref || "reference"} />
              <figcaption className="dim">reference · {ref || "—"}</figcaption>
            </figure>
            <figure className="visual-fig">
              <img src={cand ? artUrl(cand) : undefined} alt={cand || "candidate"} />
              <figcaption className="dim">
                candidate · {cand ? cand.replace("/screenshot.png", "") : "—"}
              </figcaption>
            </figure>
          </div>
        </>
      )}
    </div>
  );
}
