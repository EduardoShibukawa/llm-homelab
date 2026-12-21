import { useState } from "react";
import { EFFORTS, type Effort, type PlaygroundResult } from "./playground";

type View = "parsed" | "raw";

function num(v: number | null): string {
  return v === null ? "—" : v.toLocaleString();
}

/** Quick chat/prompt tester that proxies POST /api/playground to the engine. */
export function PlaygroundTab() {
  const [prompt, setPrompt] = useState("");
  const [system, setSystem] = useState("");
  const [effort, setEffort] = useState<Effort>("high");
  const [temperature, setTemperature] = useState("0.7");
  const [maxTokens, setMaxTokens] = useState("512");
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<PlaygroundResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [view, setView] = useState<View>("parsed");

  const send = async () => {
    if (!prompt.trim() || busy) return;
    setBusy(true);
    setError(null);
    setResult(null);
    try {
      const res = await fetch("/api/playground", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          prompt,
          system,
          effort,
          temperature: Number(temperature),
          max_tokens: Number(maxTokens),
        }),
      });
      const data = (await res.json()) as PlaygroundResult;
      if (res.ok) {
        setResult(data);
        setView("parsed");
      } else {
        setError(data.error ?? `request failed (${res.status})`);
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="panel playground">
      <h2>
        Playground <span className="dim">(proxies /v1/chat/completions)</span>
      </h2>

      <div className="pg-form">
        <label className="pg-field">
          <span className="kpi-label">system (optional)</span>
          <input
            className="pg-input"
            value={system}
            onChange={(e) => setSystem(e.target.value)}
            placeholder="system prompt…"
          />
        </label>
        <label className="pg-field">
          <span className="kpi-label">prompt</span>
          <textarea
            className="pg-textarea"
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            placeholder="what do you want to ask the engine?"
            rows={4}
          />
        </label>
        <div className="pg-row">
          <label className="pg-field">
            <span className="kpi-label">effort</span>
            <select
              className="pg-input"
              value={effort}
              onChange={(e) => setEffort(e.target.value as Effort)}
            >
              {EFFORTS.map((e) => (
                <option key={e} value={e}>
                  {e}
                </option>
              ))}
            </select>
          </label>
          <label className="pg-field">
            <span className="kpi-label">temperature</span>
            <input
              className="pg-input"
              type="number"
              min={0}
              max={2}
              step={0.1}
              value={temperature}
              onChange={(e) => setTemperature(e.target.value)}
            />
          </label>
          <label className="pg-field">
            <span className="kpi-label">max_tokens</span>
            <input
              className="pg-input"
              type="number"
              min={1}
              max={8192}
              step={1}
              value={maxTokens}
              onChange={(e) => setMaxTokens(e.target.value)}
            />
          </label>
        </div>
        <button className="btn pg-send" onClick={() => void send()} disabled={busy || !prompt.trim()}>
          {busy ? "generating…" : "Send"}
        </button>
      </div>

      {busy && (
        <p className="dim">generating — a cold prefill can take minutes on this engine…</p>
      )}
      {error && <p className="pg-error">{error}</p>}

      {result && (
        <div className="pg-result">
          <div className="pg-metrics">
            <div className="kpi">
              <span className="kpi-label">reasoning_tokens</span>
              <span className="kpi-value">{num(result.reasoningTokens)}</span>
            </div>
            <div className="kpi">
              <span className="kpi-label">content_tokens</span>
              <span className="kpi-value">{num(result.contentTokens)}</span>
            </div>
            <div className="kpi">
              <span className="kpi-label">tok/s</span>
              <span className="kpi-value">
                {result.tokPerSec === null ? "—" : result.tokPerSec.toFixed(1)}
              </span>
            </div>
            <div className="kpi">
              <span className="kpi-label">wall_s</span>
              <span className="kpi-value">{result.wallS.toFixed(1)}</span>
            </div>
            <div className="kpi">
              <span className="kpi-label">cached</span>
              <span className="kpi-value">{num(result.cachedTokens)}</span>
            </div>
          </div>

          <div className="pg-view-tabs">
            <button
              className={`chip ${view === "parsed" ? "active" : ""}`}
              onClick={() => setView("parsed")}
            >
              parsed
            </button>
            <button
              className={`chip ${view === "raw" ? "active" : ""}`}
              onClick={() => setView("raw")}
            >
              raw
            </button>
          </div>

          {view === "parsed" ? (
            <div className="pg-body">
              {result.reasoningContent && (
                <details className="pg-reasoning">
                  <summary className="dim">reasoning (hidden by default)</summary>
                  <pre className="pg-pre">{result.reasoningContent}</pre>
                </details>
              )}
              <pre className="pg-pre">{result.content ?? "(no content)"}</pre>
            </div>
          ) : (
            <pre className="pg-pre pg-raw">
              {JSON.stringify(result.raw, null, 2)}
            </pre>
          )}
        </div>
      )}
    </div>
  );
}
