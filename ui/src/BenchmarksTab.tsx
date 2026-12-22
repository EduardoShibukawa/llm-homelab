import { useCallback, useEffect, useState } from "react";
import type { BenchRow } from "./benchmarks";
import { fmtMs } from "./format";
import { VisualTab } from "./VisualTab";

type Preset = "coding-session" | "coding-quality" | "greenfield-smoke";
const PRESETS: { id: Preset; label: string; desc: string }[] = [
  { id: "coding-session", label: "Coding session", desc: "Sessão real (bench_coding_agent.py --mode session). Mede TTFT/decode/cache." },
  { id: "coding-quality", label: "Coding quality", desc: "Qualidade JSON/tool-call (bench_coding_agent.py --mode quality)." },
  { id: "greenfield-smoke", label: "Greenfield smoke", desc: "Greenfield visual 1 round (smoke). Gera artefatos para comparar." },
];

type RunState = { id?: string; preset?: string; status?: string; startedAt?: number; endedAt?: number; exitCode?: number; logPath?: string; error?: string } | null;

export function BenchmarksTab() {
  const [rows, setRows] = useState<BenchRow[]>([]);
  const [online, setOnline] = useState<boolean | null>(null);
  const [preset, setPreset] = useState<Preset>("coding-quality");
  const [preflight, setPreflight] = useState<any>(null);
  const [preflightBusy, setPreflightBusy] = useState(false);
  const [run, setRun] = useState<RunState>(null);
  const [runBusy, setRunBusy] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);
  const [selected, setSelected] = useState<BenchRow | null>(null);

  const loadRows = useCallback(async () => {
    try {
      const res = await fetch("/api/benchmarks");
      const data = (await res.json()) as { ok?: boolean; rows?: BenchRow[] };
      setOnline(data.ok === true);
      setRows(data.rows ?? []);
    } catch {
      setOnline(false);
    }
  }, []);

  const loadStatus = useCallback(async () => {
    try {
      const res = await fetch("/api/bench/status");
      const data = (await res.json()) as { run?: RunState };
      if (data.run) setRun(data.run);
    } catch { /* ignore */ }
  }, []);

  useEffect(() => { void loadRows(); void loadStatus(); }, [loadRows, loadStatus]);

  // Poll status while running
  useEffect(() => {
    if (run?.status !== "running") return;
    const t = setInterval(() => { void loadStatus(); void loadRows(); }, 3000);
    return () => clearInterval(t);
  }, [run?.status, loadStatus, loadRows]);

  const doPreflight = async () => {
    setPreflightBusy(true); setMsg(null);
    try {
      const res = await fetch("/api/bench/preflight");
      setPreflight(await res.json());
    } catch { setPreflight({ ok: false, reasons: ["falha ao consultar preflight"] }); }
    finally { setPreflightBusy(false); }
  };

  const doRun = async () => {
    if (runBusy) return;
    const p = PRESETS.find((x) => x.id === preset);
    const ok = window.confirm(`Rodar benchmark "${p?.label ?? preset}"?\n\nIsso usa a GPU. O preflight deve estar OK (lockf livre, 1 serve, sem OOM, fila drenada).`);
    if (!ok) return;
    setRunBusy(true); setMsg(null);
    try {
      const res = await fetch("/api/bench/run", {
        method: "POST", headers: { "content-type": "application/json" },
        body: JSON.stringify({ preset, confirm: true }),
      });
      const data = await res.json() as any;
      if (data.ok) { setRun(data.run); setMsg(`Benchmark iniciado (${preset}).`); }
      else { setMsg(`Bloqueado: ${data.error ?? "erro"}`); if (data.preflight) setPreflight(data.preflight); }
    } catch { setMsg("Falha ao iniciar benchmark."); }
    finally { setRunBusy(false); }
  };

  const doCancel = async () => {
    const ok = window.confirm("Cancelar o benchmark em execução?");
    if (!ok) return;
    try {
      const res = await fetch("/api/bench/cancel", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ confirm: true }) });
      const data = await res.json() as any;
      if (data.ok) { setRun(data.run); setMsg("Cancelado."); }
      else setMsg(`Não foi possível cancelar: ${data.error ?? "erro"}`);
    } catch { setMsg("Falha ao cancelar."); }
  };

  const resultClass = (pass: boolean | null): string => pass === true ? "ok" : pass === false ? "down" : "";
  const canRun = preflight?.ok === true && run?.status !== "running" && !runBusy;
  const running = run?.status === "running";

  return (
    <div className="bench-tab">
      <div className="panel">
        <div className="logs-head">
          <h2>Runner de benchmark <span className="dim">(fail-closed)</span></h2>
          {running && <span className="badge warn">rodando</span>}
        </div>
        <p className="panel-hint dim">
          Só roda com preflight OK: engine saudável, <code>serve_process_count==1</code>, <code>gpu_oom_errors==0</code>, swap não crítico, lockf livre, 1 run por vez. Confirmação obrigatória.
        </p>

        <div className="bench-runner">
          <label className="pg-field">
            <span className="kpi-label">preset</span>
            <select className="pg-input" value={preset} onChange={(e) => setPreset(e.target.value as Preset)} disabled={running}>
              {PRESETS.map((p) => <option key={p.id} value={p.id}>{p.label}</option>)}
            </select>
            <span className="dim" style={{ fontSize: 12 }}>{PRESETS.find((p) => p.id === preset)?.desc}</span>
          </label>

          <div className="controls" style={{ marginTop: 8 }}>
            <button className="btn" onClick={() => void doPreflight()} disabled={preflightBusy}>{preflightBusy ? "checando…" : "pré-checar"}</button>
            <button className="btn" onClick={() => void doRun()} disabled={!canRun} title={!preflight ? "Rode o pré-cheque primeiro" : !preflight?.ok ? "Pré-cheque falhou" : running ? "Já existe run em andamento" : "Rodar benchmark (com confirmação)"}>
              {runBusy ? "iniciando…" : "rodar benchmark"}
            </button>
            <button className="btn" onClick={() => void doCancel()} disabled={!running}>cancelar</button>
            <button className="chip" onClick={() => { void loadStatus(); void loadRows(); }}>atualizar status</button>
          </div>
        </div>

        {preflight && (
          <div className={`preflight ${preflight.ok ? "ok" : "bad"}`}>
            <div className="preflight-head">
              <strong>{preflight.ok ? "Pré-cheque OK" : "Pré-cheque bloqueado"}</strong>
              <span className="dim" style={{ fontSize: 12 }}>fail-closed</span>
            </div>
            {!preflight.ok && Array.isArray(preflight.reasons) && (
              <ul className="preflight-reasons">
                {preflight.reasons.map((r: string, i: number) => <li key={i}>{r}</li>)}
              </ul>
            )}
            <div className="preflight-checks dim">
              {Object.entries(preflight.checks ?? {}).map(([k, v]) => <span key={k} className="preflight-check">{k}: {String(v)}</span>)}
            </div>
          </div>
        )}

        {msg && <p className="control-msg dim">{msg}</p>}

        {run && (
          <div className="run-status">
            <span className="kpi-label">último run</span>
            <div className="run-status-row">
              <span className={`badge ${run.status === "ok" ? "info" : run.status === "running" ? "warn" : run.status === "error" ? "warn" : "dim-badge"}`}>{run.status ?? "—"}</span>
              <span className="dim">{run.preset ?? ""}</span>
              {run.exitCode !== undefined && <span className="dim">exit {run.exitCode}</span>}
              {run.logPath && <span className="dim">log: {run.logPath}</span>}
            </div>
          </div>
        )}
      </div>

      <div className="panel">
        <div className="logs-head">
          <h2>Resultados / replay <span className="dim">(/tmp)</span></h2>
          <button className="chip" onClick={() => void loadRows()}>recarregar</button>
        </div>
        {online === false && <p className="dim">scan de benchmarks falhou</p>}
        {rows.length === 0 ? (
          <p className="dim">nenhum benchmark em /tmp ainda. Rode um preset (com preflight OK) ou aguarde runs externos.</p>
        ) : (
          <table className="table">
            <thead>
              <tr>
                <th>run</th><th>kind</th><th>TTFT</th><th className="num">decode tok/s</th><th className="num">cache hit</th><th>score / pass</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.file} className={`clickable-row ${selected?.file === r.file ? "selected-row" : ""}`} onClick={() => setSelected(r)} title="clique para replay/detalhe">
                  <td className="table-title" title={r.file}>{r.label}</td>
                  <td>{r.kind}{r.mode ? ` · ${r.mode}` : ""}</td>
                  <td>{fmtMs(r.ttftMs)}</td>
                  <td className="num">{r.decodeTokS !== null ? r.decodeTokS.toFixed(1) : "—"}</td>
                  <td className="num">{r.cacheHit !== null ? `${(r.cacheHit * 100).toFixed(1)}%` : "—"}</td>
                  <td className={resultClass(r.pass)}>{r.score ?? (r.pass === true ? "pass" : r.pass === false ? "fail" : "—")}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}

        {selected && (
          <div className="replay-panel">
            <div className="logs-head">
              <h3>Replay: {selected.label}</h3>
              <button className="chip" onClick={() => setSelected(null)}>fechar</button>
            </div>
            <div className="session-metrics">
              <div className="session-metric"><span className="kpi-label">kind</span><span className="health-value">{selected.kind}</span></div>
              <div className="session-metric"><span className="kpi-label">mode</span><span className="health-value">{selected.mode || "—"}</span></div>
              <div className="session-metric"><span className="kpi-label">TTFT</span><span className="health-value">{fmtMs(selected.ttftMs)}</span></div>
              <div className="session-metric"><span className="kpi-label">decode tok/s</span><span className="health-value">{selected.decodeTokS?.toFixed(1) ?? "—"}</span></div>
              <div className="session-metric"><span className="kpi-label">cache hit</span><span className="health-value">{selected.cacheHit !== null ? `${(selected.cacheHit * 100).toFixed(1)}%` : "—"}</span></div>
              <div className="session-metric"><span className="kpi-label">resultado</span><span className="health-value">{selected.score ?? (selected.pass === true ? "pass" : selected.pass === false ? "fail" : "—")}</span></div>
            </div>
            <p className="panel-hint dim">Arquivo: <code>{selected.file}</code>. Replay detalhado (iteração a iteração) pode ser expandido quando os runs salvarem transcript estruturado.</p>
          </div>
        )}
      </div>

      <VisualTab />
    </div>
  );
}
