import { useState } from "react";
import { BenchmarksTab } from "./BenchmarksTab";
import { fmt, fmtMb } from "./format";
import { LogTail } from "./LogTail";
import { MetricsTab } from "./MetricsTab";
import { PlaygroundTab } from "./PlaygroundTab";
import { SessionsTab } from "./SessionsTab";
import { Sparkline } from "./Sparkline";
import { SystemHealth } from "./SystemHealth";
import { VisualTab } from "./VisualTab";
import {
  engineStateLabel,
  resolveEngineState,
  useDashboard,
} from "./useDashboard";

type ControlAction = "start" | "stop" | "restart";
type Tab = "overview" | "metricas" | "sessions" | "benchmarks" | "insights";

const TABS: { id: Tab; label: string; hint: string }[] = [
  { id: "overview", label: "Overview", hint: "estado, controles e resumo" },
  { id: "metricas", label: "Métricas", hint: "debug profundo" },
  { id: "sessions", label: "Sessões", hint: "histórico e drill-down" },
  { id: "benchmarks", label: "Benchmarks", hint: "rodar e comparar" },
  { id: "insights", label: "Insights", hint: "análise e sugestões (V3.4)" },
];

function statePillClass(state: ReturnType<typeof resolveEngineState>): string {
  if (state === "online") return "ok";
  if (state === "starting" || state === "stopping") return "warn";
  if (state === "offline") return "down";
  return "";
}

function cacheHint(pct: number, diskActive: boolean): string {
  if (pct >= 95) return "crítico: perto do limite — alto risco de re-prefill (cliff).";
  if (pct >= 80) return "atenção: acima de 80% — pode forçar re-prefill.";
  if (diskActive) return "saudável: cache com spill em SSD ativo.";
  return "saudável: prefix cache reaproveita o prompt entre chamadas.";
}

function nextAction(args: {
  state: ReturnType<typeof resolveEngineState>;
  hasSpec: boolean;
  cachePct: number;
  swapRatio: number | null;
  oom: number | null;
}): { title: string; body: string; tone: "ok" | "warn" | "bad" | "" } {
  const { state, hasSpec, cachePct, swapRatio: sr, oom } = args;
  if (state === "starting" || state === "stopping") return { title: "Aguardando engine", body: "A ação de controle está em andamento. Aguarde o /health confirmar o novo estado.", tone: "warn" };
  if (state === "offline" || state === "unknown") return { title: "Suba o engine", body: "O servidor local (:8011) está offline. Clique em Start para iniciar. Depois envie um prompt ou abra Sessões/Benchmarks.", tone: "warn" };
  if (oom !== null && oom > 0) return { title: "Investigue OOM", body: "Há erros de OOM na GPU. Pare carga extra, confira logs e mantenha 1 processo serve antes de rodar benchmark.", tone: "bad" };
  if (sr !== null && sr > 0.9) return { title: "Reduza pressão de memória", body: "Swap alto. Evite concorrência, drene a fila e só reinicie o serve se necessário.", tone: "bad" };
  if (cachePct >= 90) return { title: "Cache perto do cliff", body: "O prefix cache está quase cheio. Evite novas sessões grandes e espere drenar antes de medir TTFT.", tone: "warn" };
  if (!hasSpec) return { title: "Gere uma carga leve", body: "Engine rodando, mas sem decode recente. Envie um prompt no Playground ou rode um benchmark para ver tok/s e TTFT.", tone: "" };
  return { title: "Tudo saudável", body: "Métricas estáveis. Use Métricas para debug, Sessões para histórico ou Benchmarks para comparar rodadas.", tone: "ok" };
}

function pressureLabel(swapUsed: number | null, swapTotal: number | null, oom: number | null): { text: string; tone: string } {
  if (oom !== null && oom > 0) return { text: "OOM detectado", tone: "bad" };
  if (swapTotal && swapUsed !== null && swapTotal > 0) {
    const ratio = swapUsed / swapTotal;
    if (ratio > 0.9) return { text: "pressão alta (swap)", tone: "bad" };
    if (ratio > 0.8) return { text: "pressão moderada", tone: "warn" };
  }
  return { text: "estável", tone: "ok" };
}

function initialTab(): Tab {
  if (typeof window === "undefined") return "overview";
  const p = new URLSearchParams(window.location.search).get("tab");
  return TABS.some((t) => t.id === p) ? (p as Tab) : "overview";
}

function ageLabel(ts: number | null): string {
  if (!ts) return "sem dados ainda";
  const s = Math.max(0, Math.floor((Date.now() - ts) / 1000));
  if (s < 5) return "agora";
  if (s < 60) return `há ${s}s`;
  const m = Math.floor(s / 60);
  return `há ${m}m`;
}

export default function App() {
  const { online, snap, engineMetrics, engineMetricsOk, lastUpdate } = useDashboard();
  const [busy, setBusy] = useState<ControlAction | null>(null);
  const [controlMsg, setControlMsg] = useState<string | null>(null);
  const [tab, setTab] = useState<Tab>(initialTab);

  const engineState = resolveEngineState(online, busy);
  const isRunning = online === true;
  const isTransitioning = busy !== null;

  const runControl = async (action: ControlAction) => {
    if (busy) return;
    // Guardas de estado (além do disabled visual).
    if (action === "start" && isRunning) return;
    if ((action === "stop" || action === "restart") && !isRunning && online !== null) return;
    let confirm = false;
    if (action === "stop" || action === "restart") {
      const ok = window.confirm(
        `Confirmar ${action}? Isso vai ${action === "stop" ? "parar" : "reiniciar"} o servidor de inferência.`,
      );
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
          : `${action} falhou — ${data.error ?? `exit ${data.exitCode}`}`,
      );
    } catch {
      setControlMsg(`${action} falhou — erro de requisição`);
    } finally {
      setBusy(null);
    }
  };

  const latest = snap.spec[snap.spec.length - 1];
  const spark = snap.spec.map((s) => s.decodeTokS);
  const hasSpec = snap.spec.length > 0;
  const cachePct = Math.min(100, snap.cachePct);
  const cacheLevel = cachePct >= 95 ? "critical" : cachePct >= 80 ? "alert" : "";
  const pressure = pressureLabel(
    engineMetrics?.swap_used_mb ?? null,
    engineMetrics?.swap_total_mb ?? null,
    engineMetrics?.gpu_oom_errors ?? null,
  );
  const swapRatio = (engineMetrics?.swap_total_mb && engineMetrics.swap_total_mb > 0 && engineMetrics.swap_used_mb != null)
    ? engineMetrics.swap_used_mb / engineMetrics.swap_total_mb : null;
  const guidance = nextAction({ state: engineState, hasSpec, cachePct, swapRatio, oom: engineMetrics?.gpu_oom_errors ?? null });

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <h1>llm-homelab</h1>
          <span className="dim brand-sub">palco · dashboard local</span>
        </div>
        <div className="topbar-right">
          <span className="dim data-age" title={lastUpdate ? new Date(lastUpdate).toLocaleString() : "sem atualização"}>
            dados: {ageLabel(lastUpdate)}
          </span>
          <span className={`status-pill ${statePillClass(engineState)}`} title="Estado real via /api/health + ação em voo">
            {engineStateLabel(engineState)}
          </span>
        </div>
      </header>

      <nav className="tabs" aria-label="Navegação principal">
        {TABS.map((t) => (
          <button
            key={t.id}
            className={`tab ${tab === t.id ? "active" : ""}`}
            onClick={() => setTab(t.id)}
            title={t.hint}
          >
            {t.label}
          </button>
        ))}
      </nav>

      {tab === "overview" && (
        <>
          <div className={`panel guidance guidance-${guidance.tone || 'neutral'}`}>
            <div className="guidance-head">
              <span className="kpi-label">O que fazer agora</span>
              <span className={`badge ${guidance.tone === 'bad' ? 'warn' : guidance.tone === 'warn' ? 'warn' : guidance.tone === 'ok' ? 'info' : 'dim-badge'}`}>{engineStateLabel(engineState)}</span>
            </div>
            <div className="guidance-title">{guidance.title}</div>
            <p className="guidance-body dim">{guidance.body}</p>
          </div>

          <section className="grid">
            <div className="panel">
              <h2>Controle do engine</h2>
              <p className="panel-hint dim">
                Estado confirmado por <code>/health</code>. Start fica desabilitado enquanto estiver rodando.
              </p>
              <div className="status-row">
                <span>Estado</span>
                <span className={statePillClass(engineState)}>
                  {engineStateLabel(engineState)}
                </span>
              </div>
              <div className="controls">
                <button className="btn" disabled={isTransitioning || isRunning} title={isRunning ? "Engine já está rodando" : "Iniciar o engine"} onClick={() => void runControl("start")}>
                  {busy === "start" ? "iniciando…" : "start"}
                </button>
                <button className="btn" disabled={isTransitioning || !isRunning} title={!isRunning ? "Engine não está rodando" : "Parar o engine (pede confirmação)"} onClick={() => void runControl("stop")}>
                  {busy === "stop" ? "parando…" : "stop"}
                </button>
                <button className="btn" disabled={isTransitioning || !isRunning} title={!isRunning ? "Engine não está rodando" : "Reiniciar o engine (pede confirmação)"} onClick={() => void runControl("restart")}>
                  {busy === "restart" ? "reiniciando…" : "restart"}
                </button>
              </div>
              {controlMsg && <p className="control-msg dim">{controlMsg}</p>}
            </div>

            <div className="panel kpis kpis-4">
              <div className="kpi">
                <span className="kpi-label">decode tok/s</span>
                <span className="kpi-value">{hasSpec ? fmt(latest?.decodeTokS) : "—"}</span>
                <Sparkline data={spark} />
                <span className="kpi-hint dim">Velocidade de geração (maior = melhor).</span>
                <span className="kpi-action">O que fazer: se cair, verifique GPU/pressão e se há outro processo no serve.</span>
              </div>
              <div className="kpi">
                <span className="kpi-label">TTFT / prefill</span>
                <span className="kpi-value">{snap.latestPrefillMs !== null ? `${fmt(snap.latestPrefillMs, 0)} ms` : "—"}</span>
                <span className="kpi-sub dim">fila: {snap.latestQueueWaitMs !== null ? `${fmt(snap.latestQueueWaitMs, 0)} ms` : "—"}</span>
                <span className="kpi-hint dim">Tempo até o 1º token. Alto = prompt grande, KV frio ou fila.</span>
                <span className="kpi-action">O que fazer: reduza contexto, aqueça cache ou drene a fila antes de medir.</span>
              </div>
              <div className="kpi">
                <span className="kpi-label">cache KV</span>
                <span className="kpi-value">{snap.latestCacheMb !== null ? `${cachePct.toFixed(0)}%` : "—"}</span>
                <span className="kpi-sub dim">{fmt(snap.latestCacheMb, 0)} / {snap.maxMb} MB · disco {snap.diskHits} hit / {snap.diskSpills} spill</span>
                <span className="kpi-hint dim">{cacheHint(cachePct, snap.diskActive)}</span>
                <span className="kpi-action">O que fazer: se ≥80%, espere drenar/limpar prefixo; evite novas sessões grandes.</span>
              </div>
              <div className="kpi">
                <span className="kpi-label">memória / pressão</span>
                <span className={`kpi-value ${pressure.tone === "bad" ? "bad" : pressure.tone === "warn" ? "warn" : ""}`}>{pressure.text}</span>
                <span className="kpi-sub dim">swap {fmtMb(engineMetrics?.swap_used_mb ?? null)} / {fmtMb(engineMetrics?.swap_total_mb ?? null)}{" · "}OOM {engineMetrics?.gpu_oom_errors ?? "—"}</span>
                <span className="kpi-hint dim">Swap alto ou OOM degrada o serve. OOM deve ficar em 0.</span>
                <span className="kpi-action">O que fazer: se pressão subir, pare carga extra e reinicie o serve só se necessário.</span>
              </div>
            </div>
          </section>
          {!hasSpec && (
            <div className="panel empty-state dim">
              Sem <code>spec_prof</code> ainda — KPIs de decode aparecem quando o engine terminar um passo.
              Isso é normal se não há geração em andamento.
            </div>
          )}

          <LogTail />

          <SystemHealth metrics={engineMetrics} online={engineMetricsOk} />

          <details className="panel">
            <summary className="details-summary">Playground (manual) — enviar prompt direto ao engine</summary>
            <p className="panel-hint dim" style={{ marginTop: 8 }}>
              Área de teste manual. Mantida aqui por enquanto (decisão de fundir/manter vem depois).
            </p>
            <PlaygroundTab />
          </details>
        </>
      )}

      {tab === "metricas" && (
        <MetricsTab snap={snap} engineMetrics={engineMetrics} engineMetricsOk={engineMetricsOk} />
      )}

      {tab === "sessions" && <SessionsTab />}

      {tab === "benchmarks" && (
        <>
          <BenchmarksTab />
          <VisualTab />
        </>
      )}

      {tab === "insights" && (
        <div className="panel">
          <h2>Insights</h2>
          <p className="dim">
            Em construção (V3.4): análise determinística + explicação pelo modelo local (<code>:8011</code>), com prompt bounded,
            fila drenada, rótulo “sugestão (pode errar)”, nunca auto-aplicar.
          </p>
        </div>
      )}
    </div>
  );
}
