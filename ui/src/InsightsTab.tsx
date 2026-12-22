import { useMemo, useState } from "react";
import { formatUptime, swapRatio, type EngineMetrics } from "./engine";
import { fmt, fmtMb } from "./format";
import type { MetricsSnapshot } from "./metrics";

interface Props {
  snap: MetricsSnapshot;
  engineMetrics: EngineMetrics | null;
  online: boolean | null;
}

type Insight = { id: string; tone: "ok" | "warn" | "bad"; title: string; why: string; action: string; evidence: string };

function buildInsights(snap: MetricsSnapshot, m: EngineMetrics | null, online: boolean | null): Insight[] {
  const out: Insight[] = [];
  const latest = snap.spec[snap.spec.length - 1];
  const cachePct = Math.min(100, snap.cachePct);
  const sr = m ? swapRatio(m) : null;

  if (online === false) {
    out.push({ id: "offline", tone: "warn", title: "Engine offline", why: "O /health não respondeu.", action: "Inicie o engine no Overview e aguarde ficar 'rodando'.", evidence: "health=offline" });
  } else if (online === true) {
    out.push({ id: "online", tone: "ok", title: "Engine respondendo", why: "O /health está OK.", action: "Se precisar medir, garanta fila drenada e 1 processo serve.", evidence: "health=ok" });
  }

  if ((m?.gpu_oom_errors ?? 0) > 0) {
    out.push({ id: "oom", tone: "bad", title: "OOM na GPU detectado", why: "gpu_oom_errors > 0 indica falha de memória na GPU.", action: "Pare carga extra, reduza contexto/batch e investigue antes de novo benchmark.", evidence: `gpu_oom_errors=${m?.gpu_oom_errors}` });
  }
  if ((m?.serve_process_count ?? 1) !== 1) {
    out.push({ id: "procs", tone: "bad", title: "Contagem de serve inesperada", why: "A regra do projeto é exatamente 1 processo serve.", action: "Pare processos extras antes de qualquer benchmark de GPU.", evidence: `serve_process_count=${m?.serve_process_count ?? "null"}` });
  }
  if (sr !== null && sr > 0.9) {
    out.push({ id: "swap", tone: "bad", title: "Pressão de memória alta", why: "Swap acima de 90% degrada latência e estabilidade.", action: "Drene carga, evite concorrência e reinicie o serve só se necessário.", evidence: `swap=${fmtMb(m?.swap_used_mb ?? null)}/${fmtMb(m?.swap_total_mb ?? null)}` });
  } else if (sr !== null && sr > 0.8) {
    out.push({ id: "swap-warn", tone: "warn", title: "Pressão de memória moderada", why: "Swap acima de 80%.", action: "Monitore e evite novos runs pesados.", evidence: `swap=${fmtMb(m?.swap_used_mb ?? null)}/${fmtMb(m?.swap_total_mb ?? null)}` });
  }

  if (cachePct >= 95) {
    out.push({ id: "cache-crit", tone: "bad", title: "Prefix cache no cliff", why: "Cache KV muito cheio; re-prefill fica caro.", action: "Espere drenar, reduza sessões/contexto ou reinicie em janela segura.", evidence: `cache=${cachePct.toFixed(0)}% (${fmt(snap.latestCacheMb,0)}/${snap.maxMb} MB)` });
  } else if (cachePct >= 80) {
    out.push({ id: "cache-warn", tone: "warn", title: "Prefix cache alto", why: "Acima de 80% aumenta risco de re-prefill.", action: "Evite novas sessões grandes antes de medir TTFT.", evidence: `cache=${cachePct.toFixed(0)}% (${fmt(snap.latestCacheMb,0)}/${snap.maxMb} MB)` });
  } else if (snap.latestCacheMb !== null) {
    out.push({ id: "cache-ok", tone: "ok", title: "Prefix cache saudável", why: "Uso abaixo da zona de cliff.", action: "Mantenha sessões estáveis para aproveitar cache hit.", evidence: `cache=${cachePct.toFixed(0)}%` });
  }

  if (snap.latestQueueWaitMs !== null && snap.latestQueueWaitMs > 5000) {
    out.push({ id: "queue", tone: "warn", title: "Fila alta", why: "queue_wait alto indica contenção.", action: "Drene a fila antes de benchmark; não rode comparações em fila quente.", evidence: `queue_wait_ms=${fmt(snap.latestQueueWaitMs,0)}` });
  }
  if (latest && latest.decodeTokS > 0 && latest.decodeTokS < 40) {
    out.push({ id: "decode", tone: "warn", title: "Decode lento", why: "tok/s abaixo do esperado para carga normal.", action: "Cheque pressão, OOM, processos extras e contexto grande.", evidence: `decode_tok_s=${fmt(latest.decodeTokS)}` });
  }
  if (!latest) {
    out.push({ id: "nospec", tone: "warn", title: "Sem métricas de decode recentes", why: "Nenhum spec_prof recente foi observado.", action: "Envie um prompt leve ou rode um benchmark para coletar baseline.", evidence: "spec_prof=ausente" });
  }

  return out;
}

export function InsightsTab({ snap, engineMetrics, online }: Props) {
  const insights = useMemo(() => buildInsights(snap, engineMetrics, online), [snap, engineMetrics, online]);
  const [explain, setExplain] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  const askModel = async () => {
    if (busy) return;
    setBusy(true); setErr(null); setExplain(null);
    const latest = snap.spec[snap.spec.length - 1];
    const sr = engineMetrics ? swapRatio(engineMetrics) : null;
    const payload = {
      prompt: [
        "Você é um assistente de observabilidade local. Responda em português, curto (máx 8 bullets).",
        "Com base APENAS nestes dados, explique o estado e sugira próximas ações seguras. Não invente métricas.",
        `online=${String(online)}`,
        `decode_tok_s=${latest?.decodeTokS ?? "null"}`,
        `prefill_ms=${snap.latestPrefillMs ?? "null"}`,
        `queue_wait_ms=${snap.latestQueueWaitMs ?? "null"}`,
        `cache_pct=${Math.min(100, snap.cachePct).toFixed(1)}`,
        `swap_ratio=${sr ?? "null"}`,
        `gpu_oom_errors=${engineMetrics?.gpu_oom_errors ?? "null"}`,
        `serve_process_count=${engineMetrics?.serve_process_count ?? "null"}`,
        `requests_ok=${engineMetrics?.requests_ok ?? "null"} requests_err=${engineMetrics?.requests_err ?? "null"}`,
      ].join("\n"),
      system: "Seja conservador. Nunca recomende auto-aplicar mudanças. Se faltar dado, diga o que falta.",
      temperature: 0.2,
      maxTokens: 220,
    };
    try {
      const res = await fetch("/api/playground", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(payload) });
      const data = await res.json() as any;
      if (!res.ok || data.error) setErr(data.error || `erro ${res.status}`);
      else setExplain(data.content || "(resposta vazia)");
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="panel">
      <div className="logs-head">
        <h2>Insights <span className="dim">(determinístico + modelo local)</span></h2>
        <button className="btn" onClick={() => void askModel()} disabled={busy || online !== true} title={online !== true ? "Engine offline" : "Pede explicação ao modelo local (bounded)"}>
          {busy ? "consultando…" : "explicar com modelo local"}
        </button>
      </div>
      <p className="panel-hint dim">
        Regras determinísticas primeiro. A explicação do modelo é <strong>sugestão (pode errar)</strong>, usa prompt bounded e nunca auto-aplica mudanças.
      </p>

      <div className="insights-list">
        {insights.map((i) => (
          <div key={i.id} className={`insight insight-${i.tone}`}>
            <div className="insight-head">
              <span className={`badge ${i.tone === 'bad' ? 'warn' : i.tone === 'warn' ? 'warn' : 'info'}`}>{i.tone}</span>
              <strong>{i.title}</strong>
            </div>
            <div className="insight-body dim">{i.why}</div>
            <div className="insight-action"><span className="metric-help-key">O que fazer:</span> {i.action}</div>
            <div className="insight-evidence dim">evidência: {i.evidence}</div>
          </div>
        ))}
      </div>

      {err && <p className="control-msg" style={{ color: 'var(--warn)' }}>Erro ao consultar modelo: {err}</p>}
      {explain && (
        <div className="panel subtle-panel" style={{ marginTop: 12 }}>
          <div className="logs-head">
            <h3 style={{ margin: 0 }}>Explicação do modelo local <span className="dim">(sugestão — pode errar)</span></h3>
          </div>
          <pre className="msg-content">{explain}</pre>
        </div>
      )}
    </div>
  );
}
