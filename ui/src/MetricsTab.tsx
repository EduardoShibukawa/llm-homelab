import { formatUptime, swapRatio, type EngineMetrics } from "./engine";
import { fmt, fmtMb } from "./format";
import { Sparkline } from "./Sparkline";
import type { MetricsSnapshot } from "./metrics";
import { ConfigTab } from "./ConfigTab";

interface Props {
  snap: MetricsSnapshot;
  engineMetrics: EngineMetrics | null;
  engineMetricsOk: boolean;
}

function toneFor(ok: boolean, warn: boolean): "ok" | "warn" | "bad" | "" {
  if (!ok && !warn) return "";
  if (ok) return "ok";
  return warn ? "warn" : "bad";
}

function MetricRow(props: {
  label: string;
  value: string;
  meaning: string;
  worry: string;
  action: string;
  tone?: "ok" | "warn" | "bad" | "";
  spark?: number[];
}) {
  return (
    <div className="metric-row">
      <div className="metric-main">
        <span className="kpi-label">{props.label}</span>
        <span className={`metric-value ${props.tone ?? ""}`}>{props.value}</span>
        {props.spark && props.spark.length > 1 && <Sparkline data={props.spark} />}
      </div>
      <div className="metric-help">
        <div><span className="metric-help-key">O que é:</span> {props.meaning}</div>
        <div><span className="metric-help-key">Quando preocupar:</span> {props.worry}</div>
        <div><span className="metric-help-key">O que fazer:</span> {props.action}</div>
      </div>
    </div>
  );
}

export function MetricsTab({ snap, engineMetrics, engineMetricsOk }: Props) {
  const latest = snap.spec[snap.spec.length - 1];
  const hasSpec = snap.spec.length > 0;
  const cachePct = Math.min(100, snap.cachePct);
  const cacheTone = cachePct >= 95 ? "bad" : cachePct >= 80 ? "warn" : snap.latestCacheMb !== null ? "ok" : "";
  const swap = engineMetrics ? swapRatio(engineMetrics) : null;
  const swapTone = swap === null ? "" : swap > 0.9 ? "bad" : swap > 0.8 ? "warn" : "ok";
  const oom = engineMetrics?.gpu_oom_errors ?? null;
  const oomTone = oom === null ? "" : oom > 0 ? "bad" : "ok";
  const proc = engineMetrics?.serve_process_count ?? null;
  const procTone = proc === null ? "" : proc === 1 ? "ok" : "bad";
  const err = engineMetrics?.requests_err ?? null;
  const errTone = err === null ? "" : err > 0 ? "warn" : "ok";

  return (
    <div className="metrics-tab">
      <div className="panel">
        <h2>Desempenho</h2>
        <p className="panel-hint dim">Velocidade e latência do decode/prefill. Baseado no último <code>spec_prof</code>/<code>ttft_prof</code>.</p>
        <div className="metric-group">
          <MetricRow
            label="decode tok/s"
            value={hasSpec ? fmt(latest?.decodeTokS) : "—"}
            meaning="Quantos tokens o modelo gera por segundo na fase de decode."
            worry="Queda forte em relação ao normal (ex.: &lt;40 tok/s sem carga extra)."
            action="Verifique pressão de memória/GPU, se há 2 processos serve, ou fila saturada."
            tone={hasSpec ? (latest && latest.decodeTokS >= 50 ? "ok" : "warn") : ""}
            spark={snap.spec.map((s) => s.decodeTokS)}
          />
          <MetricRow
            label="TTFT / prefill (ms)"
            value={snap.latestPrefillMs !== null ? fmt(snap.latestPrefillMs, 1) : "—"}
            meaning="Tempo para processar o prompt antes do primeiro token (time-to-first-token / prefill)."
            worry="Sobe muito acima do baseline para o mesmo tamanho de prompt."
            action="Reduza prompt, reaproveite prefix cache (sessão quente), ou drene a fila."
            tone={snap.latestPrefillMs === null ? "" : snap.latestPrefillMs > 10000 ? "warn" : "ok"}
          />
          <MetricRow
            label="queue_wait (ms)"
            value={snap.latestQueueWaitMs !== null ? fmt(snap.latestQueueWaitMs, 1) : "—"}
            meaning="Tempo que a requisição esperou na fila antes de começar."
            worry="Acima de alguns segundos indica contenção."
            action="Drene carga, evite rajadas; em benchmark garanta fila drenada antes de medir."
            tone={snap.latestQueueWaitMs === null ? "" : snap.latestQueueWaitMs > 5000 ? "warn" : "ok"}
          />
          <MetricRow
            label="accept_rate / tok_per_step"
            value={latest ? `${(latest.acceptRate * 100).toFixed(1)}% · ${fmt(latest?.tokPerStep)} tok/step` : "—"}
            meaning="No modo especulativo, quanto do draft foi aceito e quantos tokens por passo."
            worry="Accept rate muito baixo reduz ganho do draft."
            action="Cheque temperatura/prompt; se cair após mudança, compare A/B antes de promover."
            tone={latest ? (latest.acceptRate >= 0.7 ? "ok" : "warn") : ""}
          />
          <MetricRow
            label="rollbacks / fallback_ar"
            value={latest ? `${latest.rollbacks} / ${latest.fallbackAr}` : "—"}
            meaning="Rollbacks de especulação e quedas para auto-regressivo."
            worry="Crescimento contínuo junto com queda de tok/s."
            action="Investigue qualidade do draft; use micro A/B (scripts/ab_ttft.py) antes de mudar flags."
          />
        </div>
      </div>

      <div className="panel">
        <h2>Cache &amp; Memória</h2>
        <p className="panel-hint dim">Prefix cache (KV) e pressão de memória. O cliff de cache causa re-prefill caro.</p>
        <div className="metric-group">
          <MetricRow
            label="prefix cache (RAM)"
            value={snap.latestCacheMb !== null ? `${fmt(snap.latestCacheMb, 1)} / ${snap.maxMb} MB (${cachePct.toFixed(0)}%)` : "—"}
            meaning="Quanto do prefix cache KV está em RAM para reaproveitar prompts."
            worry="≥80% (risco de cliff) ou ≥95% (crítico)."
            action="Se alto, espere drenar, reduza sessões simultâneas ou reinicie o serve em janela segura."
            tone={cacheTone}
          />
          <MetricRow
            label="disk tier (SSD)"
            value={snap.diskActive ? `${fmtMb(snap.latestDiskMb)} · ${snap.diskHits} hits · ${snap.diskSpills} spills` : "inativo"}
            meaning="Tier frio em SSD para blocos de prefixo que saíram da RAM."
            worry="Muitos spills/hits seguidos podem indicar cache RAM pequeno para a carga."
            action="Aumente LLMH_PREFIX_CACHE_MAX_MB (se houver RAM) ou aceite o spill; monitore TTFT."
            tone={snap.diskActive ? "ok" : ""}
          />
          <MetricRow
            label="swap"
            value={engineMetrics ? `${fmtMb(engineMetrics.swap_used_mb)} / ${fmtMb(engineMetrics.swap_total_mb)}` : "—"}
            meaning="Uso de swap do sistema (sinal de pressão de memória)."
            worry=">80% do swap total, ou crescendo rápido."
            action="Pare carga extra; não rode benchmark de GPU concorrente; reinicie serve só se necessário."
            tone={swapTone}
          />
          <MetricRow
            label="pressão de memória"
            value={swap === null ? "—" : swap > 0.9 ? "alta" : swap > 0.8 ? "moderada" : "estável"}
            meaning="Leitura simples derivada de swap/OOM para orientar ação."
            worry="Alta = risco de degradação/instabilidade."
            action="Reduza concorrência; mantenha 1 processo serve; monitore gpu_oom_errors."
            tone={swapTone}
          />
        </div>
      </div>

      <div className="panel">
        <h2>GPU &amp; Sistema</h2>
        <p className="panel-hint dim">Saúde do processo e recursos. Regra do projeto: exatamente 1 processo serve.</p>
        <div className="metric-group">
          <MetricRow
            label="serve_process_count"
            value={proc !== null ? String(proc) : "—"}
            meaning="Quantos processos serve estão rodando (deve ser 1)."
            worry="Qualquer valor diferente de 1."
            action="Pare processos extras antes de benchmark; use lockf para serializar GPU."
            tone={procTone}
          />
          <MetricRow
            label="uptime"
            value={engineMetrics ? formatUptime(engineMetrics.uptime_s) : "—"}
            meaning="Tempo desde o último start do engine."
            worry="Reinícios frequentes inesperados."
            action="Correlacione com logs/erros; verifique OOM e crashes."
          />
          <MetricRow
            label="gpu_oom_errors"
            value={oom !== null ? String(oom) : "—"}
            meaning="Contador de erros de OOM na GPU (deve permanecer 0)."
            worry="Qualquer valor > 0."
            action="Reduza contexto/batch/concor­rência; investigue antes de continuar."
            tone={oomTone}
          />
          <MetricRow
            label="gpu_busy / cpu / ncpu"
            value="indisponível"
            meaning="Métricas de utilização de GPU/CPU (não expostas pelo /metrics atual)."
            worry="N/A até o engine expor esses contadores."
            action="Use instrumentos externos (powermetrics/Activity Monitor) se precisar depurar."
          />
        </div>
        {!engineMetricsOk && <p className="dim" style={{ marginTop: 8 }}>/api/engine-metrics offline — mostrando último estado conhecido.</p>}
      </div>

      <div className="panel">
        <h2>Erros</h2>
        <p className="panel-hint dim">Contadores de requisições e falhas. Erros devem ser investigados pela causa raiz.</p>
        <div className="metric-group">
          <MetricRow
            label="requests ok / err"
            value={engineMetrics ? `${engineMetrics.requests_ok ?? "—"} / ${engineMetrics.requests_err ?? "—"}` : "—"}
            meaning="Total de requisições bem-sucedidas e com erro no engine."
            worry="requests_err crescendo."
            action="Abra logs (filtro erro/aviso) e corrija a causa raiz; não masque."
            tone={errTone}
          />
          <MetricRow
            label="requests_total"
            value={engineMetrics?.requests_total !== null && engineMetrics?.requests_total !== undefined ? String(engineMetrics.requests_total) : "—"}
            meaning="Total de requisições atendidas desde o start."
            worry="N/A (contador informativo)."
            action="Use junto com ok/err para calcular taxa de falha."
          />
        </div>
      </div>

      <ConfigTab />
    </div>
  );
}
