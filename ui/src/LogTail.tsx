import { useCallback, useEffect, useRef, useState } from "react";

const MAX_LOG_LINES = 800;

export type LogLevelFilter = "all" | "spec_prof" | "ttft_prof" | "aviso" | "erro";

const LOG_FILTERS: { id: LogLevelFilter; label: string }[] = [
  { id: "all", label: "todos" },
  { id: "spec_prof", label: "spec_prof" },
  { id: "ttft_prof", label: "ttft_prof" },
  { id: "aviso", label: "aviso" },
  { id: "erro", label: "erro" },
];

export function matchesLevel(line: string, filter: LogLevelFilter): boolean {
  if (filter === "all") return true;
  return line.startsWith(`${filter}:`);
}

export function lineClass(line: string): string {
  if (line.startsWith("erro:")) return "erro";
  if (line.startsWith("aviso:")) return "aviso";
  if (line.startsWith("spec_prof:")) return "spec";
  if (line.startsWith("ttft_prof:")) return "ttft";
  return "";
}

type StreamStatus = "connecting" | "live" | "error" | "paused";

export function LogTail() {
  const [lines, setLines] = useState<string[]>([]);
  const [filter, setFilter] = useState<LogLevelFilter>("all");
  const [query, setQuery] = useState("");
  const [paused, setPaused] = useState(false);
  const [autoScroll, setAutoScroll] = useState(true);
  const [status, setStatus] = useState<StreamStatus>("connecting");
  const [pendingCount, setPendingCount] = useState(0);

  const pausedRef = useRef(paused);
  const pendingRef = useRef<string[]>([]);
  const logViewRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    pausedRef.current = paused;
  }, [paused]);

  const flushPending = useCallback(() => {
    const pending = pendingRef.current;
    if (pending.length === 0) return;
    pendingRef.current = [];
    setPendingCount(0);
    setLines((prev) => {
      const next = [...prev, ...pending];
      return next.length > MAX_LOG_LINES ? next.slice(next.length - MAX_LOG_LINES) : next;
    });
  }, []);

  const append = useCallback((line: string) => {
    if (!line) return;
    if (pausedRef.current) {
      pendingRef.current.push(line);
      if (pendingRef.current.length > MAX_LOG_LINES) {
        pendingRef.current = pendingRef.current.slice(-MAX_LOG_LINES);
      }
      setPendingCount(pendingRef.current.length);
      return;
    }
    setLines((prev) => {
      const next = [...prev, line];
      return next.length > MAX_LOG_LINES ? next.slice(next.length - MAX_LOG_LINES) : next;
    });
  }, []);

  // Snapshot + SSE tail with onopen/onerror.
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
            append(line);
          }
        }
      } catch {
        /* backend offline — stays empty */
      }
      if (cancelled) return;
      setStatus("connecting");
      es = new EventSource("/api/logs/stream");
      es.onopen = () => {
        if (!cancelled) setStatus((s) => (s === "paused" ? s : "live"));
      };
      es.onmessage = (ev) => {
        if (cancelled) return;
        setStatus((s) => (s === "paused" ? s : "live"));
        append(String(ev.data));
      };
      es.onerror = () => {
        if (!cancelled) setStatus((s) => (s === "paused" ? s : "error"));
        // EventSource auto-reconnects; onopen/onmessage will flip back to live.
      };
    })();

    return () => {
      cancelled = true;
      es?.close();
    };
  }, [append]);

  // When resuming, flush buffered lines.
  useEffect(() => {
    if (!paused) {
      flushPending();
      setStatus((s) => (s === "error" ? s : "live"));
    } else {
      setStatus("paused");
    }
  }, [paused, flushPending]);

  const filtered = lines.filter((l) => {
    if (!matchesLevel(l, filter)) return false;
    if (query && !l.toLowerCase().includes(query.toLowerCase())) return false;
    return true;
  });

  useEffect(() => {
    if (!autoScroll || paused) return;
    const el = logViewRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [filtered, autoScroll, paused]);

  const statusLabel =
    status === "live"
      ? "ao vivo"
      : status === "connecting"
        ? "conectando"
        : status === "paused"
          ? `pausado${pendingCount > 0 ? ` (${pendingCount} novas)` : ""}`
          : "reconectando";

  const statusClass =
    status === "live" ? "ok" : status === "error" ? "warn" : "dim";

  return (
    <section className="panel logs">
      <div className="logs-head">
        <div className="logs-title-row">
          <h2>Logs (tempo real)</h2>
          <span className={`log-status ${statusClass}`} title="Estado do stream SSE /api/logs/stream">
            <span className={`dot ${status === "live" ? "live" : status === "error" ? "err" : ""}`} />
            {statusLabel}
          </span>
        </div>
        <div className="logs-controls">
          <input
            className="log-search"
            type="text"
            placeholder="filtrar texto…"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            aria-label="Filtrar logs por texto"
          />
          <button
            className={`chip ${paused ? "active" : ""}`}
            onClick={() => setPaused((p) => !p)}
            title={paused ? "Retomar atualização" : "Pausar atualização (não perde linhas)"}
          >
            {paused ? "retomar" : "pausar"}
          </button>
          <button
            className={`chip ${autoScroll ? "active" : ""}`}
            onClick={() => setAutoScroll((a) => !a)}
            title="Rolar automaticamente para o fim"
          >
            auto-scroll
          </button>
        </div>
      </div>
      <p className="panel-hint dim">
        Tail ao vivo do <code>/tmp/llmh_serve.log</code> via SSE. Use pausa/filtro para investigar sem perder linhas.
      </p>
      <div className="filters" style={{ marginBottom: 8 }}>
        {LOG_FILTERS.map((f) => (
          <button
            key={f.id}
            className={`chip ${filter === f.id ? "active" : ""}`}
            onClick={() => setFilter(f.id)}
          >
            {f.label}
          </button>
        ))}
        <span className="dim log-count">{filtered.length} linhas</span>
      </div>
      <div className="log-view" ref={logViewRef} aria-label="Saída de logs do engine">
        {filtered.length === 0 ? (
          <div className="dim">
            {lines.length === 0
              ? "sem linhas ainda — inicie o engine ou aguarde saída"
              : "nenhuma linha combina com o filtro"}
          </div>
        ) : (
          filtered.map((l, i) => (
            <div key={i} className={`log-line ${lineClass(l)}`}>
              {l}
            </div>
          ))
        )}
      </div>
    </section>
  );
}
