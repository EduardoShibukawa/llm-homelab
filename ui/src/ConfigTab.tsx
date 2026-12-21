import { useEffect, useState } from "react";
import {
  classifyFlag,
  FLAG_META,
  type EngineConfig,
  type FlagBadge,
} from "./config";

/** Read-only view of the active LLMH_* engine flags (GET /api/config). */
export function ConfigTab() {
  const [config, setConfig] = useState<EngineConfig | null>(null);
  const [state, setState] = useState<"loading" | "ok" | "empty">("loading");

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const res = await fetch("/api/config");
        const data = (await res.json()) as { ok?: boolean; config?: EngineConfig | null };
        if (cancelled) return;
        if (data.ok && data.config) {
          setConfig(data.config);
          setState("ok");
        } else {
          setState("empty");
        }
      } catch {
        if (!cancelled) setState("empty");
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  const badgeClass: Record<FlagBadge, string> = {
    otimizado: "badge info",
    padrão: "badge dim-badge",
    ajustar: "badge warn",
  };

  return (
    <div className="panel">
      <div className="logs-head">
        <h2>
          Config <span className="dim">(flags LLMH_* ativas · read-only)</span>
        </h2>
      </div>
      {state === "loading" && <p className="dim">carregando…</p>}
      {state === "empty" && (
        <p className="dim">
          engine offline ou <code>/config</code> indisponível — sem dados de configuração
        </p>
      )}
      {state === "ok" && config && (
        <table className="table">
          <thead>
            <tr>
              <th>flag</th>
              <th>valor</th>
              <th>o que faz</th>
              <th>status</th>
            </tr>
          </thead>
          <tbody>
            {FLAG_META.map((f) => {
              const value = config[f.key];
              const badge = classifyFlag(f.key, value);
              return (
                <tr key={f.key}>
                  <td className="table-title">
                    <code>{f.key}</code>
                  </td>
                  <td>
                    {value === undefined ? <span className="dim">—</span> : <code>{value}</code>}
                  </td>
                  <td className="flag-desc">{f.desc}</td>
                  <td>
                    <span className={badgeClass[badge]}>{badge}</span>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      )}
      {state === "ok" && config && (
        <p className="dim config-note">
          Heurística simples no front: <span className="badge info">otimizado</span> = valor
          recomendado ativo; <span className="badge dim-badge">padrão</span> = default/neutro;{" "}
          <span className="badge warn">ajustar</span> = desligado ou abaixo do recomendado.
        </p>
      )}
    </div>
  );
}
