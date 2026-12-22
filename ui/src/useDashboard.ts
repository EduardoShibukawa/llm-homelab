/**
 * useDashboard — consolidated polling "store" for the dashboard.
 * Polls /api/health, /api/metrics and /api/engine-metrics on one cadence so
 * every panel reads a single source of truth (no duplicated intervals).
 */
import { useCallback, useEffect, useState } from "react";
import type { EngineMetrics } from "./engine";
import type { MetricsSnapshot, SpecProfEntry } from "./metrics";

export const POLL_MS = 3000;

export type EngineState = "offline" | "online" | "starting" | "stopping" | "unknown";

export const EMPTY_SNAPSHOT: MetricsSnapshot = {
  spec: [],
  latestCacheMb: null,
  latestPrefillMs: null,
  latestQueueWaitMs: null,
  cacheCliff: false,
  cachePct: 0,
  maxMb: 6144,
  latestDiskMb: null,
  diskHits: 0,
  diskSpills: 0,
  diskActive: false,
};

export interface DashboardState {
  online: boolean | null;
  snap: MetricsSnapshot;
  engineMetrics: EngineMetrics | null;
  engineMetricsOk: boolean;
  lastUpdate: number | null;
}

export function useDashboard() {
  const [state, setState] = useState<DashboardState>({
    online: null,
    snap: EMPTY_SNAPSHOT,
    engineMetrics: null,
    engineMetricsOk: false,
    lastUpdate: null,
  });

  const poll = useCallback(async () => {
    const [healthRes, metricsRes, engineRes] = await Promise.allSettled([
      fetch("/api/health"),
      fetch("/api/metrics"),
      fetch("/api/engine-metrics"),
    ]);

    const online =
      healthRes.status === "fulfilled" ? healthRes.value.ok : false;

    let snapPatch: Partial<MetricsSnapshot> | null = null;
    if (metricsRes.status === "fulfilled" && metricsRes.value.ok) {
      try {
        snapPatch = (await metricsRes.value.json()) as Partial<MetricsSnapshot>;
      } catch {
        snapPatch = null;
      }
    }

    let engineMetrics: EngineMetrics | null = null;
    let engineMetricsOk = false;
    if (engineRes.status === "fulfilled" && engineRes.value.ok) {
      try {
        const data = (await engineRes.value.json()) as {
          ok?: boolean;
          metrics?: EngineMetrics | null;
        };
        engineMetrics = data.metrics ?? null;
        engineMetricsOk = data.ok === true && data.metrics != null;
      } catch {
        /* keep null */
      }
    }

    setState((prev) => ({
      online,
      snap: snapPatch
        ? {
            ...prev.snap,
            ...snapPatch,
            spec: Array.isArray(snapPatch.spec)
              ? (snapPatch.spec as SpecProfEntry[])
              : prev.snap.spec,
          }
        : prev.snap,
      engineMetrics: engineMetricsOk ? engineMetrics : null,
      engineMetricsOk,
      lastUpdate: Date.now(),
    }));
  }, []);

  useEffect(() => {
    void poll();
    const timer = setInterval(() => void poll(), POLL_MS);
    return () => clearInterval(timer);
  }, [poll]);

  return { ...state, refresh: poll };
}

export function resolveEngineState(
  online: boolean | null,
  busy: "start" | "stop" | "restart" | null,
): EngineState {
  if (busy === "start" || busy === "restart") return "starting";
  if (busy === "stop") return "stopping";
  if (online === null) return "unknown";
  return online ? "online" : "offline";
}

export function engineStateLabel(state: EngineState): string {
  switch (state) {
    case "online":
      return "rodando";
    case "offline":
      return "offline";
    case "starting":
      return "iniciando";
    case "stopping":
      return "parando";
    case "unknown":
      return "verificando";
  }
}
