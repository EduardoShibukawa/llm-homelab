/**
 * metrics.ts — client-safe re-export of the pure log/metrics parsers.
 *
 * `../server/metrics` has no Node/Bun imports (only string transforms), so
 * Vite can bundle it directly into the browser. Keeping a single source of
 * truth avoids duplicating parsing logic between server tests and the UI.
 */
export * from "../server/metrics";
