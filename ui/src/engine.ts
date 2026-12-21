/**
 * engine.ts — client-safe re-export of the engine metrics parser.
 * `../server/engine` is pure (no Node/Bun imports), so Vite bundles it directly.
 */
export * from "../server/engine";
