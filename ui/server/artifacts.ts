/**
 * artifacts.ts — pure allowlist resolution for the Visual Comparator tab.
 *
 * `GET /api/artifact/:name` must serve images without any path-traversal risk.
 * The rule is strict allowlisting, never sanitize-and-join on raw input:
 *
 *   - Reference images live directly under `bench/greenfield/` and must match
 *     `ref_<slug>.<png|jpe?g|webp|gif>` (a single path segment).
 *   - Candidate screenshots live at `<suite>/screenshot.png` under the
 *     greenfield artifacts dir, where `<suite>` matches `[A-Za-z0-9_-]+`.
 *
 * Anything else — `..`, empty segments, backslashes, extra separators, or
 * non-allowlisted filenames — resolves to null. No I/O here so the allowlist
 * is unit-testable.
 */
import { resolve, sep } from "node:path";

export interface ResolvedArtifact {
  kind: "reference" | "candidate";
  /** Absolute filesystem path (existence/read is the caller's concern). */
  path: string;
  label: string;
}

const REF_NAME_RE = /^ref_[A-Za-z0-9_-]+\.(?:png|jpe?g|webp|gif)$/;
const SUITE_RE = /^[A-Za-z0-9_-]+$/;

/**
 * Resolve an allowlisted artifact name to a filesystem path. Returns null for
 * any input that is not exactly one of the two allowed shapes.
 */
export function resolveArtifact(
  name: string,
  refDir: string,
  artifactDir: string,
): ResolvedArtifact | null {
  if (name === "" || name.includes("\\") || name.includes("\0")) return null;
  const parts = name.split("/");
  if (parts.some((p) => p === "" || p === "." || p === "..")) return null;

  if (parts.length === 1 && REF_NAME_RE.test(parts[0])) {
    return { kind: "reference", path: resolve(refDir, parts[0]), label: parts[0] };
  }
  if (parts.length === 2 && SUITE_RE.test(parts[0]) && parts[1] === "screenshot.png") {
    return {
      kind: "candidate",
      path: resolve(artifactDir, parts[0], parts[1]),
      label: `${parts[0]} · candidate`,
    };
  }
  return null;
}

/** Containment check: is `path` strictly inside (or equal to) `base`? */
export function isWithin(path: string, base: string): boolean {
  const rp = resolve(path);
  const rb = resolve(base);
  return rp === rb || rp.startsWith(rb + sep);
}
