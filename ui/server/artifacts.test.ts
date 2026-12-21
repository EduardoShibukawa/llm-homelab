import { describe, expect, test } from "bun:test";
import { isWithin, resolveArtifact } from "./artifacts";

const REF_DIR = "/repo/bench/greenfield";
const ART_DIR = "/tmp/greenfield_suite_direct_low_artifacts";

describe("resolveArtifact", () => {
  test("allows reference images", () => {
    const r = resolveArtifact("ref_pomodoro.png", REF_DIR, ART_DIR);
    expect(r?.kind).toBe("reference");
    expect(r?.path).toBe("/repo/bench/greenfield/ref_pomodoro.png");
    expect(r?.label).toBe("ref_pomodoro.png");
  });

  test("allows candidate screenshots", () => {
    const r = resolveArtifact("d2c_pomodoro/screenshot.png", REF_DIR, ART_DIR);
    expect(r?.kind).toBe("candidate");
    expect(r?.path).toBe("/tmp/greenfield_suite_direct_low_artifacts/d2c_pomodoro/screenshot.png");
  });

  test("rejects path traversal and non-allowlisted names", () => {
    const bad = [
      "../secret.png",
      "..%2Fsecret",
      "ref_/etc/passwd",
      "ref_pomodoro.png/../../etc/passwd",
      "/etc/passwd",
      "..",
      ".",
      "",
      "ref_pomodoro.exe",
      "ref_pomodoro.png/extra",
      "suite/other.txt",
      "suite/screenshot.png/../x",
      "suite/index.html",
      "C:\\Windows\\system32",
      "suite\\screenshot.png",
      "ref_pomodoro.js",
    ];
    for (const name of bad) {
      expect(resolveArtifact(name, REF_DIR, ART_DIR), name).toBeNull();
    }
  });

  test("rejects names with null bytes", () => {
    expect(resolveArtifact("ref_\0.png", REF_DIR, ART_DIR)).toBeNull();
  });
});

describe("isWithin", () => {
  test("accepts contained and equal paths", () => {
    expect(isWithin("/repo/bench/greenfield/ref.png", "/repo/bench/greenfield")).toBe(true);
    expect(isWithin("/repo/bench/greenfield", "/repo/bench/greenfield")).toBe(true);
    expect(isWithin("/tmp/art/d2c/screenshot.png", "/tmp/art")).toBe(true);
  });

  test("rejects escape via sibling prefix", () => {
    expect(isWithin("/repo/bench/greenfield-extra/x.png", "/repo/bench/greenfield")).toBe(false);
    expect(isWithin("/tmp/art", "/tmp/art/../art")).toBe(true); // resolves back to /tmp/art
  });
});
