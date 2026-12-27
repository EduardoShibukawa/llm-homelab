import { describe, expect, test } from "bun:test";
import {
  busyReason,
  formatMarkdownTable,
  formatStateJson,
  parseFreePct,
  parsePower,
  parsePressureLevel,
  parseSwapUsage,
  type MachineSnapshot,
} from "./machine_state.ts";

const freeSnap: MachineSnapshot = {
  power: "AC Power",
  pressure: "normal",
  freePct: "68%",
  swapPct: 12,
  swapText: "128.00M / 1024.00M",
  servePids: [],
  listeners: [],
  lockHolders: [],
  lightJobs: "not checked",
};

describe("machine_state parsers", () => {
  test("parses pmset power source", () => {
    expect(parsePower("Now drawing from 'AC Power'\n -InternalBattery-0")).toBe("AC Power");
    expect(parsePower("Now drawing from 'Battery Power'\n")).toBe("Battery Power");
  });

  test("parses memory pressure level and free percentage", () => {
    expect(parsePressureLevel("1\n")).toBe("normal");
    expect(parsePressureLevel("2\n")).toBe("warn");
    expect(parsePressureLevel("4\n")).toBe("critical");
    expect(parsePressureLevel("9\n")).toBe("unknown");
    expect(parseFreePct("System-wide memory free percentage: 71%\n")).toBe("71%");
  });

  test("parses vm.swapusage", () => {
    expect(parseSwapUsage("total = 2048.00M  used = 512.00M  free = 1536.00M  (encrypted)")).toEqual({
      swapPct: 25,
      swapText: "512.00M / 2048.00M",
    });
    expect(parseSwapUsage("total = 0.00M  used = 0.00M  free = 0.00M")).toEqual({
      swapPct: 0,
      swapText: "0.00M / 0.00M",
    });
  });
});

describe("machine_state decisions and formatting", () => {
  test("reports busy reasons in priority order", () => {
    expect(busyReason(freeSnap, false, 90)).toBe("");
    expect(busyReason({ ...freeSnap, power: "Battery Power" }, false, 90)).toBe("not on AC power");
    expect(busyReason({ ...freeSnap, servePids: ["1234"] }, false, 90)).toContain("serve already running");
    expect(busyReason({ ...freeSnap, listeners: ["8011"] }, false, 90)).toContain("8011");
    expect(busyReason({ ...freeSnap, lockHolders: ["555"] }, false, 90)).toContain("GPU lock held");
    expect(busyReason({ ...freeSnap, lightJobs: "777" }, true, 90)).toContain("light runner job");
    expect(busyReason({ ...freeSnap, lightJobs: "777" }, false, 90)).toBe("");
    expect(busyReason({ ...freeSnap, pressure: "critical" }, false, 90)).toBe("memory pressure critical");
    expect(busyReason({ ...freeSnap, swapPct: 91 }, false, 90)).toContain("swap 91% >= 90%");
  });

  test("formats categorical JSON without pids or hostnames", () => {
    const line = formatStateJson("after", "clean", { ...freeSnap, lightJobs: "" });
    expect(JSON.parse(line)).toEqual({
      when: "after",
      power: "AC Power",
      pressure: "normal",
      swap_pct: 12,
      gpu_lock: "free",
      light_jobs: "none",
      verdict: "clean",
    });
    const busyLine = formatStateJson("before", "BUSY after 20 min: serve already running (pid 99)", {
      ...freeSnap,
      lockHolders: ["99"],
      lightJobs: "42",
    });
    expect(JSON.parse(busyLine)).toEqual({
      when: "before",
      power: "AC Power",
      pressure: "normal",
      swap_pct: 12,
      gpu_lock: "held",
      light_jobs: "running",
      verdict: "busy",
    });
    expect(busyLine).not.toContain("pid 99");
  });

  test("formats markdown summary table", () => {
    const md = formatMarkdownTable("after", "clean", freeSnap);
    expect(md).toContain("### Machine state: after");
    expect(md).toContain("| power | AC Power |");
    expect(md).toContain("| verdict | clean |");
  });
});
