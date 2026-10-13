import { describe, expect, test } from "bun:test";
import { join } from "node:path";

// OE_PROMPT_CACHE now covers the master adjudicator as well as the workers. The flag is read at
// import, so each setting runs the probe in its own process and asserts on what the adjudicator sent.
const PROBE = join(import.meta.dir, "support", "adjudicator_cache_probe.ts");

function probe(flag: string | undefined): Record<string, unknown> {
  const env: Record<string, string> = {};
  for (const [key, value] of Object.entries(process.env)) {
    if (value !== undefined && key !== "OE_PROMPT_CACHE") env[key] = value;
  }
  if (flag !== undefined) env["OE_PROMPT_CACHE"] = flag;
  const run = Bun.spawnSync(["bun", "run", PROBE], { env, stdout: "pipe", stderr: "pipe" });
  const lines = run.stdout.toString().trim().split("\n");
  const last = lines[lines.length - 1] ?? "";
  if (run.exitCode !== 0 || !last.startsWith("{")) {
    throw new Error(`probe failed (exit ${run.exitCode}): ${run.stderr.toString().slice(-2000)}`);
  }
  return JSON.parse(last);
}

const CACHED = [{ type: "text", cache_control: { type: "ephemeral" } }];

describe("master adjudicator prompt caching", () => {
  test("with OE_PROMPT_CACHE on, the system prompt and the case message carry cache breakpoints", () => {
    const out = probe("1");
    expect(out["verdict_band"]).toBe("monitor"); // the scripted verdict, not the fallback
    expect(out["system"]).toEqual(CACHED);
    expect(out["case"]).toEqual(CACHED);
    // The trailing tool-use instruction stays uncached: a breakpoint there would buy nothing.
    expect(out["instruction"]).toBe("string");
  });

  test("with the flag unset, every adjudicator message is a plain string — unchanged behaviour", () => {
    const out = probe(undefined);
    expect(out["verdict_band"]).toBe("monitor");
    expect(out["system"]).toBe("string");
    expect(out["case"]).toBe("string");
    expect(out["instruction"]).toBe("string");
  });
});
