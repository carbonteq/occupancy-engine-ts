import { describe, expect, test } from "bun:test";
import { extractUsage } from "../src/observability/usage.ts";
import { estimateCost } from "../src/observability/pricing.ts";
import { makeTokenUsage } from "../src/observability/models.ts";

describe("extractUsage", () => {
  test("reads langchain usage_metadata incl cache details", () => {
    const msg = {
      usage_metadata: {
        input_tokens: 9491,
        output_tokens: 72,
        total_tokens: 9563,
        input_token_details: { cache_read: 5939, cache_creation: 0 },
      },
    };
    const u = extractUsage(msg);
    expect(u.input_tokens).toBe(9491);
    expect(u.output_tokens).toBe(72);
    expect(u.cache_read_input_tokens).toBe(5939);
    expect(u.cache_creation_input_tokens).toBe(0);
  });
});

describe("estimateCost (haiku, cache-aware)", () => {
  test("haiku 4.5 prices cache_read at 0.10/M, standard at 1.00/M, output at 5/M", () => {
    // 100k standard input + 88_665 cache_read + 25k output (the smoke-run shape)
    const usage = makeTokenUsage({
      input_tokens: 100_000 + 88_665,
      output_tokens: 25_000,
      cache_read_input_tokens: 88_665,
      cache_creation_input_tokens: 0,
    });
    const c = estimateCost("anthropic", "claude-haiku-4-5-20251001", usage);
    const expected = (100_000 * 1.0 + 88_665 * 0.1 + 25_000 * 5) / 1_000_000;
    expect(c.total_cost_usd!).toBeCloseTo(expected, 6);
    expect(c.pricing_status).toBe("estimated");
  });

  test("haiku 4.5 cache_write is 1.25x input", () => {
    const usage = makeTokenUsage({
      input_tokens: 1_000_000,
      output_tokens: 0,
      cache_creation_input_tokens: 1_000_000,
    });
    const c = estimateCost("anthropic", "claude-haiku-4-5", usage);
    expect(c.total_cost_usd!).toBeCloseTo(1.25, 6);
  });

  test("haiku 5.5 below the threshold uses 0.10 in / 0.50 out", () => {
    const usage = makeTokenUsage({ input_tokens: 50_000, output_tokens: 10_000 });
    const c = estimateCost("anthropic", "claude-haiku-5-5", usage);
    expect(c.total_cost_usd!).toBeCloseTo((50_000 * 0.1 + 10_000 * 0.5) / 1_000_000, 8);
    expect(c.pricing_status).toBe("estimated");
  });

  test("haiku 5.5 above the threshold uses 0.50 in / 2.50 out", () => {
    const usage = makeTokenUsage({ input_tokens: 150_000, output_tokens: 10_000 });
    const c = estimateCost("anthropic", "claude-haiku-5-5", usage);
    expect(c.total_cost_usd!).toBeCloseTo((150_000 * 0.5 + 10_000 * 2.5) / 1_000_000, 8);
  });

  test("haiku 5.5 boundary: exactly 100,000 input tokens uses the low card, 100,001 the high", () => {
    const at = estimateCost(
      "anthropic",
      "claude-haiku-5-5",
      makeTokenUsage({ input_tokens: 100_000, output_tokens: 1_000_000 }),
    );
    expect(at.total_cost_usd!).toBeCloseTo((100_000 * 0.1) / 1_000_000 + 0.5, 8);
    const over = estimateCost(
      "anthropic",
      "claude-haiku-5-5",
      makeTokenUsage({ input_tokens: 100_001, output_tokens: 1_000_000 }),
    );
    expect(over.total_cost_usd!).toBeCloseTo((100_001 * 0.5) / 1_000_000 + 2.5, 8);
  });

  test("haiku 5.5 does not match the generic haiku row", () => {
    const usage = makeTokenUsage({ input_tokens: 50_000, output_tokens: 10_000 });
    const v55 = estimateCost("anthropic", "claude-haiku-5-5", usage);
    const v45 = estimateCost("anthropic", "claude-haiku-4-5", usage);
    expect(v55.total_cost_usd!).not.toBeCloseTo(v45.total_cost_usd!, 6);
  });

  test("haiku 5.5 cache maths follows the selected card (low tier)", () => {
    const usage = makeTokenUsage({
      input_tokens: 60_000 + 20_000 + 10_000,
      output_tokens: 5_000,
      cache_read_input_tokens: 20_000,
      cache_creation_input_tokens: 10_000,
    });
    const c = estimateCost("anthropic", "claude-haiku-5-5", usage);
    const expected = (60_000 * 0.1 + 20_000 * 0.01 + 10_000 * 0.125 + 5_000 * 0.5) / 1_000_000;
    expect(c.total_cost_usd!).toBeCloseTo(expected, 8);
  });

  test("haiku 5.5 cache maths follows the selected card (high tier)", () => {
    const usage = makeTokenUsage({
      input_tokens: 100_000 + 80_000 + 40_000,
      output_tokens: 5_000,
      cache_read_input_tokens: 80_000,
      cache_creation_input_tokens: 40_000,
    });
    const c = estimateCost("anthropic", "claude-haiku-5-5", usage);
    const expected = (100_000 * 0.5 + 80_000 * 0.05 + 40_000 * 0.625 + 5_000 * 2.5) / 1_000_000;
    expect(c.total_cost_usd!).toBeCloseTo(expected, 8);
  });

  test("unknown model -> null cost", () => {
    const c = estimateCost("anthropic", "some-future-model", makeTokenUsage({ input_tokens: 10 }));
    expect(c.total_cost_usd).toBeNull();
    expect(c.pricing_status).toBe("unknown_model");
  });
});
