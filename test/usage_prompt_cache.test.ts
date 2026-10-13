import { describe, expect, test } from "bun:test";
import { AIMessage } from "@langchain/core/messages";
import { extractUsage } from "../src/observability/usage.ts";
import { estimateCost } from "../src/observability/pricing.ts";

// X-094: Anthropic reports `input_tokens` WITHOUT the cached tokens; the engine's TokenUsage means
// the whole prompt. These pin the conversion and the resulting cost.
//
// Token counts are one real cached master-adjudicator call on Haiku 5.5: 46 uncached, 11,038 written
// to cache, 2,256 read from cache, 765 out.

/** The message @langchain/anthropic 0.3.34 builds for a non-streaming call. */
function anthropicMessage(usageMetadataInput: number, raw: Record<string, number>): AIMessage {
  return new AIMessage({
    content: "",
    usage_metadata: {
      input_tokens: usageMetadataInput,
      output_tokens: raw["output_tokens"] ?? 0,
      total_tokens: usageMetadataInput + (raw["output_tokens"] ?? 0),
      input_token_details: {
        cache_creation: raw["cache_creation_input_tokens"],
        cache_read: raw["cache_read_input_tokens"],
      },
    },
    response_metadata: { model: "claude-haiku-5-5", usage: raw },
  });
}

const CACHED_RAW = {
  input_tokens: 46,
  output_tokens: 765,
  cache_creation_input_tokens: 11_038,
  cache_read_input_tokens: 2_256,
};

// 46 x $0.10 + 11,038 x $0.125 + 2,256 x $0.01 + 765 x $0.50, per million tokens.
const TRUE_COST = (46 * 0.1 + 11_038 * 0.125 + 2_256 * 0.01 + 765 * 0.5) / 1_000_000;

describe("prompt-cached Anthropic usage", () => {
  test("input_tokens becomes the whole prompt, cached tokens included", () => {
    const usage = extractUsage(anthropicMessage(46, CACHED_RAW));
    expect(usage.input_tokens).toBe(46 + 11_038 + 2_256);
    expect(usage.cache_creation_input_tokens).toBe(11_038);
    expect(usage.cache_read_input_tokens).toBe(2_256);
    expect(usage.total_tokens).toBe(46 + 11_038 + 2_256 + 765);
  });

  test("the cached call is priced at its real cost, not ~43% under it", () => {
    const usage = extractUsage(anthropicMessage(46, CACHED_RAW));
    const cost = estimateCost("anthropic", "claude-haiku-5-5", usage);
    expect(cost.total_cost_usd).toBeCloseTo(TRUE_COST, 10);
  });

  test("a LangChain that already sums the fields is not double-counted", () => {
    // Newer @langchain/anthropic versions put the full prompt in usage_metadata.input_tokens.
    // The total comes from the raw usage either way.
    const summed = anthropicMessage(46 + 11_038 + 2_256, CACHED_RAW);
    expect(extractUsage(summed).input_tokens).toBe(46 + 11_038 + 2_256);
  });

  test("an uncached Anthropic call is unchanged", () => {
    const raw = { input_tokens: 9_000, output_tokens: 700, cache_creation_input_tokens: 0, cache_read_input_tokens: 0 };
    const usage = extractUsage(anthropicMessage(9_000, raw));
    expect(usage.input_tokens).toBe(9_000);
    expect(estimateCost("anthropic", "claude-haiku-5-5", usage).total_cost_usd).toBeCloseTo(
      (9_000 * 0.1 + 700 * 0.5) / 1_000_000,
      10,
    );
  });

  test("OpenAI usage, where prompt_tokens already includes cached tokens, is unchanged", () => {
    const message = new AIMessage({
      content: "",
      usage_metadata: {
        input_tokens: 10_000,
        output_tokens: 500,
        total_tokens: 10_500,
        input_token_details: { cache_read: 4_000 },
      },
      response_metadata: { tokenUsage: { promptTokens: 10_000, completionTokens: 500 } },
    });
    const usage = extractUsage(message);
    expect(usage.input_tokens).toBe(10_000);
    expect(usage.cache_read_input_tokens).toBe(4_000);
  });
});
