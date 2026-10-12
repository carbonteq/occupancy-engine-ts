// Model pricing tables and cost estimation for token usage.
// NOTE: the openrouter_pricing live-fetch fallback is out of scope here (the benchmarks use native
// Anthropic pricing); unknown OpenRouter models return null cost when live rates are unavailable.
import { makeCostEstimate, type CostEstimate, type TokenUsage } from "./models.ts";

export interface ModelPricing {
  provider: string;
  modelPattern: RegExp;
  inputPerMillion: number;
  outputPerMillion: number;
  cacheReadPerMillion: number | null;
  cacheWritePerMillion: number | null;
  pricingVersion: string;
  // Optional second rate card, used when the request's prompt (usage.input_tokens, the total
  // including cache reads/writes) exceeds aboveThresholdInputTokens.
  aboveThresholdInputTokens?: number;
  inputPerMillionAbove?: number;
  outputPerMillionAbove?: number;
}

const BASE_PRICING_VERSION = "local-2026-06-22";
const HAIKU_PRICING_VERSION = "local-2026-10-12";

function pricing(
  provider: string,
  pattern: string,
  inputPerMillion: number,
  outputPerMillion: number,
  cacheReadPerMillion: number | null = null,
  cacheWritePerMillion: number | null = null,
  pricingVersion: string = BASE_PRICING_VERSION,
): ModelPricing {
  return {
    provider,
    modelPattern: new RegExp(pattern),
    inputPerMillion,
    outputPerMillion,
    cacheReadPerMillion,
    cacheWritePerMillion,
    pricingVersion,
  };
}

// Cache read is 0.1x and cache write 1.25x of the (selected) input rate.
function haikuTier(
  pattern: string,
  inputPerMillion: number,
  outputPerMillion: number,
): ModelPricing {
  return pricing(
    "anthropic",
    pattern,
    inputPerMillion,
    outputPerMillion,
    inputPerMillion * 0.1,
    inputPerMillion * 1.25,
    HAIKU_PRICING_VERSION,
  );
}

// Conservative best-effort table. Unknown models remain measurable with null cost.
export const PRICING: readonly ModelPricing[] = [
  pricing("anthropic", "claude.*sonnet.*4", 3.0, 15.0, 0.3, 3.75),
  // Haiku 5.5 must stay above the generic haiku row: matchPricing returns the first match.
  // Two rate cards chosen by prompt length: <=100k input tokens low card, above that high card.
  {
    ...haikuTier("claude-haiku-5", 0.1, 0.5),
    aboveThresholdInputTokens: 100_000,
    inputPerMillionAbove: 0.5,
    outputPerMillionAbove: 2.5,
  },
  haikuTier("claude.*haiku", 1.0, 5.0),
  pricing("openai", "gpt-4\\.1-mini", 0.4, 1.6, 0.1),
  pricing("openai", "gpt-4\\.1", 2.0, 8.0, 0.5),
  pricing("gemini", "gemini.*flash", 0.3, 2.5, 0.075),
  pricing("gemini", "gemini.*pro", 1.25, 10.0, 0.31),
];

export function estimateCost(provider: string, model: string, usage: TokenUsage): CostEstimate {
  const p = matchPricing(provider, model);
  if (p === null) {
    return makeCostEstimate({ pricing_status: "unknown_model" });
  }
  const cacheRead = usage.cache_read_input_tokens;
  const cacheWrite = usage.cache_creation_input_tokens;
  const standardInput = Math.max(0, usage.input_tokens - cacheRead - cacheWrite);
  const high =
    p.aboveThresholdInputTokens !== undefined &&
    p.inputPerMillionAbove !== undefined &&
    p.outputPerMillionAbove !== undefined &&
    usage.input_tokens > p.aboveThresholdInputTokens;
  const inputRate = high ? p.inputPerMillionAbove! : p.inputPerMillion;
  const outputRate = high ? p.outputPerMillionAbove! : p.outputPerMillion;
  // Cache rates scale with the selected input rate (read 0.1x, write 1.25x on tiered models).
  const scale = high ? inputRate / p.inputPerMillion : 1;
  let inputCost = (standardInput * inputRate) / 1_000_000;
  inputCost += (cacheRead * (p.cacheReadPerMillion ?? p.inputPerMillion) * scale) / 1_000_000;
  inputCost += (cacheWrite * (p.cacheWritePerMillion ?? p.inputPerMillion) * scale) / 1_000_000;
  const outputCost = (usage.output_tokens * outputRate) / 1_000_000;
  return makeCostEstimate({
    input_cost_usd: inputCost,
    output_cost_usd: outputCost,
    total_cost_usd: inputCost + outputCost,
    pricing_status: "estimated",
    pricing_version: p.pricingVersion,
  });
}

function matchPricing(provider: string, model: string): ModelPricing | null {
  const providerKey = provider.toLowerCase();
  const modelKey = model.toLowerCase();
  for (const item of PRICING) {
    if (item.provider !== providerKey) {
      continue;
    }
    if (item.modelPattern.test(modelKey)) {
      return item;
    }
  }
  return null;
}
