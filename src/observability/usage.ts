// Extract token usage from LLM responses and metadata.
import { makeTokenUsage, type TokenUsage } from "./models.ts";

type Dict = Record<string, unknown>;

export function extractUsage(message: unknown): TokenUsage {
  const responseMetadata = asDict((message as any)?.response_metadata);
  let usage = asDict((message as any)?.usage_metadata);
  if (isEmpty(usage)) {
    usage = asDict(responseMetadata["usage"]);
  }
  if (isEmpty(usage)) {
    usage = asDict(responseMetadata["token_usage"]);
  }
  const normalized = normalizeUsage(usage);
  applyAnthropicPromptTotal(normalized, asDict(responseMetadata["usage"]));
  normalized.raw_usage = usage;
  normalized.raw_response_metadata = responseMetadata;
  return normalized;
}

/**
 * `TokenUsage.input_tokens` is the WHOLE prompt, cached tokens included — how OpenAI
 * (`prompt_tokens` ⊇ `cached_tokens`) and Gemini (`promptTokenCount` ⊇ `cachedContentTokenCount`)
 * report it, and what `estimateCost` relies on when it splits out the cached share.
 *
 * Anthropic is the exception: its `input_tokens` counts only the uncached remainder, with
 * `cache_creation_input_tokens` and `cache_read_input_tokens` reported beside it, and
 * @langchain/anthropic 0.3.34 copies that number straight into `usage_metadata.input_tokens`.
 * Left alone, every prompt-cached call under-reports its prompt and `estimateCost` subtracts the
 * cache a second time — cached investigations were logged ~43% below their real cost (X-094).
 *
 * The total is derived from the raw Anthropic usage, which a non-streaming call carries verbatim in
 * `response_metadata.usage`, rather than by adding to `usage_metadata`. That stays correct if a later
 * LangChain release starts summing the fields itself. Streaming responses omit `input_tokens` from
 * that object and are left as they are; the engine does not stream model output.
 */
function applyAnthropicPromptTotal(normalized: TokenUsage, raw: Dict): void {
  const isAnthropic = "cache_creation_input_tokens" in raw || "cache_read_input_tokens" in raw;
  if (!isAnthropic || raw["input_tokens"] === undefined || raw["input_tokens"] === null) {
    return;
  }
  const cacheCreation = int(raw["cache_creation_input_tokens"]);
  const cacheRead = int(raw["cache_read_input_tokens"]);
  normalized.input_tokens = int(raw["input_tokens"]) + cacheCreation + cacheRead;
  normalized.cache_creation_input_tokens = cacheCreation;
  normalized.cache_read_input_tokens = cacheRead;
  normalized.total_tokens = normalized.input_tokens + normalized.output_tokens;
}

function normalizeUsage(usage: Dict): TokenUsage {
  const inputDetails = asDict(usage["input_token_details"] ?? usage["prompt_tokens_details"]);
  const outputDetails = asDict(usage["output_token_details"] ?? usage["completion_tokens_details"]);
  const inputTokens = int(usage["input_tokens"], usage["prompt_tokens"], usage["promptTokenCount"]);
  const outputTokens = int(usage["output_tokens"], usage["completion_tokens"], usage["candidatesTokenCount"]);
  const totalTokens = int(
    usage["total_tokens"],
    usage["totalTokenCount"],
    inputTokens || outputTokens ? inputTokens + outputTokens : 0,
  );
  const cacheRead = int(inputDetails["cache_read"], inputDetails["cached_tokens"], usage["cachedContentTokenCount"]);
  const cacheCreation = int(inputDetails["cache_creation"], usage["cache_creation_input_tokens"]);
  const reasoning = int(outputDetails["reasoning"], outputDetails["reasoning_tokens"], usage["thoughtsTokenCount"]);
  return makeTokenUsage({
    input_tokens: inputTokens,
    output_tokens: outputTokens,
    total_tokens: totalTokens,
    cache_creation_input_tokens: cacheCreation,
    cache_read_input_tokens: cacheRead,
    reasoning_output_tokens: reasoning,
    audio_input_tokens: int(inputDetails["audio"]),
    audio_output_tokens: int(outputDetails["audio"]),
  });
}

function asDict(value: unknown): Dict {
  if (value !== null && typeof value === "object" && !Array.isArray(value)) {
    return { ...(value as Dict) };
  }
  return {};
}

function isEmpty(d: Dict): boolean {
  return Object.keys(d).length === 0;
}

/** Return the first value coercible to an integer, else 0. */
function int(...values: unknown[]): number {
  for (const value of values) {
    if (value === null || value === undefined) {
      continue;
    }
    const n = Number(value);
    if (Number.isFinite(n)) {
      return Math.trunc(n);
    }
  }
  return 0;
}
