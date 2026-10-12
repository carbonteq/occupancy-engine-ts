import { describe, expect, test } from "bun:test";
import { createChatModel } from "../src/agents/llm.ts";

/**
 * The current Anthropic models reject any non-default sampling value with a 400. @langchain/anthropic
 * 0.3.34 injects its own `temperature`, `top_k: -1` and `top_p: -1` for every model it does not
 * special-case (only opus-4-1, sonnet-4-5 and haiku-4-5 are special-cased), so claude-haiku-5-5 used
 * to fail every call with `top_p cannot be set to -1 for this model` — and the orchestrator swallowed
 * it as a fallback adjudication, which looks like a working run. These tests pin the suppression.
 */
describe("anthropic model construction", () => {
  test("puts no sampling parameter on the wire", () => {
    const model = createChatModel({
      provider: "anthropic",
      model: "claude-haiku-5-5",
      api_key: "test-key",
    }) as unknown as { invocationParams: () => Record<string, unknown> };
    const params = model.invocationParams();
    expect(params["model"]).toBe("claude-haiku-5-5");
    expect(params["temperature"]).toBeUndefined();
    expect(params["top_p"]).toBeUndefined();
    expect(params["top_k"]).toBeUndefined();
    expect(params["max_tokens"]).toBe(8192);
  });

  test("a caller's temperature is still not forwarded", () => {
    const model = createChatModel({
      provider: "anthropic",
      model: "claude-haiku-5-5",
      api_key: "test-key",
      temperature: 0,
    }) as unknown as { invocationParams: () => Record<string, unknown> };
    expect(model.invocationParams()["temperature"]).toBeUndefined();
  });

  test("an undefined sampling key is dropped when the body is serialised", () => {
    expect(JSON.stringify({ top_p: undefined, model: "x" })).toBe('{"model":"x"}');
  });
});
