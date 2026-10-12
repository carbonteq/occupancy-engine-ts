// LLM provider factory: builds a configured chat model per provider.
//
// The LangChain provider packages are declared dependencies and imported statically, so there is no
// missing-module error to guard against at runtime. AgentDependencyError is preserved as an exported
// error class but is no longer thrown from a missing-import path.
//
// Timeout units: the SDKs use milliseconds, so timeout_seconds is multiplied by 1000 to preserve the
// wall-clock timeout behaviour.
import { ChatAnthropic } from "@langchain/anthropic";
import { ChatOpenAI } from "@langchain/openai";
import { ChatGoogleGenerativeAI } from "@langchain/google-genai";
import type { BaseChatModel } from "@langchain/core/language_models/chat_models";

export class AgentDependencyError extends Error {
  constructor(message?: string) {
    super(message);
    this.name = "AgentDependencyError";
  }
}

export class AgentConfigurationError extends Error {
  constructor(message?: string) {
    super(message);
    this.name = "AgentConfigurationError";
  }
}

export type LlmProvider = "auto" | "openai" | "gemini" | "anthropic";

export interface LlmConfig {
  model?: string | null;
  provider?: LlmProvider;
  api_key?: string | null;
  base_url?: string | null;
  timeout_seconds?: number;
  max_retries?: number;
  temperature?: number | null;
  max_tokens?: number | null;
}

const DEFAULT_TIMEOUT_SECONDS = 120.0;
const DEFAULT_MAX_RETRIES = 2;
// Thinking is on by default on the current Anthropic model and counts toward max_tokens, and
// LangChain's own default is far too small for an adjudication plus its thinking.
const DEFAULT_ANTHROPIC_MAX_TOKENS = 8192;

export function createChatModel(config: LlmConfig): BaseChatModel {
  const provider = resolveProvider(config.provider ?? "auto");
  if (provider === "openai") {
    return createOpenAiModel(config);
  }
  if (provider === "gemini") {
    return createGeminiModel(config);
  }
  if (provider === "anthropic") {
    return createAnthropicModel(config);
  }
  throw new AgentConfigurationError(`Unsupported LLM provider: ${provider}`);
}

export function resolveProvider(provider: LlmProvider = "auto"): "openai" | "gemini" | "anthropic" {
  if (provider !== "auto") {
    return provider;
  }
  if (envAny("OPENAI_API_KEY", "OPENAI_ADMIN_KEY")) {
    return "openai";
  }
  if (envAny("GEMINI_API_KEY", "GOOGLE_API_KEY")) {
    return "gemini";
  }
  if (envAny("ANTHROPIC_API_KEY")) {
    return "anthropic";
  }
  throw new AgentConfigurationError(
    "No LLM provider credentials found. Set OPENAI_API_KEY, GEMINI_API_KEY/GOOGLE_API_KEY, " +
      "or ANTHROPIC_API_KEY, or pass --provider with the required key.",
  );
}

function createOpenAiModel(config: LlmConfig): BaseChatModel {
  const apiKey = config.api_key || process.env.OPENAI_API_KEY || process.env.OPENAI_ADMIN_KEY;
  const baseURL = config.base_url || process.env.OPENAI_BASE_URL;
  const model = config.model || process.env.OPENAI_MODEL || "gpt-4.1-mini";
  return new ChatOpenAI({
    model,
    timeout: (config.timeout_seconds ?? DEFAULT_TIMEOUT_SECONDS) * 1000,
    maxRetries: config.max_retries ?? DEFAULT_MAX_RETRIES,
    ...(config.temperature != null ? { temperature: config.temperature } : {}),
    ...(apiKey ? { apiKey } : {}),
    ...(baseURL ? { configuration: { baseURL } } : {}),
  });
}

function createGeminiModel(config: LlmConfig): BaseChatModel {
  const apiKey = config.api_key || process.env.GEMINI_API_KEY || process.env.GOOGLE_API_KEY;
  if (!apiKey) {
    throw new AgentConfigurationError("Gemini provider requires GEMINI_API_KEY or GOOGLE_API_KEY.");
  }
  const model = config.model || process.env.GEMINI_MODEL || "gemini-2.5-flash";
  // ChatGoogleGenerativeAI exposes no `timeout` field, so timeout_seconds is not forwarded. All other
  // options map directly.
  return new ChatGoogleGenerativeAI({
    model,
    apiKey,
    maxRetries: config.max_retries ?? DEFAULT_MAX_RETRIES,
    ...(config.temperature != null ? { temperature: config.temperature } : {}),
  });
}

function createAnthropicModel(config: LlmConfig): BaseChatModel {
  const apiKey = config.api_key || process.env.ANTHROPIC_API_KEY;
  if (!apiKey) {
    throw new AgentConfigurationError("Anthropic provider requires ANTHROPIC_API_KEY.");
  }
  const model = config.model || process.env.ANTHROPIC_MODEL || "claude-haiku-5-5";
  return new ChatAnthropic({
    model,
    apiKey,
    maxRetries: config.max_retries ?? DEFAULT_MAX_RETRIES,
    clientOptions: { timeout: (config.timeout_seconds ?? DEFAULT_TIMEOUT_SECONDS) * 1000 },
    maxTokens: config.max_tokens ?? DEFAULT_ANTHROPIC_MAX_TOKENS,
    // The current Anthropic models reject ANY non-default sampling value with a 400, so none of
    // temperature, top_p or top_k may reach the wire. Not forwarding `config.temperature` is not
    // enough: @langchain/anthropic 0.3.34 puts its OWN sentinels (`temperature`, `top_k: -1`,
    // `top_p: -1`) into every request for a model it does not special-case — it special-cases only
    // opus-4-1, sonnet-4-5 and haiku-4-5, so claude-haiku-5-5 gets the sentinels and the call fails
    // with `top_p cannot be set to -1 for this model`. invocationParams() spreads invocationKwargs
    // LAST, so setting the three keys to undefined there deletes them, and undefined keys are
    // dropped when the request body is serialised. Measured: without this the master adjudicator
    // 400s on every call and silently falls back to the raw heuristic score.
    invocationKwargs: { temperature: undefined, top_p: undefined, top_k: undefined },
  });
}

function envAny(...names: string[]): boolean {
  return names.some((name) => Boolean(process.env[name]));
}
