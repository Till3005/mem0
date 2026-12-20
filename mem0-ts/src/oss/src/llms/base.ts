import { LLMConfig, Message } from "../types";

export interface LLMResponse {
  content: string;
  role: string;
  toolCalls?: Array<{
    name: string;
    arguments: string;
  }>;
}

export interface LLM {
  generateResponse(
    messages: Array<{ role: string; content: string }>,
    response_format?: { type: string },
    tools?: any[],
  ): Promise<any>;
  generateChat(messages: Message[]): Promise<LLMResponse>;
}

// Reasoning models and the bare GPT-5/GPT-6 families reject client-supplied
// sampling parameters on Chat Completions. Mirrors mem0/llms/base.py.
const REASONING_MODEL_NAMES = new Set([
  "o1",
  "o1-preview",
  "o3-mini",
  "o3",
  "gpt-5",
  "gpt-5o",
  "gpt-5o-mini",
  "gpt-5o-micro",
  "gpt-6",
]);

const REASONING_MODEL_PREFIXES = [
  "o1-",
  "o1.",
  "o3-",
  "o3.",
  "gpt-5-",
  "gpt-6-",
  "gpt-6.",
];

function baseModelName(model: string | undefined): string {
  // Strip provider prefixes (e.g. "openai/o3-mini" -> "o3-mini").
  return (model ?? "").toLowerCase().split("/").pop() ?? "";
}

export function isReasoningModel(
  model: string | undefined,
  config?: LLMConfig,
): boolean {
  if (config?.isReasoningModel != null) {
    return config.isReasoningModel;
  }
  const base = baseModelName(model);
  return (
    REASONING_MODEL_NAMES.has(base) ||
    REASONING_MODEL_PREFIXES.some((prefix) => base.startsWith(prefix))
  );
}

/**
 * Sampling parameters for OpenAI-compatible Chat Completions endpoints
 * (`temperature`, `top_p`, `max_tokens`/`max_completion_tokens`). Returns an
 * empty object for reasoning models, which reject these parameters, and only
 * includes values the config actually sets.
 */
export function openAiSamplingParams(
  config: LLMConfig,
  model: string | undefined,
): Record<string, unknown> {
  if (isReasoningModel(model ?? (config.model as string | undefined), config)) {
    return {};
  }
  const params: Record<string, unknown> = {};
  if (config.temperature != null) {
    params.temperature = config.temperature;
  }
  if (config.topP != null) {
    params.top_p = config.topP;
  }
  if (config.maxTokens != null) {
    const base = baseModelName(model ?? (config.model as string | undefined));
    // The whole GPT-5 and GPT-6 families require max_completion_tokens.
    const key =
      base.startsWith("gpt-5") || base.startsWith("gpt-6")
        ? "max_completion_tokens"
        : "max_tokens";
    params[key] = config.maxTokens;
  }
  return params;
}
