/// <reference types="jest" />
/**
 * LLM sampling parameters — unit tests.
 *
 * `LLMConfig.temperature` / `topP` / `maxTokens` must reach the provider
 * request for every binding, matching the Python SDK. Reasoning models and
 * the bare GPT-5/GPT-6 families reject sampling parameters, so they are
 * dropped for those models; `isReasoningModel` overrides the name heuristic.
 */

const mockCreate = jest.fn();
const mockStructuredCreate = jest.fn();
const mockAzureCreate = jest.fn();
const mockGroqCreate = jest.fn();
const mockMistralComplete = jest.fn();
const mockGenerateContent = jest.fn();
const mockOllamaChat = jest.fn();
const mockOllamaList = jest.fn();

jest.mock("openai", () => {
  const OpenAI = jest.fn().mockImplementation(() => ({
    chat: { completions: { create: mockCreate } },
  }));
  const AzureOpenAI = jest.fn().mockImplementation(() => ({
    chat: { completions: { create: mockAzureCreate } },
  }));
  return { __esModule: true, default: OpenAI, OpenAI, AzureOpenAI };
});

jest.mock("groq-sdk", () => ({
  Groq: jest.fn().mockImplementation(() => ({
    chat: { completions: { create: mockGroqCreate } },
  })),
}));

jest.mock("@mistralai/mistralai", () => ({
  Mistral: jest.fn().mockImplementation(() => ({
    chat: { complete: mockMistralComplete },
  })),
}));

jest.mock("@google/genai", () => ({
  GoogleGenAI: jest.fn().mockImplementation(() => ({
    models: { generateContent: mockGenerateContent },
  })),
}));

jest.mock("ollama", () => ({
  Ollama: jest.fn().mockImplementation(() => ({
    chat: mockOllamaChat,
    list: mockOllamaList,
    pull: jest.fn(),
  })),
}));

import { OpenAILLM } from "../src/llms/openai";
import { OpenAIStructuredLLM } from "../src/llms/openai_structured";
import { AzureOpenAILLM } from "../src/llms/azure";
import { GroqLLM } from "../src/llms/groq";
import { MistralLLM } from "../src/llms/mistral";
import { GoogleLLM } from "../src/llms/google";
import { OllamaLLM } from "../src/llms/ollama";
import { XAILLM } from "../src/llms/xai";
import { isReasoningModel, openAiSamplingParams } from "../src/llms/base";

const okCompletion = {
  choices: [
    { message: { content: "ok", role: "assistant", tool_calls: null } },
  ],
};

const SAMPLING_CONFIG = {
  apiKey: "test-key",
  model: "gpt-4.1-mini",
  temperature: 0.2,
  topP: 0.9,
  maxTokens: 256,
};

describe("openAiSamplingParams", () => {
  it("maps config values to OpenAI wire names", () => {
    expect(openAiSamplingParams(SAMPLING_CONFIG, "gpt-4.1-mini")).toEqual({
      temperature: 0.2,
      top_p: 0.9,
      max_tokens: 256,
    });
  });

  it("uses max_completion_tokens for GPT-5.X dot variants", () => {
    // Bare gpt-5/gpt-6 names are reasoning models and drop all sampling
    // params; dot-separated gpt-5.X variants still accept them but require
    // max_completion_tokens instead of max_tokens.
    for (const model of [
      "gpt-5.4-mini",
      "gpt-5.4-nano",
      "openai/gpt-5.4-nano",
    ]) {
      expect(openAiSamplingParams({ maxTokens: 10 }, model)).toEqual({
        max_completion_tokens: 10,
      });
    }
  });

  it("drops sampling params for reasoning models", () => {
    for (const model of [
      "o1",
      "o1-preview",
      "o3-mini",
      "o3-2025-04-16",
      "gpt-5",
      "gpt-5o",
      "gpt-5-mini",
      "gpt-6",
      "gpt-6.1-terra",
      "openai/o3",
    ]) {
      expect(openAiSamplingParams(SAMPLING_CONFIG, model)).toEqual({});
    }
  });

  it("keeps sampling params for gpt-5.X dot variants", () => {
    expect(openAiSamplingParams(SAMPLING_CONFIG, "gpt-5.4-mini")).toMatchObject(
      { temperature: 0.2, max_completion_tokens: 256 },
    );
  });

  it("honors the isReasoningModel override in both directions", () => {
    expect(
      openAiSamplingParams(
        { ...SAMPLING_CONFIG, isReasoningModel: true },
        "gpt-4.1-mini",
      ),
    ).toEqual({});
    expect(
      openAiSamplingParams(
        { ...SAMPLING_CONFIG, isReasoningModel: false },
        "o3-mini",
      ),
    ).toMatchObject({ temperature: 0.2 });
  });

  it("omits unset values", () => {
    expect(openAiSamplingParams({ model: "gpt-4.1" }, "gpt-4.1")).toEqual({});
    expect(openAiSamplingParams({ temperature: 0.5 }, "gpt-4.1")).toEqual({
      temperature: 0.5,
    });
  });
});

describe("isReasoningModel", () => {
  it("classifies by name and explicit config", () => {
    expect(isReasoningModel("o3-mini")).toBe(true);
    expect(isReasoningModel("gpt-4.1")).toBe(false);
    expect(isReasoningModel(undefined)).toBe(false);
    expect(
      isReasoningModel("custom-deployment", { isReasoningModel: true }),
    ).toBe(true);
  });
});

describe("OpenAI-compatible bindings forward sampling params", () => {
  beforeEach(() => {
    mockCreate.mockReset().mockResolvedValue(okCompletion);
    mockStructuredCreate.mockReset();
    mockAzureCreate.mockReset().mockResolvedValue(okCompletion);
    mockGroqCreate.mockReset().mockResolvedValue(okCompletion);
  });

  const messages = [{ role: "user" as const, content: "Hi" }];

  it("OpenAILLM.generateResponse and generateChat", async () => {
    const llm = new OpenAILLM(SAMPLING_CONFIG);
    await llm.generateResponse(messages);
    await llm.generateChat(messages);
    for (const call of mockCreate.mock.calls) {
      expect(call[0]).toMatchObject({
        temperature: 0.2,
        top_p: 0.9,
        max_tokens: 256,
      });
    }
  });

  it("OpenAILLM drops params for reasoning models", async () => {
    const llm = new OpenAILLM({ ...SAMPLING_CONFIG, model: "o3-mini" });
    await llm.generateChat(messages);
    const body = mockCreate.mock.calls[0][0];
    expect(body.temperature).toBeUndefined();
    expect(body.top_p).toBeUndefined();
    expect(body.max_tokens).toBeUndefined();
    expect(body.max_completion_tokens).toBeUndefined();
  });

  it("OpenAILLM uses max_completion_tokens for GPT-5/6", async () => {
    const llm = new OpenAILLM({ ...SAMPLING_CONFIG, model: "gpt-5.4-mini" });
    await llm.generateChat(messages);
    const body = mockCreate.mock.calls[0][0];
    expect(body.max_completion_tokens).toBe(256);
    expect(body.max_tokens).toBeUndefined();
    expect(body.temperature).toBe(0.2);
  });

  it("default gpt-6-luna model is treated as reasoning", async () => {
    const llm = new OpenAILLM({
      apiKey: "k",
      temperature: 0.2,
      maxTokens: 100,
    });
    await llm.generateChat(messages);
    const body = mockCreate.mock.calls[0][0];
    expect(body.temperature).toBeUndefined();
    expect(body.max_completion_tokens).toBeUndefined();
  });

  it("OpenAIStructuredLLM forwards params", async () => {
    mockCreate.mockResolvedValue(okCompletion);
    const llm = new OpenAIStructuredLLM(SAMPLING_CONFIG);
    await llm.generateResponse(messages);
    await llm.generateChat(messages);
    for (const call of mockCreate.mock.calls) {
      expect(call[0]).toMatchObject({
        temperature: 0.2,
        top_p: 0.9,
        max_tokens: 256,
      });
    }
  });

  it("AzureOpenAILLM forwards params", async () => {
    const llm = new AzureOpenAILLM({
      ...SAMPLING_CONFIG,
      modelProperties: { endpoint: "https://example.openai.azure.com" },
    });
    await llm.generateResponse(messages);
    await llm.generateChat(messages);
    for (const call of mockAzureCreate.mock.calls) {
      expect(call[0]).toMatchObject({
        temperature: 0.2,
        top_p: 0.9,
        max_tokens: 256,
      });
    }
  });

  it("GroqLLM forwards params", async () => {
    const llm = new GroqLLM(SAMPLING_CONFIG);
    await llm.generateResponse(messages);
    await llm.generateChat(messages);
    for (const call of mockGroqCreate.mock.calls) {
      expect(call[0]).toMatchObject({
        temperature: 0.2,
        top_p: 0.9,
        max_tokens: 256,
      });
    }
  });

  it("XAILLM inherits the params through OpenAILLM", async () => {
    const llm = new XAILLM({
      ...SAMPLING_CONFIG,
      apiKey: "xai-key",
      model: "grok-4.3",
    });
    await llm.generateChat(messages);
    expect(mockCreate.mock.calls[0][0]).toMatchObject({
      temperature: 0.2,
      top_p: 0.9,
      max_tokens: 256,
    });
  });
});

describe("provider-specific parameter names", () => {
  const messages = [{ role: "user" as const, content: "Hi" }];

  beforeEach(() => {
    mockMistralComplete.mockReset().mockResolvedValue({
      choices: [{ message: { content: "ok", role: "assistant" } }],
    });
    mockGenerateContent.mockReset().mockResolvedValue({
      text: "ok",
      candidates: [{ content: { role: "model", parts: [{ text: "ok" }] } }],
    });
    mockOllamaList.mockReset().mockResolvedValue({
      models: [{ name: "llama3.1:8b" }],
    });
    mockOllamaChat.mockReset().mockResolvedValue({
      message: { content: "ok", role: "assistant" },
    });
  });

  it("MistralLLM sends camelCase params", async () => {
    const llm = new MistralLLM(SAMPLING_CONFIG);
    await llm.generateResponse(messages);
    await llm.generateChat(messages);
    for (const call of mockMistralComplete.mock.calls) {
      expect(call[0]).toMatchObject({
        temperature: 0.2,
        topP: 0.9,
        maxTokens: 256,
      });
    }
  });

  it("GoogleLLM sends generationConfig params", async () => {
    const llm = new GoogleLLM(SAMPLING_CONFIG);
    await llm.generateResponse(messages);
    await llm.generateChat(messages);
    for (const call of mockGenerateContent.mock.calls) {
      expect(call[0].config).toMatchObject({
        temperature: 0.2,
        topP: 0.9,
        maxOutputTokens: 256,
      });
    }
  });

  it("OllamaLLM sends options params", async () => {
    const llm = new OllamaLLM(SAMPLING_CONFIG);
    await llm.generateResponse(messages);
    await llm.generateChat(messages);
    for (const call of mockOllamaChat.mock.calls) {
      expect(call[0].options).toEqual({
        temperature: 0.2,
        num_predict: 256,
        top_p: 0.9,
      });
    }
  });

  it("OllamaLLM omits options when nothing is configured", async () => {
    const llm = new OllamaLLM({ apiKey: "k", model: "llama3.1:8b" });
    await llm.generateChat(messages);
    expect(mockOllamaChat.mock.calls[0][0].options).toBeUndefined();
  });
});
