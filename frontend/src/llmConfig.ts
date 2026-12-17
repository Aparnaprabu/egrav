import type { HealthResponse, LLMConfig, LLMProviderType } from "./types.ts";

const VALID_PROVIDERS = new Set<LLMProviderType>([
  "gemini",
  "openai",
  "anthropic",
  "ollama",
  "openai_compatible",
]);

export const DEFAULT_FALLBACK_LLM_CONFIG: LLMConfig = {
  provider: "openai",
  model: "gpt-4o-mini",
  base_url: "",
  temperature: 0.2,
  fallback_enabled: false,
};

export interface SavedLlmConfigResult {
  config: LLMConfig;
  hasSaved: boolean;
}

export function readSavedLlmConfig(rawSaved: string | null): SavedLlmConfigResult {
  if (!rawSaved) {
    return { config: { ...DEFAULT_FALLBACK_LLM_CONFIG }, hasSaved: false };
  }
  try {
    const parsed = JSON.parse(rawSaved) as Record<string, unknown>;
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      return { config: { ...DEFAULT_FALLBACK_LLM_CONFIG }, hasSaved: false };
    }
    const rawProvider = parsed.provider;
    const provider: LLMProviderType =
      typeof rawProvider === "string" && VALID_PROVIDERS.has(rawProvider as LLMProviderType)
        ? (rawProvider as LLMProviderType)
        : DEFAULT_FALLBACK_LLM_CONFIG.provider;
    let model =
      typeof parsed.model === "string" && parsed.model
        ? parsed.model
        : DEFAULT_FALLBACK_LLM_CONFIG.model;
    if (provider === "gemini" && model === "gemini-2.5-flash") {
      model = "gemini-3.5-flash-lite";
    }
    return {
      hasSaved: true,
      config: {
        provider,
        model,
        base_url: typeof parsed.base_url === "string" ? parsed.base_url : "",
        temperature: typeof parsed.temperature === "number" ? parsed.temperature : 0.2,
        fallback_enabled: Boolean(parsed.fallback_enabled),
        fallback_provider:
          typeof parsed.fallback_provider === "string" && parsed.fallback_provider
            ? (parsed.fallback_provider as LLMConfig["fallback_provider"])
            : undefined,
        fallback_model: typeof parsed.fallback_model === "string" ? parsed.fallback_model : undefined,
      },
    };
  } catch {
    return { config: { ...DEFAULT_FALLBACK_LLM_CONFIG }, hasSaved: false };
  }
}

export function resolveLlmConfigFromHealth(
  current: LLMConfig,
  health: Pick<HealthResponse, "default_provider" | "default_model"> | null | undefined,
  hasSavedUserConfig: boolean
): LLMConfig {
  if (hasSavedUserConfig || !health) {
    return current;
  }
  const candidateProvider = health.default_provider;
  if (
    typeof candidateProvider !== "string" ||
    !VALID_PROVIDERS.has(candidateProvider as LLMProviderType)
  ) {
    return current;
  }
  const nextProvider = candidateProvider as LLMProviderType;
  const rawModel = typeof health.default_model === "string" ? health.default_model.trim() : "";
  const nextModel = rawModel || current.model;
  if (nextProvider === current.provider && nextModel === current.model) {
    return current;
  }
  return {
    ...current,
    provider: nextProvider,
    model: nextModel,
  };
}

export function serializeLlmConfig(llmConfig: LLMConfig): string {
  const safeConfig: LLMConfig = {
    provider: llmConfig.provider,
    model: llmConfig.model,
    base_url: llmConfig.base_url || "",
    temperature: llmConfig.temperature,
    fallback_enabled: Boolean(llmConfig.fallback_enabled),
    fallback_provider: llmConfig.fallback_provider,
    fallback_model: llmConfig.fallback_model,
  };
  return JSON.stringify(safeConfig);
}
