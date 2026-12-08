import React from "react";
import { CheckCircle2, KeyRound, Server, ShieldCheck, X } from "lucide-react";
import { HealthResponse, LLMConfig, LLMProviderType } from "../types";

interface Props {
  open: boolean;
  onClose: () => void;
  llmConfig: LLMConfig;
  onChangeLlmConfig: (next: LLMConfig) => void;
  embeddingMode: string;
  onChangeEmbeddingMode: (mode: string) => void;
  health: HealthResponse | null;
  onRefreshHealth?: () => void;
}

const PROVIDER_DEFAULTS: Record<LLMProviderType, string> = {
  openai: "gpt-4o-mini",
  gemini: "gemini-3.5-flash-lite",
  anthropic: "claude-3-5-sonnet-latest",
  ollama: "llama3.1",
  openai_compatible: "llama-3.3-70b-versatile",
};

const PROVIDER_MODELS: Record<LLMProviderType, string[]> = {
  openai: ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini", "gpt-4.1"],
  gemini: ["gemini-3.5-flash-lite"],
  anthropic: ["claude-3-5-sonnet-latest", "claude-3-5-haiku-latest"],
  ollama: ["llama3.1", "qwen2.5", "mistral"],
  openai_compatible: ["llama-3.3-70b-versatile", "mixtral-8x7b-32768"],
};

const PROVIDER_ENV_NAME: Record<LLMProviderType, string> = {
  openai: "OPENAI_API_KEY",
  gemini: "GEMINI_API_KEY",
  anthropic: "ANTHROPIC_API_KEY",
  openai_compatible: "OPENAI_COMPATIBLE_API_KEY",
  ollama: "OLLAMA_BASE_URL",
};

export const ConfigDrawer: React.FC<Props> = ({
  open,
  onClose,
  llmConfig,
  onChangeLlmConfig,
  embeddingMode,
  onChangeEmbeddingMode,
  health,
  onRefreshHealth,
}) => {
  if (!open) return null;

  const serverConfigured = Boolean(health?.configured_providers?.[llmConfig.provider]);
  const presetModels = PROVIDER_MODELS[llmConfig.provider] || [];
  const envVarName = PROVIDER_ENV_NAME[llmConfig.provider];

  const handleSave = () => {
    onRefreshHealth?.();
    onClose();
  };

  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-slate-900/40 backdrop-blur-xs">
      <div className="flex h-full w-full max-w-md flex-col bg-white shadow-2xl">
        <div className="flex items-center justify-between border-b border-slate-200 px-6 py-4">
          <div className="flex items-center gap-2">
            <KeyRound className="h-5 w-5 text-blue-700" />
            <h2 className="text-base font-semibold text-slate-900">LLM &amp; NLP Engine Settings</h2>
          </div>
          <button
            onClick={onClose}
            className="rounded-lg p-1.5 text-slate-500 hover:bg-slate-100 hover:text-slate-800"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <div className="flex-1 space-y-5 overflow-y-auto p-6">
          <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5 text-xs text-slate-600">
            <div className="flex items-center gap-1.5 font-semibold text-slate-800">
              <ShieldCheck className="h-4 w-4 text-emerald-600" />
              Server-Side Key Security
            </div>
            <p className="mt-1">
              API keys are managed strictly on the backend via environment variables (such as{" "}
              <code className="font-mono">OPENAI_API_KEY</code>) and are never stored in or sent
              from the browser.
            </p>
          </div>

          <div>
            <label className="mb-1.5 block text-xs font-semibold uppercase tracking-wider text-slate-600">
              LLM Provider
            </label>
            <select
              value={llmConfig.provider}
              onChange={(e) => {
                const p = e.target.value as LLMProviderType;
                onChangeLlmConfig({
                  ...llmConfig,
                  provider: p,
                  model: PROVIDER_DEFAULTS[p],
                });
              }}
              className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-blue-600 focus:outline-none"
            >
              <option value="openai">OpenAI API</option>
              <option value="gemini">Google Gemini API</option>
              <option value="anthropic">Anthropic Claude API</option>
              <option value="openai_compatible">OpenAI-Compatible (Groq, OpenRouter, vLLM)</option>
              <option value="ollama">Local Ollama</option>
            </select>
            <div className="mt-2 flex items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-2 text-xs">
              {serverConfigured ? (
                <>
                  <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-emerald-600" />
                  <span className="text-emerald-800">
                    Server-side key configured (<code className="font-mono">{envVarName}</code>)
                  </span>
                </>
              ) : (
                <>
                  <Server className="h-3.5 w-3.5 shrink-0 text-amber-600" />
                  <span className="text-amber-800">
                    Not configured on server — set{" "}
                    <code className="font-mono">{envVarName}</code> in backend environment
                  </span>
                </>
              )}
            </div>
          </div>

          <div>
            <label className="mb-1.5 block text-xs font-semibold uppercase tracking-wider text-slate-600">
              Model ID
            </label>
            <input
              type="text"
              value={llmConfig.model}
              onChange={(e) => onChangeLlmConfig({ ...llmConfig, model: e.target.value })}
              placeholder={PROVIDER_DEFAULTS[llmConfig.provider]}
              className="w-full rounded-lg border border-slate-300 px-3 py-2 font-mono text-sm text-slate-900 focus:border-blue-600 focus:outline-none"
            />
            {presetModels.length > 0 && (
              <div className="mt-2 flex flex-wrap gap-1.5">
                {presetModels.map((m) => (
                  <button
                    key={m}
                    type="button"
                    onClick={() => onChangeLlmConfig({ ...llmConfig, model: m })}
                    className={`rounded-md border px-2 py-0.5 font-mono text-[11px] transition ${
                      llmConfig.model === m
                        ? "border-slate-900 bg-slate-900 text-white"
                        : "border-slate-200 bg-slate-50 text-slate-600 hover:bg-slate-100"
                    }`}
                  >
                    {m}
                  </button>
                ))}
              </div>
            )}
          </div>

          {(llmConfig.provider === "ollama" || llmConfig.provider === "openai_compatible") && (
            <div>
              <label className="mb-1.5 block text-xs font-semibold uppercase tracking-wider text-slate-600">
                Base URL
              </label>
              <input
                type="text"
                value={llmConfig.base_url || ""}
                onChange={(e) => onChangeLlmConfig({ ...llmConfig, base_url: e.target.value })}
                placeholder={
                  llmConfig.provider === "ollama"
                    ? "http://localhost:11434"
                    : "https://api.groq.com/openai/v1"
                }
                className="w-full rounded-lg border border-slate-300 px-3 py-2 font-mono text-sm text-slate-900 focus:border-blue-600 focus:outline-none"
              />
            </div>
          )}

          <div>
            <label className="mb-1.5 block text-xs font-semibold uppercase tracking-wider text-slate-600">
              Vector Embedding Backend (FAISS)
            </label>
            <select
              value={embeddingMode}
              onChange={(e) => onChangeEmbeddingMode(e.target.value)}
              className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-blue-600 focus:outline-none"
            >
              <option value="tfidf_faiss">Fast Local TF-IDF + SVD + FAISS (Zero download)</option>
              <option value="openai">OpenAI Embeddings (text-embedding-3-small + FAISS)</option>
              <option value="gemini">Gemini Text Embeddings (text-embedding-004 + FAISS)</option>
              <option value="sentence_transformers">
                Local SentenceTransformers / SciBERT (requires sentence-transformers installed)
              </option>
            </select>
          </div>

          <div>
            <label className="mb-1.5 flex items-center justify-between text-xs font-semibold uppercase tracking-wider text-slate-600">
              <span>Temperature</span>
              <span className="font-mono text-slate-900">{llmConfig.temperature.toFixed(1)}</span>
            </label>
            <input
              type="range"
              min="0"
              max="0.7"
              step="0.1"
              value={llmConfig.temperature}
              onChange={(e) =>
                onChangeLlmConfig({ ...llmConfig, temperature: parseFloat(e.target.value) })
              }
              className="w-full accent-blue-700"
            />
          </div>

          <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5 text-xs">
            <label className="flex cursor-pointer items-center justify-between gap-2 font-semibold text-slate-800">
              <span>Controlled Fallback on Transient Failures</span>
              <input
                type="checkbox"
                checked={Boolean(llmConfig.fallback_enabled)}
                onChange={(e) =>
                  onChangeLlmConfig({
                    ...llmConfig,
                    fallback_enabled: e.target.checked,
                    fallback_provider:
                      llmConfig.fallback_provider ||
                      (llmConfig.provider === "gemini" ? "openai" : "gemini"),
                    fallback_model:
                      llmConfig.fallback_model ||
                      PROVIDER_DEFAULTS[llmConfig.provider === "gemini" ? "openai" : "gemini"],
                  })
                }
                className="h-4 w-4 accent-blue-700"
              />
            </label>
            <p className="mt-1 text-[11px] text-slate-500">
              Disabled by default. When enabled, transient 429/503/timeout failures after retries fall back only if the target provider key is configured on the backend.
            </p>
            {llmConfig.fallback_enabled && (
              <div className="mt-2.5 space-y-2">
                <select
                  value={llmConfig.fallback_provider || "openai"}
                  onChange={(e) => {
                    const fp = e.target.value as LLMProviderType;
                    onChangeLlmConfig({
                      ...llmConfig,
                      fallback_provider: fp,
                      fallback_model: PROVIDER_DEFAULTS[fp],
                    });
                  }}
                  className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-900"
                >
                  <option value="openai">OpenAI API</option>
                  <option value="gemini">Google Gemini API</option>
                  <option value="anthropic">Anthropic Claude API</option>
                  <option value="openai_compatible">OpenAI-Compatible</option>
                  <option value="ollama">Local Ollama</option>
                </select>
                <input
                  type="text"
                  value={llmConfig.fallback_model || ""}
                  onChange={(e) =>
                    onChangeLlmConfig({ ...llmConfig, fallback_model: e.target.value })
                  }
                  placeholder="Fallback Model ID"
                  className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs text-slate-900"
                />
              </div>
            )}
          </div>
        </div>

        <div className="border-t border-slate-200 px-6 py-4">
          <button
            onClick={handleSave}
            className="w-full rounded-lg bg-slate-900 px-4 py-2.5 text-sm font-semibold text-white hover:bg-slate-800"
          >
            Save &amp; Apply Settings
          </button>
        </div>
      </div>
    </div>
  );
};
