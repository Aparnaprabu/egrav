import assert from "node:assert/strict";
import test from "node:test";
import {
  DEFAULT_FALLBACK_LLM_CONFIG,
  readSavedLlmConfig,
  resolveLlmConfigFromHealth,
} from "../src/llmConfig.ts";

test("fresh browser session adopts backend health default provider and model", () => {
  const initial = readSavedLlmConfig(null);
  assert.equal(initial.hasSaved, false);

  const resolved = resolveLlmConfigFromHealth(
    initial.config,
    {
      default_provider: "gemini",
      default_model: "gemini-3.5-flash-lite",
    },
    initial.hasSaved
  );

  assert.equal(resolved.provider, "gemini");
  assert.equal(resolved.model, "gemini-3.5-flash-lite");
});

test("fresh browser session dynamically tracks non-hardcoded backend provider", () => {
  const initial = readSavedLlmConfig(null);
  const resolved = resolveLlmConfigFromHealth(
    initial.config,
    {
      default_provider: "anthropic",
      default_model: "claude-3-5-sonnet-latest",
    },
    initial.hasSaved
  );

  assert.equal(resolved.provider, "anthropic");
  assert.equal(resolved.model, "claude-3-5-sonnet-latest");
});

test("explicitly saved user configuration overrides backend default provider", () => {
  const saved = JSON.stringify({
    provider: "openai",
    model: "gpt-4o",
    base_url: "",
    temperature: 0.1,
    fallback_enabled: false,
  });
  const initial = readSavedLlmConfig(saved);
  assert.equal(initial.hasSaved, true);

  const resolved = resolveLlmConfigFromHealth(
    initial.config,
    {
      default_provider: "gemini",
      default_model: "gemini-3.5-flash-lite",
    },
    initial.hasSaved
  );

  assert.equal(resolved.provider, "openai");
  assert.equal(resolved.model, "gpt-4o");
});

test("health endpoint failure or null response leaves fallback configuration safe", () => {
  const initial = readSavedLlmConfig(null);
  const onNull = resolveLlmConfigFromHealth(initial.config, null, initial.hasSaved);
  const onUndefined = resolveLlmConfigFromHealth(initial.config, undefined, initial.hasSaved);

  assert.deepEqual(onNull, DEFAULT_FALLBACK_LLM_CONFIG);
  assert.deepEqual(onUndefined, DEFAULT_FALLBACK_LLM_CONFIG);
});

test("legacy gemini-2.5-flash saved config continues migrating cleanly", () => {
  const legacySaved = JSON.stringify({
    provider: "gemini",
    model: "gemini-2.5-flash",
    temperature: 0.2,
  });
  const initial = readSavedLlmConfig(legacySaved);
  assert.equal(initial.hasSaved, true);
  assert.equal(initial.config.provider, "gemini");
  assert.equal(initial.config.model, "gemini-3.5-flash-lite");
});
