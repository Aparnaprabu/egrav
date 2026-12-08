from __future__ import annotations

import asyncio
import json
import logging
import random
import re
from typing import Any, Awaitable, Callable, Dict, List, Optional

import httpx

from app.config import settings
from app.schemas import LLMConfig

logger = logging.getLogger("egrav.llm")

MAX_ATTEMPTS = 3
BASE_BACKOFF_SECONDS = 1.5

RetryTelemetryFn = Callable[[str], Awaitable[None]]


class LLMConfigurationError(RuntimeError):
    """Raised when no valid server-side LLM API key or endpoint is configured."""


class LLMAuthenticationError(LLMConfigurationError):
    """Raised when the upstream provider rejects the configured server-side API key."""


class LLMProviderError(RuntimeError):
    """Raised when the upstream LLM provider fails (e.g., quota exhausted, 4xx/5xx, network)."""


PROVIDER_ENV_VAR = {
    "openai": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "openai_compatible": "OPENAI_COMPATIBLE_API_KEY",
}

DEFAULT_PROVIDER_MODEL = {
    "openai": "gpt-4o-mini",
    "gemini": "gemini-3.5-flash-lite",
    "anthropic": "claude-3-5-sonnet-latest",
    "ollama": "llama3.1",
    "openai_compatible": "llama-3.3-70b-versatile",
}


def compute_backoff_with_jitter(attempt_index: int) -> float:
    """Exponential backoff (attempt_index=0 -> ~1.5s, 1 -> ~3.0s) plus random jitter."""
    base = BASE_BACKOFF_SECONDS * (2**attempt_index)
    jitter = random.uniform(0.15, 0.75)
    return round(base + jitter, 2)


def _is_permanent_quota_error(error_text: str) -> bool:
    lower = error_text.lower()
    if any(tok in lower for tok in ("insufficient_quota", "billing", "limit: 0", "free_tier_requests")):
        return True
    if "quota" in lower and "exceeded" in lower and "per minute" not in lower and "rate" not in lower:
        return True
    return False


def _extract_error_detail(resp: httpx.Response) -> str:
    raw = resp.text[:500]
    try:
        data = resp.json()
        if isinstance(data, dict):
            err = data.get("error")
            if isinstance(err, dict):
                status = err.get("status")
                msg = err.get("message")
                if status and msg:
                    return f"{status}: {msg}"
                if msg:
                    return str(msg)
    except Exception:
        pass
    return raw


class LLMClient:
    def __init__(
        self,
        config: Optional[LLMConfig] = None,
        on_retry: Optional[RetryTelemetryFn] = None,
    ) -> None:
        self.provider = (config.provider if config else settings.llm_provider).lower()
        if config and config.model:
            self.model = config.model.strip()
        elif self.provider == settings.llm_provider.lower():
            self.model = settings.llm_model
        else:
            self.model = DEFAULT_PROVIDER_MODEL.get(self.provider, settings.llm_model)
        self.temperature = config.temperature if config else 0.2
        self.base_url = (config.base_url if config and config.base_url else "").strip()
        self.on_retry = on_retry

        # API keys are strictly loaded from server-side environment variables only.
        self.api_key = ""
        if self.provider == "openai":
            self.api_key = settings.openai_api_key
        elif self.provider == "gemini":
            self.api_key = settings.gemini_api_key
        elif self.provider == "anthropic":
            self.api_key = settings.anthropic_api_key
        elif self.provider == "openai_compatible":
            self.api_key = settings.openai_compatible_api_key

        if not self.base_url:
            if self.provider == "ollama":
                self.base_url = settings.ollama_base_url or "http://localhost:11434"
            elif self.provider == "openai_compatible":
                self.base_url = settings.openai_compatible_base_url

    def _mask_secret(self, text: str) -> str:
        if self.api_key and self.api_key in text:
            return text.replace(self.api_key, "[REDACTED]")
        return text

    async def _emit_telemetry(self, message: str) -> None:
        safe_msg = self._mask_secret(message)
        logger.warning(safe_msg)
        if self.on_retry:
            try:
                await self.on_retry(safe_msg)
            except Exception:
                pass

    def validate_config(self) -> None:
        if self.provider in {"gemini", "openai", "anthropic"} and not self.api_key:
            env_name = PROVIDER_ENV_VAR[self.provider]
            raise LLMConfigurationError(
                f"Server-side API key missing for '{self.provider}'. "
                f"Set the {env_name} environment variable on the backend (e.g., in .env or Render Dashboard)."
            )
        if self.provider == "openai_compatible" and (not self.base_url or not self.api_key):
            raise LLMConfigurationError(
                "Both base_url and server-side OPENAI_COMPATIBLE_API_KEY are required for 'openai_compatible'."
            )

    async def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        json_mode: bool = False,
        max_tokens: int = 4096,
    ) -> str:
        self.validate_config()

        try:
            if self.provider == "gemini":
                return await self._call_gemini(system_prompt, user_prompt, json_mode, max_tokens)
            if self.provider in {"openai", "openai_compatible"}:
                return await self._call_openai_compat(
                    system_prompt, user_prompt, json_mode, max_tokens
                )
            if self.provider == "anthropic":
                return await self._call_anthropic(system_prompt, user_prompt, max_tokens)
            if self.provider == "ollama":
                return await self._call_ollama(system_prompt, user_prompt, json_mode)
        except httpx.HTTPError as exc:
            raise LLMProviderError(
                f"Upstream {self.provider} HTTP error: {self._mask_secret(str(exc))}"
            ) from exc

        raise LLMConfigurationError(f"Unsupported LLM provider: {self.provider}")

    async def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 4096,
    ) -> Any:
        raw = await self.complete(
            system_prompt=system_prompt,
            user_prompt=user_prompt + "\n\nRespond ONLY with valid JSON.",
            json_mode=True,
            max_tokens=max_tokens,
        )
        return extract_json(raw)

    async def _call_gemini(
        self, system_prompt: str, user_prompt: str, json_mode: bool, max_tokens: int
    ) -> str:
        model = (self.model or "gemini-3.5-flash-lite").removeprefix("models/")
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent"
        )
        generation_config: Dict[str, Any] = {
            "temperature": self.temperature,
            "maxOutputTokens": max_tokens,
        }
        if json_mode:
            generation_config["responseMimeType"] = "application/json"

        payload: Dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": generation_config,
        }
        headers = {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}

        async with httpx.AsyncClient(timeout=120.0) as client:
            for attempt in range(MAX_ATTEMPTS):
                try:
                    resp = await client.post(url, headers=headers, json=payload)
                except httpx.TimeoutException as exc:
                    if attempt < MAX_ATTEMPTS - 1:
                        delay = compute_backoff_with_jitter(attempt)
                        await self._emit_telemetry(
                            f"Gemini request timeout on '{model}' (attempt {attempt + 1}/{MAX_ATTEMPTS}); retrying in {delay}s..."
                        )
                        await asyncio.sleep(delay)
                        continue
                    msg = f"Gemini request timed out after {MAX_ATTEMPTS} attempts on '{model}': {exc}"
                    await self._emit_telemetry(msg)
                    raise LLMProviderError(msg) from exc

                # Permanent auth errors: never retry
                if resp.status_code in {401, 403}:
                    raise LLMAuthenticationError(
                        f"Gemini authentication failed ({resp.status_code}). Check GEMINI_API_KEY on the backend."
                    )

                detail = self._mask_secret(_extract_error_detail(resp))

                # Transient 503 or non-quota 429: exponential backoff + jitter up to MAX_ATTEMPTS
                if resp.status_code in {429, 503}:
                    if resp.status_code == 429 and _is_permanent_quota_error(detail):
                        msg = f"Gemini quota exhausted (429): {detail}"
                        await self._emit_telemetry(msg)
                        raise LLMProviderError(msg)

                    if attempt < MAX_ATTEMPTS - 1:
                        delay = compute_backoff_with_jitter(attempt)
                        await self._emit_telemetry(
                            f"Gemini transient {resp.status_code} on '{model}' ({detail[:120]}) — "
                            f"attempt {attempt + 1}/{MAX_ATTEMPTS}, retrying in {delay}s..."
                        )
                        await asyncio.sleep(delay)
                        continue

                    msg = (
                        f"Gemini API failed after {MAX_ATTEMPTS} attempts ({resp.status_code}) "
                        f"on '{model}': {detail}"
                    )
                    await self._emit_telemetry(msg)
                    raise LLMProviderError(msg)

                # Other 4xx/5xx permanent/unexpected errors: do not retry
                if resp.status_code >= 400:
                    raise LLMProviderError(f"Gemini API error ({resp.status_code}): {detail}")

                data = resp.json()
                candidates = data.get("candidates", [])
                if not candidates:
                    raise LLMProviderError(f"Gemini returned empty candidates: {data}")
                parts = candidates[0].get("content", {}).get("parts", [])
                return "".join(p.get("text", "") for p in parts)

        raise LLMProviderError(f"Gemini request failed after {MAX_ATTEMPTS} attempts.")

    async def _call_openai_compat(
        self, system_prompt: str, user_prompt: str, json_mode: bool, max_tokens: int
    ) -> str:
        base = (self.base_url or "https://api.openai.com/v1").rstrip("/")
        url = f"{base}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload: Dict[str, Any] = {
            "model": self.model or "gpt-4o-mini",
            "temperature": self.temperature,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        async with httpx.AsyncClient(timeout=120.0) as client:
            for attempt in range(MAX_ATTEMPTS):
                resp = await client.post(url, headers=headers, json=payload)
                if resp.status_code in {401, 403}:
                    raise LLMAuthenticationError(
                        f"OpenAI authentication failed ({resp.status_code}). Verify OPENAI_API_KEY in backend/.env or environment variables."
                    )
                detail = self._mask_secret(_extract_error_detail(resp))
                if resp.status_code in {429, 503}:
                    if resp.status_code == 429 and _is_permanent_quota_error(detail):
                        raise LLMProviderError(f"OpenAI API rate/quota error (429): {detail}")
                    if attempt < MAX_ATTEMPTS - 1:
                        delay = compute_backoff_with_jitter(attempt)
                        await self._emit_telemetry(
                            f"OpenAI transient {resp.status_code} on '{self.model}' — "
                            f"attempt {attempt + 1}/{MAX_ATTEMPTS}, retrying in {delay}s..."
                        )
                        await asyncio.sleep(delay)
                        continue
                    msg = f"OpenAI API failed after {MAX_ATTEMPTS} attempts ({resp.status_code}): {detail}"
                    await self._emit_telemetry(msg)
                    raise LLMProviderError(msg)
                if resp.status_code >= 400:
                    raise LLMProviderError(f"OpenAI API error ({resp.status_code}): {detail}")
                data = resp.json()
                return data["choices"][0]["message"]["content"]
        raise LLMProviderError(f"OpenAI request failed after {MAX_ATTEMPTS} attempts.")

    async def _call_anthropic(
        self, system_prompt: str, user_prompt: str, max_tokens: int
    ) -> str:
        url = "https://api.anthropic.com/v1/messages"
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model or "claude-3-5-sonnet-latest",
            "max_tokens": max_tokens,
            "temperature": self.temperature,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.post(url, headers=headers, json=payload)
            if resp.status_code in {401, 403}:
                raise LLMAuthenticationError(
                    f"Anthropic authentication failed ({resp.status_code}). Check ANTHROPIC_API_KEY on the backend."
                )
            if resp.status_code >= 400:
                raise LLMProviderError(
                    f"Anthropic API error ({resp.status_code}): {self._mask_secret(resp.text[:500])}"
                )
            data = resp.json()
        blocks = data.get("content", [])
        return "".join(b.get("text", "") for b in blocks if b.get("type") == "text")

    async def _call_ollama(self, system_prompt: str, user_prompt: str, json_mode: bool) -> str:
        base = (self.base_url or "http://localhost:11434").rstrip("/")
        url = f"{base}/api/chat"
        payload: Dict[str, Any] = {
            "model": self.model or "llama3.1",
            "stream": False,
            "options": {"temperature": self.temperature},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode:
            payload["format"] = "json"
        async with httpx.AsyncClient(timeout=180.0) as client:
            resp = await client.post(url, json=payload)
            if resp.status_code >= 400:
                raise LLMProviderError(f"Ollama API error ({resp.status_code}): {resp.text[:500]}")
            data = resp.json()
        return data.get("message", {}).get("content", "")

    async def embed_texts(self, texts: List[str]) -> Optional[List[List[float]]]:
        """Optional API embedding support when embedding_mode uses Gemini or OpenAI."""
        if not texts:
            return []
        if self.provider == "gemini" and self.api_key:
            url = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                "text-embedding-004:batchEmbedContents"
            )
            requests = [
                {
                    "model": "models/text-embedding-004",
                    "content": {"parts": [{"text": t[:4000]}]},
                }
                for t in texts
            ]
            headers = {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}
            async with httpx.AsyncClient(timeout=60.0) as client:
                resp = await client.post(url, headers=headers, json={"requests": requests})
                if resp.status_code == 200:
                    embs = resp.json().get("embeddings", [])
                    return [e["values"] for e in embs]
        elif self.provider in {"openai", "openai_compatible"} and self.api_key:
            base = (self.base_url or "https://api.openai.com/v1").rstrip("/")
            headers = {"Authorization": f"Bearer {self.api_key}"}
            async with httpx.AsyncClient(timeout=60.0) as client:
                resp = await client.post(
                    f"{base}/embeddings",
                    headers=headers,
                    json={"model": "text-embedding-3-small", "input": [t[:4000] for t in texts]},
                )
                if resp.status_code == 200:
                    data = resp.json().get("data", [])
                    return [d["embedding"] for d in data]
        return None


def extract_json(raw_text: str) -> Any:
    """Robustly parse JSON returned by an LLM (handles fenced code blocks and surrounding prose)."""
    text = raw_text.strip()
    if not text:
        raise ValueError("LLM returned empty response when JSON was expected.")

    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    obj_start = text.find("{")
    arr_start = text.find("[")
    starts = [i for i in (obj_start, arr_start) if i != -1]
    if not starts:
        raise ValueError(f"Could not locate JSON in LLM response: {text[:300]}")
    start = min(starts)
    opener = text[start]
    closer = "}" if opener == "{" else "]"
    end = text.rfind(closer)
    if end == -1 or end <= start:
        raise ValueError(f"Malformed JSON bounds in LLM response: {text[:300]}")
    return json.loads(text[start : end + 1])
