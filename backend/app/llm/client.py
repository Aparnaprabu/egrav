from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

import httpx

from app.config import settings
from app.schemas import LLMConfig


class LLMConfigurationError(RuntimeError):
    """Raised when no valid server-side LLM API key or endpoint is configured."""


PROVIDER_ENV_VAR = {
    "openai": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "openai_compatible": "OPENAI_COMPATIBLE_API_KEY",
}


class LLMClient:
    def __init__(self, config: Optional[LLMConfig] = None) -> None:
        self.provider = (config.provider if config else settings.llm_provider).lower()
        self.model = config.model if config and config.model else settings.llm_model
        self.temperature = config.temperature if config else 0.2
        self.base_url = (config.base_url if config and config.base_url else "").strip()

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
            raise RuntimeError(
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
        model = self.model or "gemini-2.5-flash"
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
            resp = await client.post(url, headers=headers, json=payload)
            if resp.status_code >= 400:
                raise RuntimeError(
                    f"Gemini API error ({resp.status_code}): {self._mask_secret(resp.text[:500])}"
                )
            data = resp.json()
        candidates = data.get("candidates", [])
        if not candidates:
            raise RuntimeError(f"Gemini returned empty candidates: {data}")
        parts = candidates[0].get("content", {}).get("parts", [])
        return "".join(p.get("text", "") for p in parts)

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
            resp = await client.post(url, headers=headers, json=payload)
            if resp.status_code >= 400:
                raise RuntimeError(
                    f"OpenAI API error ({resp.status_code}): {self._mask_secret(resp.text[:500])}"
                )
            data = resp.json()
        return data["choices"][0]["message"]["content"]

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
            if resp.status_code >= 400:
                raise RuntimeError(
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
                raise RuntimeError(f"Ollama API error ({resp.status_code}): {resp.text[:500]}")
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
