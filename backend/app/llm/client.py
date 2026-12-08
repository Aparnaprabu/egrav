from __future__ import annotations

import asyncio
import contextlib
import contextvars
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import json
import logging
import random
import re
import time
from typing import Any, Awaitable, Callable, Dict, Iterator, List, Optional

import httpx

from app.config import settings
from app.schemas import LLMConfig

logger = logging.getLogger("egrav.llm")

MAX_ATTEMPTS = 5
BASE_BACKOFF_SECONDS = 2.0
MAX_BACKOFF_SECONDS = 20.0
MAX_RETRY_AFTER_SECONDS = 30.0
TRANSIENT_HTTP_STATUSES = {429, 500, 502, 503, 504}

RetryTelemetryFn = Callable[[str], Awaitable[None]]
StructuredEventFn = Callable[[str, Dict[str, Any]], Awaitable[None]]

_LOG_CTX: contextvars.ContextVar[Dict[str, str]] = contextvars.ContextVar(
    "egrav_llm_log_ctx", default={}
)


@contextlib.contextmanager
def llm_log_context(**fields: str) -> Iterator[None]:
    """Attach run_id, agent, and paper_id fields to structured LLM logs and retry events."""
    current = dict(_LOG_CTX.get())
    updated = {**current, **{k: str(v) for k, v in fields.items() if v}}
    token = _LOG_CTX.set(updated)
    try:
        yield
    finally:
        _LOG_CTX.reset(token)


class LLMConfigurationError(RuntimeError):
    """Raised when no valid server-side LLM API key or endpoint is configured."""


class LLMAuthenticationError(LLMConfigurationError):
    """Raised when the upstream provider rejects the configured server-side API key."""


class LLMProviderError(RuntimeError):
    """Raised when the upstream LLM provider fails (e.g., quota exhausted, 4xx/5xx, network)."""

    def __init__(
        self,
        message: str,
        *,
        fallback_eligible: bool = False,
        status_code: Optional[int] = None,
        is_permanent_quota: bool = False,
    ) -> None:
        super().__init__(message)
        self.fallback_eligible = fallback_eligible
        self.status_code = status_code
        self.is_permanent_quota = is_permanent_quota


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

SUPPORTED_FALLBACK_PROVIDERS = {
    "openai",
    "gemini",
    "anthropic",
    "ollama",
    "openai_compatible",
}

_KEY_TOKEN_PATTERN = re.compile(
    r"(AIza[0-9A-Za-z\-_]{12,}|sk-[0-9A-Za-z\-_]{10,}|xoxb-[0-9A-Za-z\-_]+|Bearer\s+[0-9A-Za-z\-_\.]{10,})"
)


def mask_sensitive_text(text: str, extra_secrets: Optional[List[str]] = None) -> str:
    """Scrub API keys and credential patterns from logs, events, and exception strings."""
    masked = str(text or "")
    for secret in extra_secrets or []:
        if secret and secret in masked:
            masked = masked.replace(secret, "[REDACTED]")
    masked = _KEY_TOKEN_PATTERN.sub("[REDACTED]", masked)
    return masked


def parse_retry_after(
    raw_value: Any, max_delay: float = MAX_RETRY_AFTER_SECONDS
) -> Optional[float]:
    """Parse HTTP Retry-After (integer/float seconds or HTTP-date), clamped cleanly."""
    if raw_value is None:
        return None
    raw_str = str(raw_value).strip()
    if not raw_str:
        return None
    try:
        secs = float(raw_str)
        if secs > 0:
            return round(min(max(0.5, secs), max_delay), 2)
        return None
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(raw_str)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        if delta > 0:
            return round(min(max(0.5, delta), max_delay), 2)
    except Exception:
        pass
    return None


def compute_backoff_with_jitter(
    attempt_index: int,
    base_seconds: Optional[float] = None,
    max_seconds: Optional[float] = None,
) -> float:
    """Bounded exponential backoff plus randomized jitter."""
    base_val = BASE_BACKOFF_SECONDS if base_seconds is None else base_seconds
    max_val = MAX_BACKOFF_SECONDS if max_seconds is None else max_seconds
    raw_base = min(max_val, base_val * (2**attempt_index))
    jitter = random.uniform(0.15, 0.75)
    return round(raw_base + jitter, 2)


def _is_permanent_quota_error(error_text: str) -> bool:
    lower = error_text.lower()
    if any(
        tok in lower
        for tok in (
            "insufficient_quota",
            "billing",
            "limit: 0",
            "free_tier_requests",
            "credit balance is too low",
        )
    ):
        return True
    if (
        "quota" in lower
        and "exceeded" in lower
        and "per minute" not in lower
        and "rate" not in lower
        and "retry" not in lower
    ):
        return True
    return False


def _extract_error_detail(resp: httpx.Response) -> str:
    raw = (getattr(resp, "text", "") or "")[:500]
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


def _provider_label(provider: str) -> str:
    labels = {
        "gemini": "Gemini",
        "openai": "OpenAI",
        "openai_compatible": "OpenAI-Compatible",
        "anthropic": "Anthropic",
        "ollama": "Ollama",
    }
    return labels.get(provider, provider)


class LLMClient:
    def __init__(
        self,
        config: Optional[LLMConfig] = None,
        on_retry: Optional[RetryTelemetryFn] = None,
        on_event: Optional[StructuredEventFn] = None,
        _allow_fallback: bool = True,
    ) -> None:
        self._raw_config = config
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
        self.on_event = on_event
        self._allow_fallback = _allow_fallback

        # Track actual execution provenance across calls
        self.last_used_provider: str = self.provider
        self.last_used_model: str = self.model
        self.last_fallback_used: bool = False
        self.fallback_activations: int = 0
        self.providers_used: List[str] = [f"{self.provider}/{self.model}"]

        # API keys are strictly loaded from server-side environment variables only.
        self.api_key = self._resolve_api_key(self.provider)
        if not self.base_url:
            if self.provider == "ollama":
                self.base_url = settings.ollama_base_url or "http://localhost:11434"
            elif self.provider == "openai_compatible":
                self.base_url = settings.openai_compatible_base_url

        self._fallback_client: Optional[LLMClient] = (
            self._build_fallback_client(config) if _allow_fallback else None
        )

    @staticmethod
    def _resolve_api_key(provider: str) -> str:
        if provider == "openai":
            return settings.openai_api_key
        if provider == "gemini":
            return settings.gemini_api_key
        if provider == "anthropic":
            return settings.anthropic_api_key
        if provider == "openai_compatible":
            return settings.openai_compatible_api_key
        return ""

    def _build_fallback_client(self, config: Optional[LLMConfig]) -> Optional[LLMClient]:
        """Build a single-hop fallback client only when explicitly enabled, supported, and configured."""
        if config is not None:
            fb_enabled = bool(config.fallback_enabled)
            fb_provider = (config.fallback_provider or settings.llm_fallback_provider or "").strip().lower()
            fb_model = (config.fallback_model or settings.llm_fallback_model or "").strip()
            fb_base_url = (config.fallback_base_url or settings.llm_fallback_base_url or "").strip()
        else:
            fb_enabled = bool(settings.enable_llm_fallback)
            fb_provider = settings.llm_fallback_provider
            fb_model = settings.llm_fallback_model
            fb_base_url = settings.llm_fallback_base_url

        if not fb_enabled or not fb_provider:
            return None
        if fb_provider not in SUPPORTED_FALLBACK_PROVIDERS:
            logger.warning("Ignoring unsupported fallback provider '%s'.", fb_provider)
            return None
        resolved_model = fb_model or DEFAULT_PROVIDER_MODEL.get(fb_provider, "")
        if not resolved_model:
            return None
        if fb_provider == self.provider and resolved_model.removeprefix("models/") == self.model.removeprefix("models/"):
            return None

        fb_cfg = LLMConfig(
            provider=fb_provider,  # type: ignore[arg-type]
            model=resolved_model,
            base_url=fb_base_url or None,
            temperature=self.temperature,
            fallback_enabled=False,
        )
        candidate = LLMClient(
            fb_cfg,
            on_retry=self.on_retry,
            on_event=self.on_event,
            _allow_fallback=False,
        )
        try:
            candidate.validate_config()
        except LLMConfigurationError as exc:
            logger.warning(
                "Configured fallback %s/%s failed validation and will not be used: %s",
                fb_provider,
                resolved_model,
                self._mask_secret(str(exc)),
            )
            return None
        return candidate

    def _collect_secrets(self) -> List[str]:
        secrets = [
            self.api_key,
            settings.gemini_api_key,
            settings.openai_api_key,
            settings.anthropic_api_key,
            settings.openai_compatible_api_key,
        ]
        if self._fallback_client and self._fallback_client.api_key:
            secrets.append(self._fallback_client.api_key)
        return [s for s in secrets if s]

    def _mask_secret(self, text: str) -> str:
        return mask_sensitive_text(text, self._collect_secrets())

    async def _emit_telemetry(
        self,
        message: str,
        *,
        level: str = "warning",
        event_type: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        safe_msg = self._mask_secret(message)
        ctx = _LOG_CTX.get()
        log_fields = {
            **ctx,
            "provider": self.provider,
            "model": self.model,
            **(extra or {}),
        }
        kv = " ".join(f"{k}={v}" for k, v in log_fields.items() if v is not None and v != "")
        log_fn = getattr(logger, level, logger.warning)
        log_fn("%s | %s", safe_msg, kv)
        if self.on_retry and level != "info":
            try:
                await self.on_retry(safe_msg)
            except Exception:
                pass
        if self.on_event and event_type:
            try:
                await self.on_event(
                    event_type,
                    {
                        "agent": ctx.get("agent", "llm"),
                        "run_id": ctx.get("run_id"),
                        "paper_id": ctx.get("paper_id"),
                        "provider": self.provider,
                        "model": self.model,
                        "message": safe_msg,
                        **(extra or {}),
                    },
                )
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
        if self.provider not in SUPPORTED_FALLBACK_PROVIDERS:
            raise LLMConfigurationError(f"Unsupported LLM provider: {self.provider}")

    async def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        json_mode: bool = False,
        max_tokens: int = 4096,
    ) -> str:
        self.validate_config()
        t0 = time.perf_counter()

        try:
            text = await self._dispatch_provider(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                json_mode=json_mode,
                max_tokens=max_tokens,
            )
            self.last_used_provider = self.provider
            self.last_used_model = self.model
            self.last_fallback_used = False
            key = f"{self.provider}/{self.model}"
            if key not in self.providers_used:
                self.providers_used.append(key)
            await self._emit_telemetry(
                f"{_provider_label(self.provider)} completion succeeded on '{self.model}'.",
                level="info",
                extra={"status": "ok", "duration_s": round(time.perf_counter() - t0, 3)},
            )
            return text
        except LLMProviderError as primary_exc:
            if (
                self._allow_fallback
                and self._fallback_client is not None
                and getattr(primary_exc, "fallback_eligible", False)
            ):
                fb = self._fallback_client
                safe_reason = self._mask_secret(str(primary_exc))
                await self._emit_telemetry(
                    f"Activating configured fallback {fb.provider}/{fb.model} after primary "
                    f"{self.provider}/{self.model} failed: {safe_reason[:180]}",
                    level="warning",
                    event_type="provider_fallback",
                    extra={
                        "from_provider": self.provider,
                        "from_model": self.model,
                        "to_provider": fb.provider,
                        "to_model": fb.model,
                        "reason": safe_reason[:240],
                    },
                )
                try:
                    fb_text = await fb._dispatch_provider(
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        json_mode=json_mode,
                        max_tokens=max_tokens,
                    )
                    self.last_used_provider = fb.provider
                    self.last_used_model = fb.model
                    self.last_fallback_used = True
                    self.fallback_activations += 1
                    fb_key = f"{fb.provider}/{fb.model}"
                    if fb_key not in self.providers_used:
                        self.providers_used.append(fb_key)
                    return fb_text
                except Exception as fb_exc:
                    safe_fb_err = self._mask_secret(str(fb_exc))
                    raise LLMProviderError(
                        f"Primary {self.provider}/{self.model} failed ({safe_reason}) and "
                        f"fallback {fb.provider}/{fb.model} also failed ({safe_fb_err}).",
                        fallback_eligible=False,
                    ) from fb_exc
            raise

    async def _dispatch_provider(
        self,
        system_prompt: str,
        user_prompt: str,
        json_mode: bool,
        max_tokens: int,
    ) -> str:
        if self.provider == "gemini":
            return await self._call_gemini(system_prompt, user_prompt, json_mode, max_tokens)
        if self.provider in {"openai", "openai_compatible"}:
            return await self._call_openai_compat(system_prompt, user_prompt, json_mode, max_tokens)
        if self.provider == "anthropic":
            return await self._call_anthropic(system_prompt, user_prompt, max_tokens)
        if self.provider == "ollama":
            return await self._call_ollama(system_prompt, user_prompt, json_mode)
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

    async def _post_with_retry(
        self,
        provider_name: str,
        url: str,
        headers: Dict[str, str],
        payload: Dict[str, Any],
        *,
        model_label: str,
        auth_hint: str,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        max_attempts = max(MAX_ATTEMPTS, settings.llm_max_attempts)
        req_timeout = timeout or settings.llm_request_timeout_seconds

        async with httpx.AsyncClient(timeout=req_timeout) as client:
            for attempt in range(max_attempts):
                try:
                    resp = await client.post(url, headers=headers, json=payload)
                except httpx.TimeoutException as exc:
                    safe_exc = self._mask_secret(str(exc))
                    if attempt < max_attempts - 1:
                        delay = compute_backoff_with_jitter(
                            attempt,
                            base_seconds=settings.llm_base_backoff_seconds,
                            max_seconds=settings.llm_max_backoff_seconds,
                        )
                        await self._emit_telemetry(
                            f"{provider_name} request timeout on '{model_label}' "
                            f"(attempt {attempt + 1}/{max_attempts}); retrying in {delay}s...",
                            event_type="retry_triggered",
                            extra={"attempt": attempt + 1, "delay_s": delay, "status_code": "timeout"},
                        )
                        await asyncio.sleep(delay)
                        continue
                    msg = f"{provider_name} request timed out after {max_attempts} attempts on '{model_label}': {safe_exc}"
                    await self._emit_telemetry(msg, level="error", extra={"status_code": "timeout"})
                    raise LLMProviderError(msg, fallback_eligible=True) from exc
                except httpx.HTTPError as exc:
                    safe_exc = self._mask_secret(str(exc))
                    if attempt < max_attempts - 1:
                        delay = compute_backoff_with_jitter(
                            attempt,
                            base_seconds=settings.llm_base_backoff_seconds,
                            max_seconds=settings.llm_max_backoff_seconds,
                        )
                        await self._emit_telemetry(
                            f"{provider_name} network error on '{model_label}' ({safe_exc[:100]}) — "
                            f"attempt {attempt + 1}/{max_attempts}, retrying in {delay}s...",
                            event_type="retry_triggered",
                            extra={"attempt": attempt + 1, "delay_s": delay, "status_code": "network_error"},
                        )
                        await asyncio.sleep(delay)
                        continue
                    msg = f"{provider_name} network error after {max_attempts} attempts on '{model_label}': {safe_exc}"
                    await self._emit_telemetry(msg, level="error", extra={"status_code": "network_error"})
                    raise LLMProviderError(msg, fallback_eligible=True) from exc

                # Permanent auth errors: never retry or fallback silently
                if resp.status_code in {401, 403}:
                    raise LLMAuthenticationError(
                        f"{provider_name} authentication failed ({resp.status_code}). {auth_hint}"
                    )

                detail = self._mask_secret(_extract_error_detail(resp))

                if resp.status_code in TRANSIENT_HTTP_STATUSES:
                    if resp.status_code == 429 and _is_permanent_quota_error(detail):
                        msg = f"{provider_name} quota exhausted (429): {detail}"
                        await self._emit_telemetry(
                            msg,
                            level="error",
                            extra={"status_code": 429, "permanent_quota": True},
                        )
                        raise LLMProviderError(
                            msg,
                            fallback_eligible=False,
                            status_code=429,
                            is_permanent_quota=True,
                        )

                    if attempt < max_attempts - 1:
                        backoff_delay = compute_backoff_with_jitter(
                            attempt,
                            base_seconds=settings.llm_base_backoff_seconds,
                            max_seconds=settings.llm_max_backoff_seconds,
                        )
                        resp_headers = getattr(resp, "headers", None) or {}
                        retry_after = parse_retry_after(resp_headers.get("Retry-After"))
                        delay = max(backoff_delay, retry_after) if retry_after is not None else backoff_delay
                        await self._emit_telemetry(
                            f"{provider_name} transient {resp.status_code} on '{model_label}' ({detail[:120]}) — "
                            f"attempt {attempt + 1}/{max_attempts}, retrying in {delay}s...",
                            event_type="retry_triggered",
                            extra={
                                "attempt": attempt + 1,
                                "delay_s": delay,
                                "status_code": resp.status_code,
                                "retry_after_s": retry_after,
                            },
                        )
                        await asyncio.sleep(delay)
                        continue

                    msg = (
                        f"{provider_name} API failed after {max_attempts} attempts ({resp.status_code}) "
                        f"on '{model_label}': {detail}"
                    )
                    await self._emit_telemetry(
                        msg,
                        level="error",
                        extra={"status_code": resp.status_code, "attempt": max_attempts},
                    )
                    raise LLMProviderError(
                        msg,
                        fallback_eligible=True,
                        status_code=resp.status_code,
                    )

                # Non-retryable 4xx/other errors (e.g. 400 bad request, 404 model not found)
                if resp.status_code >= 400:
                    raise LLMProviderError(
                        f"{provider_name} API error ({resp.status_code}): {detail}",
                        fallback_eligible=False,
                        status_code=resp.status_code,
                    )

                return resp.json()

        raise LLMProviderError(
            f"{provider_name} request failed after {max_attempts} attempts.",
            fallback_eligible=True,
        )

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

        data = await self._post_with_retry(
            "Gemini",
            url,
            headers,
            payload,
            model_label=model,
            auth_hint="Check GEMINI_API_KEY on the backend.",
        )
        candidates = data.get("candidates", [])
        if not candidates:
            raise LLMProviderError(
                f"Gemini returned empty candidates: {data}",
                fallback_eligible=True,
            )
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
        model_name = self.model or "gpt-4o-mini"
        payload: Dict[str, Any] = {
            "model": model_name,
            "temperature": self.temperature,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        label = _provider_label(self.provider)
        env_var = PROVIDER_ENV_VAR.get(self.provider, "OPENAI_API_KEY")
        data = await self._post_with_retry(
            label,
            url,
            headers,
            payload,
            model_label=model_name,
            auth_hint=f"Verify {env_var} in backend/.env or environment variables.",
        )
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
        model_name = self.model or "claude-3-5-sonnet-latest"
        payload = {
            "model": model_name,
            "max_tokens": max_tokens,
            "temperature": self.temperature,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        data = await self._post_with_retry(
            "Anthropic",
            url,
            headers,
            payload,
            model_label=model_name,
            auth_hint="Check ANTHROPIC_API_KEY on the backend.",
        )
        blocks = data.get("content", [])
        return "".join(b.get("text", "") for b in blocks if b.get("type") == "text")

    async def _call_ollama(self, system_prompt: str, user_prompt: str, json_mode: bool) -> str:
        base = (self.base_url or "http://localhost:11434").rstrip("/")
        url = f"{base}/api/chat"
        model_name = self.model or "llama3.1"
        payload: Dict[str, Any] = {
            "model": model_name,
            "stream": False,
            "options": {"temperature": self.temperature},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode:
            payload["format"] = "json"
        data = await self._post_with_retry(
            "Ollama",
            url,
            {"Content-Type": "application/json"},
            payload,
            model_label=model_name,
            auth_hint="Check local Ollama server availability.",
            timeout=180.0,
        )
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
