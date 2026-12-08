from __future__ import annotations

import os
from pathlib import Path
from typing import List
from dotenv import dotenv_values

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_DIR.parent


def _load_env_file(env_path: Path) -> None:
    """Load non-empty variables from an env file without overriding existing OS env vars."""
    if not env_path.is_file():
        return
    for key, value in dotenv_values(env_path).items():
        if value is not None and value.strip() and not os.getenv(key, "").strip():
            os.environ[key] = value.strip()


# Load backend/.env relative to this file (independent of CWD), then optional root .env fallback.
_load_env_file(BACKEND_DIR / ".env")
_load_env_file(PROJECT_ROOT / ".env")


def _parse_cors_origins(raw: str) -> List[str]:
    origins = [item.strip() for item in (raw or "*").split(",") if item.strip()]
    return origins or ["*"]


class Settings:
    @property
    def llm_provider(self) -> str:
        return os.getenv("EGRAV_LLM_PROVIDER", "openai")

    @property
    def llm_model(self) -> str:
        return os.getenv("EGRAV_LLM_MODEL", "gpt-4o-mini")

    @property
    def gemini_api_key(self) -> str:
        return os.getenv("GEMINI_API_KEY", "").strip()

    @property
    def openai_api_key(self) -> str:
        return os.getenv("OPENAI_API_KEY", "").strip()

    @property
    def anthropic_api_key(self) -> str:
        return os.getenv("ANTHROPIC_API_KEY", "").strip()

    @property
    def openai_compatible_base_url(self) -> str:
        return os.getenv("OPENAI_COMPATIBLE_BASE_URL", "").strip()

    @property
    def openai_compatible_api_key(self) -> str:
        return os.getenv("OPENAI_COMPATIBLE_API_KEY", "").strip()

    @property
    def ollama_base_url(self) -> str:
        return os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip()

    @property
    def semantic_scholar_api_key(self) -> str:
        return os.getenv("SEMANTIC_SCHOLAR_API_KEY", "").strip()

    @property
    def openalex_email(self) -> str:
        return os.getenv("OPENALEX_EMAIL", "").strip()

    @property
    def embedding_mode(self) -> str:
        return os.getenv("EGRAV_EMBEDDING_MODE", "tfidf_faiss")

    @property
    def sentence_transformer_model(self) -> str:
        return os.getenv(
            "EGRAV_SENTENCE_TRANSFORMER_MODEL", "allenai/scibert_scivocab_uncased"
        )

    @property
    def db_path(self) -> str:
        return str(
            Path(os.getenv("EGRAV_DB_PATH", str(BACKEND_DIR / "egrav.db")))
        )

    @property
    def max_pdf_papers(self) -> int:
        return int(os.getenv("EGRAV_MAX_PDF_PAPERS", "4"))

    @property
    def llm_max_attempts(self) -> int:
        return max(1, min(8, int(os.getenv("EGRAV_LLM_MAX_ATTEMPTS", "5"))))

    @property
    def llm_base_backoff_seconds(self) -> float:
        return max(0.2, float(os.getenv("EGRAV_LLM_BASE_BACKOFF_SECONDS", "2.0")))

    @property
    def llm_max_backoff_seconds(self) -> float:
        return max(1.0, float(os.getenv("EGRAV_LLM_MAX_BACKOFF_SECONDS", "20.0")))

    @property
    def llm_request_timeout_seconds(self) -> float:
        return max(10.0, float(os.getenv("EGRAV_LLM_REQUEST_TIMEOUT_SECONDS", "120.0")))

    @property
    def enable_llm_fallback(self) -> bool:
        return os.getenv("EGRAV_ENABLE_LLM_FALLBACK", "false").strip().lower() == "true"

    @property
    def llm_fallback_provider(self) -> str:
        return os.getenv("EGRAV_LLM_FALLBACK_PROVIDER", "").strip().lower()

    @property
    def llm_fallback_model(self) -> str:
        return os.getenv("EGRAV_LLM_FALLBACK_MODEL", "").strip()

    @property
    def llm_fallback_base_url(self) -> str:
        return os.getenv("EGRAV_LLM_FALLBACK_BASE_URL", "").strip()

    @property
    def gemini_analysis_delay_seconds(self) -> float:
        return max(0.0, float(os.getenv("EGRAV_GEMINI_ANALYSIS_DELAY_SECONDS", "0.45")))

    @property
    def analysis_concurrency(self) -> int:
        return int(os.getenv("EGRAV_ANALYSIS_CONCURRENCY", "0"))

    @property
    def s2_min_interval_seconds(self) -> float:
        return float(os.getenv("EGRAV_S2_MIN_INTERVAL_SECONDS", "0"))

    @property
    def host(self) -> str:
        return os.getenv("HOST", "0.0.0.0")

    @property
    def port(self) -> int:
        return int(os.getenv("PORT", "8000"))

    @property
    def cors_origins(self) -> List[str]:
        return _parse_cors_origins(os.getenv("CORS_ORIGINS", "*"))

    @property
    def serve_frontend(self) -> bool:
        return os.getenv("SERVE_FRONTEND", "false").lower() == "true"


settings = Settings()
