"""
Application settings and configuration validation for GitHub Repository Intelligence Agent.

Supports both official OpenAI and 100% Free Groq Cloud endpoints.
Automatically sanitizes line breaks (\r, \n) and trailing spaces from .env.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, Field, SecretStr, field_validator, model_validator


class Settings(BaseModel):
    """Validated runtime configuration for the intelligence agent."""

    # --- Required API Credentials ---
    github_token: SecretStr = Field(..., description="GitHub Personal Access Token")
    openai_api_key: SecretStr = Field(..., description="OpenAI API Key or Groq Free API Key (gsk_...)")
    openai_model: str = Field(default="llama-3.1-8b-instant", description="LLM model identifier")
    supabase_url: str = Field(..., description="Supabase project URL")
    supabase_key: SecretStr = Field(..., description="Supabase service role or anon key")
    resend_api_key: SecretStr = Field(..., description="Resend API key for email delivery")
    email_from: str = Field(..., description="Verified sender email address")
    email_to: str = Field(..., description="Recipient email address(es), comma-separated")

    # --- Discovery & Filtering Limits ---
    discovery_lookback_hours: int = Field(default=24, ge=1, le=720)
    discovery_new_repo_days: int = Field(default=7, ge=1, le=90)
    discovery_max_per_query: int = Field(default=25, ge=5, le=100)
    max_repositories_per_run: int = Field(default=10, ge=1, le=100)
    min_stars_newly_created: int = Field(default=3, ge=0)
    min_stars_recently_updated: int = Field(default=20, ge=0)
    emerging_min_stars: int = Field(default=5, ge=0)
    emerging_max_stars: int = Field(default=200, ge=1)
    reanalyze_after_hours: int = Field(default=72, ge=1, le=720)

    # --- Repository Inspection & AI Token Limits ---
    max_files_per_repo: int = Field(default=15, ge=5, le=100)
    max_file_size_bytes: int = Field(default=65_536, ge=1024, le=524_288)
    max_readme_chars: int = Field(default=8_000, ge=1000, le=50_000)
    max_total_chars_for_ai: int = Field(default=35_000, ge=5000, le=150_000)
    openai_max_tokens: int = Field(default=2500, ge=500, le=8000)
    openai_temperature: float = Field(default=0.1, ge=0.0, le=1.0)

    # --- Network & Retry Configuration ---
    request_timeout_seconds: float = Field(default=45.0, ge=5.0, le=120.0)
    max_retries: int = Field(default=3, ge=1, le=8)
    retry_base_delay_seconds: float = Field(default=2.0, ge=0.5, le=30.0)

    # --- Scoring Weights ---
    weight_technical_quality: float = Field(default=0.25, ge=0.0, le=1.0)
    weight_innovation: float = Field(default=0.20, ge=0.0, le=1.0)
    weight_documentation: float = Field(default=0.15, ge=0.0, le=1.0)
    weight_maintainability: float = Field(default=0.15, ge=0.0, le=1.0)
    weight_testing: float = Field(default=0.10, ge=0.0, le=1.0)
    weight_community_activity: float = Field(default=0.15, ge=0.0, le=1.0)

    # --- Runtime Behavior ---
    reports_dir: Path = Field(default=Path("reports"))
    log_level: str = Field(default="INFO")
    dry_run: bool = Field(default=False)

    @field_validator("openai_model")
    @classmethod
    def sanitize_model_string(cls, value: str) -> str:
        # Aggressively strip whitespace, carriage returns, and newlines
        cleaned = value.strip().replace("\r", "").replace("\n", "").strip()
        return cleaned or "llama-3.1-8b-instant"

    @field_validator("supabase_url")
    @classmethod
    def validate_supabase_url(cls, value: str) -> str:
        cleaned = value.strip().replace("\r", "").replace("\n", "").rstrip("/")
        if not (cleaned.startswith("https://") or cleaned.startswith("http://")):
            raise ValueError("SUPABASE_URL must start with https:// or http://")
        return cleaned

    @field_validator("email_from", "email_to")
    @classmethod
    def validate_non_empty(cls, value: str) -> str:
        cleaned = value.strip().replace("\r", "").replace("\n", "")
        if not cleaned:
            raise ValueError("Email configuration must not be empty")
        return cleaned

    @model_validator(mode="after")
    def validate_weights(self) -> "Settings":
        total = (
            self.weight_technical_quality
            + self.weight_innovation
            + self.weight_documentation
            + self.weight_maintainability
            + self.weight_testing
            + self.weight_community_activity
        )
        if abs(total - 1.0) > 1e-4:
            raise ValueError(f"Scoring weights must sum to 1.0 (got {total:.4f})")
        return self

    @property
    def email_recipients(self) -> list[str]:
        return [addr.strip().replace("\r", "") for addr in self.email_to.split(",") if addr.strip()]

    @property
    def scoring_weights(self) -> dict[str, float]:
        return {
            "technical_quality": self.weight_technical_quality,
            "innovation": self.weight_innovation,
            "documentation": self.weight_documentation,
            "maintainability": self.weight_maintainability,
            "testing": self.weight_testing,
            "community_activity": self.weight_community_activity,
        }

    def masked_summary(self) -> dict[str, Any]:
        return {
            "provider": "Groq Cloud" if self.openai_api_key.get_secret_value().startswith("gsk_") else "OpenAI",
            "model": self.openai_model,
            "supabase_url": self.supabase_url,
            "email_from": self.email_from,
            "email_to": self.email_recipients,
            "max_repositories_per_run": self.max_repositories_per_run,
            "dry_run": self.dry_run,
        }

    @classmethod
    def from_env(cls, env_path: str | Path | None = None) -> "Settings":
        load_dotenv(dotenv_path=env_path, override=True)

        def _clean_str(name: str, default: str = "") -> str:
            raw = os.getenv(name, default)
            return raw.strip().replace("\r", "").replace("\n", "")

        def _get_int(name: str, default: int) -> int:
            clean = _clean_str(name)
            return int(clean) if clean else default

        def _get_float(name: str, default: float) -> float:
            clean = _clean_str(name)
            return float(clean) if clean else default

        def _get_bool(name: str, default: bool) -> bool:
            clean = _clean_str(name).lower()
            if not clean:
                return default
            return clean in {"1", "true", "yes", "on"}

        return cls(
            github_token=SecretStr(_clean_str("GITHUB_TOKEN")),
            openai_api_key=SecretStr(_clean_str("OPENAI_API_KEY")),
            openai_model=_clean_str("OPENAI_MODEL", "llama-3.1-8b-instant") or "llama-3.1-8b-instant",
            supabase_url=_clean_str("SUPABASE_URL"),
            supabase_key=SecretStr(_clean_str("SUPABASE_KEY")),
            resend_api_key=SecretStr(_clean_str("RESEND_API_KEY")),
            email_from=_clean_str("EMAIL_FROM", "onboarding@resend.dev"),
            email_to=_clean_str("EMAIL_TO"),
            discovery_lookback_hours=_get_int("DISCOVERY_LOOKBACK_HOURS", 24),
            discovery_new_repo_days=_get_int("DISCOVERY_NEW_REPO_DAYS", 7),
            discovery_max_per_query=_get_int("DISCOVERY_MAX_PER_QUERY", 25),
            max_repositories_per_run=_get_int("MAX_REPOSITORIES_PER_RUN", 10),
            min_stars_newly_created=_get_int("MIN_STARS_NEWLY_CREATED", 3),
            min_stars_recently_updated=_get_int("MIN_STARS_RECENTLY_UPDATED", 20),
            emerging_min_stars=_get_int("EMERGING_MIN_STARS", 5),
            emerging_max_stars=_get_int("EMERGING_MAX_STARS", 200),
            reanalyze_after_hours=_get_int("REANALYZE_AFTER_HOURS", 72),
            max_files_per_repo=_get_int("MAX_FILES_PER_REPO", 15),
            max_file_size_bytes=_get_int("MAX_FILE_SIZE_BYTES", 65_536),
            max_readme_chars=_get_int("MAX_README_CHARS", 8_000),
            max_total_chars_for_ai=_get_int("MAX_TOTAL_CHARS_FOR_AI", 35_000),
            openai_max_tokens=_get_int("OPENAI_MAX_TOKENS", 2500),
            openai_temperature=_get_float("OPENAI_TEMPERATURE", 0.1),
            request_timeout_seconds=_get_float("REQUEST_TIMEOUT_SECONDS", 45.0),
            max_retries=_get_int("MAX_RETRIES", 3),
            retry_base_delay_seconds=_get_float("RETRY_BASE_DELAY_SECONDS", 2.0),
            reports_dir=Path(_clean_str("REPORTS_DIR", "reports")),
            log_level=_clean_str("LOG_LEVEL", "INFO") or "INFO",
            dry_run=_get_bool("DRY_RUN", False),
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings.from_env()