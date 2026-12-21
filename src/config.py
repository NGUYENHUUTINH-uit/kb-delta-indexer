"""Runtime configuration loaded from environment variables and optional .env file."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings for the KB delta indexing pipeline."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    api_key: str = Field(default="", description="Primary API key (Docker -e API_KEY=...)")
    gemini_api_key: str = Field(default="", description="Fallback Gemini API key env var")

    zendesk_base_url: str = Field(default="https://support.optisigns.com")
    zendesk_locale: str = Field(default="en-us")
    max_articles: int = Field(default=50, ge=0, description="0 fetches all published articles")

    output_dir: Path = Field(default=Path("data/articles"))
    local_state_path: Path = Field(default=Path("data/state.json"))
    last_run_report_path: Path = Field(default=Path("data/last_run_report.json"))

    store_display_name: str = Field(default="kb-support-store")
    file_search_store_name: str = Field(default="")

    chunk_max_tokens: int = Field(default=500, gt=0)
    chunk_overlap_tokens: int = Field(default=80, ge=0)
    upload_delay_seconds: float = Field(default=1.0, ge=0.0)
    gemini_model: str = Field(default="gemini-3.5-flash-lite")

    gist_id: str = Field(default="")
    gist_token: str = Field(default="")

    @model_validator(mode="after")
    def validate_chunking_and_urls(self) -> "Settings":
        self.zendesk_base_url = self.zendesk_base_url.rstrip("/")
        if self.chunk_overlap_tokens >= self.chunk_max_tokens:
            raise ValueError("chunk_overlap_tokens must be smaller than chunk_max_tokens")
        return self

    @property
    def resolved_api_key(self) -> str:
        """Return API_KEY if non-empty, otherwise fall back to GEMINI_API_KEY."""
        return self.api_key.strip() or self.gemini_api_key.strip()


def load_settings() -> Settings:
    """Load settings from environment and optional .env file."""
    return Settings()
