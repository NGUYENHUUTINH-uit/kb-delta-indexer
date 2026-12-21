"""Unit tests for configuration validation and API key fallback logic."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.config import Settings


def test_resolved_api_key_prefers_api_key_over_gemini_api_key() -> None:
    settings = Settings(_env_file=None, api_key="primary-key", gemini_api_key="fallback-key")
    assert settings.resolved_api_key == "primary-key"


def test_resolved_api_key_falls_back_to_gemini_api_key() -> None:
    settings = Settings(_env_file=None, api_key="   ", gemini_api_key=" fallback-key ")
    assert settings.resolved_api_key == "fallback-key"


def test_zendesk_base_url_strips_trailing_slash() -> None:
    settings = Settings(_env_file=None, zendesk_base_url="https://support.example.com/")
    assert settings.zendesk_base_url == "https://support.example.com"


def test_chunk_overlap_must_be_smaller_than_chunk_max_tokens() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, chunk_max_tokens=100, chunk_overlap_tokens=100)
