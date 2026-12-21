"""Integration tests for main.py CLI modes using mocked scraper and uploader."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import main as main_mod
from src.config import Settings
from src.scraper import RawArticle
from src.uploader import UploadSummary


def _sample_raw_articles() -> list[RawArticle]:
    return [
        RawArticle(
            article_id=101,
            title="Article One",
            slug="article-one",
            html_url="https://support.example.com/hc/en-us/articles/101-Article-One",
            updated_at="2026-12-01T00:00:00Z",
            body_html="<h2>Intro</h2><p>Body one.</p>",
        ),
        RawArticle(
            article_id=102,
            title="Article Two",
            slug="article-two",
            html_url="https://support.example.com/hc/en-us/articles/102-Article-Two",
            updated_at="2026-12-02T00:00:00Z",
            body_html="<p>Body two.</p>",
        ),
    ]


def _make_settings(tmp_path: Path, api_key: str = "") -> Settings:
    return Settings(
        _env_file=None,
        api_key=api_key,
        gemini_api_key="",
        output_dir=tmp_path / "articles",
        local_state_path=tmp_path / "state.json",
        last_run_report_path=tmp_path / "last_run_report.json",
        gist_id="",
        gist_token="",
    )


def _mock_scraper_cls() -> MagicMock:
    instance = MagicMock()
    instance.__enter__.return_value = instance
    instance.__exit__.return_value = None
    instance.fetch_articles.return_value = _sample_raw_articles()
    cls = MagicMock(return_value=instance)
    return cls


def test_main_missing_api_key_returns_1(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(main_mod, "load_settings", lambda: _make_settings(tmp_path, api_key=""))
    assert main_mod.main([]) == 1


def test_main_scrape_only_writes_markdown_state_and_report(tmp_path: Path, monkeypatch) -> None:
    settings = _make_settings(tmp_path)
    monkeypatch.setattr(main_mod, "load_settings", lambda: settings)
    monkeypatch.setattr(main_mod, "ZendeskScraper", _mock_scraper_cls())

    assert main_mod.main(["--scrape-only"]) == 0
    assert (settings.output_dir / "article-one.md").exists()
    assert settings.local_state_path.exists()

    report = json.loads(settings.last_run_report_path.read_text(encoding="utf-8"))
    assert report["mode"] == "scrape-only"
    assert report["added"] == 2
    assert report["skipped"] == 0

    # Re-run should detect both as skipped
    assert main_mod.main(["--scrape-only"]) == 0
    report2 = json.loads(settings.last_run_report_path.read_text(encoding="utf-8"))
    assert report2["added"] == 0
    assert report2["skipped"] == 2


def test_main_dry_run_does_not_mutate_state(tmp_path: Path, monkeypatch) -> None:
    settings = _make_settings(tmp_path)
    monkeypatch.setattr(main_mod, "load_settings", lambda: settings)
    monkeypatch.setattr(main_mod, "ZendeskScraper", _mock_scraper_cls())

    assert main_mod.main(["--dry-run"]) == 0
    assert not settings.local_state_path.exists()
    report = json.loads(settings.last_run_report_path.read_text(encoding="utf-8"))
    assert report["mode"] == "dry-run"
    assert report["added"] == 2


def test_main_full_sync_uses_succeeded_changed_slugs_and_returns_exit_codes(
    tmp_path: Path,
    monkeypatch,
) -> None:
    settings = _make_settings(tmp_path, api_key="fake-key")
    monkeypatch.setattr(main_mod, "load_settings", lambda: settings)
    monkeypatch.setattr(main_mod, "ZendeskScraper", _mock_scraper_cls())

    uploader = MagicMock()
    uploader.resolve_or_create_store.return_value = "fileSearchStores/mock"
    uploader.list_remote_documents.return_value = []
    uploader.sync.return_value = UploadSummary(
        store_name="fileSearchStores/mock",
        added=2,
        updated=0,
        skipped=0,
        files_uploaded=2,
        chunks_embedded=4,
        failed=0,
        changed_slugs=["article-one", "article-two"],
    )
    monkeypatch.setattr(main_mod, "GeminiStoreUploader", MagicMock(return_value=uploader))

    assert main_mod.main([]) == 0
    report = json.loads(settings.last_run_report_path.read_text(encoding="utf-8"))
    assert report["changed_slugs"] == ["article-one", "article-two"]
    assert settings.local_state_path.exists()

    # Partial failure returns exit 1 and records only succeeded slugs
    uploader.sync.return_value = UploadSummary(
        store_name="fileSearchStores/mock",
        added=1,
        updated=0,
        skipped=0,
        files_uploaded=1,
        chunks_embedded=2,
        failed=1,
        errors=["add article-two.md: boom"],
        changed_slugs=["article-one"],
    )
    assert main_mod.main([]) == 1
    report_fail = json.loads(settings.last_run_report_path.read_text(encoding="utf-8"))
    assert report_fail["failed"] == 1
    assert report_fail["changed_slugs"] == ["article-one"]
