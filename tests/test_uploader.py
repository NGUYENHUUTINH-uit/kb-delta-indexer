"""Unit tests for the Gemini File Search Store uploader with mocked SDK client."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from google.genai import types

from src.cleaner import CleanedArticle
from src.delta import DeltaPlan, RemoteDocInfo
from src.uploader import GeminiStoreUploader


def _article(article_id: int, content_hash: str, chunks: int = 2) -> CleanedArticle:
    return CleanedArticle(
        article_id=article_id,
        title=f"Article {article_id}",
        slug=f"article-{article_id}",
        filename=f"article-{article_id}.md",
        html_url=f"https://example.com/hc/en-us/articles/{article_id}",
        updated_at="2026-12-01T00:00:00Z",
        markdown=f"# Article {article_id}\n\nBody text.\n",
        content_hash=content_hash,
        estimated_chunks=chunks,
    )


def _mock_client() -> MagicMock:
    client = MagicMock()
    client.file_search_stores.list.return_value = []
    client.file_search_stores.create.return_value = SimpleNamespace(
        name="fileSearchStores/store-1",
        display_name="kb-support-store",
    )
    client.file_search_stores.documents.list.return_value = []
    client.file_search_stores.upload_to_file_search_store.return_value = SimpleNamespace(
        done=False,
        error=None,
    )
    client.operations.get.return_value = SimpleNamespace(done=True, error=None)
    return client


def test_resolve_or_create_store_creates_when_missing() -> None:
    client = _mock_client()
    uploader = GeminiStoreUploader(api_key="fake", client=client, sleep_fn=lambda _: None)

    name = uploader.resolve_or_create_store(display_name="kb-support-store")

    assert name == "fileSearchStores/store-1"
    client.file_search_stores.create.assert_called_once()
    cfg = client.file_search_stores.create.call_args.kwargs["config"]
    assert cfg.display_name == "kb-support-store"


def test_resolve_or_create_store_reuses_existing_by_display_name() -> None:
    client = _mock_client()
    client.file_search_stores.list.return_value = [
        SimpleNamespace(name="fileSearchStores/other", display_name="other"),
        SimpleNamespace(name="fileSearchStores/kb", display_name="kb-support-store"),
    ]
    uploader = GeminiStoreUploader(api_key="fake", client=client, sleep_fn=lambda _: None)

    assert uploader.resolve_or_create_store(display_name="kb-support-store") == "fileSearchStores/kb"
    client.file_search_stores.create.assert_not_called()


def test_list_remote_documents_parses_metadata_and_display_name_fallback() -> None:
    client = _mock_client()
    client.file_search_stores.documents.list.return_value = [
        SimpleNamespace(
            name="fileSearchStores/kb/documents/d1",
            display_name="one.md",
            custom_metadata=[
                SimpleNamespace(key="article_id", string_value="101"),
                SimpleNamespace(key="content_hash", string_value="aaa111"),
                SimpleNamespace(key="updated_at", string_value="2026-12-01T00:00:00Z"),
            ],
        ),
        SimpleNamespace(
            name="fileSearchStores/kb/documents/d2",
            display_name="two.md [id:202|hash:bbb222]",
            custom_metadata=[],
        ),
        SimpleNamespace(
            name="fileSearchStores/kb/documents/unmanaged",
            display_name="manual-file.pdf",
            custom_metadata=[],
        ),
    ]
    uploader = GeminiStoreUploader(api_key="fake", client=client, sleep_fn=lambda _: None)

    docs = uploader.list_remote_documents("fileSearchStores/kb")

    assert len(docs) == 2
    assert docs[0].article_id == 101
    assert docs[0].content_hash == "aaa111"
    assert docs[1].article_id == 202
    assert docs[1].content_hash == "bbb222"


def test_sync_uploads_before_deleting_and_tracks_files_chunks_and_slugs(tmp_path: Path) -> None:
    client = _mock_client()
    call_order: list[str] = []

    def _record_upload(*args, **kwargs):
        call_order.append(f"upload:{kwargs['config'].display_name}")
        return SimpleNamespace(done=False, error=None)

    def _record_delete(*args, **kwargs):
        call_order.append(f"delete:{kwargs['name']}")

    client.file_search_stores.upload_to_file_search_store.side_effect = _record_upload
    client.file_search_stores.documents.delete.side_effect = _record_delete

    uploader = GeminiStoreUploader(
        api_key="fake",
        chunk_max_tokens=500,
        chunk_overlap_tokens=80,
        upload_delay_seconds=0.0,
        poll_interval_seconds=0.0,
        client=client,
        sleep_fn=lambda _: None,
    )

    added_art = _article(1, "h_add", chunks=3)
    updated_art = _article(2, "h_new", chunks=4)
    skipped_art = _article(3, "h_same", chunks=5)
    old_doc = RemoteDocInfo(
        resource_name="fileSearchStores/kb/documents/old2",
        article_id=2,
        content_hash="h_old",
        updated_at="2026-11-01T00:00:00Z",
        display_name="article-2.md",
    )

    file_paths = {}
    for art in (added_art, updated_art, skipped_art):
        path = tmp_path / art.filename
        path.write_text(art.markdown, encoding="utf-8")
        file_paths[art.article_id] = path

    plan = DeltaPlan(
        added=[added_art],
        updated=[(updated_art, [old_doc])],
        skipped=[skipped_art],
    )

    summary = uploader.sync(plan, store_name="fileSearchStores/kb", file_paths=file_paths)

    assert summary.added == 1
    assert summary.updated == 1
    assert summary.skipped == 1
    assert summary.files_uploaded == 2
    assert summary.chunks_embedded == 7
    assert summary.failed == 0
    assert summary.changed_slugs == ["article-2", "article-1"]

    # Replacement MUST upload BEFORE stale document is deleted
    assert call_order[0].startswith("upload:article-2.md")
    assert call_order[1] == "delete:fileSearchStores/kb/documents/old2"
    assert call_order[2].startswith("upload:article-1.md")

    # Force-delete called for stale document
    client.file_search_stores.documents.delete.assert_called_once()
    del_kwargs = client.file_search_stores.documents.delete.call_args.kwargs
    assert del_kwargs["name"] == "fileSearchStores/kb/documents/old2"
    assert isinstance(del_kwargs["config"], types.DeleteDocumentConfig)
    assert del_kwargs["config"].force is True

    # Upload called exactly twice (skipped article untouched)
    assert client.file_search_stores.upload_to_file_search_store.call_count == 2
    first_cfg = client.file_search_stores.upload_to_file_search_store.call_args_list[0].kwargs[
        "config"
    ]
    assert first_cfg.mime_type == "text/markdown"
    assert first_cfg.chunking_config.white_space_config.max_tokens_per_chunk == 500
    assert first_cfg.chunking_config.white_space_config.max_overlap_tokens == 80
    meta_map = {m.key: m.string_value for m in first_cfg.custom_metadata}
    assert meta_map["article_id"] == "2"
    assert meta_map["content_hash"] == "h_new"
    client.operations.get.assert_called()


def test_sync_keeps_old_doc_when_replacement_upload_fails(tmp_path: Path) -> None:
    client = _mock_client()
    client.file_search_stores.upload_to_file_search_store.side_effect = RuntimeError("boom")
    uploader = GeminiStoreUploader(
        api_key="fake",
        upload_delay_seconds=0.0,
        poll_interval_seconds=0.0,
        client=client,
        sleep_fn=lambda _: None,
    )

    updated_art = _article(2, "h_new", chunks=4)
    path = tmp_path / updated_art.filename
    path.write_text(updated_art.markdown, encoding="utf-8")
    old_doc = RemoteDocInfo(
        resource_name="fileSearchStores/kb/documents/old2",
        article_id=2,
        content_hash="h_old",
        updated_at="2026-11-01T00:00:00Z",
        display_name="article-2.md",
    )

    plan = DeltaPlan(added=[], updated=[(updated_art, [old_doc])], skipped=[])
    summary = uploader.sync(plan, store_name="fileSearchStores/kb", file_paths={2: path})

    assert summary.updated == 0
    assert summary.failed == 1
    assert summary.changed_slugs == []
    assert len(summary.errors) == 1
    client.file_search_stores.documents.delete.assert_not_called()


def test_sync_records_operation_error_as_failure(tmp_path: Path) -> None:
    client = _mock_client()
    client.operations.get.return_value = SimpleNamespace(done=True, error="indexing failed")
    uploader = GeminiStoreUploader(
        api_key="fake",
        upload_delay_seconds=0.0,
        poll_interval_seconds=0.0,
        client=client,
        sleep_fn=lambda _: None,
    )

    added_art = _article(9, "h9", chunks=2)
    path = tmp_path / added_art.filename
    path.write_text(added_art.markdown, encoding="utf-8")

    plan = DeltaPlan(added=[added_art], updated=[], skipped=[])
    summary = uploader.sync(plan, store_name="fileSearchStores/kb", file_paths={9: path})

    assert summary.added == 0
    assert summary.failed == 1
    assert summary.changed_slugs == []
    assert "indexing failed" in summary.errors[0]
