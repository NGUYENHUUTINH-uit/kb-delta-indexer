"""Google Gemini File Search Store uploader using the official google-genai SDK."""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from src.cleaner import CleanedArticle
from src.delta import DeltaPlan, RemoteDocInfo

logger = logging.getLogger(__name__)

_DISPLAY_NAME_META_RE = re.compile(r"\[id:(\d+)\|hash:([a-fA-F0-9]+)\]")
_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})


def _is_retryable_error(exc: BaseException) -> bool:
    if isinstance(exc, (httpx.TransportError, TimeoutError, ConnectionError)):
        return True
    if isinstance(exc, genai_errors.APIError):
        return getattr(exc, "code", None) in _RETRYABLE_STATUS_CODES
    return False


@dataclass(slots=True)
class UploadSummary:
    """Result counters from syncing a DeltaPlan to a Gemini File Search Store."""

    store_name: str
    added: int = 0
    updated: int = 0
    skipped: int = 0
    files_uploaded: int = 0
    chunks_embedded: int = 0
    failed: int = 0
    errors: list[str] = field(default_factory=list)
    changed_slugs: list[str] = field(default_factory=list)


def _extract_metadata(doc: Any) -> tuple[int | None, str, str]:
    """Extract (article_id, content_hash, updated_at) from Document metadata or display_name."""
    article_id: int | None = None
    content_hash = ""
    updated_at = ""

    raw_metadata = getattr(doc, "custom_metadata", None) or []
    for item in raw_metadata:
        if isinstance(item, dict):
            key = item.get("key")
            value = item.get("string_value")
        else:
            key = getattr(item, "key", None)
            value = getattr(item, "string_value", None)

        if key == "article_id" and value is not None:
            try:
                article_id = int(str(value))
            except ValueError:
                pass
        elif key == "content_hash" and value is not None:
            content_hash = str(value)
        elif key == "updated_at" and value is not None:
            updated_at = str(value)

    display_name = str(getattr(doc, "display_name", "") or "")
    if article_id is None or not content_hash:
        match = _DISPLAY_NAME_META_RE.search(display_name)
        if match:
            if article_id is None:
                article_id = int(match.group(1))
            if not content_hash:
                content_hash = match.group(2)

    return article_id, content_hash, updated_at


class GeminiStoreUploader:
    """Manages a Gemini File Search Store and performs stateless delta uploads."""

    def __init__(
        self,
        api_key: str,
        chunk_max_tokens: int = 500,
        chunk_overlap_tokens: int = 80,
        upload_delay_seconds: float = 1.0,
        poll_interval_seconds: float = 2.0,
        operation_timeout_seconds: float = 180.0,
        client: Any | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.chunk_max_tokens = chunk_max_tokens
        self.chunk_overlap_tokens = chunk_overlap_tokens
        self.upload_delay_seconds = upload_delay_seconds
        self.poll_interval_seconds = poll_interval_seconds
        self.operation_timeout_seconds = operation_timeout_seconds
        self._client = client if client is not None else genai.Client(api_key=api_key)
        self._sleep = sleep_fn

    @retry(
        retry=retry_if_exception(_is_retryable_error),
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1, min=1, max=16),
        reraise=True,
    )
    def _list_stores(self) -> list[Any]:
        return list(self._client.file_search_stores.list())

    @retry(
        retry=retry_if_exception(_is_retryable_error),
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1, min=1, max=16),
        reraise=True,
    )
    def _create_store(self, display_name: str) -> Any:
        return self._client.file_search_stores.create(
            config=types.CreateFileSearchStoreConfig(display_name=display_name)
        )

    @retry(
        retry=retry_if_exception(_is_retryable_error),
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1, min=1, max=16),
        reraise=True,
    )
    def _list_documents_raw(self, store_name: str) -> list[Any]:
        return list(self._client.file_search_stores.documents.list(parent=store_name))

    @retry(
        retry=retry_if_exception(_is_retryable_error),
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1, min=1, max=16),
        reraise=True,
    )
    def _get_operation(self, operation: Any) -> Any:
        return self._client.operations.get(operation)

    def find_store(self, store_name: str = "", display_name: str = "") -> str | None:
        """Return an existing File Search Store resource name, or None if not found."""
        if store_name.strip():
            return store_name.strip()
        for store in self._list_stores():
            if getattr(store, "display_name", None) == display_name:
                return str(store.name)
        return None

    def resolve_or_create_store(self, store_name: str = "", display_name: str = "") -> str:
        """Find an existing store by resource/display name, or create a new one."""
        existing = self.find_store(store_name=store_name, display_name=display_name)
        if existing:
            logger.info("Using existing File Search Store: %s", existing)
            return existing

        store = self._create_store(display_name)
        created_name = str(store.name)
        logger.info(
            "Created new File Search Store: %s (display_name=%r)",
            created_name,
            display_name,
        )
        return created_name

    def list_remote_documents(self, store_name: str) -> list[RemoteDocInfo]:
        """List all indexed documents in the given store for stateless delta sync."""
        docs: list[RemoteDocInfo] = []
        for doc in self._list_documents_raw(store_name):
            article_id, content_hash, updated_at = _extract_metadata(doc)
            if article_id is None:
                logger.warning(
                    "Skipping unmanaged remote document without article_id: %s (%r)",
                    getattr(doc, "name", "?"),
                    getattr(doc, "display_name", ""),
                )
                continue
            docs.append(
                RemoteDocInfo(
                    resource_name=str(doc.name),
                    article_id=article_id,
                    content_hash=content_hash,
                    updated_at=updated_at,
                    display_name=str(getattr(doc, "display_name", "") or ""),
                )
            )
        return docs

    @retry(
        retry=retry_if_exception(_is_retryable_error),
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1, min=1, max=16),
        reraise=True,
    )
    def delete_document(self, doc_name: str) -> None:
        """Force-delete an indexed document (including its chunks) from the store."""
        self._client.file_search_stores.documents.delete(
            name=doc_name,
            config=types.DeleteDocumentConfig(force=True),
        )
        logger.info("Deleted stale remote document: %s", doc_name)

    @retry(
        retry=retry_if_exception(_is_retryable_error),
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=2, min=2, max=20),
        reraise=True,
    )
    def _start_upload(
        self,
        store_name: str,
        article: CleanedArticle,
        file_path: Path,
    ) -> Any:
        display_name = f"{article.slug}.md [id:{article.article_id}|hash:{article.content_hash}]"
        config = types.UploadToFileSearchStoreConfig(
            display_name=display_name,
            mime_type="text/markdown",
            chunking_config=types.ChunkingConfig(
                white_space_config=types.WhiteSpaceConfig(
                    max_tokens_per_chunk=self.chunk_max_tokens,
                    max_overlap_tokens=self.chunk_overlap_tokens,
                )
            ),
            custom_metadata=[
                types.CustomMetadata(key="article_id", string_value=str(article.article_id)),
                types.CustomMetadata(key="content_hash", string_value=article.content_hash),
                types.CustomMetadata(key="updated_at", string_value=article.updated_at),
                types.CustomMetadata(key="article_url", string_value=article.html_url),
            ],
        )
        return self._client.file_search_stores.upload_to_file_search_store(
            file_search_store_name=store_name,
            file=str(file_path),
            config=config,
        )

    def upload_article(
        self,
        store_name: str,
        article: CleanedArticle,
        file_path: Path,
    ) -> None:
        """Upload a Markdown article and poll until indexing finishes."""
        operation = self._start_upload(store_name, article, file_path)
        deadline = time.monotonic() + self.operation_timeout_seconds

        while not getattr(operation, "done", False):
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Timed out waiting for indexing operation on {article.filename}"
                )
            self._sleep(self.poll_interval_seconds)
            operation = self._get_operation(operation)

        op_error = getattr(operation, "error", None)
        if op_error:
            raise RuntimeError(f"Indexing failed for {article.filename}: {op_error}")

        logger.info(
            "Uploaded %s (article_id=%d, hash=%s, est_chunks=%d)",
            article.filename,
            article.article_id,
            article.content_hash,
            article.estimated_chunks,
        )

    def sync(
        self,
        plan: DeltaPlan,
        store_name: str,
        file_paths: dict[int, Path],
    ) -> UploadSummary:
        """Execute a DeltaPlan: replace updated docs, upload added docs, skip unchanged."""
        summary = UploadSummary(store_name=store_name, skipped=len(plan.skipped))
        operations_run = 0

        for article, old_docs in plan.updated:
            try:
                if operations_run > 0 and self.upload_delay_seconds > 0:
                    self._sleep(self.upload_delay_seconds)
                # Upload replacement first so an upload error never deletes the existing doc.
                self.upload_article(store_name, article, file_paths[article.article_id])
                summary.updated += 1
                summary.files_uploaded += 1
                summary.chunks_embedded += article.estimated_chunks
                summary.changed_slugs.append(article.slug)
                for old_doc in old_docs:
                    try:
                        self.delete_document(old_doc.resource_name)
                    except Exception as del_exc:  # noqa: BLE001
                        logger.warning(
                            "Uploaded replacement for %s but failed deleting stale doc %s "
                            "(will be cleaned up on next run): %s",
                            article.filename,
                            old_doc.resource_name,
                            del_exc,
                        )
            except Exception as exc:  # noqa: BLE001
                summary.failed += 1
                summary.errors.append(f"update {article.filename}: {exc}")
                logger.exception("Failed updating %s", article.filename)
            operations_run += 1

        for article in plan.added:
            try:
                if operations_run > 0 and self.upload_delay_seconds > 0:
                    self._sleep(self.upload_delay_seconds)
                self.upload_article(store_name, article, file_paths[article.article_id])
                summary.added += 1
                summary.files_uploaded += 1
                summary.chunks_embedded += article.estimated_chunks
                summary.changed_slugs.append(article.slug)
            except Exception as exc:  # noqa: BLE001
                summary.failed += 1
                summary.errors.append(f"add {article.filename}: {exc}")
                logger.exception("Failed adding %s", article.filename)
            operations_run += 1

        return summary
