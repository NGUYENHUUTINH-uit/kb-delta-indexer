"""Stateless delta detection between scraped articles and indexed documents."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from src.cleaner import CleanedArticle


@dataclass(frozen=True, slots=True)
class RemoteDocInfo:
    """Metadata representation of a document currently stored in the knowledge base."""

    resource_name: str
    article_id: int
    content_hash: str
    updated_at: str
    display_name: str


@dataclass(frozen=True, slots=True)
class DeltaPlan:
    """Delta sync plan categorizing articles into added, updated, and skipped."""

    added: list[CleanedArticle]
    updated: list[tuple[CleanedArticle, list[RemoteDocInfo]]]
    skipped: list[CleanedArticle]


def compute_delta(
    articles: list[CleanedArticle],
    remote_docs: list[RemoteDocInfo],
) -> DeltaPlan:
    """Classify each article against existing remote documents by article_id and hash."""
    by_id: dict[int, list[RemoteDocInfo]] = {}
    for doc in remote_docs:
        by_id.setdefault(doc.article_id, []).append(doc)

    added: list[CleanedArticle] = []
    updated: list[tuple[CleanedArticle, list[RemoteDocInfo]]] = []
    skipped: list[CleanedArticle] = []

    for article in articles:
        existing = by_id.get(article.article_id)
        if not existing:
            added.append(article)
        elif len(existing) == 1 and existing[0].content_hash == article.content_hash:
            skipped.append(article)
        else:
            # Content hash changed OR duplicate remote docs exist for the same article_id
            updated.append((article, existing))

    return DeltaPlan(added=added, updated=updated, skipped=skipped)


def load_local_state(state_path: Path) -> list[RemoteDocInfo]:
    """Load local JSON state into RemoteDocInfo entries for offline/scrape-only runs."""
    if not state_path.exists():
        return []
    raw = json.loads(state_path.read_text(encoding="utf-8"))
    entries = raw.get("articles", {}) if isinstance(raw, dict) else {}
    docs: list[RemoteDocInfo] = []
    for article_id_str, info in entries.items():
        if not isinstance(info, dict):
            continue
        docs.append(
            RemoteDocInfo(
                resource_name=f"local:{article_id_str}",
                article_id=int(article_id_str),
                content_hash=str(info.get("content_hash", "")),
                updated_at=str(info.get("updated_at", "")),
                display_name=str(info.get("filename", "")),
            )
        )
    return docs


def save_local_state(state_path: Path, articles: list[CleanedArticle]) -> None:
    """Persist article hashes locally for audit and offline scrape-only delta checks."""
    state_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "articles": {
            str(article.article_id): {
                "slug": article.slug,
                "filename": article.filename,
                "content_hash": article.content_hash,
                "updated_at": article.updated_at,
                "html_url": article.html_url,
                "estimated_chunks": article.estimated_chunks,
            }
            for article in articles
        }
    }
    state_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
