"""Unit tests for stateless delta detection and local state helpers."""

from __future__ import annotations

from pathlib import Path

from src.cleaner import CleanedArticle
from src.delta import RemoteDocInfo, compute_delta, load_local_state, save_local_state


def _article(article_id: int, content_hash: str, slug: str = "art") -> CleanedArticle:
    return CleanedArticle(
        article_id=article_id,
        title=f"Title {article_id}",
        slug=f"{slug}-{article_id}",
        filename=f"{slug}-{article_id}.md",
        html_url=f"https://example.com/articles/{article_id}",
        updated_at="2026-12-01T00:00:00Z",
        markdown=f"# Title {article_id}\n",
        content_hash=content_hash,
        estimated_chunks=1,
    )


def _remote(name: str, article_id: int, content_hash: str) -> RemoteDocInfo:
    return RemoteDocInfo(
        resource_name=name,
        article_id=article_id,
        content_hash=content_hash,
        updated_at="2026-12-01T00:00:00Z",
        display_name=f"art-{article_id}.md",
    )


def test_compute_delta_classifies_added_updated_skipped_and_duplicates() -> None:
    articles = [
        _article(1, "hash_same"),
        _article(2, "hash_new"),
        _article(3, "hash_brand_new"),
        _article(4, "hash_dup"),
    ]
    remote_docs = [
        _remote("store/doc1", 1, "hash_same"),
        _remote("store/doc2", 2, "hash_old"),
        _remote("store/doc4a", 4, "hash_dup"),
        _remote("store/doc4b", 4, "hash_dup"),
    ]

    plan = compute_delta(articles, remote_docs)

    assert [a.article_id for a in plan.skipped] == [1]
    assert [a.article_id for a in plan.added] == [3]

    updated_map = {art.article_id: [d.resource_name for d in old] for art, old in plan.updated}
    assert updated_map == {
        2: ["store/doc2"],
        4: ["store/doc4a", "store/doc4b"],
    }


def test_local_state_roundtrip(tmp_path: Path) -> None:
    state_file = tmp_path / "state.json"
    assert load_local_state(state_file) == []

    articles = [_article(10, "aaa111"), _article(20, "bbb222")]
    save_local_state(state_file, articles)

    loaded = load_local_state(state_file)
    assert len(loaded) == 2
    plan = compute_delta(articles, loaded)
    assert len(plan.skipped) == 2
    assert plan.added == []
    assert plan.updated == []
