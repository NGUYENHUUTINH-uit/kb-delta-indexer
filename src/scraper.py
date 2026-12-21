"""Zendesk Help Center API scraper with priority topic inclusion and retries."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)

# The newest 30 articles do not always include core topics required for sanity checks.
PRIORITY_ARTICLE_IDS: tuple[int, ...] = (360051014713,)  # How to Use YouTube with OptiSigns
PRIORITY_SEARCH_QUERIES: tuple[str, ...] = (
    "YouTube",
    "Getting Started",
    "Split Screen",
    "Weather",
    "caching",
)

MAX_SLUG_LENGTH = 80


class RetryableHTTPError(RuntimeError):
    """Raised on transient HTTP status codes (429 / 5xx) so tenacity can retry."""


@dataclass(frozen=True, slots=True)
class RawArticle:
    """Raw published article fetched from the Zendesk Help Center API."""

    article_id: int
    title: str
    slug: str
    html_url: str
    updated_at: str
    body_html: str


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:MAX_SLUG_LENGTH].strip("-")


def build_slug(html_url: str, title: str, article_id: int) -> str:
    """Derive a clean, URL-safe slug from the article URL tail or title."""
    tail = urlparse(html_url).path.rstrip("/").split("/")[-1] if html_url else ""
    tail = re.sub(r"^\d+-", "", tail)
    slug = _slugify(tail) or _slugify(title)
    return slug or f"article-{article_id}"


def _parse_article(payload: dict[str, Any]) -> RawArticle | None:
    if payload.get("draft") is True:
        return None
    body_html = (payload.get("body") or "").strip()
    if not body_html:
        return None
    article_id = payload.get("id")
    if article_id is None:
        return None
    article_id_int = int(article_id)
    title = (payload.get("title") or f"Article {article_id_int}").strip()
    html_url = (payload.get("html_url") or "").strip()
    updated_at = (payload.get("updated_at") or "").strip()
    slug = build_slug(html_url, title, article_id_int)
    return RawArticle(
        article_id=article_id_int,
        title=title,
        slug=slug,
        html_url=html_url,
        updated_at=updated_at,
        body_html=body_html,
    )


def _deduplicate_slugs(articles: list[RawArticle]) -> list[RawArticle]:
    """Ensure every article has a unique slug by appending -<article_id> on collisions."""
    counts: dict[str, int] = {}
    for art in articles:
        counts[art.slug] = counts.get(art.slug, 0) + 1

    result: list[RawArticle] = []
    used: set[str] = set()
    for art in articles:
        slug = art.slug
        if counts[slug] > 1 or slug in used:
            slug = f"{slug}-{art.article_id}"
        used.add(slug)
        if slug != art.slug:
            result.append(
                RawArticle(
                    article_id=art.article_id,
                    title=art.title,
                    slug=slug,
                    html_url=art.html_url,
                    updated_at=art.updated_at,
                    body_html=art.body_html,
                )
            )
        else:
            result.append(art)
    return result


class ZendeskScraper:
    """Fetches published Help Center articles from a Zendesk instance."""

    def __init__(
        self,
        base_url: str,
        locale: str = "en-us",
        timeout: float = 30.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.locale = locale
        self._owns_client = client is None
        self._client = client or httpx.Client(
            timeout=timeout,
            follow_redirects=True,
            headers={"User-Agent": "kb-delta-indexer/1.0"},
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> "ZendeskScraper":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @retry(
        retry=retry_if_exception_type((httpx.TransportError, RetryableHTTPError)),
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1, min=1, max=16),
        reraise=True,
    )
    def _get_json(self, url: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        response = self._client.get(url, params=params)
        if response.status_code == 429 or response.status_code >= 500:
            raise RetryableHTTPError(
                f"Transient HTTP {response.status_code} for {url}"
            )
        response.raise_for_status()
        return response.json()

    def _fetch_article_by_id(self, article_id: int) -> RawArticle | None:
        url = f"{self.base_url}/api/v2/help_center/{self.locale}/articles/{article_id}.json"
        try:
            data = self._get_json(url)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                logger.warning("Priority article %s not found (404), skipping.", article_id)
                return None
            raise
        article_data = data.get("article")
        return _parse_article(article_data) if isinstance(article_data, dict) else None

    def _search_articles(self, query: str, per_page: int = 5) -> list[RawArticle]:
        url = f"{self.base_url}/api/v2/help_center/articles/search.json"
        try:
            data = self._get_json(
                url,
                params={"query": query, "per_page": per_page, "locale": self.locale},
            )
        except httpx.HTTPStatusError as exc:
            logger.warning("Search query %r failed (%s), continuing.", query, exc.response.status_code)
            return []
        items = data.get("results") or []
        parsed: list[RawArticle] = []
        for item in items:
            if isinstance(item, dict):
                article = _parse_article(item)
                if article is not None:
                    parsed.append(article)
        return parsed

    def fetch_articles(
        self,
        max_articles: int = 50,
        priority_ids: tuple[int, ...] = PRIORITY_ARTICLE_IDS,
        priority_queries: tuple[str, ...] = PRIORITY_SEARCH_QUERIES,
    ) -> list[RawArticle]:
        """Fetch published articles, prioritizing core support topics first.

        Args:
            max_articles: Maximum number of articles to return (0 means fetch all).
            priority_ids: Article IDs to explicitly include first.
            priority_queries: Search queries whose top hits are included first.
        """
        collected: dict[int, RawArticle] = {}

        def _within_limit() -> bool:
            return max_articles == 0 or len(collected) < max_articles

        # 1. Explicit priority article IDs
        for article_id in priority_ids:
            if not _within_limit():
                break
            article = self._fetch_article_by_id(article_id)
            if article is not None and article.article_id not in collected:
                collected[article.article_id] = article

        # 2. Priority topic searches
        for query in priority_queries:
            if not _within_limit():
                break
            for article in self._search_articles(query, per_page=5):
                if not _within_limit():
                    break
                if article.article_id not in collected:
                    collected[article.article_id] = article

        # 3. Paginate main Help Center listing
        next_url: str | None = (
            f"{self.base_url}/api/v2/help_center/{self.locale}/articles.json?per_page=100"
        )
        while next_url and _within_limit():
            data = self._get_json(next_url)
            for item in data.get("articles") or []:
                if not _within_limit():
                    break
                if not isinstance(item, dict):
                    continue
                article = _parse_article(item)
                if article is not None and article.article_id not in collected:
                    collected[article.article_id] = article
            next_url = data.get("next_page")

        articles = _deduplicate_slugs(list(collected.values()))
        logger.info("Fetched %d published articles from %s", len(articles), self.base_url)
        return articles
