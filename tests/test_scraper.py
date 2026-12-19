"""Unit tests for the Zendesk Help Center scraper using mocked HTTP responses."""

from __future__ import annotations

import httpx
import respx

from src.scraper import ZendeskScraper, build_slug


def test_build_slug_strips_numeric_id_prefix_and_sanitizes() -> None:
    slug = build_slug(
        "https://support.example.com/hc/en-us/articles/360051014713-How-to-Use-YouTube!",
        "Fallback Title",
        360051014713,
    )
    assert slug == "how-to-use-youtube"


@respx.mock
def test_scraper_includes_priority_article_skips_drafts_paginates_and_dedupes_slugs() -> None:
    base = "https://support.example.com"

    # Priority article
    respx.get(f"{base}/api/v2/help_center/en-us/articles/360051014713.json").mock(
        return_value=httpx.Response(
            200,
            json={
                "article": {
                    "id": 360051014713,
                    "title": "How to Use YouTube",
                    "html_url": f"{base}/hc/en-us/articles/360051014713-How-to-Use-YouTube",
                    "updated_at": "2026-11-25T18:07:32Z",
                    "draft": False,
                    "body": "<p>YouTube guide</p>",
                }
            },
        )
    )

    # Priority search
    respx.get(f"{base}/api/v2/help_center/articles/search.json").mock(
        return_value=httpx.Response(
            200,
            json={
                "results": [
                    {
                        "id": 360051014713,  # duplicate ID should be ignored
                        "title": "How to Use YouTube",
                        "html_url": f"{base}/hc/en-us/articles/360051014713-How-to-Use-YouTube",
                        "updated_at": "2026-11-25T18:07:32Z",
                        "draft": False,
                        "body": "<p>YouTube guide</p>",
                    },
                    {
                        "id": 200,
                        "title": "Draft Article",
                        "html_url": f"{base}/hc/en-us/articles/200-Draft",
                        "updated_at": "2026-11-01T00:00:00Z",
                        "draft": True,
                        "body": "<p>Hidden</p>",
                    },
                ]
            },
        )
    )

    page2_url = f"{base}/api/v2/help_center/en-us/articles.json?per_page=100&page=2"
    respx.get(f"{base}/api/v2/help_center/en-us/articles.json?per_page=100").mock(
        return_value=httpx.Response(
            200,
            json={
                "articles": [
                    {
                        "id": 1,
                        "title": "Same Name",
                        "html_url": f"{base}/hc/en-us/articles/1-Same-Name",
                        "updated_at": "2026-12-01T00:00:00Z",
                        "draft": False,
                        "body": "<p>First</p>",
                    },
                    {
                        "id": 2,
                        "title": "Empty Body",
                        "html_url": f"{base}/hc/en-us/articles/2-Empty",
                        "updated_at": "2026-12-01T00:00:00Z",
                        "draft": False,
                        "body": "   ",
                    },
                ],
                "next_page": page2_url,
            },
        )
    )
    respx.get(page2_url).mock(
        return_value=httpx.Response(
            200,
            json={
                "articles": [
                    {
                        "id": 3,
                        "title": "Same Name",
                        "html_url": f"{base}/hc/en-us/articles/3-Same-Name",
                        "updated_at": "2026-12-02T00:00:00Z",
                        "draft": False,
                        "body": "<p>Second</p>",
                    }
                ],
                "next_page": None,
            },
        )
    )

    with ZendeskScraper(base_url=base) as scraper:
        articles = scraper.fetch_articles(
            max_articles=30,
            priority_ids=(360051014713,),
            priority_queries=("YouTube",),
        )

    ids = [a.article_id for a in articles]
    assert ids == [360051014713, 1, 3]
    slugs = [a.slug for a in articles]
    assert slugs == ["how-to-use-youtube", "same-name-1", "same-name-3"]


@respx.mock
def test_scraper_respects_max_articles_and_keeps_priority_id() -> None:
    base = "https://support.example.com"
    respx.get(f"{base}/api/v2/help_center/en-us/articles/360051014713.json").mock(
        return_value=httpx.Response(
            200,
            json={
                "article": {
                    "id": 360051014713,
                    "title": "YouTube Guide",
                    "html_url": f"{base}/hc/en-us/articles/360051014713-YouTube-Guide",
                    "updated_at": "2026-11-25T18:07:32Z",
                    "draft": False,
                    "body": "<p>Content</p>",
                }
            },
        )
    )
    respx.get(f"{base}/api/v2/help_center/en-us/articles.json?per_page=100").mock(
        return_value=httpx.Response(
            200,
            json={
                "articles": [
                    {
                        "id": idx,
                        "title": f"Article {idx}",
                        "html_url": f"{base}/hc/en-us/articles/{idx}-Article-{idx}",
                        "updated_at": "2026-12-01T00:00:00Z",
                        "draft": False,
                        "body": f"<p>Body {idx}</p>",
                    }
                    for idx in range(100, 140)
                ],
                "next_page": None,
            },
        )
    )

    with ZendeskScraper(base_url=base) as scraper:
        articles = scraper.fetch_articles(
            max_articles=30,
            priority_ids=(360051014713,),
            priority_queries=(),
        )

    assert len(articles) == 30
    assert articles[0].article_id == 360051014713
