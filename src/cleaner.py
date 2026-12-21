"""HTML cleaning and Markdown normalization for Help Center articles."""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup, Tag
from markdownify import MarkdownConverter

from src.scraper import RawArticle

DROP_TAGS: tuple[str, ...] = (
    "script",
    "style",
    "noscript",
    "nav",
    "footer",
    "aside",
    "iframe",
    "form",
    "button",
    "svg",
)

UNWANTED_ATTR_TOKENS: frozenset[str] = frozenset(
    {
        "ad",
        "ads",
        "advert",
        "advertisement",
        "adunit",
        "adsense",
        "nav",
        "navbar",
        "navigation",
        "breadcrumb",
        "breadcrumbs",
        "cookie",
        "cookies",
        "cookiebanner",
        "sidebar",
        "footer",
        "share",
        "sharebar",
        "social",
        "vote",
        "votes",
        "voting",
        "feedback",
        "promo",
    }
)

PROTECTED_CONTENT_TAGS: frozenset[str] = frozenset(
    {"html", "body", "article", "main", "h1", "h2", "h3", "h4", "h5", "h6", "pre", "code", "a"}
)


@dataclass(frozen=True, slots=True)
class CleanedArticle:
    """Normalized Markdown article with deterministic hash and chunk estimate."""

    article_id: int
    title: str
    slug: str
    filename: str
    html_url: str
    updated_at: str
    markdown: str
    content_hash: str
    estimated_chunks: int


def _extract_code_language(el: Tag) -> str:
    """Extract fenced code language from class='language-...' or 'lang-...'."""
    candidates: list[Tag] = [el]
    if el.name == "pre":
        code_child = el.find("code")
        if isinstance(code_child, Tag):
            candidates.insert(0, code_child)
    for node in candidates:
        classes = node.get("class") or []
        if isinstance(classes, str):
            classes = classes.split()
        for cls in classes:
            match = re.match(r"^(?:language|lang)-([a-zA-Z0-9_+-]+)$", cls)
            if match:
                return match.group(1).lower()
    return ""


class _CleanMarkdownConverter(MarkdownConverter):
    """Markdownify subclass preserving relative links and fenced code languages."""

    def convert_pre(self, el: Any, text: str, parent_tags: set[str] | None = None) -> str:
        if not text:
            return ""
        code_language = _extract_code_language(el)
        code_text = text.strip("\n")
        return f"\n\n```{code_language}\n{code_text}\n```\n\n"


def _has_unwanted_token(value: str) -> bool:
    tokens = {t for t in re.split(r"[^a-z0-9]+", value.lower()) if t}
    if tokens & UNWANTED_ATTR_TOKENS:
        return True
    return "banner" in tokens and bool(tokens & {"ad", "ads", "cookie", "promo"})


def _is_unwanted_element(tag: Tag) -> bool:
    if tag.attrs is None or tag.name in PROTECTED_CONTENT_TAGS:
        return False
    classes = tag.get("class") or []
    if isinstance(classes, list):
        class_str = " ".join(str(c) for c in classes)
    else:
        class_str = str(classes)
    el_id = str(tag.get("id") or "")
    combined = f"{class_str} {el_id}".strip()
    return bool(combined) and _has_unwanted_token(combined)


def _is_empty_anchor(tag: Tag) -> bool:
    if tag.name != "a":
        return False
    if tag.get("href"):
        return False
    if tag.find("img"):
        return False
    return not tag.get_text(strip=True)


def clean_html_to_markdown(html: str) -> str:
    """Strip chrome/noise from HTML and convert cleanly to normalized Markdown."""
    if not html or not html.strip():
        return ""

    soup = BeautifulSoup(html, "html.parser")

    # 1. Remove non-content / chrome tags
    for tag in list(soup.find_all(DROP_TAGS)):
        tag.decompose()

    # 2. Remove ad/nav/cookie/sidebar/share/vote containers
    for tag in list(soup.find_all(True)):
        if tag.attrs is None:
            continue
        if _is_unwanted_element(tag):
            tag.decompose()

    # 3. Remove empty <a name="..."></a> anchors
    for anchor in list(soup.find_all("a")):
        if anchor.attrs is not None and _is_empty_anchor(anchor):
            anchor.decompose()

    # 4. Remove empty paragraphs left after anchor cleanup
    for paragraph in list(soup.find_all("p")):
        if paragraph.attrs is None:
            continue
        if not paragraph.find("img") and not paragraph.get_text(strip=True):
            paragraph.decompose()

    # 5. Unwrap purely stylistic inline wrappers so headings/emphasis render cleanly
    for wrapper in list(soup.find_all(["span", "font"])):
        if wrapper.attrs is not None:
            wrapper.unwrap()

    converter = _CleanMarkdownConverter(
        heading_style="ATX",
        bullets="-",
        code_language_callback=_extract_code_language,
    )
    markdown = converter.convert_soup(soup)

    # Normalize line endings, non-breaking spaces, trailing spaces, excess blank lines
    markdown = markdown.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    lines = [line.rstrip() for line in markdown.split("\n")]
    normalized = "\n".join(lines)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized).strip()
    return normalized


def estimate_chunk_count(text: str, max_tokens: int, overlap_tokens: int) -> int:
    """Estimate chunk count using whitespace token windows matching Gemini chunking."""
    tokens = text.split()
    if not tokens:
        return 0
    if len(tokens) <= max_tokens:
        return 1
    step = max(1, max_tokens - overlap_tokens)
    return 1 + math.ceil((len(tokens) - max_tokens) / step)


def compute_content_hash(markdown: str) -> str:
    """Return a deterministic 16-hex-char SHA-256 hash of normalized Markdown."""
    return hashlib.sha256(markdown.encode("utf-8")).hexdigest()[:16]


def build_article_markdown(
    article: RawArticle,
    chunk_max_tokens: int = 500,
    chunk_overlap_tokens: int = 80,
) -> CleanedArticle:
    """Convert a RawArticle into a CleanedArticle with source metadata and hash."""
    body_markdown = clean_html_to_markdown(article.body_html)

    header_lines = [
        f"# {article.title}",
        "",
        f"Article URL: {article.html_url}",
        f"Article ID: {article.article_id}",
        f"Updated At: {article.updated_at}",
        "",
        "---",
        "",
        "",
    ]
    footer_lines = [
        "",
        "---",
        f"Source — Article URL: {article.html_url}",
        "",
    ]
    markdown = "\n".join(header_lines) + body_markdown + "\n" + "\n".join(footer_lines)
    markdown = re.sub(r"\n{3,}", "\n\n", markdown)

    content_hash = compute_content_hash(markdown)
    estimated_chunks = estimate_chunk_count(markdown, chunk_max_tokens, chunk_overlap_tokens)
    filename = f"{article.slug}.md"

    return CleanedArticle(
        article_id=article.article_id,
        title=article.title,
        slug=article.slug,
        filename=filename,
        html_url=article.html_url,
        updated_at=article.updated_at,
        markdown=markdown,
        content_hash=content_hash,
        estimated_chunks=estimated_chunks,
    )


def write_articles(articles: list[CleanedArticle], output_dir: Path) -> dict[int, Path]:
    """Write normalized Markdown files to output_dir and return {article_id: Path}."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[int, Path] = {}
    for article in articles:
        file_path = output_dir / article.filename
        file_path.write_text(article.markdown, encoding="utf-8", newline="\n")
        paths[article.article_id] = file_path
    return paths
