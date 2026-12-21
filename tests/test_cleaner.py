"""Unit tests for HTML cleaning, Markdown normalization, hashing, and chunk estimates."""

from __future__ import annotations

from pathlib import Path

from src.cleaner import (
    build_article_markdown,
    clean_html_to_markdown,
    compute_content_hash,
    estimate_chunk_count,
    write_articles,
)
from src.scraper import RawArticle


def test_clean_html_preserves_headings_links_and_code_blocks() -> None:
    html = """
    <nav><a href="/home">Top Nav</a></nav>
    <div class="ad-banner">Buy now!</div>
    <div class="article-votes">Was this helpful?</div>
    <aside class="sidebar">Related links</aside>
    <script>console.log("tracking")</script>
    <style>.hidden { display: none; }</style>
    <p><a name="Intro"></a></p>
    <h2 id="h_1"><span style="color:#434343;">Getting Started</span></h2>
    <p>Jump to <a href="#NextSteps">Next Steps</a> or read
    <a href="/hc/en-us/articles/18823504383891">the setup guide</a>.</p>
    <p>Use inline <code>POST</code> requests:</p>
    <pre><code class="language-json">{"status": "ok"}</code></pre>
    <footer>Copyright notice</footer>
    """
    md = clean_html_to_markdown(html)

    assert "## Getting Started" in md
    assert "[Next Steps](#NextSteps)" in md
    assert "[the setup guide](/hc/en-us/articles/18823504383891)" in md
    assert "`POST`" in md
    assert '```json\n{"status": "ok"}\n```' in md

    assert "Top Nav" not in md
    assert "Buy now!" not in md
    assert "Was this helpful?" not in md
    assert "Related links" not in md
    assert "console.log" not in md
    assert ".hidden" not in md
    assert "Copyright notice" not in md


def test_clean_html_keeps_legitimate_words_containing_ad_or_nav() -> None:
    html = """
    <div class="upload-instructions">
      <p>Adding your address and loading the header video completes setup.</p>
    </div>
    """
    md = clean_html_to_markdown(html)
    assert "Adding your address and loading the header video completes setup." in md


def test_clean_html_normalizes_non_breaking_spaces() -> None:
    html = "<p>Step\u00a0one:\u00a0paste\u00a0URL.</p>"
    md = clean_html_to_markdown(html)
    assert "\u00a0" not in md
    assert md == "Step one: paste URL."


def test_build_article_markdown_prepends_url_and_hashes_deterministically() -> None:
    raw = RawArticle(
        article_id=360051014713,
        title="How to Use YouTube with OptiSigns",
        slug="how-to-use-youtube-with-optisigns",
        html_url="https://support.optisigns.com/hc/en-us/articles/360051014713-How-to-Use-YouTube-with-OptiSigns",
        updated_at="2026-11-25T18:07:32Z",
        body_html="<h2>Steps</h2><ul><li>Paste the link.</li></ul>",
    )
    cleaned_a = build_article_markdown(raw, chunk_max_tokens=500, chunk_overlap_tokens=80)
    cleaned_b = build_article_markdown(raw, chunk_max_tokens=500, chunk_overlap_tokens=80)

    assert cleaned_a.filename == "how-to-use-youtube-with-optisigns.md"
    assert cleaned_a.content_hash == cleaned_b.content_hash
    assert cleaned_a.content_hash == compute_content_hash(cleaned_a.markdown)
    assert f"Article URL: {raw.html_url}" in cleaned_a.markdown
    assert f"Source — Article URL: {raw.html_url}" in cleaned_a.markdown
    assert "---\n\n## Steps" in cleaned_a.markdown
    assert "- Paste the link." in cleaned_a.markdown
    assert cleaned_a.estimated_chunks == 1


def test_estimate_chunk_count_handles_empty_single_and_overlap_windows() -> None:
    assert estimate_chunk_count("", 500, 80) == 0
    assert estimate_chunk_count("one two three", 500, 80) == 1

    ten_words = " ".join(f"w{i}" for i in range(10))
    # step = 6 - 2 = 4 -> [0..6), [4..10) => 2 chunks
    assert estimate_chunk_count(ten_words, 6, 2) == 2

    eleven_words = " ".join(f"w{i}" for i in range(11))
    # step = 4 -> [0..6), [4..10), [8..11) => 3 chunks
    assert estimate_chunk_count(eleven_words, 6, 2) == 3


def test_write_articles_creates_utf8_markdown_files(tmp_path: Path) -> None:
    raw = RawArticle(
        article_id=101,
        title="Sample",
        slug="sample-article",
        html_url="https://example.com/hc/en-us/articles/101-Sample",
        updated_at="2026-12-01T00:00:00Z",
        body_html="<p>Hello world</p>",
    )
    cleaned = build_article_markdown(raw)
    paths = write_articles([cleaned], tmp_path)

    assert paths[101] == tmp_path / "sample-article.md"
    assert paths[101].read_text(encoding="utf-8") == cleaned.markdown
