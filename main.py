"""CLI entrypoint for the KB Delta Indexer daily pipeline."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections.abc import Sequence

from src.cleaner import build_article_markdown, write_articles
from src.config import load_settings
from src.delta import compute_delta, load_local_state, save_local_state
from src.reporter import RunReport, publish_to_gist, write_local_report
from src.scraper import ZendeskScraper
from src.uploader import GeminiStoreUploader

logger = logging.getLogger(__name__)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scrape Help Center articles to Markdown and delta-sync to Gemini File Search."
    )
    parser.add_argument(
        "--scrape-only",
        action="store_true",
        help="Scrape, normalize Markdown, and run local delta check without calling Gemini API.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute delta without uploading or mutating remote/local state.",
    )
    parser.add_argument(
        "--max-articles",
        type=int,
        default=None,
        help="Override MAX_ARTICLES (0 fetches all published articles).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args(argv)
    started = time.monotonic()

    settings = load_settings()
    max_articles = settings.max_articles if args.max_articles is None else args.max_articles
    if max_articles < 0:
        logger.error("--max-articles must be >= 0 (got %d).", max_articles)
        return 1
    if 0 < max_articles < 30:
        logger.warning(
            "max_articles=%d is below the recommended minimum of 30 articles.", max_articles
        )

    api_key = settings.resolved_api_key
    if not args.scrape_only and not args.dry_run and not api_key:
        logger.error("Missing API key. Set API_KEY (or GEMINI_API_KEY) in environment or .env.")
        return 1

    # 1. Scrape Zendesk Help Center articles
    logger.info(
        "Scraping up to %s articles from %s (%s)...",
        "ALL" if max_articles == 0 else max_articles,
        settings.zendesk_base_url,
        settings.zendesk_locale,
    )
    with ZendeskScraper(
        base_url=settings.zendesk_base_url,
        locale=settings.zendesk_locale,
    ) as scraper:
        raw_articles = scraper.fetch_articles(max_articles=max_articles)

    # 2. Clean HTML -> Markdown and save <slug>.md
    cleaned_articles = [
        build_article_markdown(
            raw,
            chunk_max_tokens=settings.chunk_max_tokens,
            chunk_overlap_tokens=settings.chunk_overlap_tokens,
        )
        for raw in raw_articles
    ]
    file_paths = write_articles(cleaned_articles, settings.output_dir)
    total_estimated_chunks = sum(a.estimated_chunks for a in cleaned_articles)
    logger.info(
        "Saved %d clean Markdown files to %s (estimated total chunks=%d).",
        len(cleaned_articles),
        settings.output_dir,
        total_estimated_chunks,
    )

    # 3. Offline scrape-only mode
    if args.scrape_only:
        remote_docs = load_local_state(settings.local_state_path)
        plan = compute_delta(cleaned_articles, remote_docs)
        save_local_state(settings.local_state_path, cleaned_articles)

        changed_slugs = [a.slug for a in plan.added] + [a.slug for a, _ in plan.updated]
        duration = time.monotonic() - started
        report = RunReport.create(
            mode="scrape-only",
            store_name="local",
            total_scraped=len(cleaned_articles),
            added=len(plan.added),
            updated=len(plan.updated),
            skipped=len(plan.skipped),
            files_uploaded=0,
            chunks_embedded=0,
            failed=0,
            duration_seconds=duration,
            changed_slugs=changed_slugs,
        )
        write_local_report(report, settings.last_run_report_path)
        logger.info(
            "Scrape-only complete | total=%d | added=%d updated=%d skipped=%d | "
            "files_uploaded=0 chunks_embedded=0 | estimated_chunks=%d | duration=%.2fs",
            report.total_scraped,
            report.added,
            report.updated,
            report.skipped,
            total_estimated_chunks,
            report.duration_seconds,
        )
        return 0

    # 4. Dry-run mode (no uploads, no state mutation)
    if args.dry_run:
        store_name = "local-dry-run"
        if api_key:
            uploader = GeminiStoreUploader(
                api_key=api_key,
                chunk_max_tokens=settings.chunk_max_tokens,
                chunk_overlap_tokens=settings.chunk_overlap_tokens,
                upload_delay_seconds=settings.upload_delay_seconds,
            )
            found = uploader.find_store(
                store_name=settings.file_search_store_name,
                display_name=settings.store_display_name,
            )
            if found:
                store_name = found
                remote_docs = uploader.list_remote_documents(found)
            else:
                store_name = f"not-created:{settings.store_display_name}"
                remote_docs = []
        else:
            remote_docs = load_local_state(settings.local_state_path)

        plan = compute_delta(cleaned_articles, remote_docs)
        changed_slugs = [a.slug for a in plan.added] + [a.slug for a, _ in plan.updated]
        duration = time.monotonic() - started
        planned_chunks = sum(a.estimated_chunks for a in plan.added) + sum(
            a.estimated_chunks for a, _ in plan.updated
        )
        report = RunReport.create(
            mode="dry-run",
            store_name=store_name,
            total_scraped=len(cleaned_articles),
            added=len(plan.added),
            updated=len(plan.updated),
            skipped=len(plan.skipped),
            files_uploaded=0,
            chunks_embedded=0,
            failed=0,
            duration_seconds=duration,
            changed_slugs=changed_slugs,
        )
        write_local_report(report, settings.last_run_report_path)
        logger.info(
            "Dry-run complete | store=%s | total=%d | added=%d updated=%d skipped=%d | "
            "planned_uploads=%d planned_chunks=%d | duration=%.2fs",
            store_name,
            report.total_scraped,
            report.added,
            report.updated,
            report.skipped,
            len(changed_slugs),
            planned_chunks,
            report.duration_seconds,
        )
        return 0

    # 5. Full stateless delta sync to Gemini File Search Store
    uploader = GeminiStoreUploader(
        api_key=api_key,
        chunk_max_tokens=settings.chunk_max_tokens,
        chunk_overlap_tokens=settings.chunk_overlap_tokens,
        upload_delay_seconds=settings.upload_delay_seconds,
    )
    store_name = uploader.resolve_or_create_store(
        store_name=settings.file_search_store_name,
        display_name=settings.store_display_name,
    )
    remote_docs = uploader.list_remote_documents(store_name)
    plan = compute_delta(cleaned_articles, remote_docs)
    logger.info(
        "Delta plan for %s | added=%d updated=%d skipped=%d (remote_docs=%d)",
        store_name,
        len(plan.added),
        len(plan.updated),
        len(plan.skipped),
        len(remote_docs),
    )

    summary = uploader.sync(plan=plan, store_name=store_name, file_paths=file_paths)
    if summary.failed == 0:
        save_local_state(settings.local_state_path, cleaned_articles)

    changed_slugs = [a.slug for a in plan.added] + [a.slug for a, _ in plan.updated]
    duration = time.monotonic() - started
    report = RunReport.create(
        mode="sync",
        store_name=store_name,
        total_scraped=len(cleaned_articles),
        added=summary.added,
        updated=summary.updated,
        skipped=summary.skipped,
        files_uploaded=summary.files_uploaded,
        chunks_embedded=summary.chunks_embedded,
        failed=summary.failed,
        duration_seconds=duration,
        changed_slugs=changed_slugs,
    )
    write_local_report(report, settings.last_run_report_path)

    if settings.gist_id and settings.gist_token:
        publish_to_gist(report, settings.gist_id, settings.gist_token)

    logger.info(
        "Sync complete | store=%s | total=%d | added=%d updated=%d skipped=%d | "
        "files_uploaded=%d chunks_embedded=%d | failed=%d | duration=%.2fs",
        store_name,
        report.total_scraped,
        report.added,
        report.updated,
        report.skipped,
        report.files_uploaded,
        report.chunks_embedded,
        report.failed,
        report.duration_seconds,
    )
    if summary.errors:
        for err in summary.errors:
            logger.error("Upload error: %s", err)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
