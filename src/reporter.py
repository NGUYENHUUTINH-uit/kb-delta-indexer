"""Run summary artifact writer and optional public GitHub Gist publisher."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger(__name__)

MAX_HISTORY_LINES = 100
REPORT_FILENAME = "last_run_report.json"
HISTORY_FILENAME = "run_history.log"


@dataclass(frozen=True, slots=True)
class RunReport:
    """Structured summary of a single pipeline execution."""

    timestamp_utc: str
    mode: str
    store_name: str
    total_scraped: int
    added: int
    updated: int
    skipped: int
    files_uploaded: int
    chunks_embedded: int
    failed: int
    duration_seconds: float
    changed_slugs: list[str]

    @classmethod
    def create(
        cls,
        *,
        mode: str,
        store_name: str,
        total_scraped: int,
        added: int,
        updated: int,
        skipped: int,
        files_uploaded: int,
        chunks_embedded: int,
        failed: int,
        duration_seconds: float,
        changed_slugs: list[str],
    ) -> "RunReport":
        return cls(
            timestamp_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            mode=mode,
            store_name=store_name,
            total_scraped=total_scraped,
            added=added,
            updated=updated,
            skipped=skipped,
            files_uploaded=files_uploaded,
            chunks_embedded=chunks_embedded,
            failed=failed,
            duration_seconds=round(duration_seconds, 2),
            changed_slugs=changed_slugs,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_history_line(self) -> str:
        return (
            f"{self.timestamp_utc} | mode={self.mode} | scraped={self.total_scraped} | "
            f"added={self.added} updated={self.updated} skipped={self.skipped} | "
            f"files_uploaded={self.files_uploaded} chunks_embedded={self.chunks_embedded} | "
            f"failed={self.failed} duration={self.duration_seconds:.2f}s"
        )


def write_local_report(report: RunReport, report_path: Path) -> Path:
    """Write the run report JSON locally."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report.to_dict(), indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return report_path


def publish_to_gist(
    report: RunReport,
    gist_id: str,
    gist_token: str,
    client: httpx.Client | None = None,
) -> str | None:
    """Publish last_run_report.json and append run_history.log to a GitHub Gist.

    Best-effort: logs a warning and returns None if publishing fails so the main
    indexing job exit code is not masked by transient Gist issues.
    """
    if not gist_id or not gist_token:
        return None

    url = f"https://api.github.com/gists/{gist_id}"
    headers = {
        "Authorization": f"Bearer {gist_token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }

    owns_client = client is None
    http_client = client or httpx.Client(timeout=20.0)
    try:
        existing_history = ""
        get_resp = http_client.get(url, headers=headers)
        if get_resp.status_code == 200:
            files = get_resp.json().get("files") or {}
            history_file = files.get(HISTORY_FILENAME) or {}
            existing_history = str(history_file.get("content") or "").strip()
        else:
            logger.warning(
                "Could not fetch existing gist %s (HTTP %s); creating fresh history.",
                gist_id,
                get_resp.status_code,
            )

        lines = [line for line in existing_history.splitlines() if line.strip()]
        lines.append(report.to_history_line())
        lines = lines[-MAX_HISTORY_LINES:]

        payload = {
            "files": {
                REPORT_FILENAME: {"content": json.dumps(report.to_dict(), indent=2) + "\n"},
                HISTORY_FILENAME: {"content": "\n".join(lines) + "\n"},
            }
        }
        patch_resp = http_client.patch(url, headers=headers, json=payload)
        patch_resp.raise_for_status()
        html_url = patch_resp.json().get("html_url")
        logger.info("Published run report to GitHub Gist: %s", html_url or gist_id)
        return str(html_url) if html_url else None
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to publish run report to GitHub Gist %s: %s", gist_id, exc)
        return None
    finally:
        if owns_client:
            http_client.close()
