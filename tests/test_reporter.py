"""Unit tests for local JSON report writing and GitHub Gist publishing."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import respx

from src.reporter import (
    HISTORY_FILENAME,
    REPORT_FILENAME,
    RunReport,
    publish_to_gist,
    write_local_report,
)


def _sample_report() -> RunReport:
    return RunReport.create(
        mode="sync",
        store_name="fileSearchStores/kb123",
        total_scraped=50,
        added=2,
        updated=1,
        skipped=47,
        files_uploaded=3,
        chunks_embedded=9,
        failed=0,
        duration_seconds=4.567,
        changed_slugs=["a", "b", "c"],
    )


def test_write_local_report_persists_valid_json(tmp_path: Path) -> None:
    report = _sample_report()
    out_path = tmp_path / "last_run_report.json"

    write_local_report(report, out_path)
    loaded = json.loads(out_path.read_text(encoding="utf-8"))

    assert loaded["store_name"] == "fileSearchStores/kb123"
    assert loaded["added"] == 2
    assert loaded["updated"] == 1
    assert loaded["skipped"] == 47
    assert loaded["duration_seconds"] == 4.57


@respx.mock
def test_publish_to_gist_appends_history_and_updates_report() -> None:
    gist_id = "abc123gist"
    url = f"https://api.github.com/gists/{gist_id}"

    respx.get(url).mock(
        return_value=httpx.Response(
            200,
            json={
                "files": {
                    HISTORY_FILENAME: {
                        "content": "2026-12-18T02:00:00Z | mode=sync | scraped=50 | added=50\n"
                    }
                }
            },
        )
    )
    patch_route = respx.patch(url).mock(
        return_value=httpx.Response(
            200,
            json={"html_url": f"https://gist.github.com/user/{gist_id}"},
        )
    )

    report = _sample_report()
    with httpx.Client() as client:
        html_url = publish_to_gist(report, gist_id=gist_id, gist_token="tok_test", client=client)

    assert html_url == f"https://gist.github.com/user/{gist_id}"
    sent_payload = json.loads(patch_route.calls[0].request.content.decode("utf-8"))
    history_text = sent_payload["files"][HISTORY_FILENAME]["content"]
    assert "2026-12-18T02:00:00Z" in history_text
    assert "added=2 updated=1 skipped=47" in history_text
    assert REPORT_FILENAME in sent_payload["files"]


@respx.mock
def test_publish_to_gist_returns_none_on_error() -> None:
    gist_id = "broken"
    url = f"https://api.github.com/gists/{gist_id}"
    respx.get(url).mock(return_value=httpx.Response(200, json={"files": {}}))
    respx.patch(url).mock(return_value=httpx.Response(500, json={"message": "error"}))

    with httpx.Client() as client:
        result = publish_to_gist(_sample_report(), gist_id=gist_id, gist_token="tok", client=client)

    assert result is None
