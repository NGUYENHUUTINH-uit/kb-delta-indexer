"""HTTP handler tests for the local Web Playground (scripts/chat_ui.py)."""

from __future__ import annotations

import threading
from http.server import ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx

from scripts.chat_ui import MAX_REQUEST_BYTES, make_handler


def _start_test_server(client: MagicMock) -> tuple[ThreadingHTTPServer, str]:
    handler_cls = make_handler(
        client=client,
        model="gemini-3.5-flash-lite",
        store_name="fileSearchStores/test-store",
        store_display_name="kb-support-store",
        document_count=50,
        api_key="super-secret-key",
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}"


def test_chat_ui_endpoints_and_validation() -> None:
    fake_client = MagicMock()
    fake_client.models.generate_content.return_value = SimpleNamespace(
        text="Here is how to add YouTube.",
        candidates=[
            SimpleNamespace(
                grounding_metadata=SimpleNamespace(
                    grounding_chunks=[
                        SimpleNamespace(
                            retrieved_context=SimpleNamespace(
                                title="how-to-use-youtube-with-optisigns.md",
                                uri=None,
                            )
                        )
                    ]
                )
            )
        ],
    )

    server, base_url = _start_test_server(fake_client)
    try:
        with httpx.Client(timeout=10.0) as http:
            root = http.get(f"{base_url}/")
            assert root.status_code == 200
            assert "KB Assistant Playground" in root.text

            meta = http.get(f"{base_url}/api/meta")
            assert meta.status_code == 200
            meta_json = meta.json()
            assert meta_json["store_name"] == "fileSearchStores/test-store"
            assert meta_json["document_count"] == 50
            assert "OptiBot" in meta_json["system_prompt"]

            chat = http.post(f"{base_url}/api/chat", json={"question": "How do I add YouTube?"})
            assert chat.status_code == 200
            chat_json = chat.json()
            assert chat_json["answer"] == "Here is how to add YouTube."
            assert chat_json["grounding_sources"] == ["how-to-use-youtube-with-optisigns.md"]
            assert isinstance(chat_json["latency_ms"], int)

            empty = http.post(f"{base_url}/api/chat", json={"question": "   "})
            assert empty.status_code == 400

            bad_json = http.post(
                f"{base_url}/api/chat",
                content=b"{not-json",
                headers={"Content-Type": "application/json"},
            )
            assert bad_json.status_code == 400

            too_large = http.post(
                f"{base_url}/api/chat",
                content=b"x" * (MAX_REQUEST_BYTES + 1),
                headers={"Content-Type": "application/json"},
            )
            assert too_large.status_code == 413

            fake_client.models.generate_content.side_effect = RuntimeError(
                "Leak check super-secret-key failed"
            )
            err = http.post(f"{base_url}/api/chat", json={"question": "Trigger error"})
            assert err.status_code == 500
            assert "super-secret-key" not in err.text
            assert "***" in err.text
    finally:
        server.shutdown()
        server.server_close()
