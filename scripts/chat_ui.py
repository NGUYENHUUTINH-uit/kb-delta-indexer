"""Local Web Playground UI connected directly to the Gemini File Search Store."""

from __future__ import annotations

import argparse
import json
import sys
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from google import genai

from scripts.query_assistant import DEFAULT_QUESTION, SYSTEM_PROMPT, generate_with_retry
from src.config import load_settings
from src.uploader import GeminiStoreUploader

MAX_REQUEST_BYTES = 65536

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>KB Assistant Playground</title>
  <style>
    :root {
      --bg: #0f1117;
      --surface: #161922;
      --surface-2: #1e2230;
      --border: #2c3144;
      --text: #e8ecf4;
      --muted: #98a2b3;
      --accent: #6ea8fe;
      --accent-strong: #3b82f6;
      --green: #34d399;
      --green-bg: rgba(52, 211, 153, 0.12);
      --user-bg: #23304c;
      --code-bg: #0b0d13;
      --danger: #f87171;
    }
    * { box-sizing: border-box; }
    html, body {
      margin: 0;
      padding: 0;
      height: 100%;
      background: var(--bg);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
      font-size: 14px;
      line-height: 1.5;
    }
    .app {
      display: grid;
      grid-template-rows: 58px 1fr;
      height: 100vh;
    }
    header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 0 22px;
      background: var(--surface);
      border-bottom: 1px solid var(--border);
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 12px;
      font-weight: 600;
      font-size: 15px;
    }
    .dot {
      width: 10px;
      height: 10px;
      border-radius: 50%;
      background: var(--green);
      box-shadow: 0 0 8px var(--green);
    }
    .header-meta {
      display: flex;
      align-items: center;
      gap: 10px;
      font-size: 12px;
    }
    .badge {
      padding: 4px 10px;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: var(--surface-2);
      color: var(--muted);
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 11.5px;
    }
    .badge.live {
      color: var(--green);
      background: var(--green-bg);
      border-color: rgba(52, 211, 153, 0.35);
      font-family: inherit;
      font-weight: 500;
    }
    main {
      display: grid;
      grid-template-columns: 1fr 340px;
      min-height: 0;
    }
    .chat-col {
      display: flex;
      flex-direction: column;
      min-height: 0;
      border-right: 1px solid var(--border);
    }
    .chips {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      padding: 12px 24px;
      border-bottom: 1px solid var(--border);
      background: rgba(22, 25, 34, 0.65);
    }
    .chips-label {
      color: var(--muted);
      font-size: 12px;
      align-self: center;
      margin-right: 4px;
    }
    .chip {
      border: 1px solid var(--border);
      background: var(--surface-2);
      color: var(--text);
      border-radius: 999px;
      padding: 5px 12px;
      font-size: 12.5px;
      cursor: pointer;
      transition: border-color 0.15s, background 0.15s;
    }
    .chip:hover {
      border-color: var(--accent);
      background: #232a3e;
    }
    .messages {
      flex: 1;
      overflow-y: auto;
      padding: 24px;
      display: flex;
      flex-direction: column;
      gap: 18px;
    }
    .empty {
      margin: auto;
      max-width: 520px;
      text-align: center;
      color: var(--muted);
      padding: 28px;
      border: 1px dashed var(--border);
      border-radius: 14px;
      background: rgba(22, 25, 34, 0.5);
    }
    .empty h2 {
      margin: 0 0 8px;
      color: var(--text);
      font-size: 16px;
      font-weight: 600;
    }
    .msg {
      display: flex;
      flex-direction: column;
      gap: 6px;
      max-width: 820px;
      width: 100%;
    }
    .msg.user {
      align-self: flex-end;
      align-items: flex-end;
    }
    .msg.assistant {
      align-self: flex-start;
    }
    .role {
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--muted);
      padding: 0 4px;
    }
    .bubble {
      padding: 13px 16px;
      border-radius: 12px;
      border: 1px solid var(--border);
      background: var(--surface);
      width: fit-content;
      max-width: 100%;
      word-break: break-word;
    }
    .msg.user .bubble {
      background: var(--user-bg);
      border-color: #32466e;
    }
    .msg.assistant .bubble {
      width: 100%;
    }
    .bubble p {
      margin: 0 0 8px;
    }
    .bubble p:last-child {
      margin-bottom: 0;
    }
    .bubble ul, .bubble ol {
      margin: 6px 0 10px;
      padding-left: 20px;
    }
    .bubble li {
      margin-bottom: 5px;
    }
    .bubble code {
      background: var(--code-bg);
      padding: 1px 5px;
      border-radius: 4px;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 12.5px;
      color: #c3dafe;
    }
    .bubble a {
      color: var(--accent);
      text-decoration: none;
    }
    .bubble a:hover {
      text-decoration: underline;
    }
    .sources {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 6px;
      padding: 8px 12px;
      border-radius: 10px;
      background: var(--surface-2);
      border: 1px solid var(--border);
      font-size: 11.5px;
      color: var(--muted);
    }
    .source-tag {
      padding: 2px 8px;
      border-radius: 6px;
      background: var(--green-bg);
      color: var(--green);
      border: 1px solid rgba(52, 211, 153, 0.25);
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 11px;
    }
    .latency {
      margin-left: auto;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      color: var(--muted);
    }
    .error-box {
      color: var(--danger);
      border-color: rgba(248, 113, 113, 0.4);
      background: rgba(248, 113, 113, 0.08);
    }
    .composer {
      padding: 14px 24px 18px;
      border-top: 1px solid var(--border);
      background: var(--surface);
      display: flex;
      gap: 10px;
      align-items: flex-end;
    }
    textarea {
      flex: 1;
      min-height: 46px;
      max-height: 140px;
      resize: none;
      background: var(--bg);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px 14px;
      font-family: inherit;
      font-size: 14px;
      outline: none;
    }
    textarea:focus {
      border-color: var(--accent);
    }
    button.send {
      height: 46px;
      padding: 0 22px;
      border-radius: 10px;
      border: none;
      background: var(--accent-strong);
      color: #fff;
      font-weight: 600;
      font-size: 13.5px;
      cursor: pointer;
      transition: background 0.15s;
    }
    button.send:hover:not(:disabled) {
      background: #2563eb;
    }
    button.send:disabled {
      opacity: 0.55;
      cursor: not-allowed;
    }
    aside {
      background: var(--surface);
      padding: 18px 18px 24px;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 14px;
    }
    .sidebar-title {
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--muted);
      font-weight: 600;
      margin: 0;
    }
    .card {
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px 13px;
    }
    .card-label {
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--muted);
      margin-bottom: 5px;
    }
    .card-value {
      font-weight: 600;
      font-size: 13.5px;
      word-break: break-word;
    }
    .card-sub {
      margin-top: 4px;
      font-size: 11.5px;
      color: var(--muted);
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      word-break: break-all;
    }
    .status-pill {
      display: inline-block;
      margin-top: 6px;
      padding: 2px 9px;
      border-radius: 999px;
      font-size: 11.5px;
      font-weight: 500;
      color: var(--green);
      background: var(--green-bg);
      border: 1px solid rgba(52, 211, 153, 0.35);
    }
    pre.prompt {
      margin: 6px 0 0;
      padding: 10px 11px;
      border-radius: 8px;
      background: var(--code-bg);
      border: 1px solid var(--border);
      white-space: pre-wrap;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 11.8px;
      line-height: 1.5;
      color: #d6deeb;
    }
    @media (max-width: 920px) {
      main { grid-template-columns: 1fr; }
      aside { border-top: 1px solid var(--border); max-height: 300px; }
    }
  </style>
</head>
<body>
  <div class="app">
    <header>
      <div class="brand">
        <span class="dot"></span>
        <span>KB Assistant Playground</span>
      </div>
      <div class="header-meta">
        <span class="badge live">Gemini File Search API</span>
        <span class="badge" id="header-store">loading...</span>
      </div>
    </header>
    <main>
      <section class="chat-col">
        <div class="chips">
          <span class="chips-label">Quick test:</span>
          <button class="chip" type="button" data-q="How do I add a YouTube video?">How do I add a YouTube video?</button>
          <button class="chip" type="button" data-q="How do I set up Split Screen?">How do I set up Split Screen?</button>
          <button class="chip" type="button" data-q="How do I get started with the API?">How do I get started with the API?</button>
        </div>
        <div class="messages" id="messages">
          <div class="empty" id="empty-state">
            <h2>Ready to query your indexed knowledge base</h2>
            <p>Click a quick test prompt above or ask a question below. Answers are grounded solely in your API-loaded Gemini File Search Store with cited <code>Article URL:</code> links.</p>
          </div>
        </div>
        <form class="composer" id="chat-form">
          <textarea id="question" rows="1" placeholder="Ask a question about the indexed docs... (Enter to send, Shift+Enter for newline)"></textarea>
          <button class="send" id="send-btn" type="submit">Send</button>
        </form>
      </section>
      <aside>
        <h3 class="sidebar-title">Run Settings</h3>
        <div class="card">
          <div class="card-label">Model</div>
          <div class="card-value" id="meta-model">-</div>
        </div>
        <div class="card">
          <div class="card-label">Tool</div>
          <div class="card-value">File Search (Managed Vector Store)</div>
          <span class="status-pill">Enabled (API-loaded)</span>
        </div>
        <div class="card">
          <div class="card-label">Vector Store</div>
          <div class="card-value" id="meta-store-display">-</div>
          <div class="card-sub" id="meta-store-name">-</div>
          <span class="status-pill" id="meta-doc-count">loading docs...</span>
        </div>
        <div class="card">
          <div class="card-label">System Instructions (Verbatim)</div>
          <pre class="prompt" id="meta-system-prompt"></pre>
        </div>
      </aside>
    </main>
  </div>

  <script>
    const messagesEl = document.getElementById("messages");
    const emptyState = document.getElementById("empty-state");
    const form = document.getElementById("chat-form");
    const input = document.getElementById("question");
    const sendBtn = document.getElementById("send-btn");

    function escapeHtml(text) {
      return text
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
    }

    function formatInline(escaped) {
      // Inline code
      let out = escaped.replace(/`([^`]+)`/g, "<code>$1</code>");
      // Replace Markdown links with placeholders so bare-URL linkifier never touches hrefs
      const links = [];
      out = out.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, (_, label, url) => {
        const idx = links.length;
        if (label.includes("http")) {
          links.push(`<a href="${url}" target="_blank" rel="noopener noreferrer">${label}</a>`);
        } else {
          links.push(
            `<a href="${url}" target="_blank" rel="noopener noreferrer">${label}</a> ` +
            `(<a href="${url}" target="_blank" rel="noopener noreferrer">${url}</a>)`
          );
        }
        return `\u0000LINK_${idx}\u0000`;
      });
      // Bold **text**
      out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
      // Bare URLs
      out = out.replace(/(^|[\s(>])(https?:\/\/[^\s<)]+)/g, '$1<a href="$2" target="_blank" rel="noopener noreferrer">$2</a>');
      // Restore Markdown link placeholders
      out = out.replace(/\u0000LINK_(\d+)\u0000/g, (_, idx) => links[Number(idx)]);
      return out;
    }

    function renderMarkdown(raw) {
      const lines = raw.replace(/\r\n/g, "\n").split("\n");
      const html = [];
      let inList = null;

      function closeList() {
        if (inList) {
          html.push(`</${inList}>`);
          inList = null;
        }
      }

      for (const line of lines) {
        const trimmed = line.trim();
        if (!trimmed) {
          closeList();
          continue;
        }
        const ulMatch = trimmed.match(/^[-*•]\s+(.*)$/);
        const olMatch = trimmed.match(/^\d+\.\s+(.*)$/);
        if (ulMatch) {
          if (inList !== "ul") {
            closeList();
            html.push("<ul>");
            inList = "ul";
          }
          html.push(`<li>${formatInline(escapeHtml(ulMatch[1]))}</li>`);
        } else if (olMatch) {
          if (inList !== "ol") {
            closeList();
            html.push("<ol>");
            inList = "ol";
          }
          html.push(`<li>${formatInline(escapeHtml(olMatch[1]))}</li>`);
        } else {
          closeList();
          html.push(`<p>${formatInline(escapeHtml(trimmed))}</p>`);
        }
      }
      closeList();
      return html.join("");
    }

    function appendMessage(role, content, meta = null, isError = false) {
      if (emptyState) emptyState.remove();
      const wrap = document.createElement("div");
      wrap.className = `msg ${role}`;

      const roleEl = document.createElement("div");
      roleEl.className = "role";
      roleEl.textContent = role === "user" ? "User" : "Assistant";
      wrap.appendChild(roleEl);

      const bubble = document.createElement("div");
      bubble.className = isError ? "bubble error-box" : "bubble";
      if (role === "user") {
        bubble.textContent = content;
      } else {
        bubble.innerHTML = renderMarkdown(content);
      }
      wrap.appendChild(bubble);

      if (meta && !isError) {
        const srcRow = document.createElement("div");
        srcRow.className = "sources";
        const label = document.createElement("span");
        label.textContent = "Grounding Sources:";
        srcRow.appendChild(label);
        if (meta.grounding_sources && meta.grounding_sources.length) {
          for (const src of meta.grounding_sources) {
            const tag = document.createElement("span");
            tag.className = "source-tag";
            tag.textContent = src;
            srcRow.appendChild(tag);
          }
        } else {
          const none = document.createElement("span");
          none.textContent = "none returned";
          srcRow.appendChild(none);
        }
        if (typeof meta.latency_ms === "number") {
          const lat = document.createElement("span");
          lat.className = "latency";
          lat.textContent = `${meta.latency_ms} ms`;
          srcRow.appendChild(lat);
        }
        wrap.appendChild(srcRow);
      }

      messagesEl.appendChild(wrap);
      messagesEl.scrollTop = messagesEl.scrollHeight;
      return wrap;
    }

    async function loadMeta() {
      const resp = await fetch("/api/meta");
      const meta = await resp.json();
      document.getElementById("header-store").textContent = meta.store_name;
      document.getElementById("meta-model").textContent = meta.model;
      document.getElementById("meta-store-display").textContent = meta.store_display_name;
      document.getElementById("meta-store-name").textContent = meta.store_name;
      document.getElementById("meta-doc-count").textContent = `${meta.document_count} documents indexed`;
      document.getElementById("meta-system-prompt").textContent = meta.system_prompt;
    }

    async function askQuestion(question) {
      const q = question.trim();
      if (!q || sendBtn.disabled) return;
      sendBtn.disabled = true;
      input.value = "";
      appendMessage("user", q);
      const pending = appendMessage("assistant", "Searching indexed knowledge base...");

      try {
        const resp = await fetch("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question: q }),
        });
        const data = await resp.json();
        pending.remove();
        if (!resp.ok) {
          appendMessage("assistant", data.error || "Request failed.", null, true);
        } else {
          appendMessage("assistant", data.answer || "(empty response)", data);
        }
      } catch (err) {
        pending.remove();
        appendMessage("assistant", `Network error: ${err.message}`, null, true);
      } finally {
        sendBtn.disabled = false;
        input.focus();
      }
    }

    form.addEventListener("submit", (e) => {
      e.preventDefault();
      askQuestion(input.value);
    });

    input.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        askQuestion(input.value);
      }
    });

    document.querySelectorAll(".chip").forEach((chip) => {
      chip.addEventListener("click", () => askQuestion(chip.dataset.q || chip.textContent));
    });

    loadMeta().catch((err) => {
      document.getElementById("header-store").textContent = "meta error";
      console.error(err);
    });
  </script>
</body>
</html>
"""


def _extract_grounding_sources(response: Any) -> list[str]:
    sources: list[str] = []
    seen: set[str] = set()
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return sources
    grounding = getattr(candidates[0], "grounding_metadata", None)
    chunks = getattr(grounding, "grounding_chunks", None) or []
    for chunk in chunks:
        ctx = getattr(chunk, "retrieved_context", None)
        if not ctx:
            continue
        title = getattr(ctx, "title", None)
        uri = getattr(ctx, "uri", None)
        label = f"{title or 'doc'}" + (f" ({uri})" if uri else "")
        if label not in seen:
            seen.add(label)
            sources.append(label)
    return sources


def make_handler(
    *,
    client: Any,
    model: str,
    store_name: str,
    store_display_name: str,
    document_count: int,
    api_key: str = "",
) -> type[BaseHTTPRequestHandler]:
    meta_payload = json.dumps(
        {
            "store_name": store_name,
            "store_display_name": store_display_name,
            "document_count": document_count,
            "model": model,
            "system_prompt": SYSTEM_PROMPT,
            "default_question": DEFAULT_QUESTION,
        }
    ).encode("utf-8")

    class PlaygroundHandler(BaseHTTPRequestHandler):
        def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            self._send_bytes(
                status,
                "application/json; charset=utf-8",
                json.dumps(payload).encode("utf-8"),
            )

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            print(f"[chat_ui] {self.address_string()} - {format % args}", flush=True)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/":
                self._send_bytes(
                    HTTPStatus.OK,
                    "text/html; charset=utf-8",
                    HTML_TEMPLATE.encode("utf-8"),
                )
            elif path == "/api/meta":
                self._send_bytes(HTTPStatus.OK, "application/json; charset=utf-8", meta_payload)
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path != "/api/chat":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return

            try:
                content_len = int(self.headers.get("Content-Length", "0"))
                if content_len < 0:
                    raise ValueError("negative Content-Length")
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length header."})
                return

            if content_len > MAX_REQUEST_BYTES:
                self._send_json(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    {"error": f"Payload exceeds {MAX_REQUEST_BYTES} bytes limit."},
                )
                return

            try:
                raw_body = self.rfile.read(content_len)
                payload = json.loads(raw_body.decode("utf-8") or "{}")
            except (ValueError, UnicodeDecodeError):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON payload."})
                return

            question = str(payload.get("question") or "").strip()
            if not question:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Question cannot be empty."})
                return

            started = time.monotonic()
            try:
                response = generate_with_retry(
                    client,
                    model=model,
                    question=question,
                    store_name=store_name,
                )
                latency_ms = int((time.monotonic() - started) * 1000)
                answer = response.text or "(empty response)"
                grounding_sources = _extract_grounding_sources(response)
            except Exception as exc:  # noqa: BLE001
                message = f"{type(exc).__name__}: {exc}"
                if api_key:
                    message = message.replace(api_key, "***")
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": f"Query failed ({message[:240]})"},
                )
                return

            self._send_json(
                HTTPStatus.OK,
                {
                    "answer": answer,
                    "grounding_sources": grounding_sources,
                    "model": model,
                    "store_name": store_name,
                    "latency_ms": latency_ms,
                },
            )

    return PlaygroundHandler


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Launch local Web Playground connected to the Gemini File Search Store."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8787, help="Port to listen on (default: 8787)")
    args = parser.parse_args()

    settings = load_settings()
    api_key = settings.resolved_api_key
    if not api_key:
        print("ERROR: Set API_KEY (or GEMINI_API_KEY) before starting chat_ui.py.", file=sys.stderr)
        return 1

    uploader = GeminiStoreUploader(api_key=api_key)
    store_name = uploader.find_store(
        store_name=settings.file_search_store_name,
        display_name=settings.store_display_name,
    )
    if not store_name:
        print(
            f"ERROR: Store {settings.store_display_name!r} not found. Run `python main.py` first.",
            file=sys.stderr,
        )
        return 1

    document_count = len(uploader.list_remote_documents(store_name))
    client = genai.Client(api_key=api_key)

    handler_cls = make_handler(
        client=client,
        model=settings.gemini_model,
        store_name=store_name,
        store_display_name=settings.store_display_name,
        document_count=document_count,
        api_key=api_key,
    )
    server = ThreadingHTTPServer((args.host, args.port), handler_cls)
    print(
        f"KB Assistant Playground running at http://{args.host}:{args.port} "
        f"| store={store_name} ({document_count} docs) | model={settings.gemini_model}",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
