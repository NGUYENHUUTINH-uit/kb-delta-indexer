"""Query the Gemini File Search Store using the verbatim support system prompt."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from typing import Any

from google import genai
from google.genai import types
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from src.config import load_settings
from src.uploader import GeminiStoreUploader, _is_retryable_error

SYSTEM_PROMPT = """You are OptiBot, the customer-support bot for OptiSigns.com.

• Tone: helpful, factual, concise.
• Only answer using the uploaded docs.
• Max 5 bullet points; else link to the doc.
• Cite up to 3 "Article URL:" lines per reply."""

DEFAULT_QUESTION = "How do I add a YouTube video?"


@retry(
    retry=retry_if_exception(_is_retryable_error),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    reraise=True,
)
def generate_with_retry(
    client: Any,
    *,
    model: str,
    question: str,
    store_name: str,
    system_prompt: str = SYSTEM_PROMPT,
    temperature: float = 0.2,
) -> Any:
    """Query Gemini File Search Store with automatic retries on transient errors."""
    return client.models.generate_content(
        model=model,
        contents=question,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=temperature,
            tools=[
                types.Tool(
                    file_search=types.FileSearch(file_search_store_names=[store_name])
                )
            ],
        ),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Sanity-check query against File Search Store.")
    parser.add_argument(
        "question",
        nargs="?",
        default=DEFAULT_QUESTION,
        help=f"Question to ask (default: {DEFAULT_QUESTION!r})",
    )
    args = parser.parse_args()

    settings = load_settings()
    api_key = settings.resolved_api_key
    if not api_key:
        print("ERROR: Set API_KEY (or GEMINI_API_KEY) before running this script.", file=sys.stderr)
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

    client = genai.Client(api_key=api_key)
    print(f"Store: {store_name}")
    print(f"Model: {settings.gemini_model}")
    print(f"Question: {args.question}\n")

    response = generate_with_retry(
        client,
        model=settings.gemini_model,
        question=args.question,
        store_name=store_name,
    )

    print("=== Answer ===")
    print(response.text or "(empty response)")

    candidates = getattr(response, "candidates", None) or []
    if candidates:
        grounding = getattr(candidates[0], "grounding_metadata", None)
        chunks = getattr(grounding, "grounding_chunks", None) or []
        if chunks:
            print("\n=== Grounding Sources ===")
            seen: set[str] = set()
            for chunk in chunks:
                ctx = getattr(chunk, "retrieved_context", None)
                title = getattr(ctx, "title", None) if ctx else None
                uri = getattr(ctx, "uri", None) if ctx else None
                label = f"{title or 'doc'}" + (f" ({uri})" if uri else "")
                if label not in seen:
                    seen.add(label)
                    print(f"- {label}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
