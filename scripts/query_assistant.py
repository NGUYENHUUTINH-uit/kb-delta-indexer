"""Query the Gemini File Search Store using the verbatim support system prompt."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from google import genai
from google.genai import types

from src.config import load_settings
from src.uploader import GeminiStoreUploader

SYSTEM_PROMPT = """You are OptiBot, the customer-support bot for OptiSigns.com.

• Tone: helpful, factual, concise.
• Only answer using the uploaded docs.
• Max 5 bullet points; else link to the doc.
• Cite up to 3 "Article URL:" lines per reply."""

DEFAULT_QUESTION = "How do I add a YouTube video?"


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

    response = client.models.generate_content(
        model=settings.gemini_model,
        contents=args.question,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.2,
            tools=[
                types.Tool(
                    file_search=types.FileSearch(file_search_store_names=[store_name])
                )
            ],
        ),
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
