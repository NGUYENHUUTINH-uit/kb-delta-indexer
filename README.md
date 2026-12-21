# KB Delta Indexer

Automated daily pipeline that scrapes Help Center articles via the Zendesk API into clean Markdown, detects new/updated content using SHA-256 hashes, and incrementally syncs only the delta to a managed **Google Gemini File Search Store** via the `google-genai` API.

## Setup

1. Python 3.12+ and a Gemini API key from [Google AI Studio](https://aistudio.google.com/).
2. Install dependencies and copy the environment template:

```bash
python -m venv .venv
.venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.sample .env           # set API_KEY=<your_gemini_api_key>
```

Key environment variables (see `.env.sample`): `API_KEY` (or `GEMINI_API_KEY`), `MAX_ARTICLES` (`50` default; `0` fetches all), `STORE_DISPLAY_NAME`, `FILE_SEARCH_STORE_NAME`, `CHUNK_MAX_TOKENS`, `CHUNK_OVERLAP_TOKENS`, and optional `GIST_ID` / `GIST_TOKEN` for public run logs.

## Chunking & Delta Strategy

- **Chunking:** Gemini File Search `white_space_config` with `max_tokens_per_chunk=500` and `max_overlap_tokens=80` balances retrieval precision with enough overlap to preserve multi-step instructions. Each `.md` file prepends and appends `Article URL:` metadata so citations stay grounded across chunks.
- **Stateless Delta Sync:** Every normalized Markdown file is hashed (`SHA-256`, 16 hex chars) and tagged in `custom_metadata` (`article_id`, `content_hash`, `updated_at`, `article_url`). On each run, existing documents are listed from the store to classify articles as `added`, `updated` (old document force-deleted, new version uploaded), or `skipped`. Each run logs `added`, `updated`, `skipped`, `files_uploaded`, and `chunks_embedded`.

## Run Locally & Docker

```bash
# Offline scrape + Markdown normalization check (no API key needed)
python main.py --scrape-only

# Full sync to Gemini File Search Store (creates/reuses store automatically)
python main.py

# Sanity-check query against the indexed store with the verbatim system prompt
python scripts/query_assistant.py "How do I add a YouTube video?"

# Launch local Web Playground connected to the Gemini File Search Store
python scripts/chat_ui.py

# Run unit tests
pytest -v

# Build & run once in Docker (exits 0)
docker build -t kb-delta-indexer .
docker run --rm -e API_KEY=<your_gemini_api_key> kb-delta-indexer main.py
```

## Daily Job Deployment & Logs

Scheduled once daily (`0 10 * * *` UTC) via **GitHub Actions** (`.github/workflows/daily-sync.yml`), which runs unit tests, builds and executes the `Dockerfile` container (`docker run --rm -e API_KEY=... kb-delta-indexer main.py`), uploads `last_run_report.json` as a run artifact, and publishes logs to a public GitHub Gist.

- **Daily job logs & artifacts (GitHub Actions):** [Daily Sync Workflow Runs](https://github.com/NGUYENHUUTINH-uit/kb-delta-indexer/actions/workflows/daily-sync.yml)
- **Last run JSON & history (GitHub Gist):** [Daily Job Logs & Run History](https://gist.github.com/NGUYENHUUTINH-uit/8e18f3b148e6c7fd1b38463f0860bc9f)

## Assistant Sanity Check

Verified via Gemini File Search API (`python scripts/chat_ui.py` & `scripts/query_assistant.py`) with the verbatim system prompt attached to `kb-support-store`.

Prompt tested: **`How do I add a YouTube video?`**

![Assistant Sanity Check](docs/screenshot.png)
