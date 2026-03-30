# Social Listen — Bluesky OSINT Intelligence Pipeline

Ingests Bluesky posts on a configurable topic, enriches them with LLM extraction,
clusters them semantically, scores corroboration and relevance, surfaces entity
co-occurrence networks, association rules, actor–target relationships, and temporal
precursor signals — all presented in a Streamlit intelligence briefing dashboard.

---

## Quick-start: Full Replication

### 1. Prerequisites

| Requirement | Notes |
|---|---|
| Python 3.12+ | Managed via `uv` |
| [`uv`](https://docs.astral.sh/uv/getting-started/installation/) | Fast Python package manager |
| [`ruff`](https://docs.astral.sh/ruff/) | Linting & formatting (run via `uvx`) |
| [`ty`](https://docs.astral.sh/ty/) | Type checking (run via `uvx`) |
| Bluesky account + app password | <https://bsky.app/settings/app-passwords> |
| OpenAI API key | gpt-5-mini + text-embedding-3-small |

### 2. Install dependencies

```bash
uv sync --all-extras
```

### 3. Configure credentials

```bash
cp .env.example .env
```

Edit `.env` and fill in your values:

```env
# Bluesky credentials
BLUESKY_HANDLE=your-handle.bsky.social
BLUESKY_APP_PASSWORD=xxxx-xxxx-xxxx-xxxx

# OpenAI
OPENAI_API_KEY=sk-...
```

> The SQLite database (`data/social_listen.db`) is created automatically on first run.
> It is intentionally excluded from version control — only `data/outputs/pipeline_output.json` is committed.

### 4. Run the pipeline

```bash
uv run python scripts/run_pipeline.py
```

This executes all six phases in sequence and writes `data/outputs/pipeline_output.json`:

| Phase | What it does | Requires API? |
|---|---|---|
| 1 — Ingestion | Search Bluesky, store posts + author profiles | Bluesky |
| 2 — Filtering | Label filter, post filter, author credibility scoring | No |
| 3 — Enrichment | LLM entity extraction + entity resolution | OpenAI ($) |
| 4 — Embedding | Semantic embeddings (text-embedding-3-small) | OpenAI ($) |
| 5 — Clustering | UMAP + HDBSCAN, cluster scoring, relevance scoring | No |
| 6 — Analytics | Entity network, association rules, actor network, precursor signals | No |

**Skip ingestion** (re-use already-stored posts, saves Bluesky API calls):

```bash
uv run python scripts/run_pipeline.py --skip-ingestion
```

### 5. Open the dashboard

```bash
uv run streamlit run scripts/run_dashboard.py
```

Streamlit will print a local URL (default `http://localhost:8501`). Open it in your browser.

The dashboard reads `data/outputs/pipeline_output.json` — no live API calls required at this step.

---

## Development

### Running Tests

```bash
# Unit tests — no API keys needed, fast
uv run pytest tests/unit/ -v

# Integration tests — hits live Bluesky API, writes snapshots to tests/outputs/
uv run pytest tests/integration/ -v -m integration

# All tests
uv run pytest -v
```

### Linting & Type Checking

```bash
uvx ruff check          # lint
uvx ruff format         # auto-format
uvx ruff format --check # dry-run (CI)
uvx ty check            # type check
```

All tool config lives in `pyproject.toml` under `[tool.ruff]` and `[tool.ty]`.
