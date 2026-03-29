# Social Listen — Bluesky OSINT Intelligence Pipeline

## Setup

```bash
uv sync --all-extras          # install all deps (prod + dev)
cp .env.example .env          # fill in real credentials
```

## Running Tests

```bash
# Unit tests (no API keys needed, fast)
uv run pytest tests/unit/ -v

# Integration tests (requires .env with Bluesky credentials)
# Hits the live Bluesky API and writes conversion output to data/integration_test_output.json
uv run pytest tests/integration/ -v -m integration

# All tests
uv run pytest -v
```

## Linting & Type Checking

```bash
uvx ruff check          # lint
uvx ruff format         # auto-format
uvx ruff format --check # dry-run (CI)
uvx ty check            # type check
```

All tool config lives in `pyproject.toml` under `[tool.ruff]` and `[tool.ty]`.
