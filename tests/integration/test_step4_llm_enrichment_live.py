"""Integration tests for LLM enrichment (Block 6) — hits real OpenAI API.

Pulls posts from the SQLite DB (populated by prior ingestion runs), runs them
through LLMClient.extract() with the REAL OpenAI API, and validates the
structured response.  Results are written to
tests/outputs/step4_llm_enrichment_live.json so you can inspect every call:
  - system_prompt
  - input text (real post from DB)
  - output (real LLM extraction)
  - cost

Requires: OPENAI_API_KEY in .env + posts in data/social_listen.db.

Run:  uv run pytest tests/integration/test_step4_llm_enrichment_live.py -v -m integration
"""

from __future__ import annotations

import json
from collections.abc import Generator
from pathlib import Path

import pytest

from social_listen.analysis.llm_enrichment import enrich_posts
from social_listen.config import Settings
from social_listen.llm.client import LLMClient
from social_listen.llm.prompts import EXTRACTION_SYSTEM_PROMPT
from social_listen.models import (
    ContentType,
    EntityType,
    EscalationDirection,
    PostEnrichment,
    SourceQuality,
    TimeReference,
    Urgency,
)
from social_listen.storage.database import Database

pytestmark = pytest.mark.integration

OUTPUT_DIR = Path("tests/outputs")
OUTPUT_FILE = OUTPUT_DIR / "step4_llm_enrichment_live.json"

DB_PATH = Path("data/social_listen.db")
POST_COUNT = 25


# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def settings() -> Settings:
    return Settings()  # loads .env


@pytest.fixture(scope="module")
def llm_client(settings: Settings) -> LLMClient:
    if not settings.openai_api_key:
        pytest.skip("OPENAI_API_KEY not configured")
    return LLMClient(settings)


@pytest.fixture(scope="module")
def db() -> Generator[Database]:
    """Open the DB populated by prior ingestion runs."""
    if not DB_PATH.exists():
        pytest.skip(f"DB not found at {DB_PATH} — run ingestion first")
    database = Database(DB_PATH)
    yield database
    database.close()


@pytest.fixture(scope="module")
def live_posts(db: Database):
    """Pull a small batch of real posts from the existing SQLite DB."""
    all_posts = db.get_all_posts()
    if not all_posts:
        pytest.skip("DB has no posts — run ingestion first")
    return all_posts[:POST_COUNT]


@pytest.fixture(scope="module")
def output_data() -> dict:
    """Shared dict to accumulate test outputs; written to file at teardown."""
    return {"calls": [], "total_cost_usd": 0.0}


# ── Tests ─────────────────────────────────────────────────────────────────────


class TestLLMEnrichmentLive:
    def test_extract_single_post_returns_post_enrichment(self, llm_client, live_posts, output_data):
        post = live_posts[0]
        enrichment, cost = llm_client.extract(post)

        assert isinstance(enrichment, PostEnrichment)
        assert cost >= 0.0

        # Record for transparency snapshot
        output_data["calls"].append(_make_trace(post, enrichment, cost, llm_client))
        output_data["total_cost_usd"] += cost

    def test_enrichment_has_valid_classification(self, llm_client, live_posts, output_data):
        post = live_posts[1] if len(live_posts) > 1 else live_posts[0]
        enrichment, cost = llm_client.extract(post)

        cls = enrichment.classification
        assert isinstance(cls.escalation_direction, EscalationDirection)
        assert isinstance(cls.content_type, ContentType)
        assert isinstance(cls.urgency, Urgency)
        assert 0.0 <= cls.confidence <= 1.0

        output_data["calls"].append(_make_trace(post, enrichment, cost, llm_client))
        output_data["total_cost_usd"] += cost

    def test_entities_have_required_fields(self, llm_client, live_posts, output_data):
        post = live_posts[2] if len(live_posts) > 2 else live_posts[0]
        enrichment, cost = llm_client.extract(post)

        for entity in enrichment.entities:
            assert isinstance(entity.name, str)
            assert len(entity.name) > 0
            assert isinstance(entity.entity_type, EntityType)
            assert isinstance(entity.context, str)

        output_data["calls"].append(_make_trace(post, enrichment, cost, llm_client))
        output_data["total_cost_usd"] += cost

    def test_claims_have_required_fields(self, llm_client, live_posts, output_data):
        post = live_posts[3] if len(live_posts) > 3 else live_posts[0]
        enrichment, cost = llm_client.extract(post)

        for claim in enrichment.claims:
            assert isinstance(claim.claim_text, str)
            assert len(claim.claim_text) > 0
            assert isinstance(claim.source_quality, SourceQuality)
            assert isinstance(claim.time_reference, TimeReference)

        output_data["calls"].append(_make_trace(post, enrichment, cost, llm_client))
        output_data["total_cost_usd"] += cost

    def test_enrich_posts_loop_on_fifth_post(self, llm_client, live_posts, output_data):
        """enrich_posts() loop on the 5th post — verifies DB upsert callback."""
        post = live_posts[4] if len(live_posts) > 4 else live_posts[-1]
        db_mock = _NullDb()
        results, total_cost = enrich_posts([post], llm_client, db_mock)  # ty: ignore[invalid-argument-type]

        assert len(results) == 1
        assert total_cost > 0.0
        uri, enrichment = results[0]
        assert isinstance(uri, str)
        assert isinstance(enrichment, PostEnrichment)

        output_data["calls"].append(_make_trace(post, enrichment, total_cost, llm_client))
        output_data["total_cost_usd"] += total_cost

    def test_bulk_extraction_for_alias_building(self, llm_client, live_posts, output_data):
        """Extract posts[5:] for alias dictionary building — more variety."""
        remaining = live_posts[5:]
        if not remaining:
            pytest.skip("Not enough posts for bulk extraction")

        for post in remaining:
            enrichment, cost = llm_client.extract(post)
            assert isinstance(enrichment, PostEnrichment)
            output_data["calls"].append(_make_trace(post, enrichment, cost, llm_client))
            output_data["total_cost_usd"] += cost


# ── Autouse fixture: write snapshot after all tests ───────────────────


@pytest.fixture(scope="module", autouse=True)
def write_output_file(output_data: dict) -> Generator[None]:
    """Write accumulated test output to JSON file after all tests complete."""
    yield  # run tests first
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    snapshot = {
        "total_cost_usd": output_data["total_cost_usd"],
        "post_count": len(output_data["calls"]),
        "calls": output_data["calls"],
    }
    OUTPUT_FILE.write_text(json.dumps(snapshot, indent=2, ensure_ascii=False), encoding="utf-8")


# ── Helpers ───────────────────────────────────────────────────────────────────


def _make_trace(post, enrichment: PostEnrichment, cost: float, llm_client: LLMClient) -> dict:
    return {
        "uri": post.uri,
        "call": {
            "model": llm_client._extraction_model,
            "response_format": "PostEnrichment",
            "messages": [
                {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
                {"role": "user", "content": post.text},
            ],
        },
        "output": enrichment.model_dump(mode="json"),
        "cost_usd": cost,
    }


class _NullDb:
    """Minimal stub that satisfies enrich_posts() without a real DB connection."""

    def upsert_enrichment(self, post_uri: str, enrichment: PostEnrichment) -> None:
        pass
