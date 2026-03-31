"""Integration test for Block 8 — scoring + relevance on real clustered data.

Runs the FULL pipeline: embed → cluster (with scoring) → relevance scoring.
Verifies that corroboration, escalation trajectory, confidence, and concern
vector matches are populated on real data.

Requires: OPENAI_API_KEY in .env + enriched posts in data/social_listen.db.

Run:  uv run pytest tests/integration/test_step8_scoring_live.py -v -m integration
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from social_listen.analysis.embeddings import embed_posts
from social_listen.analysis.event_clustering import cluster_posts
from social_listen.analysis.relevance_scoring import CONCERN_VECTORS, score_cluster_relevance
from social_listen.config import Settings
from social_listen.llm.client import LLMClient
from social_listen.models import PostEnrichment
from social_listen.storage.database import Database

pytestmark = pytest.mark.integration

OUTPUT_DIR = Path("tests/outputs")
OUTPUT_FILE = OUTPUT_DIR / "step8_scoring_live.json"

DB_PATH = Path("data/social_listen.db")
POST_LIMIT = 300  # All ~270 posts


@pytest.fixture(scope="module")
def settings() -> Settings:
    return Settings()


@pytest.fixture(scope="module")
def llm_client(settings: Settings) -> LLMClient:
    return LLMClient(settings)


@pytest.fixture(scope="module")
def db() -> Database:
    assert DB_PATH.exists(), f"DB not found at {DB_PATH}"
    return Database(DB_PATH)


@pytest.fixture(scope="module")
def enriched_posts(db: Database):
    """Load posts that already have enrichments in the DB."""
    posts = db.get_all_posts()[:POST_LIMIT]
    assert len(posts) >= 10, f"Need ≥10 posts, found {len(posts)}"

    enrichments: dict[str, PostEnrichment] = {}
    for p in posts:
        row = db._conn.execute(
            "SELECT entities, claims, classification FROM enrichments WHERE post_uri = ?",
            (p.uri,),
        ).fetchone()
        if row:
            enrichments[p.uri] = PostEnrichment(
                entities=json.loads(row["entities"]),
                claims=json.loads(row["claims"]),
                classification=json.loads(row["classification"]),
            )
    return posts, enrichments


class TestScoringLive:
    def test_full_pipeline_with_scoring(self, llm_client, db, settings, enriched_posts):
        """Embed → cluster (with scores) → relevance — end-to-end."""
        posts, enrichments = enriched_posts

        # Step 1: embed
        embeddings = embed_posts(posts, llm_client)

        # Step 2: cluster (now includes scoring)
        clusters = cluster_posts(posts, enrichments, embeddings, llm_client, db, settings)
        assert len(clusters) > 0

        # Verify scoring fields populated
        for c in clusters:
            assert 0.0 <= c.corroboration_score <= 1.0
            assert c.escalation_trajectory in ("rising", "stable", "declining")
            assert 0.0 <= c.confidence_score <= 1.0

        # Step 3: relevance scoring
        relevance_results = score_cluster_relevance(clusters, llm_client, db)
        assert len(relevance_results) > 0

        # Step 4: write output for inspection
        output = {
            "posts_total": len(posts),
            "posts_with_enrichments": len(enrichments),
            "clusters_found": len(clusters),
            "concern_vectors": list(CONCERN_VECTORS.keys()),
            "clusters": [],
        }
        for c in clusters:
            cluster_data: dict = {
                "cluster_id": c.cluster_id,
                "post_count": len(c.post_uris),
                "unique_authors": c.unique_author_count,
                "corroboration_score": c.corroboration_score,
                "escalation_trajectory": c.escalation_trajectory,
                "confidence_score": c.confidence_score,
                "summary": c.summary,
                "entity_list": c.entity_list,
                "temporal_start": c.temporal_start.isoformat() if c.temporal_start else None,
                "temporal_end": c.temporal_end.isoformat() if c.temporal_end else None,
            }
            # Add relevance scores if available
            if c.cluster_id in relevance_results:
                cluster_data["relevance"] = [
                    {
                        "concern": r.matched_concern,
                        "similarity": r.cosine_similarity,
                    }
                    for r in sorted(relevance_results[c.cluster_id], key=lambda r: r.cosine_similarity, reverse=True)
                ]
            output["clusters"].append(cluster_data)

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        OUTPUT_FILE.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")

        # Assertions on relevance
        for _cluster_id, rels in relevance_results.items():
            assert len(rels) == len(CONCERN_VECTORS)
            for r in rels:
                assert 0.0 <= r.cosine_similarity <= 1.0
                assert r.target_type == "cluster"
