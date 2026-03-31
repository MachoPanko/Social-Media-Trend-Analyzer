"""Integration test for Block 7 — embeddings + clustering on real data.

Pulls enriched posts from the DB, embeds them via the REAL OpenAI API,
clusters with HDBSCAN, and writes results to tests/outputs/.

Requires: OPENAI_API_KEY in .env + enriched posts in data/social_listen.db.

Run:  uv run pytest tests/integration/test_step7_clustering_live.py -v -m integration
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from social_listen.analysis.embeddings import embed_posts
from social_listen.analysis.event_clustering import cluster_posts
from social_listen.config import Settings
from social_listen.llm.client import LLMClient
from social_listen.models import PostEnrichment
from social_listen.storage.database import Database

pytestmark = pytest.mark.integration

OUTPUT_DIR = Path("tests/outputs")
OUTPUT_FILE = OUTPUT_DIR / "step7_clustering_live.json"

DB_PATH = Path("data/social_listen.db")
POST_LIMIT = 300  # Cover all ~270 enriched posts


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

    # Load enrichments for these posts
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


class TestEmbeddingLive:
    def test_embed_returns_float_vectors(self, llm_client, enriched_posts):
        posts, _ = enriched_posts
        sample = posts[:5]
        embeddings = embed_posts(sample, llm_client)

        assert len(embeddings) == len(sample)
        for _uri, vec in embeddings.items():
            assert isinstance(vec, np.ndarray)
            assert vec.dtype == np.float32
            assert vec.shape[0] > 0  # non-empty vector


class TestClusteringLive:
    def test_full_pipeline(self, llm_client, db, settings, enriched_posts):
        """Embed → cluster → persist — end-to-end on real data."""
        posts, enrichments = enriched_posts

        # Step 1: embed
        embeddings = embed_posts(posts, llm_client)
        assert len(embeddings) == len(posts)

        # Step 2: cluster
        clusters = cluster_posts(posts, enrichments, embeddings, llm_client, db, settings)

        # Step 3: write output for inspection
        output = {
            "posts_embedded": len(embeddings),
            "embedding_dim": len(next(iter(embeddings.values()))),
            "clusters_found": len(clusters),
            "clusters": [],
        }
        for c in clusters:
            output["clusters"].append(
                {
                    "cluster_id": c.cluster_id,
                    "post_count": len(c.post_uris),
                    "unique_authors": c.unique_author_count,
                    "entity_list": c.entity_list,
                    "summary": c.summary,
                    "temporal_start": c.temporal_start.isoformat() if c.temporal_start else None,
                    "temporal_end": c.temporal_end.isoformat() if c.temporal_end else None,
                }
            )

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        OUTPUT_FILE.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")

        # Basic assertions
        assert isinstance(clusters, list)
        for c in clusters:
            assert len(c.post_uris) >= settings.hdbscan_min_cluster_size
            assert c.unique_author_count >= 1
            assert isinstance(c.summary, str)
