"""Integration test for Blocks 10-13 — network analysis + sequential patterns on real data.

Runs entity co-occurrence, association rules, actor network, and sequential
pattern mining on the enriched posts in the SQLite DB.

Requires: enriched posts in data/social_listen.db.

Run:  uv run pytest tests/integration/test_step10_13_analysis_live.py -v -m integration
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from social_listen.analysis.actor_network import build_actor_network
from social_listen.analysis.association_rules import mine_association_rules
from social_listen.analysis.entity_network import build_entity_cooccurrence
from social_listen.analysis.sequential_patterns import build_entity_timeseries, detect_precursors
from social_listen.models import PostEnrichment
from social_listen.storage.database import Database

pytestmark = pytest.mark.integration

OUTPUT_DIR = Path("tests/outputs")
OUTPUT_FILE = OUTPUT_DIR / "step10_13_analysis_live.json"

DB_PATH = Path("data/social_listen.db")
POST_LIMIT = 300


@pytest.fixture(scope="module")
def db() -> Database:
    assert DB_PATH.exists(), f"DB not found at {DB_PATH}"
    return Database(DB_PATH)


@pytest.fixture(scope="module")
def enriched_posts(db: Database):
    """Load posts and their enrichments from the DB."""
    posts = db.get_all_posts()[:POST_LIMIT]
    assert len(posts) >= 10, f"Need >= 10 posts, found {len(posts)}"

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


class TestAnalysisLive:
    def test_full_analysis_pipeline(self, db, enriched_posts):
        """Run all Block 10-13 analyses on real data."""
        posts, enrichments = enriched_posts

        # Block 10: Entity co-occurrence
        entity_edges = build_entity_cooccurrence(enrichments, min_edge_weight=2)
        assert isinstance(entity_edges, list)

        # Block 11: Association rules
        rules_df = mine_association_rules(enrichments, min_support=0.03, min_confidence=0.3, min_lift=1.0)
        # Rules may be empty depending on data distribution — that's fine.

        # Block 12: Actor network
        actor_edges = build_actor_network(enrichments, min_weight=1)
        assert isinstance(actor_edges, list)

        # Block 13: Sequential patterns
        timeseries = build_entity_timeseries(posts, enrichments, window_hours=24)
        assert len(timeseries) > 0

        precursors = detect_precursors(posts, enrichments, window_hours=24, max_lag_windows=3)
        # Precursors may be empty if no escalation spikes — that's valid.

        # Write output for inspection
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        output = {
            "posts_total": len(posts),
            "posts_with_enrichments": len(enrichments),
            "entity_cooccurrence": {
                "edges": len(entity_edges),
                "top_10": [e.model_dump() for e in entity_edges[:10]],
            },
            "association_rules": {
                "rules_found": len(rules_df),
                "top_10": rules_df.head(10).to_dict(orient="records") if not rules_df.empty else [],
            },
            "actor_network": {
                "edges": len(actor_edges),
                "top_10": [e.model_dump() for e in actor_edges[:10]],
            },
            "sequential_patterns": {
                "entities_tracked": len(timeseries),
                "total_spikes": sum(len(ts.spike_windows) for ts in timeseries),
                "precursor_patterns": len(precursors),
                "top_10_precursors": [
                    {
                        "entity": p.entity,
                        "lag_hours": p.lag_hours,
                        "precision": round(p.precision, 3),
                        "co_occurrence_count": p.co_occurrence_count,
                    }
                    for p in precursors[:10]
                ],
            },
        }

        OUTPUT_FILE.write_text(json.dumps(output, indent=2, default=str))

        # Basic assertions
        assert output["entity_cooccurrence"]["edges"] >= 0
        assert output["sequential_patterns"]["entities_tracked"] > 0
