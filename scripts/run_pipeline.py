"""Full pipeline orchestrator — runs all phases in order.

Usage:
    uv run python scripts/run_pipeline.py          # full pipeline
    uv run python scripts/run_pipeline.py --skip-ingestion   # skip Phase 1

Phases:
    1. Ingestion   — search Bluesky, store posts + authors
    2. Filtering   — label filter, post filter, author scoring
    3. Enrichment  — LLM extraction + entity resolution  ($ cost)
    4. Embedding   — text-embedding-3-small               ($ cost)
    5. Clustering  — UMAP + HDBSCAN + scoring + relevance ($ cost for summaries + embeddings)
    6. Analytics   — entity network, association rules, actor network, sequential patterns ($0)
"""

from __future__ import annotations

import argparse
import json
import uuid
from datetime import UTC, datetime
from pathlib import Path

import structlog

from social_listen.analysis.actor_network import build_actor_network
from social_listen.analysis.association_rules import mine_association_rules
from social_listen.analysis.embeddings import embed_posts
from social_listen.analysis.entity_network import build_entity_cooccurrence
from social_listen.analysis.event_clustering import cluster_posts
from social_listen.analysis.llm_enrichment import enrich_posts
from social_listen.analysis.relevance_scoring import score_cluster_relevance
from social_listen.analysis.sequential_patterns import build_entity_timeseries, detect_precursors
from social_listen.config import Settings
from social_listen.filtering.author_scorer import score_authors
from social_listen.filtering.label_filter import filter_by_labels
from social_listen.filtering.post_filter import filter_posts
from social_listen.ingestion.bluesky_client import BlueskyClient
from social_listen.ingestion.queries import build_queries
from social_listen.llm.client import LLMClient
from social_listen.models import BlueskyPost, PipelineRunMetadata, PostEnrichment
from social_listen.storage.database import Database

logger = structlog.get_logger()

POSTS_PER_QUERY = 5
OUTPUT_DIR = Path("data/outputs")


def _collect_posts(
    client: BlueskyClient,
    settings: Settings,
) -> list[BlueskyPost]:
    """Search Bluesky using all query groups and deduplicate."""
    from social_listen.ingestion.bluesky_client import SEARCH_PAGE_LIMIT

    queries = build_queries(settings)
    seen_uris: set[str] = set()
    collected: list[BlueskyPost] = []

    for query in queries:
        if len(collected) >= settings.max_posts_per_run:
            break
        cursor: str | None = None
        fetched = 0
        while fetched < POSTS_PER_QUERY and len(collected) < settings.max_posts_per_run:
            page_size = min(SEARCH_PAGE_LIMIT, POSTS_PER_QUERY - fetched)
            posts, cursor = client.search_posts(
                query.q,
                limit=page_size,
                lang=query.lang,
                domain=query.domain,
                since=query.since,
                until=query.until,
            )
            for post in posts:
                if post.uri not in seen_uris:
                    seen_uris.add(post.uri)
                    collected.append(post)
            fetched += len(posts)
            if cursor is None or len(posts) == 0:
                break

    logger.info("ingestion_complete", unique_posts=len(collected))
    return collected


def _load_enrichments_from_db(db: Database, posts: list[BlueskyPost]) -> dict[str, PostEnrichment]:
    """Load already-persisted enrichments for a given set of posts."""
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
    return enrichments


def run_pipeline(*, skip_ingestion: bool = False) -> dict:
    """Execute the full pipeline end-to-end.

    Returns a summary dict with counts and key outputs.
    """
    settings = Settings()
    db = Database(settings.db_path)
    llm_client = LLMClient(settings)

    run = PipelineRunMetadata(
        run_id=str(uuid.uuid4()),
        started_at=datetime.now(UTC),
    )

    try:
        # ── Phase 1: Ingestion ───────────────────────────────────────
        if skip_ingestion:
            logger.info("phase1_skipped")
            all_posts = db.get_all_posts()
        else:
            logger.info("phase1_ingestion_start")
            client = BlueskyClient(settings)
            raw_posts = _collect_posts(client, settings)

            # Fetch author profiles
            unique_dids = list({p.author_did for p in raw_posts})
            profiles = client.get_profiles(unique_dids)
            db.upsert_posts(raw_posts)
            db.upsert_authors(profiles)
            all_posts = db.get_all_posts()

        run.posts_ingested = len(all_posts)
        logger.info("phase1_done", posts=len(all_posts))

        # ── Phase 2: Filtering ───────────────────────────────────────
        logger.info("phase2_filtering_start")
        label_filtered, _ = filter_by_labels(all_posts)
        post_filtered = filter_posts(label_filtered, settings)

        # Author scoring
        unique_dids = list({p.author_did for p in post_filtered})
        profiles_rows = (
            db._conn.execute(
                "SELECT * FROM authors WHERE did IN ({})".format(",".join("?" * len(unique_dids))),
                unique_dids,
            ).fetchall()
            if unique_dids
            else []
        )

        from social_listen.models import AuthorProfile

        author_profiles = []
        for row in profiles_rows:
            author_profiles.append(
                AuthorProfile(
                    did=row["did"],
                    handle=row["handle"],
                    display_name=row["display_name"] or "",
                    description=row["description"] or "",
                    followers_count=row["followers_count"],
                    follows_count=row["follows_count"],
                    posts_count=row["posts_count"],
                    created_at=row["created_at"],
                    labels=json.loads(row["labels"]) if row["labels"] else [],
                )
            )
        author_scores = score_authors(author_profiles, settings)
        for score in author_scores:
            db.upsert_author_score(score)

        passing_dids = {s.author_did for s in author_scores if s.passes_threshold}
        filtered_posts = [p for p in post_filtered if p.author_did in passing_dids]
        run.posts_filtered = len(filtered_posts)
        logger.info("phase2_done", filtered=len(filtered_posts))

        # ── Phase 3: LLM Enrichment ─────────────────────────────────
        logger.info("phase3_enrichment_start")
        # Only enrich posts not already enriched
        existing = _load_enrichments_from_db(db, filtered_posts)
        to_enrich = [p for p in filtered_posts if p.uri not in existing]
        if to_enrich:
            new_results, cost = enrich_posts(to_enrich, llm_client, db)
            for uri, enr in new_results:
                existing[uri] = enr
            run.total_cost_usd += cost

        enrichments = existing
        run.posts_enriched = len(enrichments)
        logger.info("phase3_done", enriched=len(enrichments))

        # ── Phase 4: Embeddings ──────────────────────────────────────
        logger.info("phase4_embeddings_start")
        enriched_posts_list = [p for p in filtered_posts if p.uri in enrichments]
        embeddings = embed_posts(enriched_posts_list, llm_client)
        logger.info("phase4_done", embedded=len(embeddings))

        # ── Phase 5: Clustering + Scoring + Relevance ────────────────
        logger.info("phase5_clustering_start")
        clusters = cluster_posts(enriched_posts_list, enrichments, embeddings, llm_client, db, settings)
        relevance = score_cluster_relevance(clusters, llm_client, db)
        run.clusters_found = len(clusters)
        logger.info("phase5_done", clusters=len(clusters))

        # ── Phase 6: Analytics ($0 cost) ─────────────────────────────
        logger.info("phase6_analytics_start")
        entity_edges = build_entity_cooccurrence(enrichments)
        rules_df = mine_association_rules(enrichments)
        actor_edges = build_actor_network(enrichments)
        timeseries = build_entity_timeseries(enriched_posts_list, enrichments)
        precursors = detect_precursors(enriched_posts_list, enrichments)
        logger.info(
            "phase6_done",
            entity_edges=len(entity_edges),
            rules=len(rules_df),
            actor_edges=len(actor_edges),
            timeseries_entities=len(timeseries),
            precursors=len(precursors),
        )

        # ── Finalize ─────────────────────────────────────────────────
        run.completed_at = datetime.now(UTC)
        db.insert_run(run)

        # Write outputs for dashboard
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        summary = {
            "run_id": run.run_id,
            "started_at": run.started_at.isoformat(),
            "completed_at": run.completed_at.isoformat(),
            "posts_ingested": run.posts_ingested,
            "posts_filtered": run.posts_filtered,
            "posts_enriched": run.posts_enriched,
            "clusters_found": run.clusters_found,
            "total_cost_usd": round(run.total_cost_usd, 4),
            "clusters": [
                {
                    "cluster_id": c.cluster_id,
                    "post_count": len(c.post_uris),
                    "summary": c.summary,
                    "corroboration": c.corroboration_score,
                    "trajectory": c.escalation_trajectory,
                    "confidence": c.confidence_score,
                    "entities": c.entity_list,
                    "relevance": [
                        {"concern": r.matched_concern, "score": round(r.cosine_similarity, 3)}
                        for r in relevance.get(c.cluster_id, [])
                    ],
                }
                for c in clusters
            ],
            "entity_network": [e.as_dict() for e in entity_edges[:50]],
            "actor_network": [e.as_dict() for e in actor_edges[:50]],
            "association_rules": rules_df.head(30).to_dict(orient="records") if not rules_df.empty else [],
            "precursors": [
                {
                    "entity": p.entity,
                    "lag_hours": p.lag_hours,
                    "precision": round(p.precision, 3),
                }
                for p in precursors[:30]
            ],
        }
        (OUTPUT_DIR / "pipeline_output.json").write_text(json.dumps(summary, indent=2, default=str))
        logger.info("pipeline_output_written", path=str(OUTPUT_DIR / "pipeline_output.json"))

    finally:
        db.close()

    logger.info(
        "pipeline_complete",
        run_id=run.run_id,
        clusters=run.clusters_found,
        cost=round(run.total_cost_usd, 4),
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the full social listening pipeline")
    parser.add_argument("--skip-ingestion", action="store_true", help="Skip Phase 1 ingestion")
    args = parser.parse_args()
    run_pipeline(skip_ingestion=args.skip_ingestion)
