"""Run the ingestion phase: search Bluesky, deduplicate, and store posts + authors.

Usage:
    uv run python scripts/run_ingestion.py
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

import structlog

from social_listen.config import Settings, get_settings
from social_listen.ingestion.bluesky_client import SEARCH_PAGE_LIMIT, BlueskyClient
from social_listen.ingestion.queries import SearchQuery, build_queries
from social_listen.models import BlueskyPost, PipelineRunMetadata
from social_listen.storage.database import Database

logger = structlog.get_logger()

# ── Constants ────────────────────────────────────────────────────────────────

# Posts fetched per query — moderate so every query contributes to coverage
# 78 queries x 10 = ~780 raw, dedup to max_posts_per_run (500)
POSTS_PER_QUERY = 5


def _collect_posts(
    client: BlueskyClient,
    queries: list[SearchQuery],
    max_total: int,
) -> list[BlueskyPost]:
    """Iterate queries, paginate each, and deduplicate by URI.

    Stops once max_total unique posts are collected or all queries exhausted.

    Args:
        client: Authenticated BlueskyClient.
        queries: Search queries to iterate.
        max_total: Maximum unique posts to collect across all queries.

    Returns:
        Deduplicated list of BlueskyPost models.
    """
    seen_uris: set[str] = set()
    collected: list[BlueskyPost] = []

    for query in queries:
        if len(collected) >= max_total:
            break

        cursor: str | None = None
        fetched_for_query = 0

        while fetched_for_query < POSTS_PER_QUERY and len(collected) < max_total:
            page_size = min(SEARCH_PAGE_LIMIT, POSTS_PER_QUERY - fetched_for_query)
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

            fetched_for_query += len(posts)

            # No more pages for this query
            if cursor is None or len(posts) == 0:
                break

        logger.info(
            "query_done",
            q=query.q,
            lang=query.lang,
            domain=query.domain,
            group=query.group,
            fetched=fetched_for_query,
            unique_total=len(collected),
        )

    logger.info("collection_complete", unique_posts=len(collected), queries_run=len(queries))
    return collected


def _extract_unique_dids(posts: list[BlueskyPost]) -> list[str]:
    """Extract unique author DIDs from a list of posts."""
    seen: set[str] = set()
    dids: list[str] = []
    for post in posts:
        if post.author_did not in seen:
            seen.add(post.author_did)
            dids.append(post.author_did)
    return dids


def run_ingestion(settings: Settings | None = None) -> PipelineRunMetadata:
    """Execute a full ingestion run: search → dedup → store.

    Args:
        settings: Pipeline settings. Uses get_settings() if not provided.

    Returns:
        PipelineRunMetadata for this run.
    """
    settings = settings or get_settings()

    run = PipelineRunMetadata(
        run_id=str(uuid.uuid4()),
        started_at=datetime.now(UTC),
    )

    # Build queries from settings
    queries = build_queries(settings)

    # Collect posts (deduplicated by URI)
    client = BlueskyClient(settings)
    posts = _collect_posts(client, queries, max_total=settings.max_posts_per_run)

    # Fetch author profiles for all unique authors
    author_dids = _extract_unique_dids(posts)
    profiles = client.get_profiles(author_dids)

    # Store everything
    db = Database(settings.db_path)
    try:
        new_posts = db.upsert_posts(posts)
        db.upsert_authors(profiles)

        run.posts_ingested = new_posts
        run.completed_at = datetime.now(UTC)
        db.insert_run(run)

        logger.info(
            "ingestion_complete",
            run_id=run.run_id,
            posts_collected=len(posts),
            posts_new=new_posts,
            authors=len(profiles),
            post_count_db=db.get_post_count(),
        )
    finally:
        db.close()

    return run


if __name__ == "__main__":
    run_ingestion()
