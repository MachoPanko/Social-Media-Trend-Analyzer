"""LLM enrichment loop — Stage A of the pipeline.

Iterates over filtered BlueskyPost objects, calls LLMClient.extract() on each,
stores the result in the enrichments table, and accumulates token costs.

This is the module that wires the extraction loop described in the plan:

    for each filtered post:
        enrichment = llm_client.extract(post)   # → PostEnrichment
        db.upsert_enrichment(post.uri, enrichment)
    return list of (uri, PostEnrichment) pairs for downstream Blocks 7-13

"""

from __future__ import annotations

import structlog

from social_listen.analysis.entity_resolver import resolve_enrichment
from social_listen.llm.client import LLMClient
from social_listen.models import BlueskyPost, PostEnrichment
from social_listen.storage.database import Database

logger = structlog.get_logger()

# Number of posts to log a progress heartbeat after (not a batch boundary —
# extraction is one API call per post, not batched in a single message).
LOG_PROGRESS_EVERY = 10


def enrich_posts(
    posts: list[BlueskyPost],
    llm_client: LLMClient,
    db: Database,
) -> tuple[list[tuple[str, PostEnrichment]], float]:
    """Extract structured intelligence from every post and persist to DB.

    One OpenAI call per post using structured outputs (response_format=PostEnrichment).
    Results are stored in the enrichments table immediately after each extraction
    so a partial run can be resumed without re-processing already-enriched posts.

    Parameters
    ----------
    posts : list[BlueskyPost]
        Filtered posts from Block 5. Caller is responsible for passing only
        posts that survived label + post + author filters.
    llm_client : LLMClient
        Injected LLM client (never instantiated here).
    db : Database
        Injected database (never instantiated here).

    Returns
    -------
    results : list[tuple[str, PostEnrichment]]
        (post_uri, enrichment) for every successfully enriched post.
        Returned in-memory for immediate use by Blocks 7-13 (embeddings,
        clustering, etc.) — no need to re-query the DB in the same run.
    total_cost_usd : float
        Accumulated token cost across all extraction calls.
    """
    results: list[tuple[str, PostEnrichment]] = []
    total_cost = 0.0
    errors = 0

    logger.info("enrichment_started", post_count=len(posts))

    for i, post in enumerate(posts, start=1):
        try:
            enrichment, cost = llm_client.extract(post)
            enrichment = resolve_enrichment(enrichment)
            db.upsert_enrichment(post.uri, enrichment)
            results.append((post.uri, enrichment))
            total_cost += cost
        except Exception as exc:  # log + skip, never abort the whole run
            errors += 1
            logger.error(
                "enrichment_failed",
                uri=post.uri,
                error=str(exc),
                errors_so_far=errors,
            )
            continue

        if i % LOG_PROGRESS_EVERY == 0:
            logger.info(
                "enrichment_progress",
                processed=i,
                total=len(posts),
                cost_so_far=round(total_cost, 4),
            )

    logger.info(
        "enrichment_complete",
        enriched=len(results),
        errors=errors,
        total_cost_usd=round(total_cost, 4),
    )
    return results, total_cost
