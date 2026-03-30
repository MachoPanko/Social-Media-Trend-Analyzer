"""Event clustering via UMAP + HDBSCAN over post embeddings.

1. UMAP reduces 1536-d OpenAI vectors to a low-dimensional manifold
   (preserves local neighbourhood structure, makes density estimation viable).
2. HDBSCAN finds variable-density clusters in the reduced space.
3. Each cluster gets a GPT-generated one-line summary.
"""

from __future__ import annotations

import numpy as np
import structlog
from sklearn.cluster import HDBSCAN
from umap import UMAP

from social_listen.analysis.cluster_scoring import (
    calibrate_confidence,
    compute_escalation_trajectory,
    score_corroboration,
)
from social_listen.config import Settings
from social_listen.llm.client import LLMClient
from social_listen.models import BlueskyPost, EventCluster, PostEnrichment
from social_listen.storage.database import Database

logger = structlog.get_logger()

# UMAP distance metric — cosine is the natural choice for text embeddings.
_UMAP_METRIC = "cosine"
# Fixed random seed for reproducible UMAP projections.
_UMAP_RANDOM_STATE = 42
# Maximum posts to include in a single cluster summary prompt.
_MAX_POSTS_FOR_SUMMARY = 10
# Maximum characters per post text included in summary prompt.
_MAX_TEXT_PER_POST = 500

# Prompt for cluster summary — given the concatenated post texts,
# produce a single-sentence intelligence summary.
_SUMMARY_SYSTEM = (
    "You are a geopolitical intelligence analyst. "
    "Given the posts below, write ONE concise sentence summarising the event or theme they share. "
    "Do not editorialize — state only what the posts collectively report."
)


def cluster_posts(
    posts: list[BlueskyPost],
    enrichments: dict[str, PostEnrichment],
    embeddings: dict[str, np.ndarray],
    llm_client: LLMClient,
    db: Database,
    settings: Settings,
) -> list[EventCluster]:
    """Run HDBSCAN on embeddings, build EventCluster objects, persist to DB.

    Parameters
    ----------
    posts : list[BlueskyPost]
        All posts that were embedded.
    enrichments : dict[str, PostEnrichment]
        URI → enrichment from Block 6 (used for entity list).
    embeddings : dict[str, np.ndarray]
        URI → float32 vector from Block 7A.
    llm_client : LLMClient
        For generating cluster summaries.
    db : Database
        Injected database.
    settings : Settings
        Pipeline settings (hdbscan_min_cluster_size).

    Returns
    -------
    list[EventCluster]
        Detected clusters (noise points are excluded).
    """
    # Build aligned arrays — only posts that have an embedding
    ordered_posts = [p for p in posts if p.uri in embeddings]
    if len(ordered_posts) < settings.hdbscan_min_cluster_size:
        logger.warning("too_few_posts_for_clustering", count=len(ordered_posts))
        return []

    matrix = np.vstack([embeddings[p.uri] for p in ordered_posts])

    # UMAP: reduce 1536-d → low-d manifold so HDBSCAN can estimate density.
    # cosine metric is natural for text embeddings; n_components=15 keeps
    # enough structure for nuanced cluster separation.
    reduced = UMAP(
        n_components=settings.umap_n_components,
        metric=_UMAP_METRIC,
        random_state=_UMAP_RANDOM_STATE,
    ).fit_transform(matrix)

    clusterer = HDBSCAN(
        min_cluster_size=settings.hdbscan_min_cluster_size,
        metric="euclidean",
    )
    labels = clusterer.fit_predict(reduced)

    # Group posts by cluster label (label -1 = noise, skip)
    cluster_map: dict[int, list[BlueskyPost]] = {}
    for post, label in zip(ordered_posts, labels, strict=True):
        if label == -1:
            continue
        cluster_map.setdefault(int(label), []).append(post)

    logger.info(
        "clustering_done",
        total_posts=len(ordered_posts),
        clusters=len(cluster_map),
        noise=int((labels == -1).sum()),
    )

    clusters: list[EventCluster] = []
    for cluster_id, cluster_posts_list in sorted(cluster_map.items()):
        cluster = _build_cluster(
            cluster_id,
            cluster_posts_list,
            enrichments,
            llm_client,
        )
        db.upsert_cluster(cluster)
        clusters.append(cluster)

    logger.info("clusters_persisted", count=len(clusters))
    return clusters


def _build_cluster(
    cluster_id: int,
    posts: list[BlueskyPost],
    enrichments: dict[str, PostEnrichment],
    llm_client: LLMClient,
) -> EventCluster:
    """Assemble an EventCluster from its member posts."""
    uris = [p.uri for p in posts]

    # Collect unique entities across cluster members
    entity_names: set[str] = set()
    for p in posts:
        enr = enrichments.get(p.uri)
        if enr:
            entity_names.update(e.name for e in enr.entities)

    # Temporal bounds
    sorted_dates = sorted(p.created_at for p in posts)

    # Unique authors
    unique_authors = len({p.author_did for p in posts})

    # GPT summary
    summary = _summarise_cluster(posts, llm_client)

    # Scoring: corroboration, escalation trajectory, confidence
    corroboration = score_corroboration(posts, enrichments)
    trajectory = compute_escalation_trajectory(posts, enrichments)
    confidence = calibrate_confidence(corroboration, posts, enrichments)

    return EventCluster(
        cluster_id=cluster_id,
        post_uris=uris,
        summary=summary,
        entity_list=sorted(entity_names),
        unique_author_count=unique_authors,
        corroboration_score=corroboration,
        escalation_trajectory=trajectory,
        confidence_score=confidence,
        temporal_start=sorted_dates[0],
        temporal_end=sorted_dates[-1],
    )


def _summarise_cluster(posts: list[BlueskyPost], llm_client: LLMClient) -> str:
    """Generate a one-sentence cluster summary via GPT."""
    # Concatenate up to 10 post texts to stay within context window
    combined = "\n---\n".join(p.text[:_MAX_TEXT_PER_POST] for p in posts[:_MAX_POSTS_FOR_SUMMARY])
    try:
        return llm_client.summarize(_SUMMARY_SYSTEM, combined)
    except Exception as exc:
        logger.warning("cluster_summary_failed", error=str(exc))
        return ""
