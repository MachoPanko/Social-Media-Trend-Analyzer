"""Semantic relevance scoring — maps event clusters to TotalEnergies concern vectors.

Each concern vector is a natural-language description of a risk that matters
to TotalEnergies.  The module embeds these descriptions and each cluster's
summary, then computes cosine similarity to find which concerns are active.
"""

from __future__ import annotations

import numpy as np
import structlog

from social_listen.llm.client import LLMClient
from social_listen.models import EventCluster, TotalEnergiesRelevance
from social_listen.storage.database import Database

logger = structlog.get_logger()

# ── TotalEnergies Concern Vectors ────────────────────────────────────────────
# These are configurable risk descriptions — swappable in production with
# expert-curated vectors from the company's risk teams.

CONCERN_VECTORS: dict[str, str] = {
    "hormuz_shipping": (
        "Disruption to LNG and oil shipping through the Strait of Hormuz, "
        "including naval mines, vessel seizures, GPS jamming, and blockade threats."
    ),
    "oil_price_volatility": (
        "Sudden oil and gas price spikes driven by Persian Gulf military escalation, "
        "supply disruptions, or sanctions enforcement affecting global energy markets."
    ),
    "sanctions_risk": (
        "Changes in international sanctions on Iran, Russia, or Gulf states "
        "that affect energy trade, JCPOA compliance, and export licensing."
    ),
    "personnel_safety": (
        "Threats to foreign workers and military personnel in the Middle East "
        "from missile strikes, drone attacks, or ground operations targeting "
        "bases, embassies, and civilian infrastructure."
    ),
    "gas_supply_stability": (
        "Disruption to LNG supply from Qatar and the broader Gulf region, "
        "including damage to gas fields, export terminals, and pipeline infrastructure."
    ),
    "proxy_conflict_spread": (
        "Expansion of proxy warfare by Iran-backed groups including Hezbollah, "
        "Houthis, and Iraqi militias targeting Gulf states, Red Sea shipping, "
        "or Israeli and Western assets."
    ),
    "nuclear_escalation": (
        "Escalation involving nuclear facilities, enrichment programmes, "
        "or threats of nuclear weapon use by any state actor in the region."
    ),
}


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two vectors."""
    dot = float(np.dot(a, b))
    norm = float(np.linalg.norm(a) * np.linalg.norm(b))
    if norm == 0:
        return 0.0
    return dot / norm


def score_cluster_relevance(
    clusters: list[EventCluster],
    llm_client: LLMClient,
    db: Database,
) -> dict[int, list[TotalEnergiesRelevance]]:
    """Score every cluster against all concern vectors and persist results.

    Returns a dict of cluster_id → list of relevance scores.
    """
    if not clusters:
        return {}

    # Embed all concern vector descriptions + all cluster summaries in one batch
    concern_names = list(CONCERN_VECTORS.keys())
    concern_texts = list(CONCERN_VECTORS.values())
    summary_texts = [c.summary for c in clusters if c.summary]

    if not summary_texts:
        logger.warning("no_cluster_summaries_for_relevance")
        return {}

    all_texts = concern_texts + summary_texts
    raw_embeddings = llm_client.embed(all_texts)

    # Split back into concern embeddings and summary embeddings
    concern_vecs = [np.array(v, dtype=np.float32) for v in raw_embeddings[: len(concern_texts)]]
    summary_vecs = [np.array(v, dtype=np.float32) for v in raw_embeddings[len(concern_texts) :]]

    # Map summaries back to clusters (only clusters with non-empty summaries)
    clusters_with_summaries = [c for c in clusters if c.summary]

    results: dict[int, list[TotalEnergiesRelevance]] = {}

    for cluster, summary_vec in zip(clusters_with_summaries, summary_vecs, strict=True):
        cluster_scores: list[TotalEnergiesRelevance] = []

        for concern_name, concern_vec, concern_desc in zip(concern_names, concern_vecs, concern_texts, strict=True):
            sim = _cosine_similarity(summary_vec, concern_vec)

            relevance = TotalEnergiesRelevance(
                target_type="cluster",
                target_id=str(cluster.cluster_id),
                matched_concern=concern_name,
                cosine_similarity=round(sim, 4),
                concern_description=concern_desc,
            )
            db.insert_relevance(relevance)
            cluster_scores.append(relevance)

        results[cluster.cluster_id] = cluster_scores

    logger.info(
        "relevance_scoring_done",
        clusters_scored=len(results),
        concern_vectors=len(concern_names),
    )
    return results
