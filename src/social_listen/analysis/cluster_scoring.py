"""Cluster-level scoring: corroboration, escalation trajectory, confidence.

These functions operate on the posts and enrichments within a single cluster
to produce the three core analytical scores the pipeline contract requires.
"""

from __future__ import annotations

from social_listen.models import BlueskyPost, EscalationDirection, PostEnrichment, SourceQuality

_MIN_POSTS_FOR_TRAJECTORY = 2
_TRAJECTORY_DELTA_THRESHOLD = 0.2
_MIN_POSTS_FOR_RECENCY = 2

# Source-quality weights — higher = more credible contribution to corroboration.
_SOURCE_QUALITY_WEIGHT: dict[SourceQuality, float] = {
    SourceQuality.OFFICIAL_STATEMENT: 1.0,
    SourceQuality.MULTIPLE_REPORTS: 0.8,
    SourceQuality.SINGLE_SOURCE: 0.5,
    SourceQuality.RUMOR: 0.2,
    SourceQuality.UNVERIFIED: 0.1,
}

# Corroboration sub-score weights (must sum to 1.0).
_CORROBORATION_AUTHOR_WEIGHT = 0.5
_CORROBORATION_QUALITY_WEIGHT = 0.3
_CORROBORATION_DIVERSITY_WEIGHT = 0.2

# 5+ unique authors saturates the author-diversity factor.
_AUTHOR_DIVERSITY_SATURATION = 5
# 3+ distinct source-quality levels saturates the diversity bonus.
_QUALITY_TYPE_SATURATION = 3
# Fallback when a cluster has no claims to average over.
_DEFAULT_SOURCE_QUALITY = 0.3

# Confidence calibration weights (must sum to 1.0).
_CONFIDENCE_CORROBORATION_WEIGHT = 0.40
_CONFIDENCE_LLM_WEIGHT = 0.30
_CONFIDENCE_RECENCY_WEIGHT = 0.15
_CONFIDENCE_VOLUME_WEIGHT = 0.15
# Fallback when no LLM classification confidences are available.
_DEFAULT_LLM_CONFIDENCE = 0.3
# Posts within the most recent 48 h of the cluster span count as "recent".
_RECENCY_WINDOW_SECONDS = 48 * 3600
# 10+ posts saturates the volume factor.
_VOLUME_SATURATION = 10


def score_corroboration(
    posts: list[BlueskyPost],
    enrichments: dict[str, PostEnrichment],
) -> float:
    """Score how well a cluster is corroborated by independent sources.

    Factors:
    - Unique author count (more independent observers = higher score)
    - Source quality diversity (mix of official + independent beats single-type)
    - Weighted source quality of claims

    Returns a float in [0, 1].
    """
    if not posts:
        return 0.0

    unique_authors = len({p.author_did for p in posts})

    # Collect source qualities from all claims across cluster posts
    quality_weights: list[float] = []
    quality_types: set[SourceQuality] = set()
    for p in posts:
        enr = enrichments.get(p.uri)
        if enr:
            for claim in enr.claims:
                quality_types.add(claim.source_quality)
                quality_weights.append(_SOURCE_QUALITY_WEIGHT.get(claim.source_quality, 0.1))

    # Author diversity: diminishing returns after saturation point
    author_factor = min(1.0, unique_authors / _AUTHOR_DIVERSITY_SATURATION)

    # Source quality: average weight of claims (fallback if no claims)
    avg_quality = sum(quality_weights) / len(quality_weights) if quality_weights else _DEFAULT_SOURCE_QUALITY

    # Source type diversity bonus: more distinct quality levels = better
    diversity_bonus = min(1.0, len(quality_types) / _QUALITY_TYPE_SATURATION) if quality_types else 0.0

    # Weighted combination of the three factors
    return round(
        _CORROBORATION_AUTHOR_WEIGHT * author_factor
        + _CORROBORATION_QUALITY_WEIGHT * avg_quality
        + _CORROBORATION_DIVERSITY_WEIGHT * diversity_bonus,
        3,
    )


def compute_escalation_trajectory(
    posts: list[BlueskyPost],
    enrichments: dict[str, PostEnrichment],
) -> str:
    """Determine whether a cluster's escalation is rising, stable, or declining.

    Splits posts chronologically into early and late halves, compares the
    proportion of escalatory vs de-escalatory content.

    Returns "rising", "stable", or "declining".
    """
    if len(posts) < _MIN_POSTS_FOR_TRAJECTORY:
        return "stable"

    sorted_posts = sorted(posts, key=lambda p: p.created_at)

    # Collect escalation direction per post (chronological order)
    directions: list[EscalationDirection] = []
    for p in sorted_posts:
        enr = enrichments.get(p.uri)
        if enr and enr.classification:
            directions.append(enr.classification.escalation_direction)

    if len(directions) < _MIN_POSTS_FOR_TRAJECTORY:
        return "stable"

    mid = len(directions) // 2
    early = directions[:mid]
    late = directions[mid:]

    def _escalation_score(dirs: list[EscalationDirection]) -> float:
        """Net escalation: +1 for escalatory, -1 for de-escalatory, 0 neutral."""
        if not dirs:
            return 0.0
        total = sum(
            1.0 if d == EscalationDirection.ESCALATORY else (-1.0 if d == EscalationDirection.DE_ESCALATORY else 0.0)
            for d in dirs
        )
        return total / len(dirs)

    early_score = _escalation_score(early)
    late_score = _escalation_score(late)

    delta = late_score - early_score
    if delta > _TRAJECTORY_DELTA_THRESHOLD:
        return "rising"
    elif delta < -_TRAJECTORY_DELTA_THRESHOLD:
        return "declining"
    else:
        return "stable"


def calibrate_confidence(
    corroboration_score: float,
    posts: list[BlueskyPost],
    enrichments: dict[str, PostEnrichment],
) -> float:
    """Produce a transparent confidence score for the cluster.

    Combines:
    - Corroboration (40%): how well-sourced is the event?
    - LLM confidence (30%): average extraction confidence across posts
    - Recency (15%): more recent = higher confidence
    - Volume (15%): more posts = more signal

    Returns a float in [0, 1].
    """
    # LLM extraction confidence average
    confidences: list[float] = []
    for p in posts:
        enr = enrichments.get(p.uri)
        if enr and enr.classification:
            confidences.append(enr.classification.confidence)

    avg_confidence = sum(confidences) / len(confidences) if confidences else _DEFAULT_LLM_CONFIDENCE

    # Recency: fraction of posts from the most recent window of the cluster span
    if len(posts) >= _MIN_POSTS_FOR_RECENCY:
        sorted_posts = sorted(posts, key=lambda p: p.created_at)
        span = (sorted_posts[-1].created_at - sorted_posts[0].created_at).total_seconds()
        if span > 0:
            cutoff = sorted_posts[-1].created_at.timestamp() - _RECENCY_WINDOW_SECONDS
            recent_count = sum(1 for p in sorted_posts if p.created_at.timestamp() >= cutoff)
            recency_factor = recent_count / len(posts)
        else:
            recency_factor = 1.0  # all posts same timestamp
    else:
        recency_factor = 0.5

    # Volume: diminishing returns after saturation point
    volume_factor = min(1.0, len(posts) / _VOLUME_SATURATION)

    score = (
        _CONFIDENCE_CORROBORATION_WEIGHT * corroboration_score
        + _CONFIDENCE_LLM_WEIGHT * avg_confidence
        + _CONFIDENCE_RECENCY_WEIGHT * recency_factor
        + _CONFIDENCE_VOLUME_WEIGHT * volume_factor
    )
    return round(min(1.0, max(0.0, score)), 3)
