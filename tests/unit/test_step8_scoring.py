"""Unit tests for Block 8 — cluster scoring and relevance scoring."""

from datetime import UTC, datetime

import numpy as np
import pytest

from social_listen.analysis.cluster_scoring import (
    calibrate_confidence,
    compute_escalation_trajectory,
    score_corroboration,
)
from social_listen.analysis.relevance_scoring import (
    CONCERN_VECTORS,
    _cosine_similarity,
    score_cluster_relevance,
)
from social_listen.models import (
    BlueskyPost,
    ContentType,
    EntityType,
    EscalationDirection,
    EventCluster,
    ExtractedEntity,
    IntelligenceClaim,
    PostClassification,
    PostEnrichment,
    SourceQuality,
    TotalEnergiesRelevance,
    Urgency,
)

# ── Helpers ──────────────────────────────────────────────────────────────────


def _post(uri: str, author: str = "did:a", ts: datetime | None = None) -> BlueskyPost:
    return BlueskyPost(
        uri=uri,
        cid="cid",
        text="test",
        author_did=author,
        author_handle="h",
        created_at=ts or datetime(2026, 3, 15, tzinfo=UTC),
    )


def _enrichment(
    *,
    escalation: EscalationDirection = EscalationDirection.NEUTRAL,
    confidence: float = 0.5,
    source_quality: SourceQuality = SourceQuality.SINGLE_SOURCE,
) -> PostEnrichment:
    return PostEnrichment(
        entities=[ExtractedEntity(name="Iran", entity_type=EntityType.LOCATION)],
        claims=[
            IntelligenceClaim(
                claim_text="test",
                source_quality=source_quality,
            )
        ],
        classification=PostClassification(
            escalation_direction=escalation,
            content_type=ContentType.FACT_CLAIM,
            urgency=Urgency.DEVELOPING,
            confidence=confidence,
        ),
    )


# ── Corroboration ────────────────────────────────────────────────────────────


class TestScoreCorroboration:
    def test_empty_posts_returns_zero(self):
        assert score_corroboration([], {}) == 0.0

    def test_single_author_low_score(self):
        posts = [_post("at://1")]
        enrichments = {"at://1": _enrichment(source_quality=SourceQuality.UNVERIFIED)}
        score = score_corroboration(posts, enrichments)
        assert 0 < score < 0.3

    def test_many_authors_higher_score(self):
        posts = [_post(f"at://{i}", author=f"did:{i}") for i in range(6)]
        enrichments = {p.uri: _enrichment(source_quality=SourceQuality.MULTIPLE_REPORTS) for p in posts}
        score = score_corroboration(posts, enrichments)
        assert score > 0.5

    def test_official_sources_boost_score(self):
        posts = [_post("at://1"), _post("at://2", author="did:b")]
        low = score_corroboration(
            posts,
            {p.uri: _enrichment(source_quality=SourceQuality.RUMOR) for p in posts},
        )
        high = score_corroboration(
            posts,
            {p.uri: _enrichment(source_quality=SourceQuality.OFFICIAL_STATEMENT) for p in posts},
        )
        assert high > low

    def test_score_in_range(self):
        posts = [_post(f"at://{i}", author=f"did:{i}") for i in range(10)]
        enrichments = {p.uri: _enrichment() for p in posts}
        score = score_corroboration(posts, enrichments)
        assert 0.0 <= score <= 1.0


# ── Escalation Trajectory ───────────────────────────────────────────────────


class TestComputeEscalationTrajectory:
    def test_single_post_stable(self):
        assert compute_escalation_trajectory([_post("at://1")], {}) == "stable"

    def test_rising_trajectory(self):
        """Early neutral, late escalatory → rising."""
        posts = [
            _post("at://1", ts=datetime(2026, 3, 1, tzinfo=UTC)),
            _post("at://2", ts=datetime(2026, 3, 2, tzinfo=UTC)),
            _post("at://3", ts=datetime(2026, 3, 3, tzinfo=UTC)),
            _post("at://4", ts=datetime(2026, 3, 4, tzinfo=UTC)),
        ]
        enrichments = {
            "at://1": _enrichment(escalation=EscalationDirection.NEUTRAL),
            "at://2": _enrichment(escalation=EscalationDirection.NEUTRAL),
            "at://3": _enrichment(escalation=EscalationDirection.ESCALATORY),
            "at://4": _enrichment(escalation=EscalationDirection.ESCALATORY),
        }
        assert compute_escalation_trajectory(posts, enrichments) == "rising"

    def test_declining_trajectory(self):
        """Early escalatory, late de-escalatory → declining."""
        posts = [
            _post("at://1", ts=datetime(2026, 3, 1, tzinfo=UTC)),
            _post("at://2", ts=datetime(2026, 3, 2, tzinfo=UTC)),
            _post("at://3", ts=datetime(2026, 3, 3, tzinfo=UTC)),
            _post("at://4", ts=datetime(2026, 3, 4, tzinfo=UTC)),
        ]
        enrichments = {
            "at://1": _enrichment(escalation=EscalationDirection.ESCALATORY),
            "at://2": _enrichment(escalation=EscalationDirection.ESCALATORY),
            "at://3": _enrichment(escalation=EscalationDirection.DE_ESCALATORY),
            "at://4": _enrichment(escalation=EscalationDirection.DE_ESCALATORY),
        }
        assert compute_escalation_trajectory(posts, enrichments) == "declining"

    def test_stable_trajectory(self):
        """All neutral → stable."""
        posts = [
            _post("at://1", ts=datetime(2026, 3, 1, tzinfo=UTC)),
            _post("at://2", ts=datetime(2026, 3, 2, tzinfo=UTC)),
        ]
        enrichments = {
            "at://1": _enrichment(escalation=EscalationDirection.NEUTRAL),
            "at://2": _enrichment(escalation=EscalationDirection.NEUTRAL),
        }
        assert compute_escalation_trajectory(posts, enrichments) == "stable"


# ── Confidence Calibration ───────────────────────────────────────────────────


class TestCalibrateConfidence:
    def test_returns_float_in_range(self):
        posts = [_post(f"at://{i}", author=f"did:{i}") for i in range(5)]
        enrichments = {p.uri: _enrichment(confidence=0.8) for p in posts}
        score = calibrate_confidence(0.6, posts, enrichments)
        assert 0.0 <= score <= 1.0

    def test_higher_corroboration_higher_confidence(self):
        posts = [_post(f"at://{i}", author=f"did:{i}") for i in range(3)]
        enrichments = {p.uri: _enrichment(confidence=0.5) for p in posts}
        low = calibrate_confidence(0.1, posts, enrichments)
        high = calibrate_confidence(0.9, posts, enrichments)
        assert high > low

    def test_no_enrichments_still_works(self):
        posts = [_post("at://1")]
        score = calibrate_confidence(0.5, posts, {})
        assert 0.0 <= score <= 1.0


# ── Cosine Similarity ───────────────────────────────────────────────────────


class TestCosineSimilarity:
    def test_identical_vectors(self):
        v = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        assert abs(_cosine_similarity(v, v) - 1.0) < 1e-5

    def test_orthogonal_vectors(self):
        a = np.array([1.0, 0.0], dtype=np.float32)
        b = np.array([0.0, 1.0], dtype=np.float32)
        assert abs(_cosine_similarity(a, b)) < 1e-5

    def test_zero_vector(self):
        a = np.zeros(3, dtype=np.float32)
        b = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        assert _cosine_similarity(a, b) == 0.0


# ── Relevance Scoring ───────────────────────────────────────────────────────


class _FakeEmbedClient:
    """Stub that returns deterministic vectors for relevance scoring tests."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        # Return vectors based on text length for deterministic but varied results
        return [[float(len(t) % 10)] * 8 for t in texts]


class _FakeDb:
    def __init__(self) -> None:
        self.relevances: list[TotalEnergiesRelevance] = []

    def insert_relevance(self, relevance: TotalEnergiesRelevance) -> None:
        self.relevances.append(relevance)


class TestScoreClusterRelevance:
    def test_empty_clusters_returns_empty(self):
        result = score_cluster_relevance(
            [],
            _FakeEmbedClient(),  # ty: ignore[invalid-argument-type]
            _FakeDb(),  # ty: ignore[invalid-argument-type]
        )
        assert result == {}

    def test_scores_all_concern_vectors(self):
        clusters = [
            EventCluster(cluster_id=0, summary="Iran missile strike on Strait of Hormuz shipping"),
            EventCluster(cluster_id=1, summary="JCPOA sanctions negotiations in Vienna"),
        ]
        db = _FakeDb()
        result = score_cluster_relevance(
            clusters,
            _FakeEmbedClient(),  # ty: ignore[invalid-argument-type]
            db,  # ty: ignore[invalid-argument-type]
        )
        assert len(result) == 2
        # Each cluster scored against all concern vectors
        assert len(result[0]) == len(CONCERN_VECTORS)
        assert len(result[1]) == len(CONCERN_VECTORS)
        # All persisted to DB
        assert len(db.relevances) == 2 * len(CONCERN_VECTORS)

    def test_relevance_scores_have_correct_fields(self):
        clusters = [EventCluster(cluster_id=0, summary="test summary")]
        db = _FakeDb()
        result = score_cluster_relevance(
            clusters,
            _FakeEmbedClient(),  # ty: ignore[invalid-argument-type]
            db,  # ty: ignore[invalid-argument-type]
        )
        for rel in result[0]:
            assert rel.target_type == "cluster"
            assert rel.target_id == "0"
            assert rel.matched_concern in CONCERN_VECTORS
            assert 0.0 <= rel.cosine_similarity <= 1.0

    def test_no_summaries_returns_empty(self):
        clusters = [EventCluster(cluster_id=0, summary="")]
        result = score_cluster_relevance(
            clusters,
            _FakeEmbedClient(),  # ty: ignore[invalid-argument-type]
            _FakeDb(),  # ty: ignore[invalid-argument-type]
        )
        assert result == {}
