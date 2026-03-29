"""Unit tests for Pydantic data models."""

from datetime import UTC, datetime, timezone

import pytest

from social_listen.models import (
    AuthorProfile,
    AuthorReliabilityScore,
    BlueskyPost,
    ContentType,
    EnrichedPost,
    EntityType,
    EscalationDirection,
    EventCluster,
    ExtractedEntity,
    IntelligenceClaim,
    PipelineRunMetadata,
    PostClassification,
    PostEnrichment,
    SourceQuality,
    TotalEnergiesRelevance,
    Urgency,
)

# ── BlueskyPost ──────────────────────────────────────────────────────────────


class TestBlueskyPost:
    def test_minimal_construction(self) -> None:
        post = BlueskyPost(
            uri="at://did:plc:abc/app.bsky.feed.post/123",
            cid="bafyabc",
            text="Iran oil sanctions extended",
            author_did="did:plc:abc",
            author_handle="analyst.bsky.social",
            created_at=datetime(2026, 3, 27, tzinfo=UTC),
        )
        assert post.uri == "at://did:plc:abc/app.bsky.feed.post/123"
        assert post.like_count == 0
        assert post.langs == []
        assert post.labels == []
        assert post.embed_urls == []

    def test_full_construction(self) -> None:
        post = BlueskyPost(
            uri="at://did:plc:abc/app.bsky.feed.post/123",
            cid="bafyabc",
            text="Breaking: Iran strikes update",
            author_did="did:plc:abc",
            author_handle="reporter.bsky.social",
            author_display_name="War Reporter",
            created_at=datetime(2026, 3, 27, tzinfo=UTC),
            like_count=42,
            repost_count=10,
            reply_count=5,
            langs=["en", "fa"],
            labels=["news"],
            indexed_at=datetime(2026, 3, 27, tzinfo=UTC),
            embed_urls=["https://reuters.com/article"],
        )
        assert post.like_count == 42
        assert post.langs == ["en", "fa"]
        assert len(post.embed_urls) == 1

    def test_serialization_roundtrip(self) -> None:
        post = BlueskyPost(
            uri="at://did:plc:abc/app.bsky.feed.post/123",
            cid="bafyabc",
            text="Test",
            author_did="did:plc:abc",
            author_handle="test.bsky.social",
            created_at=datetime(2026, 3, 27, tzinfo=UTC),
        )
        data = post.model_dump()
        restored = BlueskyPost.model_validate(data)
        assert restored == post

    def test_json_roundtrip(self) -> None:
        post = BlueskyPost(
            uri="at://did:plc:abc/app.bsky.feed.post/123",
            cid="bafyabc",
            text="Test",
            author_did="did:plc:abc",
            author_handle="test.bsky.social",
            created_at=datetime(2026, 3, 27, tzinfo=UTC),
        )
        json_str = post.model_dump_json()
        restored = BlueskyPost.model_validate_json(json_str)
        assert restored.uri == post.uri


# ── AuthorProfile ────────────────────────────────────────────────────────────


class TestAuthorProfile:
    def test_minimal(self) -> None:
        profile = AuthorProfile(did="did:plc:abc", handle="analyst.bsky.social")
        assert profile.followers_count == 0
        assert profile.description == ""
        assert profile.associated_feedgens == 0

    def test_full(self) -> None:
        profile = AuthorProfile(
            did="did:plc:abc",
            handle="analyst.bsky.social",
            display_name="OSINT Analyst",
            description="Journalist covering Iran. Reuters contributor.",
            followers_count=15000,
            follows_count=500,
            posts_count=8000,
            created_at=datetime(2023, 1, 1, tzinfo=UTC),
            labels=["bot"],
            associated_feedgens=2,
            associated_lists=1,
            associated_starter_packs=0,
        )
        assert profile.followers_count == 15000
        assert "bot" in profile.labels


# ── AuthorReliabilityScore ───────────────────────────────────────────────────


class TestAuthorReliabilityScore:
    def test_construction(self) -> None:
        score = AuthorReliabilityScore(
            author_did="did:plc:abc",
            score=0.75,
            feature_breakdown={"log_followers": 0.8, "ratio": 0.7, "bio_match": 1.0},
            passes_threshold=True,
        )
        assert score.score == 0.75
        assert score.passes_threshold is True
        assert len(score.feature_breakdown) == 3


# ── Enrichment Models ────────────────────────────────────────────────────────


class TestPostEnrichment:
    def test_empty_enrichment(self) -> None:
        enrichment = PostEnrichment()
        assert enrichment.entities == []
        assert enrichment.claims == []
        assert enrichment.classification.escalation_direction == EscalationDirection.NEUTRAL

    def test_full_enrichment(self) -> None:
        enrichment = PostEnrichment(
            entities=[
                ExtractedEntity(name="IRGC", entity_type=EntityType.MILITARY_UNIT, context="Launched strikes"),
                ExtractedEntity(name="Strait of Hormuz", entity_type=EntityType.LOCATION),
            ],
            claims=[
                IntelligenceClaim(
                    claim_text="IRGC launched drone strikes near Hormuz",
                    actor="IRGC",
                    action="drone strike",
                    location="Strait of Hormuz",
                    source_quality=SourceQuality.MULTIPLE_REPORTS,
                ),
            ],
            classification=PostClassification(
                escalation_direction=EscalationDirection.ESCALATORY,
                content_type=ContentType.FACT_CLAIM,
                urgency=Urgency.BREAKING,
                confidence=0.85,
            ),
        )
        assert len(enrichment.entities) == 2
        assert enrichment.claims[0].source_quality == SourceQuality.MULTIPLE_REPORTS
        assert enrichment.classification.urgency == Urgency.BREAKING

    def test_schema_guides_compact_extraction_fields(self) -> None:
        entity_schema = ExtractedEntity.model_json_schema()
        claim_schema = IntelligenceClaim.model_json_schema()

        assert "prefer one word" in entity_schema["properties"]["context"]["description"].lower()
        assert "1-4 word" in claim_schema["properties"]["claim_text"]["description"].lower()
        assert "single-word action tag" in claim_schema["properties"]["action"]["description"].lower()


class TestPostClassification:
    def test_confidence_bounds(self) -> None:
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            PostClassification(confidence=1.5)
        with pytest.raises(ValidationError):
            PostClassification(confidence=-0.1)

    def test_valid_confidence(self) -> None:
        pc = PostClassification(confidence=0.0)
        assert pc.confidence == 0.0
        pc = PostClassification(confidence=1.0)
        assert pc.confidence == 1.0


# ── EnrichedPost ─────────────────────────────────────────────────────────────


class TestEnrichedPost:
    def test_construction(self) -> None:
        post = BlueskyPost(
            uri="at://did:plc:abc/app.bsky.feed.post/123",
            cid="bafyabc",
            text="Iran sanctions update",
            author_did="did:plc:abc",
            author_handle="test.bsky.social",
            created_at=datetime(2026, 3, 27, tzinfo=UTC),
        )
        enriched = EnrichedPost(post=post)
        assert enriched.author_score is None
        assert enriched.enrichment is None


# ── EventCluster ─────────────────────────────────────────────────────────────


class TestEventCluster:
    def test_construction(self) -> None:
        cluster = EventCluster(
            cluster_id=0,
            post_uris=["at://a/1", "at://b/2", "at://c/3"],
            summary="IRGC naval exercises near Strait of Hormuz",
            unique_author_count=3,
            corroboration_score=0.8,
            escalation_trajectory="rising",
        )
        assert len(cluster.post_uris) == 3
        assert cluster.escalation_trajectory == "rising"


# ── TotalEnergiesRelevance ───────────────────────────────────────────────────


class TestTotalEnergiesRelevance:
    def test_construction(self) -> None:
        rel = TotalEnergiesRelevance(
            target_type="cluster",
            target_id="0",
            matched_concern="Hormuz shipping disruption",
            cosine_similarity=0.87,
            concern_description="Disruption to LNG shipping through Strait of Hormuz",
        )
        assert rel.cosine_similarity == 0.87

    def test_similarity_bounds(self) -> None:
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            TotalEnergiesRelevance(
                target_type="post",
                target_id="x",
                matched_concern="test",
                cosine_similarity=1.5,
            )


# ── PipelineRunMetadata ──────────────────────────────────────────────────────


class TestPipelineRunMetadata:
    def test_construction(self) -> None:
        meta = PipelineRunMetadata(
            run_id="run-001",
            started_at=datetime(2026, 3, 27, tzinfo=UTC),
            posts_ingested=200,
            posts_filtered=120,
        )
        assert meta.completed_at is None
        assert meta.total_cost_usd == 0.0
