"""Unit tests for Pydantic data models — constraint validation and serialization."""

from datetime import UTC, datetime

import pytest

from social_listen.models import (
    BlueskyPost,
    ExtractedEntity,
    IntelligenceClaim,
    PostClassification,
    TotalEnergiesRelevance,
)

# ── BlueskyPost serialization ────────────────────────────────────────────────


class TestBlueskyPost:
    def test_defaults_for_optional_fields(self) -> None:
        post = BlueskyPost(
            uri="at://did:plc:abc/app.bsky.feed.post/123",
            cid="bafyabc",
            text="Iran oil sanctions extended",
            author_did="did:plc:abc",
            author_handle="analyst.bsky.social",
            created_at=datetime(2026, 3, 27, tzinfo=UTC),
        )
        assert post.like_count == 0
        assert post.langs == []
        assert post.labels == []
        assert post.embed_urls == []

    def test_json_roundtrip(self) -> None:
        post = BlueskyPost(
            uri="at://did:plc:abc/app.bsky.feed.post/123",
            cid="bafyabc",
            text="Test",
            author_did="did:plc:abc",
            author_handle="test.bsky.social",
            created_at=datetime(2026, 3, 27, tzinfo=UTC),
        )
        restored = BlueskyPost.model_validate_json(post.model_dump_json())
        assert restored == post


# ── Constraint validation ────────────────────────────────────────────────────


class TestPostClassification:
    def test_confidence_rejects_out_of_range(self) -> None:
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            PostClassification(confidence=1.5)
        with pytest.raises(ValidationError):
            PostClassification(confidence=-0.1)

    def test_confidence_accepts_boundary_values(self) -> None:
        assert PostClassification(confidence=0.0).confidence == 0.0
        assert PostClassification(confidence=1.0).confidence == 1.0


class TestTotalEnergiesRelevance:
    def test_similarity_rejects_out_of_range(self) -> None:
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            TotalEnergiesRelevance(
                target_type="post",
                target_id="x",
                matched_concern="test",
                cosine_similarity=1.5,
            )


# ── Schema descriptions (guide LLM structured output) ───────────────────────


class TestSchemaDescriptions:
    def test_field_descriptions_guide_compact_output(self) -> None:
        entity_schema = ExtractedEntity.model_json_schema()
        claim_schema = IntelligenceClaim.model_json_schema()

        assert "prefer one word" in entity_schema["properties"]["context"]["description"].lower()
        assert "1-4 word" in claim_schema["properties"]["claim_text"]["description"].lower()
        assert "single-word action tag" in claim_schema["properties"]["action"]["description"].lower()
