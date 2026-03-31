"""Unit tests for the noise-filtering layer (Block 5).

Covers: label_filter, post_filter, author_scorer.
"""

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from social_listen.config import Settings
from social_listen.filtering.author_scorer import (
    AGE_SATURATION_DAYS,
    _account_age_score,
    _ff_ratio_score,
    _log_scale,
    score_author,
    score_authors,
)
from social_listen.filtering.label_filter import (
    BOT_LABELS,
    DROP_LABELS,
    filter_by_labels,
)
from social_listen.filtering.post_filter import (
    NEGATIVE_KEYWORDS,
    _filter_near_duplicates,
    _filter_negative_keywords,
    _filter_short_texts,
    _jaccard_similarity,
    filter_posts,
)
from social_listen.models import AuthorProfile, BlueskyPost

OUTPUTS_DIR = Path(__file__).resolve().parent.parent / "outputs"

# ── Helpers ──────────────────────────────────────────────────────────────────


def _make_post(
    uri: str = "at://did:plc:test/app.bsky.feed.post/abc",
    text: str = "Iran conflict analysis for intelligence purposes",
    labels: list[str] | None = None,
) -> BlueskyPost:
    return BlueskyPost(
        uri=uri,
        cid="bafytest",
        text=text,
        author_did="did:plc:testauthor",
        author_handle="testuser.bsky.social",
        created_at=datetime(2025, 1, 15, tzinfo=UTC),
        labels=labels or [],
    )


def _make_profile(
    did: str = "did:plc:testauthor",
    followers: int = 500,
    follows: int = 200,
    posts: int = 100,
    description: str = "OSINT analyst",
    created_at: datetime | None = None,
    feedgens: int = 0,
    lists: int = 0,
) -> AuthorProfile:
    return AuthorProfile(
        did=did,
        handle="testuser.bsky.social",
        display_name="Test User",
        description=description,
        followers_count=followers,
        follows_count=follows,
        posts_count=posts,
        created_at=created_at or datetime(2024, 1, 1, tzinfo=UTC),
        associated_feedgens=feedgens,
        associated_lists=lists,
    )


# ═══════════════════════════════════════════════════════════════════════════
# Label Filter Tests
# ═══════════════════════════════════════════════════════════════════════════


class TestLabelFilter:
    def test_clean_posts_pass_through(self):
        posts = [_make_post(uri=f"at://test/{i}") for i in range(3)]
        kept, bot_dids = filter_by_labels(posts)
        assert len(kept) == 3
        assert len(bot_dids) == 0

    def test_spam_label_dropped(self):
        posts = [_make_post(labels=["spam"])]
        kept, _ = filter_by_labels(posts)
        assert len(kept) == 0

    def test_hide_label_dropped(self):
        posts = [_make_post(labels=["!hide"])]
        kept, _ = filter_by_labels(posts)
        assert len(kept) == 0

    def test_bot_label_flagged_not_dropped(self):
        posts = [_make_post(labels=["bot"])]
        kept, bot_dids = filter_by_labels(posts)
        assert len(kept) == 1
        assert "did:plc:testauthor" in bot_dids

    def test_mixed_labels(self):
        posts = [
            _make_post(uri="at://clean/1"),
            _make_post(uri="at://spam/2", labels=["spam"]),
            _make_post(uri="at://bot/3", labels=["bot"]),
            _make_post(uri="at://hidden/4", labels=["!hide", "other"]),
        ]
        kept, bot_dids = filter_by_labels(posts)
        assert len(kept) == 2  # clean + bot
        assert bot_dids == {"did:plc:testauthor"}

    def test_drop_labels_constant(self):
        assert "spam" in DROP_LABELS
        assert "!hide" in DROP_LABELS

    def test_bot_labels_constant(self):
        assert "bot" in BOT_LABELS


# ═══════════════════════════════════════════════════════════════════════════
# Post Filter Tests
# ═══════════════════════════════════════════════════════════════════════════


class TestJaccardSimilarity:
    def test_identical_strings(self):
        assert _jaccard_similarity("hello world", "hello world") == 1.0

    def test_completely_different(self):
        assert _jaccard_similarity("hello world", "foo bar") == 0.0

    def test_partial_overlap(self):
        sim = _jaccard_similarity("Iran conflict oil", "Iran oil sanctions")
        # tokens: {iran, conflict, oil} & {iran, oil, sanctions}
        # intersection=2, union=4 → 0.5
        assert sim == pytest.approx(0.5)

    def test_empty_string(self):
        assert _jaccard_similarity("", "hello") == 0.0
        assert _jaccard_similarity("hello", "") == 0.0

    def test_case_insensitive(self):
        assert _jaccard_similarity("Iran Oil", "iran oil") == 1.0


class TestShortTextFilter:
    def test_short_texts_dropped(self):
        posts = [
            _make_post(text="ok"),  # 2 chars
            _make_post(text="This is long enough text for filtering"),
        ]
        kept, dropped = _filter_short_texts(posts, min_length=15)
        assert len(kept) == 1
        assert dropped == 1

    def test_exact_threshold(self):
        posts = [_make_post(text="a" * 15)]
        kept, dropped = _filter_short_texts(posts, min_length=15)
        assert len(kept) == 1
        assert dropped == 0


class TestNegativeKeywordFilter:
    def test_negative_keyword_dropped(self):
        posts = [_make_post(text="follow for follow please repost")]
        kept, dropped = _filter_negative_keywords(posts)
        assert len(kept) == 0
        assert dropped == 1

    def test_clean_text_kept(self):
        posts = [_make_post(text="Iran sanctions impact on oil exports")]
        kept, dropped = _filter_negative_keywords(posts)
        assert len(kept) == 1
        assert dropped == 0

    def test_case_insensitive(self):
        posts = [_make_post(text="FOLLOW FOR FOLLOW")]
        _kept, dropped = _filter_negative_keywords(posts)
        assert dropped == 1

    def test_negative_keywords_set_exists(self):
        assert len(NEGATIVE_KEYWORDS) > 0


class TestNearDuplicateFilter:
    def test_exact_duplicate_dropped(self):
        posts = [
            _make_post(uri="at://a/1", text="Iran launches missile strike reports say"),
            _make_post(uri="at://a/2", text="Iran launches missile strike reports say"),
        ]
        kept, dropped = _filter_near_duplicates(posts, threshold=0.9)
        assert len(kept) == 1
        assert dropped == 1

    def test_different_posts_kept(self):
        posts = [
            _make_post(uri="at://a/1", text="Iran launches missile strike"),
            _make_post(uri="at://a/2", text="Oil prices surge after sanctions"),
        ]
        kept, dropped = _filter_near_duplicates(posts, threshold=0.9)
        assert len(kept) == 2
        assert dropped == 0

    def test_near_duplicate_above_threshold_dropped(self):
        # Same tokens with one extra word → high Jaccard
        posts = [
            _make_post(uri="at://a/1", text="Iran oil sanctions conflict update today"),
            _make_post(uri="at://a/2", text="Iran oil sanctions conflict update today breaking"),
        ]
        # Jaccard: 6/7 ≈ 0.857 — below 0.9, so both kept
        kept, _dropped = _filter_near_duplicates(posts, threshold=0.9)
        assert len(kept) == 2

        # With lower threshold, the second is dropped
        kept2, dropped2 = _filter_near_duplicates(posts, threshold=0.8)
        assert len(kept2) == 1
        assert dropped2 == 1


class TestFilterPostsIntegration:
    def test_full_pipeline(self):
        settings = Settings(
            min_text_length=10,
            near_duplicate_threshold=0.9,
        )
        posts = [
            _make_post(uri="at://a/1", text="Iran conflict escalation analysis today"),
            _make_post(uri="at://a/2", text="ok"),  # too short
            _make_post(uri="at://a/3", text="follow for follow repost me"),  # neg kw
            _make_post(uri="at://a/4", text="Iran conflict escalation analysis today"),  # exact dup of /1
            _make_post(uri="at://a/5", text="Oil sanctions impact on Gulf region trade"),
        ]
        result = filter_posts(posts, settings)
        assert len(result) == 2  # /1 and /5 survive


# ═══════════════════════════════════════════════════════════════════════════
# Author Scorer Tests
# ═══════════════════════════════════════════════════════════════════════════


class TestLogScale:
    def test_zero(self):
        assert _log_scale(0) == 0.0

    def test_negative(self):
        assert _log_scale(-5) == 0.0

    def test_positive(self):
        score = _log_scale(1000)
        assert 0.0 < score < 1.0

    def test_at_cap(self):
        assert _log_scale(100_000) == pytest.approx(1.0)

    def test_above_cap(self):
        assert _log_scale(999_999) == pytest.approx(1.0)


class TestFFRatioScore:
    def test_both_zero(self):
        assert _ff_ratio_score(0, 0) == 0.0

    def test_high_followers_zero_follows(self):
        score = _ff_ratio_score(1000, 0)
        assert score == 0.8

    def test_balanced_ratio(self):
        score = _ff_ratio_score(500, 500)
        assert 0.3 < score < 0.8

    def test_low_ratio_scores_lower(self):
        low = _ff_ratio_score(10, 1000)
        high = _ff_ratio_score(1000, 10)
        assert low < high


class TestAccountAgeScore:
    def test_none_created_at(self):
        assert _account_age_score(None) == 0.0

    def test_old_account_saturates(self):
        old = datetime(2020, 1, 1, tzinfo=UTC)
        score = _account_age_score(old)
        assert score == pytest.approx(1.0)

    def test_new_account_low_score(self):
        recent = datetime.now(UTC)
        score = _account_age_score(recent)
        assert score < 0.1

    def test_saturation_constant(self):
        assert AGE_SATURATION_DAYS == 365


class TestScoreAuthor:
    def test_healthy_profile_passes(self):
        settings = Settings(author_score_threshold=0.3)
        profile = _make_profile()
        result = score_author(profile, settings)
        assert result.passes_threshold is True
        assert result.score > 0.3
        assert result.author_did == profile.did
        assert len(result.feature_breakdown) == 7

    def test_empty_profile_fails(self):
        settings = Settings(author_score_threshold=0.3)
        profile = _make_profile(
            followers=0,
            follows=0,
            posts=0,
            description="",
            created_at=None,
        )
        result = score_author(profile, settings)
        assert result.passes_threshold is False
        assert result.score < 0.3

    def test_feature_breakdown_keys(self):
        settings = Settings(author_score_threshold=0.3)
        result = score_author(_make_profile(), settings)
        expected_keys = {
            "followers",
            "ff_ratio",
            "post_count",
            "account_age",
            "has_bio",
            "associated",
            "engagement_proxy",
        }
        assert set(result.feature_breakdown.keys()) == expected_keys

    def test_all_features_bounded_0_1(self):
        settings = Settings(author_score_threshold=0.3)
        result = score_author(_make_profile(), settings)
        for key, val in result.feature_breakdown.items():
            assert 0.0 <= val <= 1.0, f"{key}={val} out of range"

    def test_associated_feedgens_boost(self):
        settings = Settings(author_score_threshold=0.3)
        base = score_author(_make_profile(), settings)
        boosted = score_author(_make_profile(feedgens=2, lists=1), settings)
        assert boosted.score > base.score


class TestScoreAuthors:
    def test_batch_scoring(self):
        settings = Settings(author_score_threshold=0.3)
        profiles = [_make_profile(did=f"did:plc:author{i}", followers=i * 100) for i in range(5)]
        results = score_authors(profiles, settings)
        assert len(results) == 5
        # Author with 0 followers should score lower than author with 400
        assert results[0].score < results[4].score


# ═══════════════════════════════════════════════════════════════════════════
# Snapshot Output
# ═══════════════════════════════════════════════════════════════════════════


class TestFilterSnapshotOutput:
    """Dump filter results to tests/outputs/ for manual inspection."""

    def test_snapshot_filters_to_outputs(self) -> None:
        """Run all 3 filter stages on sample data and write JSON snapshot."""
        settings = Settings(
            min_text_length=10,
            near_duplicate_threshold=0.9,
            author_score_threshold=0.3,
        )

        # ── Sample posts covering every filter path ──
        sample_posts = [
            _make_post(uri="at://good/1", text="Iran launches missile strike on Saudi oil facility"),
            _make_post(uri="at://good/2", text="Oil sanctions tightened by EU council today"),
            _make_post(uri="at://good/3", text="IRGC deploys naval assets in Strait of Hormuz region"),
            _make_post(uri="at://spam/4", text="Buy cheap oil stocks now", labels=["spam"]),
            _make_post(uri="at://hidden/5", text="Hidden moderated post", labels=["!hide"]),
            _make_post(uri="at://bot/6", text="Reuters: Iran sanctions update via automated feed", labels=["bot"]),
            _make_post(uri="at://short/7", text="lol ok"),
            _make_post(uri="at://neg/8", text="follow for follow and repost me please"),
            _make_post(uri="at://dup/9", text="Iran launches missile strike on Saudi oil facility"),  # dup of /1
            _make_post(uri="at://good/10", text="TotalEnergies halts South Pars gas project amid tensions"),
        ]

        # Stage 1: label filter
        after_labels, bot_dids = filter_by_labels(sample_posts)

        # Stage 2: post filter
        after_posts = filter_posts(after_labels, settings)

        # Stage 3: author scorer
        sample_profiles = [
            _make_profile(did="did:plc:testauthor", followers=500, follows=200, posts=100),
            _make_profile(did="did:plc:empty", followers=0, follows=0, posts=0, description="", created_at=None),
            _make_profile(did="did:plc:power", followers=10000, follows=500, posts=2000, feedgens=2, lists=1),
        ]
        scores = score_authors(sample_profiles, settings)

        # Build output payload
        payload = {
            "label_filter": {
                "input_count": len(sample_posts),
                "kept_count": len(after_labels),
                "dropped_uris": [p.uri for p in sample_posts if p not in after_labels],
                "bot_dids": sorted(bot_dids),
            },
            "post_filter": {
                "input_count": len(after_labels),
                "kept_count": len(after_posts),
                "surviving_uris": [p.uri for p in after_posts],
            },
            "author_scorer": [
                {
                    "did": s.author_did,
                    "score": s.score,
                    "passes_threshold": s.passes_threshold,
                    "feature_breakdown": {k: round(v, 4) for k, v in s.feature_breakdown.items()},
                }
                for s in scores
            ],
        }

        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        out = OUTPUTS_DIR / "step3_filter_unit.json"
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        assert out.exists()
        assert payload["label_filter"]["kept_count"] < payload["label_filter"]["input_count"]
        assert payload["post_filter"]["kept_count"] < payload["post_filter"]["input_count"]
