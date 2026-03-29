"""Integration tests for noise filtering — exercises filters against live API data.

Fetches real posts and profiles from Bluesky, then runs them through:
  1. label_filter  → drop spam/!hide, flag bots
  2. post_filter   → drop short texts, negative keywords, near-duplicates
  3. author_scorer → score real author profiles

Results are written to tests/outputs/step3_filter_live.json for inspection.

Run:  uv run pytest tests/integration/test_filters_live.py -v -m integration
"""

import json
from collections.abc import Generator
from pathlib import Path

import pytest

from social_listen.config import Settings
from social_listen.filtering.author_scorer import score_authors
from social_listen.filtering.label_filter import filter_by_labels
from social_listen.filtering.post_filter import filter_posts
from social_listen.ingestion.bluesky_client import BlueskyClient
from social_listen.models import AuthorProfile, AuthorReliabilityScore, BlueskyPost

pytestmark = pytest.mark.integration

OUTPUT_DIR = Path("tests/outputs")
OUTPUT_FILE = OUTPUT_DIR / "step3_filter_live.json"

# Fetch enough posts to exercise dedup and variety
SEARCH_QUERIES = ["Iran oil", "Iran sanctions", "IRGC missile"]
POSTS_PER_QUERY = 10


@pytest.fixture(scope="module")
def settings() -> Settings:
    return Settings()


@pytest.fixture(scope="module")
def client(settings: Settings) -> BlueskyClient:
    if not settings.bluesky_handle or not settings.bluesky_app_password:
        pytest.skip("Bluesky credentials not configured in .env")
    c = BlueskyClient(settings)
    c.login()
    return c


@pytest.fixture(scope="module")
def live_posts(client: BlueskyClient) -> list[BlueskyPost]:
    """Fetch real posts from multiple queries, dedup by URI."""
    seen_uris: set[str] = set()
    posts: list[BlueskyPost] = []
    for q in SEARCH_QUERIES:
        batch, _ = client.search_posts(q, limit=POSTS_PER_QUERY)
        for p in batch:
            if p.uri not in seen_uris:
                seen_uris.add(p.uri)
                posts.append(p)
    return posts


@pytest.fixture(scope="module")
def live_profiles(client: BlueskyClient, live_posts: list[BlueskyPost]) -> list[AuthorProfile]:
    """Fetch real profiles for all unique authors in the post set."""
    unique_dids = list({p.author_did for p in live_posts})
    return client.get_profiles(unique_dids)


@pytest.fixture(scope="module")
def output_data() -> dict:
    return {}


class TestLabelFilterLive:
    def test_label_filter_on_real_posts(
        self, live_posts: list[BlueskyPost], output_data: dict
    ) -> None:
        kept, bot_dids = filter_by_labels(live_posts)

        # Should not crash; kept ≤ input
        assert len(kept) <= len(live_posts)
        # All kept posts are BlueskyPost instances
        assert all(isinstance(p, BlueskyPost) for p in kept)

        output_data["label_filter"] = {
            "input_count": len(live_posts),
            "kept_count": len(kept),
            "dropped_count": len(live_posts) - len(kept),
            "bot_dids": sorted(bot_dids),
            "sample_labels": [
                {"uri": p.uri, "labels": p.labels}
                for p in live_posts
                if p.labels
            ][:10],
        }


class TestPostFilterLive:
    def test_post_filter_on_real_posts(
        self,
        live_posts: list[BlueskyPost],
        settings: Settings,
        output_data: dict,
    ) -> None:
        # Run label filter first (same pipeline order)
        after_labels, _ = filter_by_labels(live_posts)
        kept = filter_posts(after_labels, settings)

        assert len(kept) <= len(after_labels)
        assert all(isinstance(p, BlueskyPost) for p in kept)
        # All surviving posts meet min text length
        assert all(len(p.text) >= settings.min_text_length for p in kept)

        output_data["post_filter"] = {
            "input_count": len(after_labels),
            "kept_count": len(kept),
            "dropped_count": len(after_labels) - len(kept),
            "surviving_texts": [
                {"uri": p.uri, "text": p.text[:120]} for p in kept[:10]
            ],
        }


class TestAuthorScorerLive:
    def test_scorer_on_real_profiles(
        self,
        live_profiles: list[AuthorProfile],
        settings: Settings,
        output_data: dict,
    ) -> None:
        scores = score_authors(live_profiles, settings)

        assert len(scores) == len(live_profiles)
        assert all(isinstance(s, AuthorReliabilityScore) for s in scores)

        passing = [s for s in scores if s.passes_threshold]
        failing = [s for s in scores if not s.passes_threshold]

        # Scores are bounded 0-1
        for s in scores:
            assert 0.0 <= s.score <= 1.0
            for key, val in s.feature_breakdown.items():
                assert 0.0 <= val <= 1.0, f"{s.author_did} {key}={val} out of range"

        output_data["author_scorer"] = {
            "total_profiles": len(scores),
            "passing": len(passing),
            "failing": len(failing),
            "threshold": settings.author_score_threshold,
            "scores": sorted(
                [
                    {
                        "did": s.author_did,
                        "score": s.score,
                        "passes": s.passes_threshold,
                        "features": {k: round(v, 4) for k, v in s.feature_breakdown.items()},
                    }
                    for s in scores
                ],
                key=lambda x: x["score"],
                reverse=True,
            ),
        }


class TestFullFilterPipelineLive:
    def test_end_to_end_filter_pipeline(
        self,
        live_posts: list[BlueskyPost],
        live_profiles: list[AuthorProfile],
        settings: Settings,
        output_data: dict,
    ) -> None:
        """Run all 3 stages in pipeline order, verify final survivor set."""
        # Stage 1: labels
        after_labels, bot_dids = filter_by_labels(live_posts)
        # Stage 2: post filters
        after_posts = filter_posts(after_labels, settings)
        # Stage 3: author scores
        scores = score_authors(live_profiles, settings)
        passing_dids = {s.author_did for s in scores if s.passes_threshold}

        # Stage 4: drop posts from low-score authors
        survivors = [p for p in after_posts if p.author_did in passing_dids]

        output_data["pipeline_summary"] = {
            "raw_posts": len(live_posts),
            "after_label_filter": len(after_labels),
            "after_post_filter": len(after_posts),
            "after_author_filter": len(survivors),
            "unique_authors_scored": len(scores),
            "authors_passing": len(passing_dids),
            "bot_dids": sorted(bot_dids),
        }

        # At minimum, something should survive if we got posts at all
        if len(live_posts) > 0:
            assert len(after_labels) > 0, "Label filter dropped everything — unexpected"


@pytest.fixture(scope="module", autouse=True)
def write_output_file(output_data: dict) -> Generator[None]:
    """Write accumulated results to JSON after all tests complete."""
    yield
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(json.dumps(output_data, indent=2, default=str), encoding="utf-8")
