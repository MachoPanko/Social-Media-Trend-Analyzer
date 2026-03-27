"""Integration tests for BlueskyClient — exercises real API + model conversion.

These tests hit the live Bluesky API and verify that:
1. _post_to_model correctly converts SDK PostView → BlueskyPost
2. _profile_to_model correctly converts SDK ProfileViewDetailed → AuthorProfile
3. All fields are populated with sensible values (no None where int expected, etc.)

Run:  uv run pytest tests/integration/ -v -m integration --output-file=data/test_output.txt
"""

import json
from collections.abc import Generator
from datetime import datetime
from pathlib import Path

import pytest

from social_listen.config import Settings
from social_listen.ingestion.bluesky_client import BlueskyClient
from social_listen.models import AuthorProfile, BlueskyPost

# Mark all tests in this module as integration (requires API credentials)
pytestmark = pytest.mark.integration

OUTPUT_DIR = Path("data")
OUTPUT_FILE = OUTPUT_DIR / "integration_test_output.json"


@pytest.fixture(scope="module")
def client() -> BlueskyClient:
    """Create and authenticate a BlueskyClient for the test session."""
    settings = Settings()
    if not settings.bluesky_handle or not settings.bluesky_app_password:
        pytest.skip("Bluesky credentials not configured in .env")
    c = BlueskyClient(settings)
    c.login()
    return c


@pytest.fixture(scope="module")
def output_data() -> dict[str, list[dict]]:
    """Shared dict to accumulate test outputs; written to file at teardown."""
    return {"posts": [], "profiles": []}


class TestPostConversion:
    """Verify _post_to_model produces valid BlueskyPost from real API data."""

    def test_search_returns_typed_posts(self, client: BlueskyClient, output_data: dict) -> None:
        posts, _cursor = client.search_posts("Iran oil", limit=3)

        assert len(posts) > 0, "Expected at least 1 post from search"
        for post in posts:
            assert isinstance(post, BlueskyPost)

            # Required fields are non-empty strings
            assert post.uri.startswith("at://")
            assert len(post.cid) > 0
            assert len(post.text) > 0
            assert post.author_did.startswith("did:")
            assert len(post.author_handle) > 0

            # created_at was coerced from SDK str → datetime
            assert isinstance(post.created_at, datetime)

            # Numeric fields are ints, not None
            assert isinstance(post.like_count, int)
            assert isinstance(post.repost_count, int)
            assert isinstance(post.reply_count, int)

            # List fields are lists, not None
            assert isinstance(post.langs, list)
            assert isinstance(post.labels, list)
            assert isinstance(post.embed_urls, list)

            output_data["posts"].append(post.model_dump(mode="json"))


class TestProfileConversion:
    """Verify _profile_to_model produces valid AuthorProfile from real API data."""

    def test_profiles_returns_typed_profiles(self, client: BlueskyClient, output_data: dict) -> None:
        # First fetch some posts to get real author DIDs
        posts, _ = client.search_posts("Iran", limit=3)
        assert len(posts) > 0
        dids = list({p.author_did for p in posts})

        profiles = client.get_profiles(dids)

        assert len(profiles) > 0, "Expected at least 1 profile"
        for profile in profiles:
            assert isinstance(profile, AuthorProfile)

            # Required fields
            assert profile.did.startswith("did:")
            assert len(profile.handle) > 0

            # Numeric fields are ints, not None
            assert isinstance(profile.followers_count, int)
            assert isinstance(profile.follows_count, int)
            assert isinstance(profile.posts_count, int)
            assert isinstance(profile.associated_feedgens, int)
            assert isinstance(profile.associated_lists, int)
            assert isinstance(profile.associated_starter_packs, int)

            # created_at coercion
            if profile.created_at is not None:
                assert isinstance(profile.created_at, datetime)

            output_data["profiles"].append(profile.model_dump(mode="json"))


@pytest.fixture(scope="module", autouse=True)
def write_output_file(output_data: dict) -> Generator[None]:
    """Write accumulated test output to JSON file after all tests complete."""
    yield  # run tests first
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(json.dumps(output_data, indent=2, default=str))
