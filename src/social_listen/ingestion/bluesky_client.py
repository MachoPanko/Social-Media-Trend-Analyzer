"""Bluesky AT Protocol client wrapper.

Wraps the atproto SDK to provide typed access to searchPosts, getProfiles,
and getFollowers. Handles login, pagination, retry, and conversion to our
Pydantic models.
"""

from __future__ import annotations

import structlog
from atproto import Client
from atproto_client.models.app.bsky.actor.defs import (
    ProfileAssociated,
    ProfileViewDetailed,
)
from atproto_client.models.app.bsky.embed.external import View as ExternalEmbedView
from atproto_client.models.app.bsky.embed.images import View as ImagesEmbedView
from atproto_client.models.app.bsky.embed.record import View as RecordEmbedView
from atproto_client.models.app.bsky.embed.record_with_media import View as RecordWithMediaEmbedView
from atproto_client.models.app.bsky.embed.video import View as VideoEmbedView
from atproto_client.models.app.bsky.feed.defs import PostView
from atproto_client.models.app.bsky.feed.post import Record as PostRecord
from atproto_client.models.app.bsky.feed.search_posts import Params as SearchPostsParams
from atproto_client.models.app.bsky.graph.get_followers import Params as GetFollowersParams
from atproto_client.models.com.atproto.label.defs import Label
from tenacity import RetryCallState, retry, stop_after_attempt, wait_exponential

from social_listen.config import Settings
from social_listen.models import AuthorProfile, BlueskyPost

logger = structlog.get_logger()

# ── Bluesky API constants ────────────────────────────────────────────────────

# Maximum posts the searchPosts API returns per request (hard server limit)
SEARCH_PAGE_LIMIT = 100

# Default page size for search_posts when caller doesn't specify
SEARCH_DEFAULT_LIMIT = 25

# Maximum actors per getProfiles batch (hard server limit)
PROFILES_BATCH_SIZE = 25

# Default/max followers to sample per get_followers_sample call
FOLLOWERS_PAGE_LIMIT = 100

# ── Retry configuration ─────────────────────────────────────────────────────
# Bluesky rate limit: 3000 req / 5 min = 10 req/s.
#
# Backoff sequence with multiplier=2, min=4:
#   attempt 1 fail → wait  4s  (stays well under 10 req/s)
#   attempt 2 fail → wait  8s
#   attempt 3 fail → wait 16s
#   attempt 4 fail → wait 32s  (total wait ~60s, enough for a 5-min window to rotate)
#
# stop=4:   one extra attempt over the default 3 for compound failures
# min=4:    never retry faster than 0.25 req/s
# max=120:  cap individual waits at 2 min to avoid hanging forever
RETRY_MAX_ATTEMPTS = 4
RETRY_MULTIPLIER = 2
RETRY_MIN_WAIT = 4
RETRY_MAX_WAIT = 120

# Union of all embed view types the SDK can return on PostView.embed
EmbedView = (
    ExternalEmbedView | ImagesEmbedView | VideoEmbedView | RecordEmbedView | RecordWithMediaEmbedView
)


def _extract_embed_urls(embed: EmbedView | None) -> list[str]:
    """Pull URLs from a post's embed object (external links, images, etc.)."""
    urls: list[str] = []
    if embed is None:
        return urls
    # External link embeds
    if isinstance(embed, ExternalEmbedView):
        urls.append(embed.external.uri)
    # Record-with-media embeds can nest an external
    if isinstance(embed, RecordWithMediaEmbedView) and isinstance(embed.media, ExternalEmbedView):
        urls.append(embed.media.external.uri)
    return urls


def _extract_label_values(labels: list[Label] | None) -> list[str]:
    """Extract label value strings from atproto label objects."""
    if not labels:
        return []
    return [lbl.val for lbl in labels]


def _post_to_model(post: PostView) -> BlueskyPost:
    """Convert an atproto PostView object to our BlueskyPost model."""
    # searchPosts always returns feed.post.Record, but the SDK types it as a broad union.
    record = post.record
    if not isinstance(record, PostRecord):
        msg = f"Unexpected record type: {type(record)}"
        raise TypeError(msg)
    return BlueskyPost(
        uri=post.uri,
        cid=post.cid,
        text=record.text,
        author_did=post.author.did,
        author_handle=post.author.handle,
        author_display_name=post.author.display_name or "",
        created_at=record.created_at,  # ty: ignore[invalid-argument-type]  # SDK str, Pydantic coerces to datetime
        like_count=post.like_count or 0,
        repost_count=post.repost_count or 0,
        reply_count=post.reply_count or 0,
        langs=record.langs or [],
        labels=_extract_label_values(post.labels),
        indexed_at=post.indexed_at,  # ty: ignore[invalid-argument-type]  # SDK str, Pydantic coerces to datetime
        embed_urls=_extract_embed_urls(post.embed),
    )


def _profile_to_model(profile: ProfileViewDetailed) -> AuthorProfile:
    """Convert an atproto ProfileViewDetailed to our AuthorProfile model."""
    associated: ProfileAssociated | None = profile.associated
    return AuthorProfile(
        did=profile.did,
        handle=profile.handle,
        display_name=profile.display_name or "",
        description=profile.description or "",
        followers_count=profile.followers_count or 0,
        follows_count=profile.follows_count or 0,
        posts_count=profile.posts_count or 0,
        created_at=profile.created_at,  # ty: ignore[invalid-argument-type]  # SDK str, Pydantic coerces to datetime
        labels=_extract_label_values(profile.labels),
        associated_feedgens=(associated.feedgens or 0) if associated else 0,
        associated_lists=(associated.lists or 0) if associated else 0,
        associated_starter_packs=(associated.starter_packs or 0) if associated else 0,
    )


def _log_retry(retry_state: RetryCallState) -> None:
    """Log a warning before each retry sleep so we can see rate-limit pressure."""
    sleep_secs = retry_state.next_action.sleep if retry_state.next_action else 0  # type: ignore[union-attr]
    logger.warning(
        "bluesky_retry",
        attempt=retry_state.attempt_number,
        wait_seconds=round(sleep_secs, 1),
    )


_RETRY_DECORATOR = retry(
    stop=stop_after_attempt(RETRY_MAX_ATTEMPTS),
    wait=wait_exponential(multiplier=RETRY_MULTIPLIER, min=RETRY_MIN_WAIT, max=RETRY_MAX_WAIT),
    reraise=True,
    before_sleep=_log_retry,
)


class BlueskyClient:
    """Typed wrapper around the atproto Client for OSINT ingestion."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client = Client()
        self._logged_in = False

    def login(self) -> None:
        """Authenticate with Bluesky using app password."""
        self._client.login(
            self._settings.bluesky_handle,
            self._settings.bluesky_app_password,
        )
        self._logged_in = True
        logger.info("bluesky_login_success", handle=self._settings.bluesky_handle)

    def _ensure_login(self) -> None:
        if not self._logged_in:
            self.login()

    @_RETRY_DECORATOR
    def search_posts(
        self,
        query: str,
        *,
        limit: int = SEARCH_DEFAULT_LIMIT,
        sort: str = "latest",
        lang: str | None = None,
        domain: str | None = None,
        since: str | None = None,
        until: str | None = None,
        cursor: str | None = None,
    ) -> tuple[list[BlueskyPost], str | None]:
        """Search posts and return (posts, next_cursor).

        Args:
            query: Search query string (Lucene syntax).
            limit: Max posts per page (API max 100).
            sort: "latest" or "top".
            lang: Language filter (e.g. "en", "fa").
            domain: Domain filter (e.g. "reuters.com").
            since: ISO timestamp lower bound.
            until: ISO timestamp upper bound.
            cursor: Pagination cursor from previous call.

        Returns:
            Tuple of (list of BlueskyPost models, next cursor or None).
        """
        self._ensure_login()

        params = SearchPostsParams(
            q=query,
            limit=min(limit, SEARCH_PAGE_LIMIT),
            sort=sort,
            lang=lang,
            domain=domain,
            since=since,
            until=until,
            cursor=cursor,
        )

        resp = self._client.app.bsky.feed.search_posts(params=params)

        posts = [_post_to_model(p) for p in resp.posts]
        next_cursor = resp.cursor if resp.cursor else None

        logger.info(
            "bluesky_search",
            query=query,
            lang=lang,
            domain=domain,
            returned=len(posts),
            has_more=next_cursor is not None,
        )
        return posts, next_cursor

    @_RETRY_DECORATOR
    def get_profiles(self, dids: list[str]) -> list[AuthorProfile]:
        """Fetch author profiles in batches of 25 (API limit).

        Args:
            dids: List of DIDs or handles to look up.

        Returns:
            List of AuthorProfile models.
        """
        self._ensure_login()

        profiles: list[AuthorProfile] = []

        for i in range(0, len(dids), PROFILES_BATCH_SIZE):
            batch = dids[i : i + PROFILES_BATCH_SIZE]
            resp = self._client.app.bsky.actor.get_profiles(params={"actors": batch})
            profiles.extend(_profile_to_model(p) for p in resp.profiles)
            logger.info("bluesky_profiles_fetched", batch_size=len(batch), total_so_far=len(profiles))

        return profiles

    @_RETRY_DECORATOR
    def get_followers_sample(self, actor: str, limit: int = FOLLOWERS_PAGE_LIMIT) -> list[str]:
        """Fetch a sample of an actor's followers (DIDs).

        Args:
            actor: DID or handle of the actor.
            limit: Max followers to fetch.

        Returns:
            List of follower DIDs.
        """
        self._ensure_login()

        followers: list[str] = []
        cursor: str | None = None

        while len(followers) < limit:
            page_limit = min(FOLLOWERS_PAGE_LIMIT, limit - len(followers))
            params = GetFollowersParams(actor=actor, limit=page_limit, cursor=cursor)

            resp = self._client.app.bsky.graph.get_followers(params=params)
            for f in resp.followers:
                followers.append(f.did)

            cursor = resp.cursor if resp.cursor else None
            if not cursor or not resp.followers:
                break

        logger.info("bluesky_followers_fetched", actor=actor, count=len(followers))
        return followers
