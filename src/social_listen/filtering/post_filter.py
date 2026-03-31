"""Post-level deterministic filters: text length, near-duplicates, negative keywords.

Applied after label_filter and before LLM enrichment to remove noise cheaply.
"""

import structlog

from social_listen.config import Settings
from social_listen.models import BlueskyPost

logger = structlog.get_logger()

# Keywords whose presence in post text disqualifies the post.
# Lowercase comparison — extend via settings if needed.
NEGATIVE_KEYWORDS: frozenset[str] = frozenset(
    {
        "follow for follow",
        "f4f",
        "follow back",
        "like for like",
        "l4l",
        "sub for sub",
        "s4s",
        "giveaway",
        "free iphone",
        "free ipad",
        "free macbook",
        "win a free",
        "enter to win",
        "contest alert",
        "gift card",
        "voucher code",
        "promo code",
        "discount code",
        "special offer",
        "exclusive deal",
        "limited time offer",
        "flash sale",
        "buy now",
        "shop now",
        "order now",
        "link in bio",
        "onlyfans",
        "fansly",
        "snapchat premium",
        "crypto airdrop",
        "airdrop claim",
        "claim your airdrop",
        "nft drop",
        "mint now",
        "get rich quick",
        "financial freedom course",
    }
)


def _jaccard_similarity(a: str, b: str) -> float:
    """Token-level Jaccard similarity between two strings."""
    tokens_a = set(a.lower().split())
    tokens_b = set(b.lower().split())
    if not tokens_a or not tokens_b:
        return 0.0
    intersection = tokens_a & tokens_b
    union = tokens_a | tokens_b
    return len(intersection) / len(union)


def _filter_short_texts(posts: list[BlueskyPost], min_length: int) -> tuple[list[BlueskyPost], int]:
    """Drop posts shorter than *min_length* characters."""
    kept = [p for p in posts if len(p.text) >= min_length]
    return kept, len(posts) - len(kept)


def _filter_negative_keywords(
    posts: list[BlueskyPost],
) -> tuple[list[BlueskyPost], int]:
    """Drop posts containing any negative keyword (case-insensitive)."""
    kept: list[BlueskyPost] = []
    dropped = 0
    for post in posts:
        text_lower = post.text.lower()
        if any(kw in text_lower for kw in NEGATIVE_KEYWORDS):
            dropped += 1
        else:
            kept.append(post)
    return kept, dropped


def _filter_near_duplicates(posts: list[BlueskyPost], threshold: float) -> tuple[list[BlueskyPost], int]:
    """Remove near-duplicate posts using Jaccard similarity.

    Compares each post against all previously-kept posts.
    First occurrence wins; later near-duplicates are dropped.
    """
    kept: list[BlueskyPost] = []
    dropped = 0
    for post in posts:
        is_dup = any(_jaccard_similarity(post.text, existing.text) >= threshold for existing in kept)
        if is_dup:
            dropped += 1
        else:
            kept.append(post)
    return kept, dropped


def filter_posts(posts: list[BlueskyPost], settings: Settings) -> list[BlueskyPost]:
    """Apply all deterministic post-level filters in sequence.

    Order: short text → negative keywords → near-duplicates.
    Each stage logs its own drop count.
    """
    remaining = posts

    remaining, short_dropped = _filter_short_texts(remaining, settings.min_text_length)
    remaining, kw_dropped = _filter_negative_keywords(remaining)
    remaining, dup_dropped = _filter_near_duplicates(remaining, settings.near_duplicate_threshold)

    logger.info(
        "post_filter_applied",
        input=len(posts),
        kept=len(remaining),
        short_dropped=short_dropped,
        keyword_dropped=kw_dropped,
        duplicate_dropped=dup_dropped,
    )
    return remaining
