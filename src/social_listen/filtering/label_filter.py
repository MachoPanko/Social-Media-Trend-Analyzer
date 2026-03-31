"""Moderation-label filter: drop spam/hidden posts, flag bots.

Bluesky's moderation system attaches labels to posts and authors.
This filter acts on post-level labels before any heavier processing.
"""

import structlog

from social_listen.models import BlueskyPost

logger = structlog.get_logger()

# Labels that cause immediate post removal
DROP_LABELS: frozenset[str] = frozenset({"spam", "!hide"})

# Labels that indicate bot authorship (kept as feature, not dropped)
BOT_LABELS: frozenset[str] = frozenset({"bot"})


def filter_by_labels(posts: list[BlueskyPost]) -> tuple[list[BlueskyPost], set[str]]:
    """Remove posts with spam/hidden labels; identify bot-authored DIDs.

    Returns
    -------
    kept : list[BlueskyPost]
        Posts that passed the label filter.
    bot_dids : set[str]
        Author DIDs flagged as bots (their posts are *kept*, not dropped).
    """
    kept: list[BlueskyPost] = []
    bot_dids: set[str] = set()
    dropped = 0

    for post in posts:
        label_set = set(post.labels)

        if label_set & DROP_LABELS:
            dropped += 1
            continue

        if label_set & BOT_LABELS:
            bot_dids.add(post.author_did)

        kept.append(post)

    logger.info(
        "label_filter_applied",
        input=len(posts),
        kept=len(kept),
        dropped=dropped,
        bots_flagged=len(bot_dids),
    )
    return kept, bot_dids
