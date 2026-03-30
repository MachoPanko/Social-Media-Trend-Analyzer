"""Author reliability scoring from profile features.

Produces a 0-1 score per author using lightweight heuristics over
`AuthorProfile` fields.  No LLM calls — pure arithmetic.
"""

import math
from datetime import UTC, datetime

import structlog

from social_listen.config import Settings
from social_listen.models import AuthorProfile, AuthorReliabilityScore

logger = structlog.get_logger()

# ── Feature weight constants ────────────────────────────────────────────────
# Each weight sums to 1.0 to produce a normalized 0-1 composite score.

# Non-zero follower count signals real audience; log-scaled to dampen whales.
WEIGHT_FOLLOWERS = 0.25
# Extreme follow/follower ratio is a spam indicator; healthy ratio ~0.5-2.0.
WEIGHT_FF_RATIO = 0.15
# Authors with meaningful post history are more credible.
WEIGHT_POST_COUNT = 0.15
# Older accounts are harder to fake at scale.
WEIGHT_ACCOUNT_AGE = 0.15
# A non-empty bio signals intentional identity construction.
WEIGHT_HAS_BIO = 0.10
# Feed generators / lists indicate power-user behaviour.
WEIGHT_ASSOCIATED = 0.10
# Very low engagement per post hints at a bot or dead account.
WEIGHT_ENGAGEMENT_PROXY = 0.10

# Log-scale cap: followers/posts counts above this are treated equally.
LOG_CAP = 100_000
# Account age (days) at which the age feature saturates.
AGE_SATURATION_DAYS = 365
# High followers, zero follows — likely noteworthy account.
_FF_RATIO_HIGH_FOLLOWERS_SCORE = 0.8
# Sigmoid steepness for ff-ratio scoring curve.
_FF_RATIO_SIGMOID_STEEPNESS = 1.5
# Sigmoid centering offset (log-space); ratio=1 maps to this.
_FF_RATIO_SIGMOID_CENTER = 0.5
# Max combined feedgens + lists before the associated feature saturates.
_ASSOCIATED_FEATURE_MAX = 3.0


def _log_scale(value: int, cap: int = LOG_CAP) -> float:
    """Return a 0-1 log-scaled value, capped at *cap*."""
    if value <= 0:
        return 0.0
    clamped = min(value, cap)
    return math.log1p(clamped) / math.log1p(cap)


def _ff_ratio_score(followers: int, follows: int) -> float:
    """Score the follower/following ratio.

    Healthy range (~0.5-5.0) scores high; extreme ratios score low.
    """
    if followers == 0 and follows == 0:
        return 0.0
    if follows == 0:
        # High followers, zero follows — likely noteworthy account
        return _FF_RATIO_HIGH_FOLLOWERS_SCORE
    ratio = followers / follows
    # Logistic-style sigmoid centered around ratio=1.0
    # ratio=1 → 0.73, ratio=0.1 → 0.27, ratio=10 → 0.95
    return 1.0 / (1.0 + math.exp(-_FF_RATIO_SIGMOID_STEEPNESS * (math.log1p(ratio) - _FF_RATIO_SIGMOID_CENTER)))


def _account_age_score(created_at: datetime | None) -> float:
    """Score based on account age in days, saturating at AGE_SATURATION_DAYS."""
    if created_at is None:
        return 0.0
    age_days = (datetime.now(UTC) - created_at).days
    if age_days <= 0:
        return 0.0
    return min(age_days / AGE_SATURATION_DAYS, 1.0)


def score_author(profile: AuthorProfile, settings: Settings) -> AuthorReliabilityScore:
    """Compute a reliability score for a single author.

    Returns an `AuthorReliabilityScore` with the composite score,
    per-feature breakdown, and whether the threshold is passed.
    """
    features: dict[str, float] = {
        "followers": _log_scale(profile.followers_count),
        "ff_ratio": _ff_ratio_score(profile.followers_count, profile.follows_count),
        "post_count": _log_scale(profile.posts_count),
        "account_age": _account_age_score(profile.created_at),
        "has_bio": 1.0 if len(profile.description.strip()) > 0 else 0.0,
        "associated": min((profile.associated_feedgens + profile.associated_lists) / _ASSOCIATED_FEATURE_MAX, 1.0),
        "engagement_proxy": _log_scale(profile.followers_count + profile.posts_count),
    }

    composite = (
        features["followers"] * WEIGHT_FOLLOWERS
        + features["ff_ratio"] * WEIGHT_FF_RATIO
        + features["post_count"] * WEIGHT_POST_COUNT
        + features["account_age"] * WEIGHT_ACCOUNT_AGE
        + features["has_bio"] * WEIGHT_HAS_BIO
        + features["associated"] * WEIGHT_ASSOCIATED
        + features["engagement_proxy"] * WEIGHT_ENGAGEMENT_PROXY
    )

    return AuthorReliabilityScore(
        author_did=profile.did,
        score=round(composite, 4),
        feature_breakdown=features,
        passes_threshold=composite >= settings.author_score_threshold,
    )


def score_authors(profiles: list[AuthorProfile], settings: Settings) -> list[AuthorReliabilityScore]:
    """Score a batch of author profiles.

    Returns all scores (including those below threshold) so callers
    can persist them before filtering.
    """
    scores = [score_author(p, settings) for p in profiles]

    passing = sum(1 for s in scores if s.passes_threshold)
    logger.info(
        "authors_scored",
        total=len(scores),
        passing=passing,
        threshold=settings.author_score_threshold,
    )
    return scores
