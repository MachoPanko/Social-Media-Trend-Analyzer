"""Sequential pattern mining — Block 13.

Two analyses:
1. Entity emergence/decay — frequency timeseries with spike/drop-off detection.
2. Precursor detection — which entity appearances tend to precede escalation
   spikes (lag analysis).

Inputs: list[BlueskyPost] + dict[str, PostEnrichment] (keyed by URI).
Pure computation, $0 cost.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone

import structlog

from social_listen.models import BlueskyPost, EscalationDirection, PostEnrichment

logger = structlog.get_logger()

# Rolling window for frequency counts.
_WINDOW_HOURS = 24
# A spike is defined as frequency exceeding the window mean by this factor.
_SPIKE_FACTOR = 2.0
# Maximum lag (in windows) to search for precursor patterns.
_MAX_LAG_WINDOWS = 3


@dataclass(slots=True)
class EntityTimeseries:
    """Frequency timeseries for a single entity."""

    entity: str
    windows: list[datetime]
    counts: list[int]
    mean_count: float
    spike_windows: list[datetime]


@dataclass(slots=True)
class PrecursorPattern:
    """An entity whose appearance tends to precede escalation spikes."""

    entity: str
    lag_windows: int
    lag_hours: float
    co_occurrence_count: int
    escalation_spike_count: int
    precision: float  # co_occurrence_count / escalation_spike_count


def build_entity_timeseries(
    posts: list[BlueskyPost],
    enrichments: dict[str, PostEnrichment],
    window_hours: int = _WINDOW_HOURS,
    spike_factor: float = _SPIKE_FACTOR,
) -> list[EntityTimeseries]:
    """Build per-entity frequency timeseries with spike detection.

    Parameters
    ----------
    posts : list[BlueskyPost]
        Posts with created_at timestamps.
    enrichments : dict[str, PostEnrichment]
        URI-keyed enrichments from Stage A.
    window_hours : int
        Size of each time window in hours.
    spike_factor : float
        Frequency must exceed mean * spike_factor to count as a spike.

    Returns
    -------
    list[EntityTimeseries]
        One entry per entity that appears at least once, sorted by entity name.
    """
    if not posts:
        return []

    # Find global time range
    timestamps = [p.created_at for p in posts]
    t_min = min(timestamps)
    t_max = max(timestamps)

    # Make t_min timezone-aware if it's naive
    if t_min.tzinfo is None:
        t_min = t_min.replace(tzinfo=UTC)
    if t_max.tzinfo is None:
        t_max = t_max.replace(tzinfo=UTC)

    delta = timedelta(hours=window_hours)

    # Build window boundaries
    windows: list[datetime] = []
    current = t_min
    while current <= t_max:
        windows.append(current)
        current += delta
    if not windows:
        return []

    # Map entity → window_index → count
    entity_window_counts: dict[str, Counter[int]] = defaultdict(Counter)

    for post in posts:
        enr = enrichments.get(post.uri)
        if not enr:
            continue
        ts = post.created_at
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=UTC)
        # Find window index
        offset = (ts - t_min).total_seconds()
        window_idx = int(offset // delta.total_seconds())
        window_idx = min(window_idx, len(windows) - 1)

        for ent in enr.entities:
            entity_window_counts[ent.name][window_idx] += 1

    results: list[EntityTimeseries] = []
    for entity, wc in sorted(entity_window_counts.items()):
        counts = [wc.get(i, 0) for i in range(len(windows))]
        mean_count = sum(counts) / len(counts) if counts else 0.0
        threshold = mean_count * spike_factor
        spike_wins = [windows[i] for i, c in enumerate(counts) if c > threshold and threshold > 0]

        results.append(
            EntityTimeseries(
                entity=entity,
                windows=windows,
                counts=counts,
                mean_count=mean_count,
                spike_windows=spike_wins,
            )
        )

    logger.info(
        "entity_timeseries_built",
        entities=len(results),
        windows=len(windows),
        total_spikes=sum(len(ts.spike_windows) for ts in results),
    )
    return results


def detect_precursors(
    posts: list[BlueskyPost],
    enrichments: dict[str, PostEnrichment],
    window_hours: int = _WINDOW_HOURS,
    max_lag_windows: int = _MAX_LAG_WINDOWS,
) -> list[PrecursorPattern]:
    """Detect entities that tend to appear before escalation spikes.

    An "escalation window" is a time window where escalatory posts dominate.
    For each such window, we look back up to *max_lag_windows* windows and
    record which entities appeared, then compute precision (how often the
    entity actually preceded an escalation window).

    Parameters
    ----------
    posts : list[BlueskyPost]
        Posts with timestamps.
    enrichments : dict[str, PostEnrichment]
        URI-keyed enrichments.
    window_hours : int
        Window size in hours.
    max_lag_windows : int
        How many windows to look back.

    Returns
    -------
    list[PrecursorPattern]
        Sorted by precision descending, then co_occurrence_count descending.
    """
    if not posts:
        return []

    timestamps = [p.created_at for p in posts]
    t_min = min(timestamps)
    if t_min.tzinfo is None:
        t_min = t_min.replace(tzinfo=UTC)
    t_max = max(timestamps)
    if t_max.tzinfo is None:
        t_max = t_max.replace(tzinfo=UTC)

    delta = timedelta(hours=window_hours)
    windows: list[datetime] = []
    current = t_min
    while current <= t_max:
        windows.append(current)
        current += delta
    if not windows:
        return []

    n_windows = len(windows)

    # Map window_index → set of entities that appeared
    window_entities: dict[int, set[str]] = defaultdict(set)
    # Map window_index → count of escalatory posts
    window_escalatory: Counter[int] = Counter()
    window_total: Counter[int] = Counter()

    for post in posts:
        enr = enrichments.get(post.uri)
        if not enr:
            continue
        ts = post.created_at
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=UTC)
        offset = (ts - t_min).total_seconds()
        window_idx = int(offset // delta.total_seconds())
        window_idx = min(window_idx, n_windows - 1)

        window_total[window_idx] += 1
        if enr.classification.escalation_direction == EscalationDirection.ESCALATORY:
            window_escalatory[window_idx] += 1
        for ent in enr.entities:
            window_entities[window_idx].add(ent.name)

    # Identify escalation spike windows (majority escalatory)
    _escalation_fraction = 0.5
    spike_indices = {
        i
        for i in range(n_windows)
        if window_total[i] > 0 and window_escalatory[i] / window_total[i] > _escalation_fraction
    }

    if not spike_indices:
        logger.info("no_escalation_spikes_found")
        return []

    # For each spike window, look back and record precursor entities
    entity_precursor_count: Counter[tuple[str, int]] = Counter()  # (entity, lag) → count

    for spike_idx in spike_indices:
        for lag in range(1, max_lag_windows + 1):
            look_idx = spike_idx - lag
            if look_idx < 0:
                continue
            for entity in window_entities.get(look_idx, set()):
                entity_precursor_count[(entity, lag)] += 1

    # Build patterns
    patterns: list[PrecursorPattern] = []
    for (entity, lag), count in entity_precursor_count.items():
        precision = count / len(spike_indices) if spike_indices else 0.0
        patterns.append(
            PrecursorPattern(
                entity=entity,
                lag_windows=lag,
                lag_hours=lag * window_hours,
                co_occurrence_count=count,
                escalation_spike_count=len(spike_indices),
                precision=precision,
            )
        )

    patterns.sort(key=lambda p: (-p.precision, -p.co_occurrence_count))

    logger.info(
        "precursor_patterns_detected",
        escalation_windows=len(spike_indices),
        total_patterns=len(patterns),
    )
    return patterns
