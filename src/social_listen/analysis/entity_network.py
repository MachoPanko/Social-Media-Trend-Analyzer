"""Entity co-occurrence network — Block 10.

Each post is a "basket" of entity names.  An edge between two entities means
they appeared together in at least one post, and the edge weight is the number
of posts where they co-occur.

Pure computation over Stage A enrichment outputs, $0 cost.
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations

import structlog

from social_listen.models import PostEnrichment

logger = structlog.get_logger()

# Minimum edge weight to include in the output — filters noise edges.
_MIN_EDGE_WEIGHT = 2


class EntityEdge:
    """A weighted undirected edge between two entities."""

    __slots__ = ("entity_a", "entity_b", "weight")

    def __init__(self, entity_a: str, entity_b: str, weight: int) -> None:
        # Canonical ordering: alphabetical for consistent dedup
        self.entity_a, self.entity_b = sorted([entity_a, entity_b])
        self.weight = weight

    def as_dict(self) -> dict[str, str | int]:
        return {"entity_a": self.entity_a, "entity_b": self.entity_b, "weight": self.weight}


def build_entity_cooccurrence(
    enrichments: dict[str, PostEnrichment],
    min_edge_weight: int = _MIN_EDGE_WEIGHT,
) -> list[EntityEdge]:
    """Build a weighted undirected co-occurrence graph from enrichments.

    Parameters
    ----------
    enrichments : dict[str, PostEnrichment]
        URI-keyed enrichment mapping (from Block 6).
    min_edge_weight : int
        Only return edges that appear in at least this many posts.

    Returns
    -------
    list[EntityEdge]
        Edges sorted by descending weight.
    """
    pair_counts: Counter[tuple[str, str]] = Counter()

    _min_entities_for_pair = 2
    for enr in enrichments.values():
        names = sorted({e.name for e in enr.entities})
        if len(names) < _min_entities_for_pair:
            continue
        for a, b in combinations(names, 2):
            pair_counts[(a, b)] += 1

    edges = [EntityEdge(a, b, weight) for (a, b), weight in pair_counts.items() if weight >= min_edge_weight]
    edges.sort(key=lambda e: e.weight, reverse=True)

    logger.info(
        "entity_cooccurrence_built",
        total_pairs=len(pair_counts),
        edges_above_threshold=len(edges),
        min_edge_weight=min_edge_weight,
    )
    return edges
