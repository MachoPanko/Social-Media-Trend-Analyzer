"""Actor-Action-Target directed network -- Block 12.

Each IntelligenceClaim has actor, action, target fields.  This module builds
a directed graph: actor → target with edges labelled by action, weighted by
the number of claims carrying that triple.

Pure computation over Stage A outputs, $0 cost.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import structlog

from social_listen.models import PostEnrichment

logger = structlog.get_logger()

_MIN_EDGE_WEIGHT = 2


@dataclass(slots=True)
class ActorTargetEdge:
    """Directed weighted edge: actor → target."""

    actor: str
    target: str
    actions: dict[str, int] = field(default_factory=dict)
    total_weight: int = 0

    def as_dict(self) -> dict[str, object]:
        return {
            "actor": self.actor,
            "target": self.target,
            "actions": self.actions,
            "total_weight": self.total_weight,
        }


def build_actor_network(
    enrichments: dict[str, PostEnrichment],
    min_weight: int = _MIN_EDGE_WEIGHT,
) -> list[ActorTargetEdge]:
    """Build a directed actor → target graph from claim triples.

    Parameters
    ----------
    enrichments : dict[str, PostEnrichment]
        URI-keyed enrichment mapping from Stage A.
    min_weight : int
        Minimum total claim count for an edge to be included.

    Returns
    -------
    list[ActorTargetEdge]
        Edges sorted by total_weight descending.
    """
    # Count (actor, target, action) triples
    triple_counts: Counter[tuple[str, str, str]] = Counter()

    for enr in enrichments.values():
        for claim in enr.claims:
            actor = claim.actor.strip()
            target = claim.target.strip()
            action = claim.action.strip() or "unspecified"
            if not actor or not target:
                continue
            triple_counts[(actor, target, action)] += 1

    # Aggregate into edges keyed by (actor, target)
    edge_map: dict[tuple[str, str], ActorTargetEdge] = {}
    for (actor, target, action), count in triple_counts.items():
        key = (actor, target)
        if key not in edge_map:
            edge_map[key] = ActorTargetEdge(actor=actor, target=target)
        edge = edge_map[key]
        edge.actions[action] = edge.actions.get(action, 0) + count
        edge.total_weight += count

    edges = [e for e in edge_map.values() if e.total_weight >= min_weight]
    edges.sort(key=lambda e: e.total_weight, reverse=True)

    logger.info(
        "actor_network_built",
        raw_triples=sum(triple_counts.values()),
        unique_edges=len(edge_map),
        edges_above_threshold=len(edges),
    )
    return edges
