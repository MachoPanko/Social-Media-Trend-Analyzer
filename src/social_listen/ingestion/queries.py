"""Themed search query sets for Bluesky ingestion.

Organizes queries into 5 thematic groups covering the Iran conflict
intelligence space, plus 1 domain-filtered lane for high-confidence sources.

Each query is a SearchQuery with q (Lucene syntax), lang, and optional domain.
The ingestion loop iterates these and deduplicates results by post URI.
"""

from __future__ import annotations

from dataclasses import dataclass

import structlog

from social_listen.config import TRUSTED_DOMAINS, Settings

logger = structlog.get_logger()


@dataclass(frozen=True, slots=True)
class SearchQuery:
    """A single Bluesky searchPosts query specification."""

    q: str
    lang: str
    domain: str | None = None
    # Which thematic group this query belongs to (for logging / diagnostics)
    group: str = ""
    # ISO-8601 temporal bounds passed to Bluesky searchPosts
    since: str | None = None
    until: str | None = None


# ── Thematic query terms ─────────────────────────────────────────────────────
# Each group captures a distinct intelligence facet of the Iran conflict.
# Terms use Lucene syntax understood by Bluesky's searchPosts API.

_MILITARY_CONFLICT = [
    "Iran military",
    "Iran strikes",
    "IRGC",
    "Iran attack",
    "Iran war",
]

_ENERGY_SHIPPING = [
    "Iran oil",
    "Strait of Hormuz",
    "Persian Gulf shipping",
    "Iran energy",
]

_SANCTIONS_DIPLOMACY = [
    "Iran sanctions",
    "Iran nuclear",
    "JCPOA",
    "Iran diplomacy",
]

_PROXY_REGIONAL = [
    "Houthi attacks",
    "Iran proxy",
    "Iran Israel",
    "Iran Hezbollah",
    "Red Sea shipping",
]

_MARKET_IMPACT = [
    "oil price Iran",
    "energy market Iran",
    "oil supply disruption",
]

_ALL_GROUPS: list[tuple[str, list[str]]] = [
    ("military", _MILITARY_CONFLICT),
    ("energy", _ENERGY_SHIPPING),
    ("sanctions", _SANCTIONS_DIPLOMACY),
    ("proxy", _PROXY_REGIONAL),
    ("market", _MARKET_IMPACT),
]


def build_queries(settings: Settings) -> list[SearchQuery]:
    """Build the full list of SearchQuery objects from settings.

    Generates one query per term x language combination, plus a domain-filtered
    lane that appends trusted outlet queries in English only.

    Args:
        settings: Pipeline settings (provides search_languages).

    Returns:
        Flat list of SearchQuery objects for the ingestion loop to iterate.
    """
    queries: list[SearchQuery] = []

    # Themed queries across all configured languages
    since = settings.search_since or None
    until = settings.search_until or None

    for group_name, terms in _ALL_GROUPS:
        for term in terms:
            for lang in settings.search_languages:
                queries.append(
                    SearchQuery(q=term, lang=lang, group=group_name, since=since, until=until)
                )

    # Domain-filtered lane: English only, one query per trusted domain
    # Uses a broad "Iran" query scoped to each high-confidence outlet
    for domain in TRUSTED_DOMAINS:
        queries.append(
            SearchQuery(q="Iran", lang="en", domain=domain, group="domain", since=since, until=until)
        )

    logger.info(
        "queries_built",
        themed=len(queries) - len(TRUSTED_DOMAINS),
        domain_filtered=len(TRUSTED_DOMAINS),
        total=len(queries),
    )
    return queries
