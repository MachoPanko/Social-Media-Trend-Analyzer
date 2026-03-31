"""Entity name resolution via manually curated alias dictionary.

Normalizes variant spellings of the same real-world entity to a single
canonical form.  Built from analysis of 270 post extractions (gpt-5-mini,
2026-01-27 to 2026-03-27).  Names not in the alias map pass through unchanged.

Usage:
    from social_listen.analysis.entity_resolver import resolve_enrichment

    enrichment = resolve_enrichment(raw_enrichment)
"""

from __future__ import annotations

from copy import deepcopy

import structlog

from social_listen.models import PostEnrichment

logger = structlog.get_logger()

# ── Alias map ────────────────────────────────────────────────────────────────
# Variant (case-insensitive key) → canonical form.
# Only entries that actually appear in the extraction output are included.
# Single-form entities are not listed — they pass through unchanged.

_ALIAS_ENTRIES: dict[str, list[str]] = {
    # ── Persons ──────────────────────────────────────────────────────────
    "Donald Trump": [
        "Trump",
        "tRump",
        "President Trump",
        "POTUS",
        "the orange felon",
        "Donald J. Trump",
    ],
    "Benjamin Netanyahu": ["Netanyahu"],
    "Vladimir Putin": ["Putin"],
    "Marco Rubio": ["Rubio"],
    "Pete Hegseth": ["Hegseth"],
    "Abbas Araqchi": ["Araghchi", "Abbas Araghchi"],
    "Hassan Nasrallah": ["Nasrallah"],
    "Volodymyr Zelensky": ["Zelensky", "Volodymyr Zelenskyy"],
    "Jared Kushner": ["Kushner"],
    "Ali Khamenei": ["Khamenei"],
    "Lindsey Graham": ["Graham"],
    "Kash Patel": ["Patel"],
    "Tulsi Gabbard": ["Gabbard"],
    "Ali Larijani": ["Larijani"],
    "Steve Witkoff": ["Witkoff"],
    "Sergey Lavrov": ["Lavrov"],
    # ── Countries / territories ──────────────────────────────────────────
    "Iran": ["Islamic Republic of Iran"],
    "United States": ["US", "USA", "U.S.", "America"],
    "United Kingdom": ["UK", "Britain"],
    "Turkey": ["Turkiye"],
    "Ukraine": ["UKR"],
    "Israel": ["Zionist entity"],
    "Russia": ["Kremlin", "Moscow"],
    # ── Locations ────────────────────────────────────────────────────────
    "Strait of Hormuz": [
        "Hormuz Strait",
        "Hormuz",
        "SoH",
        "Strait",
        "Straits",
        "Straits of Hormuz",
    ],
    "Bab al-Mandeb Strait": ["Bab al-Mandab Strait", "Bab-el-Mandeb Strait"],
    "Persian Gulf": ["Gulf"],
    "Middle East": ["Mideast"],
    "Al Shiyukh Port": ["Al-Shuyukh"],
    "Gaza": ["Gaza Strip"],
    "South Pars": ["Pars gas fields", "South Pars gas field", "South Pars / North Dome gas field"],
    "Natanz": ["Natanz uranium enrichment plant"],
    "Dimona": ["Dimona nuclear reactor", "Negev Nuclear Research Center", "Negev Nuclear Research Center (Dimona)"],
    "Bushehr": ["Bushehr Nuclear Power Plant"],
    # ── Organizations / military ─────────────────────────────────────────
    "IRGC": [
        "IRGC Navy",
        "Islamic Revolutionary Guard Corps",
        "Revolutionary Guards",
        "Iran's Revolutionary Guards",
        "Islamic Revolutionary Guard Corps Navy",
    ],
    "Houthis": ["Houthi", "Houthi rebels", "Houthi movement", "Ansar Allah"],
    "White House": ["The White House"],
    "G7": ["G-7", "Group of Seven"],
    "AP": ["AP News", "Associated Press"],
    "BBC": ["BBC News", "British Broadcasting Corporation"],
    "CIA": ["Central Intelligence Agency"],
    "IDF": ["Israel Defense Forces"],
    "AIPAC": ["American Israel Public Affairs Committee"],
    "The New York Times": ["New York Times"],
    "Republican Party": ["Republican Party (United States)"],
    "Obama administration": ["Barack Obama administration"],
    "COSCO Shipping": ["COSCO Shipping Corporation"],
    "Trump administration": ["Admin"],
    "US military": [
        "U.S. military",
        "American forces",
        "US forces",
        "United States military",
        "United States Armed Forces",
    ],
    "JCPOA": [
        "Joint Comprehensive Plan of Action",
        "Iran Nuclear Deal",
        "Joint Comprehensive Plan of Action (JCPOA)",
    ],
}

# Build the fast lookup: lowercased variant → canonical
ALIAS_MAP: dict[str, str] = {}
for canonical, variants in _ALIAS_ENTRIES.items():
    # Map the canonical name itself (for case-insensitive matching)
    ALIAS_MAP[canonical.lower()] = canonical
    for variant in variants:
        key = variant.lower()
        if key in ALIAS_MAP:
            logger.warning(
                "duplicate_alias",
                variant=variant,
                existing=ALIAS_MAP[key],
                new=canonical,
            )
        ALIAS_MAP[key] = canonical


def resolve_name(name: str) -> str:
    """Resolve a single name to its canonical form.

    Case-insensitive lookup.  Returns the original if no alias exists.
    """
    return ALIAS_MAP.get(name.lower(), name)


def resolve_enrichment(enrichment: PostEnrichment) -> PostEnrichment:
    """Return a copy of the enrichment with all name fields resolved."""
    resolved = deepcopy(enrichment)

    for entity in resolved.entities:
        entity.name = resolve_name(entity.name)

    for claim in resolved.claims:
        if claim.actor:
            claim.actor = resolve_name(claim.actor)
        if claim.target:
            claim.target = resolve_name(claim.target)
        if claim.location:
            claim.location = resolve_name(claim.location)

    return resolved
