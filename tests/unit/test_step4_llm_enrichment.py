"""Unit tests for entity resolver alias normalization."""

from __future__ import annotations

from social_listen.analysis.entity_resolver import ALIAS_MAP, resolve_enrichment, resolve_name
from social_listen.models import (
    ContentType,
    EntityType,
    EscalationDirection,
    ExtractedEntity,
    IntelligenceClaim,
    PostClassification,
    PostEnrichment,
    SourceQuality,
    TimeReference,
    Urgency,
)


class TestEntityResolver:
    """Tests for entity_resolver.py alias normalization."""

    def test_known_alias_maps_to_canonical(self) -> None:
        assert resolve_name("Trump") == "Donald Trump"
        assert resolve_name("tRump") == "Donald Trump"
        assert resolve_name("POTUS") == "Donald Trump"
        assert resolve_name("Donald J. Trump") == "Donald Trump"
        assert resolve_name("Netanyahu") == "Benjamin Netanyahu"
        assert resolve_name("US") == "United States"
        assert resolve_name("USA") == "United States"
        assert resolve_name("U.S.") == "United States"
        assert resolve_name("IRGC Navy") == "IRGC"
        assert resolve_name("Hormuz Strait") == "Strait of Hormuz"
        assert resolve_name("Straits of Hormuz") == "Strait of Hormuz"
        assert resolve_name("Volodymyr Zelenskyy") == "Volodymyr Zelensky"
        assert resolve_name("Islamic Republic of Iran") == "Iran"
        assert resolve_name("Ansar Allah") == "Houthis"
        assert resolve_name("Associated Press") == "AP"
        assert resolve_name("Joint Comprehensive Plan of Action") == "JCPOA"

    def test_unknown_name_passes_through(self) -> None:
        assert resolve_name("Some Random Name") == "Some Random Name"
        assert resolve_name("NATO") == "NATO"
        assert resolve_name("Bayraktar") == "Bayraktar"

    def test_case_insensitive(self) -> None:
        assert resolve_name("trump") == "Donald Trump"
        assert resolve_name("TRUMP") == "Donald Trump"
        assert resolve_name("us") == "United States"
        assert resolve_name("houthis") == "Houthis"

    def test_canonical_name_maps_to_itself(self) -> None:
        assert resolve_name("Donald Trump") == "Donald Trump"
        assert resolve_name("United States") == "United States"
        assert resolve_name("IRGC") == "IRGC"
        assert resolve_name("Iran") == "Iran"

    def test_resolve_enrichment_normalizes_entity_names(self) -> None:
        enrichment = PostEnrichment(
            entities=[
                ExtractedEntity(name="Trump", entity_type=EntityType.PERSON, context="leader"),
                ExtractedEntity(name="UK", entity_type=EntityType.ORGANIZATION, context="nation"),
            ],
            claims=[],
            classification=PostClassification(
                escalation_direction=EscalationDirection.NEUTRAL,
                content_type=ContentType.OPINION,
                urgency=Urgency.BACKGROUND,
                confidence=0.5,
            ),
        )
        resolved = resolve_enrichment(enrichment)
        assert resolved.entities[0].name == "Donald Trump"
        assert resolved.entities[1].name == "United Kingdom"

    def test_resolve_enrichment_normalizes_claim_fields(self) -> None:
        enrichment = PostEnrichment(
            entities=[],
            claims=[
                IntelligenceClaim(
                    claim_text="attack",
                    actor="tRump",
                    action="threaten",
                    target="Netanyahu",
                    location="Mideast",
                    implication="escalation",
                    source_quality=SourceQuality.UNVERIFIED,
                    time_reference=TimeReference.RECENT,
                ),
            ],
            classification=PostClassification(
                escalation_direction=EscalationDirection.ESCALATORY,
                content_type=ContentType.ANALYSIS,
                urgency=Urgency.DEVELOPING,
                confidence=0.7,
            ),
        )
        resolved = resolve_enrichment(enrichment)
        assert resolved.claims[0].actor == "Donald Trump"
        assert resolved.claims[0].target == "Benjamin Netanyahu"
        assert resolved.claims[0].location == "Middle East"

    def test_resolve_enrichment_does_not_mutate_original(self) -> None:
        original = PostEnrichment(
            entities=[
                ExtractedEntity(name="Trump", entity_type=EntityType.PERSON, context="leader"),
            ],
            claims=[],
            classification=PostClassification(
                escalation_direction=EscalationDirection.NEUTRAL,
                content_type=ContentType.OPINION,
                urgency=Urgency.BACKGROUND,
                confidence=0.5,
            ),
        )
        resolved = resolve_enrichment(original)
        assert original.entities[0].name == "Trump"
        assert resolved.entities[0].name == "Donald Trump"

    def test_empty_claim_fields_not_resolved(self) -> None:
        enrichment = PostEnrichment(
            entities=[],
            claims=[
                IntelligenceClaim(
                    claim_text="test",
                    actor="",
                    action="test",
                    target="",
                    location="",
                    source_quality=SourceQuality.UNVERIFIED,
                    time_reference=TimeReference.RECENT,
                ),
            ],
            classification=PostClassification(
                escalation_direction=EscalationDirection.NEUTRAL,
                content_type=ContentType.OPINION,
                urgency=Urgency.BACKGROUND,
                confidence=0.5,
            ),
        )
        resolved = resolve_enrichment(enrichment)
        assert resolved.claims[0].actor == ""
        assert resolved.claims[0].target == ""
        assert resolved.claims[0].location == ""

    def test_alias_map_has_no_empty_keys(self) -> None:
        for key in ALIAS_MAP:
            assert key.strip(), "Alias map should not have blank keys"
