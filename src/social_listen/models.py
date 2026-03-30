"""Pydantic data models for the entire pipeline.

These models define the typed contracts between pipeline stages.
Every data boundary (API → storage, storage → filter, filter → enrichment, etc.)
passes through one of these models.
"""

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field, field_validator

# ── Enums ────────────────────────────────────────────────────────────────────


class EscalationDirection(StrEnum):
    ESCALATORY = "escalatory"
    DE_ESCALATORY = "de-escalatory"
    NEUTRAL = "neutral"


class ContentType(StrEnum):
    FACT_CLAIM = "fact_claim"
    ANALYSIS = "analysis"
    OPINION = "opinion"
    RUMOR = "rumor"
    OFFICIAL_STATEMENT = "official_statement"


class Urgency(StrEnum):
    BREAKING = "breaking"
    DEVELOPING = "developing"
    BACKGROUND = "background"


class SourceQuality(StrEnum):
    OFFICIAL_STATEMENT = "official_statement"
    MULTIPLE_REPORTS = "multiple_reports"
    SINGLE_SOURCE = "single_source"
    RUMOR = "rumor"
    UNVERIFIED = "unverified"


class EntityType(StrEnum):
    PERSON = "person"
    ORGANIZATION = "organization"
    LOCATION = "location"
    MILITARY_UNIT = "military_unit"
    WEAPON_SYSTEM = "weapon_system"
    EVENT = "event"


class TimeReference(StrEnum):
    CURRENT = "current"
    RECENT = "recent"
    HISTORICAL = "historical"


# ── Ingestion Models ─────────────────────────────────────────────────────────


class BlueskyPost(BaseModel):
    """A post ingested from Bluesky's searchPosts API."""

    uri: str
    cid: str
    text: str
    author_did: str
    author_handle: str
    author_display_name: str = ""
    created_at: datetime
    like_count: int = 0
    repost_count: int = 0
    reply_count: int = 0
    langs: list[str] = Field(default_factory=list)
    labels: list[str] = Field(default_factory=list)
    indexed_at: datetime | None = None
    embed_urls: list[str] = Field(default_factory=list)


class AuthorProfile(BaseModel):
    """An author's profile fetched from Bluesky's getProfiles API."""

    did: str
    handle: str
    display_name: str = ""
    description: str = ""
    followers_count: int = 0
    follows_count: int = 0
    posts_count: int = 0
    created_at: datetime | None = None
    labels: list[str] = Field(default_factory=list)
    associated_feedgens: int = 0
    associated_lists: int = 0
    associated_starter_packs: int = 0


# ── Filtering Models ─────────────────────────────────────────────────────────


class AuthorReliabilityScore(BaseModel):
    """Author reliability score computed from profile features."""

    author_did: str
    score: float
    feature_breakdown: dict[str, float] = Field(default_factory=dict)
    passes_threshold: bool = False


# ── Enrichment Models (Stage A — LLM output) ────────────────────────────────


class ExtractedEntity(BaseModel):
    """A named entity extracted from a post."""

    name: str = Field(
        description="Canonical English entity name only. No explanations or descriptive clauses.",
    )
    entity_type: EntityType
    context: str = Field(
        default="",
        description="Very short role or theme label. Prefer one word; otherwise keep it to a few words.",
    )


class IntelligenceClaim(BaseModel):
    """A structured intelligence claim extracted from a post."""

    claim_text: str = Field(
        description="Short claim theme in English. Prefer one word; compact 1-4 word label.",
    )
    actor: str = Field(
        default="",
        description="Canonical actor name only. No descriptive clauses.",
    )
    action: str = Field(
        default="",
        description="Single-word action tag when possible, for example strike, close, threaten, mediate, deploy.",
    )
    location: str = Field(
        default="",
        description="Canonical place name only.",
    )
    target: str = Field(
        default="",
        description="Canonical target name only. Keep it short and resolution-friendly.",
    )
    implication: str = Field(
        default="",
        description="Short consequence theme. Prefer one word; otherwise keep it to a few words.",
    )
    source_quality: SourceQuality = SourceQuality.UNVERIFIED
    time_reference: TimeReference = TimeReference.CURRENT


class PostClassification(BaseModel):
    """Classification of a post's escalation, content type, and urgency."""

    escalation_direction: EscalationDirection = EscalationDirection.NEUTRAL
    content_type: ContentType = ContentType.OPINION
    urgency: Urgency = Urgency.BACKGROUND
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class PostEnrichment(BaseModel):
    """Combined LLM extraction output for a single post."""

    entities: list[ExtractedEntity] = Field(default_factory=list)
    claims: list[IntelligenceClaim] = Field(default_factory=list)
    classification: PostClassification = Field(default_factory=PostClassification)


class EnrichedPost(BaseModel):
    """A post with all enrichment data attached."""

    post: BlueskyPost
    author_score: AuthorReliabilityScore | None = None
    enrichment: PostEnrichment | None = None


# ── Analysis Models (Stage B — Cross-Post) ───────────────────────────────────


class EventCluster(BaseModel):
    """A group of related posts detected by embedding clustering."""

    cluster_id: int
    post_uris: list[str] = Field(default_factory=list)
    summary: str = ""
    entity_list: list[str] = Field(default_factory=list)
    unique_author_count: int = 0
    corroboration_score: float = 0.0
    escalation_trajectory: str = ""  # "rising" | "stable" | "declining"
    confidence_score: float = 0.0
    temporal_start: datetime | None = None
    temporal_end: datetime | None = None


class TotalEnergiesRelevance(BaseModel):
    """Semantic relevance score mapping a post or cluster to a TotalEnergies concern."""

    target_type: str  # "post" | "cluster"
    target_id: str  # post URI or cluster_id as string
    matched_concern: str
    cosine_similarity: float = Field(default=0.0, ge=0.0, le=1.0)
    concern_description: str = ""


# ── Pipeline Run Metadata ────────────────────────────────────────────────────


class PipelineRunMetadata(BaseModel):
    """Metadata for a single pipeline execution."""

    run_id: str
    started_at: datetime
    completed_at: datetime | None = None
    posts_ingested: int = 0
    posts_filtered: int = 0
    posts_enriched: int = 0
    clusters_found: int = 0
    total_cost_usd: float = 0.0


# ── Presentation / Output Models ────────────────────────────────────────────
# Typed contracts for pipeline_output.json — consumed by the dashboard.


class ConcernMatch(BaseModel):
    """A single TotalEnergies concern matched to a cluster."""

    concern: str
    score: float = Field(default=0.0, ge=0.0, le=1.0)
    description: str = ""


class NarrativeClusterOutput(BaseModel):
    """Dashboard-ready representation of a narrative cluster."""

    cluster_id: int
    post_count: int = 0
    summary: str = ""
    corroboration: float = 0.0
    confidence: float = 0.0
    trajectory: str = ""
    unique_authors: int = 0
    temporal_start: datetime | None = None
    temporal_end: datetime | None = None
    entities: list[str] = Field(default_factory=list)
    relevance: list[ConcernMatch] = Field(default_factory=list)


class EntityCooccurrenceEdgeOutput(BaseModel):
    """A weighted undirected edge between two co-occurring entities."""

    entity_a: str
    entity_b: str
    weight: int = 0


class ActorTargetRelationshipOutput(BaseModel):
    """A directed actor → target edge with action breakdown."""

    actor: str
    target: str
    actions: dict[str, int] = Field(default_factory=dict)
    total_weight: int = 0


class AssociationRuleOutput(BaseModel):
    """A single FP-Growth association rule."""

    antecedents: list[str] = Field(default_factory=list)
    consequents: list[str] = Field(default_factory=list)
    support: float = 0.0
    confidence: float = 0.0
    lift: float = 0.0


class EntityTrendPoint(BaseModel):
    """A single time-window data point in an entity trend series."""

    window_start: str = ""
    count: int = 0
    is_spike: bool = False


class EntityTrendSeriesOutput(BaseModel):
    """Time-series trend data for a single entity."""

    entity: str
    total_mentions: int = 0
    peak_mentions: int = 0
    spike_count: int = 0
    points: list[EntityTrendPoint] = Field(default_factory=list)


class PrecursorSignalOutput(BaseModel):
    """An entity that appeared before escalation spikes."""

    entity: str
    lag_windows: int = 0
    lag_hours: int = 0
    precision: float = 0.0
    co_occurrence_count: int = 0
    escalation_spike_count: int = 0


class PipelinePresentationOutput(BaseModel):
    """Top-level output model written to pipeline_output.json."""

    run_id: str
    started_at: datetime
    completed_at: datetime | None = None
    posts_ingested: int = 0
    posts_filtered: int = 0
    posts_enriched: int = 0
    clusters_found: int = 0
    total_cost_usd: float = 0.0
    clusters: list[NarrativeClusterOutput] = Field(default_factory=list)
    entity_network: list[EntityCooccurrenceEdgeOutput] = Field(default_factory=list)
    actor_network: list[ActorTargetRelationshipOutput] = Field(default_factory=list)
    association_rules: list[AssociationRuleOutput] = Field(default_factory=list)
    entity_trends: list[EntityTrendSeriesOutput] = Field(default_factory=list)
    precursors: list[PrecursorSignalOutput] = Field(default_factory=list)
