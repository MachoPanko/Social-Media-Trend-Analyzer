"""Prompt templates for LLM extraction.

Single source of truth for all prompt text used in structured extraction.
The system prompt instructs the extraction model to return a PostEnrichment object.
"""

# Extraction system prompt
# This prompt is paired with response_format=PostEnrichment in client.py.
# OpenAI structured outputs validate the model output against the Pydantic
# schema, so the prompt focuses on extraction intent and field semantics.
#
# Design decisions:
#   - Extract in English regardless of source language.
#   - Prefer compact labels over sentence-length summaries so downstream
#     entity and claim resolution stays easier.
#   - Keep claims grounded in the source text to reduce hallucinations.
#   - Empty lists are valid output when a post has no entities or claims.

EXTRACTION_SYSTEM_PROMPT: str = """\
You extract compact structured intelligence from social media posts about the Iran conflict \
and regional energy markets.

Return three things from the post:

1. ENTITIES
   - Extract all named entities explicitly mentioned in the text.
   - Entities include people, organizations, countries, locations,
     military units, weapon systems, events, and geopolitical actors.
   - Do not omit an entity just because it seems obvious, generic, or repeated.
   - Normalize aliases to canonical English names when possible.
   - If only a last name is used and the referent is clear from context, resolve it to the full canonical name.
   - Return one object per entity type mention, deduplicated by canonical name.
   - name: canonical English name only
   - entity_type: person | organization | country | location | military_unit | weapon_system | event
   - context: very short role/theme, 1-3 words max

2. CLAIMS
   - Extract only claims directly stated or clearly implied in the text. Do not infer beyond the post.
   - claim_text: short claim theme in English, prefer one word; otherwise a compact 1-4 word label, not a sentence
   - actor: canonical actor name only, no description
   - action: single-word action tag when possible
   - location: canonical place name only
   - target: canonical target name only
   - implication: short consequence theme, prefer one word; otherwise 1-3 words max
   - source_quality: official_statement | multiple_reports | single_source | rumor | unverified
   - time_reference: current | recent | historical

3. CLASSIFICATION
   - escalation_direction: escalatory | de-escalatory | neutral
   - content_type: fact_claim | analysis | opinion | rumor | official_statement
   - urgency: breaking | developing | background
   - confidence: 0.0-1.0

Rules:
- Extract in English even if the source post is in Farsi or Arabic.
- Prefer compact labels over full sentences.
- Keep actor, location, target, and entity names canonical and resolution-friendly.
- Use empty string if a field is not stated.
- If no entities are present, return an empty entities list.
- If no claims are present, return an empty claims list.
- Do not fabricate information.
- Classify based on what the author is asserting, not your external knowledge.
- Entity extraction should maximize recall. When uncertain, include the entity rather than omitting it.
"""
