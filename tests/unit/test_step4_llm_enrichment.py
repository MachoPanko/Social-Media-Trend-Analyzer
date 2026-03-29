"""Unit tests for LLM enrichment layer (Block 6).

All OpenAI calls are mocked — no API cost, no network required.
Tests verify:
  - LLMClient.extract() correctly wires structured outputs and returns (PostEnrichment, float)
  - LLMClient.embed() batches correctly and returns vectors
  - enrich_posts() loop: persists to DB, accumulates cost, handles errors gracefully
  - EXTRACTION_SYSTEM_PROMPT: present and non-empty
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import pytest

from social_listen.analysis.llm_enrichment import LOG_PROGRESS_EVERY, enrich_posts
from social_listen.config import Settings
from social_listen.llm.client import (
    COST_PER_INPUT_TOKEN,
    COST_PER_OUTPUT_TOKEN,
    EMBED_BATCH_SIZE,
    LLMClient,
)
from social_listen.llm.prompts import EXTRACTION_SYSTEM_PROMPT
from social_listen.models import (
    BlueskyPost,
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

OUTPUT_DIR = Path("tests/outputs")
OUTPUT_FILE_UNIT = OUTPUT_DIR / "step4_llm_enrichment_unit.json"
DB_PATH = Path("data/social_listen.db")
SNAPSHOT_POST_COUNT = 5

# ── Helpers ──────────────────────────────────────────────────────────────────


def _make_post(uri: str = "at://did:plc:test/app.bsky.feed.post/abc") -> BlueskyPost:
    return BlueskyPost(
        uri=uri,
        cid="bafytest",
        text="Iranian forces launched a missile strike near the Strait of Hormuz today.",
        author_did="did:plc:testauthor",
        author_handle="analyst.bsky.social",
        created_at=datetime(2025, 1, 15, tzinfo=UTC),
    )


def _make_enrichment() -> PostEnrichment:
    return PostEnrichment(
        entities=[
            ExtractedEntity(
                name="Strait of Hormuz",
                entity_type=EntityType.LOCATION,
                context="Site of missile strike",
            )
        ],
        claims=[
            IntelligenceClaim(
                claim_text="Iranian forces launched a missile strike near the Strait of Hormuz.",
                actor="Iranian forces",
                action="launched missile strike",
                location="Strait of Hormuz",
                target="",
                implication="",
                source_quality=SourceQuality.SINGLE_SOURCE,
                time_reference=TimeReference.CURRENT,
            )
        ],
        classification=PostClassification(
            escalation_direction=EscalationDirection.ESCALATORY,
            content_type=ContentType.FACT_CLAIM,
            urgency=Urgency.BREAKING,
            confidence=0.85,
        ),
    )


def _make_mock_parse_response(enrichment: PostEnrichment) -> MagicMock:
    """Build a mock that mimics openai ParsedChatCompletion."""
    mock_response = MagicMock()
    mock_response.choices[0].message.parsed = enrichment
    mock_response.usage.prompt_tokens = 200
    mock_response.usage.completion_tokens = 150
    return mock_response


# ═══════════════════════════════════════════════════════════════════════════
# Prompt Tests
# ═══════════════════════════════════════════════════════════════════════════


class TestExtractionPrompt:
    def test_prompt_is_non_empty(self):
        assert len(EXTRACTION_SYSTEM_PROMPT) > 100

    def test_prompt_mentions_entities(self):
        assert "ENTITIES" in EXTRACTION_SYSTEM_PROMPT

    def test_prompt_mentions_claims(self):
        assert "CLAIMS" in EXTRACTION_SYSTEM_PROMPT

    def test_prompt_mentions_classification(self):
        assert "CLASSIFICATION" in EXTRACTION_SYSTEM_PROMPT

    def test_prompt_instructs_english_output(self):
        assert "English" in EXTRACTION_SYSTEM_PROMPT

    def test_prompt_no_hallucination_instruction(self):
        assert "fabricate" in EXTRACTION_SYSTEM_PROMPT.lower() or "not infer" in EXTRACTION_SYSTEM_PROMPT.lower()

    def test_prompt_prefers_compact_labels(self):
        assert "compact labels" in EXTRACTION_SYSTEM_PROMPT.lower()

    def test_prompt_mentions_one_word_preference(self):
        assert "prefer one word" in EXTRACTION_SYSTEM_PROMPT.lower()


# ═══════════════════════════════════════════════════════════════════════════
# LLMClient.extract() Tests
# ═══════════════════════════════════════════════════════════════════════════


class TestLLMClientExtract:
    def test_extract_returns_enrichment_and_cost(self):
        settings = Settings(openai_api_key="test-key")
        expected = _make_enrichment()
        mock_response = _make_mock_parse_response(expected)

        with patch("social_listen.llm.client.OpenAI"):
            client = LLMClient(settings)
            client._client.beta.chat.completions.parse.return_value = mock_response

            enrichment, _cost = client.extract(_make_post())

        assert isinstance(enrichment, PostEnrichment)
        assert len(enrichment.entities) == 1
        assert enrichment.entities[0].name == "Strait of Hormuz"
        assert len(enrichment.claims) == 1
        assert enrichment.classification.urgency == Urgency.BREAKING
        assert enrichment.classification.escalation_direction == EscalationDirection.ESCALATORY

    def test_extract_cost_calculated_from_usage(self):
        settings = Settings(openai_api_key="test-key")
        mock_response = _make_mock_parse_response(_make_enrichment())
        mock_response.usage.prompt_tokens = 200
        mock_response.usage.completion_tokens = 150

        with patch("social_listen.llm.client.OpenAI"):
            client = LLMClient(settings)
            client._client.beta.chat.completions.parse.return_value = mock_response

            _, cost = client.extract(_make_post())

        expected_cost = 200 * COST_PER_INPUT_TOKEN + 150 * COST_PER_OUTPUT_TOKEN
        assert cost == pytest.approx(expected_cost)

    def test_extract_returns_empty_enrichment_on_null_parsed(self):
        """If model returns null (refusal), we fall back to empty PostEnrichment."""
        settings = Settings(openai_api_key="test-key")
        mock_response = _make_mock_parse_response(None)  # type: ignore

        with patch("social_listen.llm.client.OpenAI"):
            client = LLMClient(settings)
            client._client.beta.chat.completions.parse.return_value = mock_response

            enrichment, _cost = client.extract(_make_post())

        assert isinstance(enrichment, PostEnrichment)
        assert enrichment.entities == []
        assert enrichment.claims == []

    def test_extract_passes_system_prompt(self):
        settings = Settings(openai_api_key="test-key")

        with patch("social_listen.llm.client.OpenAI"):
            client = LLMClient(settings)
            client._client.beta.chat.completions.parse.return_value = _make_mock_parse_response(_make_enrichment())

            client.extract(_make_post())

        call_args = client._client.beta.chat.completions.parse.call_args
        messages = call_args.kwargs["messages"]
        assert messages[0]["role"] == "system"
        assert messages[0]["content"] == EXTRACTION_SYSTEM_PROMPT

    def test_extract_passes_post_text_as_user_message(self):
        settings = Settings(openai_api_key="test-key")
        post = _make_post()

        with patch("social_listen.llm.client.OpenAI"):
            client = LLMClient(settings)
            client._client.beta.chat.completions.parse.return_value = _make_mock_parse_response(_make_enrichment())

            client.extract(post)

        call_args = client._client.beta.chat.completions.parse.call_args
        messages = call_args.kwargs["messages"]
        assert messages[1]["role"] == "user"
        assert messages[1]["content"] == post.text

    def test_extract_uses_response_format_post_enrichment(self):
        settings = Settings(openai_api_key="test-key")

        with patch("social_listen.llm.client.OpenAI"):
            client = LLMClient(settings)
            client._client.beta.chat.completions.parse.return_value = _make_mock_parse_response(_make_enrichment())

            client.extract(_make_post())

        call_args = client._client.beta.chat.completions.parse.call_args
        assert call_args.kwargs["response_format"] is PostEnrichment


# ═══════════════════════════════════════════════════════════════════════════
# LLMClient.embed() Tests
# ═══════════════════════════════════════════════════════════════════════════


class TestLLMClientEmbed:
    def _make_mock_embedding_response(self, n: int) -> MagicMock:
        mock = MagicMock()
        mock.data = [MagicMock(embedding=[0.1, 0.2, 0.3], index=i) for i in range(n)]
        return mock

    def test_embed_returns_one_vector_per_text(self):
        settings = Settings(openai_api_key="test-key")
        texts = ["text one", "text two", "text three"]

        with patch("social_listen.llm.client.OpenAI"):
            client = LLMClient(settings)
            client._client.embeddings.create.return_value = self._make_mock_embedding_response(3)

            vectors = client.embed(texts)

        assert len(vectors) == 3
        assert all(isinstance(v, list) for v in vectors)

    def test_embed_batches_large_input(self):
        settings = Settings(openai_api_key="test-key")
        n = EMBED_BATCH_SIZE + 10
        texts = [f"text {i}" for i in range(n)]

        with patch("social_listen.llm.client.OpenAI"):
            client = LLMClient(settings)
            # Return appropriate size per batch call
            client._client.embeddings.create.side_effect = [
                self._make_mock_embedding_response(EMBED_BATCH_SIZE),
                self._make_mock_embedding_response(10),
            ]
            vectors = client.embed(texts)

        assert len(vectors) == n
        assert client._client.embeddings.create.call_count == 2


# ═══════════════════════════════════════════════════════════════════════════
# enrich_posts() Loop Tests
# ═══════════════════════════════════════════════════════════════════════════


class TestEnrichPosts:
    def _make_mock_llm_client(self, enrichment: PostEnrichment, cost: float = 0.001) -> MagicMock:
        mock = MagicMock()
        mock.extract.return_value = (enrichment, cost)
        return mock

    def _make_mock_db(self) -> MagicMock:
        return MagicMock()

    def test_returns_one_result_per_post(self):
        posts = [_make_post(f"at://test/{i}") for i in range(3)]
        enrichment = _make_enrichment()

        results, cost = enrich_posts(
            posts,
            self._make_mock_llm_client(enrichment, 0.001),
            self._make_mock_db(),
        )

        assert len(results) == 3
        assert cost == pytest.approx(0.003)

    def test_each_result_is_uri_enrichment_tuple(self):
        post = _make_post("at://test/abc")
        enrichment = _make_enrichment()

        results, _ = enrich_posts(
            [post],
            self._make_mock_llm_client(enrichment),
            self._make_mock_db(),
        )

        uri, result_enrichment = results[0]
        assert uri == "at://test/abc"
        assert result_enrichment == enrichment

    def test_upsert_enrichment_called_per_post(self):
        posts = [_make_post(f"at://test/{i}") for i in range(5)]
        db = self._make_mock_db()

        enrich_posts(posts, self._make_mock_llm_client(_make_enrichment()), db)

        assert db.upsert_enrichment.call_count == 5

    def test_error_in_one_post_does_not_abort_loop(self):
        posts = [_make_post(f"at://test/{i}") for i in range(3)]
        mock_client = MagicMock()
        mock_client.extract.side_effect = [
            (_make_enrichment(), 0.001),
            RuntimeError("API timeout"),
            (_make_enrichment(), 0.001),
        ]

        results, cost = enrich_posts(posts, mock_client, self._make_mock_db())

        # 2 succeed, 1 skipped — loop must not abort
        assert len(results) == 2
        assert cost == pytest.approx(0.002)

    def test_total_cost_is_accumulated(self):
        posts = [_make_post(f"at://test/{i}") for i in range(4)]
        mock_client = MagicMock()
        mock_client.extract.return_value = (_make_enrichment(), 0.005)

        _, cost = enrich_posts(posts, mock_client, self._make_mock_db())

        assert cost == pytest.approx(0.020)

    def test_empty_post_list_returns_empty(self):
        results, cost = enrich_posts([], MagicMock(), self._make_mock_db())
        assert results == []
        assert cost == 0.0

    def test_log_progress_every_constant_positive(self):
        assert LOG_PROGRESS_EVERY > 0

    def test_cost_constants_positive(self):
        assert COST_PER_INPUT_TOKEN > 0
        assert COST_PER_OUTPUT_TOKEN > 0
        # Output tokens should cost more than input
        assert COST_PER_OUTPUT_TOKEN > COST_PER_INPUT_TOKEN


# ═══════════════════════════════════════════════════════════════════════════
# Transparency Snapshot
# Writes tests/outputs/step4_llm_enrichment_unit.json so you can inspect
# exactly what the client sends to OpenAI and what it receives back.
# ═══════════════════════════════════════════════════════════════════════════


class TestTransparencySnapshot:
    def test_extraction_transparency_snapshot(self):
        """Pull real posts from the SQLite DB and capture the exact system prompt,
        user input, and (mocked) enrichment output per post.

        OpenAI calls are still mocked — no API cost, no network required.
        The snapshot shows the real post text so you can verify the input
        to the model looks exactly right.
        """
        from social_listen.storage.database import Database  # local import — DB optional

        if not DB_PATH.exists():
            pytest.skip(f"DB not found at {DB_PATH} — run ingestion first")

        db = Database(DB_PATH)
        all_posts = db.get_all_posts()
        db.close()

        if not all_posts:
            pytest.skip("DB has no posts — run ingestion first")

        posts = all_posts[:SNAPSHOT_POST_COUNT]
        settings = Settings(openai_api_key="test-key")

        # Build a fresh mocked enrichment for every post so each trace is distinct
        def make_enrichment_for(post_text: str) -> PostEnrichment:
            """Return an enrichment whose claim_text echoes the post text."""
            return PostEnrichment(
                entities=[],
                claims=[
                    IntelligenceClaim(
                        claim_text=post_text[:120],
                        actor="",
                        action="",
                        location="",
                        target="",
                        implication="",
                        source_quality=SourceQuality.UNVERIFIED,
                        time_reference=TimeReference.CURRENT,
                    )
                ],
                classification=PostClassification(
                    escalation_direction=EscalationDirection.NEUTRAL,
                    content_type=ContentType.OPINION,
                    urgency=Urgency.BACKGROUND,
                    confidence=0.5,
                ),
            )

        with patch("social_listen.llm.client.OpenAI"):
            client = LLMClient(settings)

            traces = []
            for post in posts:
                enrichment = make_enrichment_for(post.text)
                mock_response = _make_mock_parse_response(enrichment)
                mock_response.usage.prompt_tokens = 180
                mock_response.usage.completion_tokens = 120
                client._client.beta.chat.completions.parse.return_value = mock_response

                result_enrichment, cost = client.extract(post)

                call_args = client._client.beta.chat.completions.parse.call_args
                messages_sent = call_args.kwargs["messages"]
                model_used = call_args.kwargs["model"]
                response_format_cls = call_args.kwargs["response_format"]

                traces.append(
                    {
                        "uri": post.uri,
                        "call": {
                            "model": model_used,
                            "response_format": response_format_cls.__name__,
                            "messages": [
                                {"role": m["role"], "content": m["content"]}
                                for m in messages_sent
                            ],
                        },
                        "output": result_enrichment.model_dump(mode="json"),
                        "cost_usd": cost,
                        "usage": {"prompt_tokens": 180, "completion_tokens": 120},
                    }
                )

        snapshot = {
            "note": "OpenAI calls are MOCKED. Input text is real data from the DB.",
            "post_count": len(traces),
            "calls": traces,
        }
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        OUTPUT_FILE_UNIT.write_text(json.dumps(snapshot, indent=2, ensure_ascii=False), encoding="utf-8")

        # Structural assertions on every trace
        assert len(traces) == len(posts)
        for i, trace in enumerate(traces):
            messages = trace["call"]["messages"]
            assert messages[0]["role"] == "system"
            assert messages[0]["content"] == EXTRACTION_SYSTEM_PROMPT, (
                f"Post {i}: system prompt mismatch"
            )
            assert messages[1]["role"] == "user"
            assert messages[1]["content"] == posts[i].text, (
                f"Post {i}: user content should be the raw post text"
            )
            assert trace["call"]["response_format"] == "PostEnrichment"
            assert "entities" in trace["output"]
            assert "claims" in trace["output"]
            assert "classification" in trace["output"]

        assert OUTPUT_FILE_UNIT.exists()


# ── Entity resolver tests ────────────────────────────────────────────────────


class TestEntityResolver:
    """Unit tests for entity_resolver.py alias normalization."""

    def test_known_alias_maps_to_canonical(self):
        from social_listen.analysis.entity_resolver import resolve_name

        assert resolve_name("Trump") == "Donald Trump"
        assert resolve_name("tRump") == "Donald Trump"
        assert resolve_name("POTUS") == "Donald Trump"
        assert resolve_name("Netanyahu") == "Benjamin Netanyahu"
        assert resolve_name("US") == "United States"
        assert resolve_name("USA") == "United States"
        assert resolve_name("U.S.") == "United States"
        assert resolve_name("IRGC Navy") == "IRGC"
        assert resolve_name("Hormuz Strait") == "Strait of Hormuz"
        assert resolve_name("SoH") == "Strait of Hormuz"

    def test_unknown_name_passes_through(self):
        from social_listen.analysis.entity_resolver import resolve_name

        assert resolve_name("Some Random Name") == "Some Random Name"
        assert resolve_name("NATO") == "NATO"
        assert resolve_name("Bayraktar") == "Bayraktar"

    def test_case_insensitive(self):
        from social_listen.analysis.entity_resolver import resolve_name

        assert resolve_name("trump") == "Donald Trump"
        assert resolve_name("TRUMP") == "Donald Trump"
        assert resolve_name("us") == "United States"
        assert resolve_name("houthis") == "Houthis"

    def test_canonical_name_maps_to_itself(self):
        """If someone already used the canonical name, it should stay."""
        from social_listen.analysis.entity_resolver import resolve_name

        assert resolve_name("Donald Trump") == "Donald Trump"
        assert resolve_name("United States") == "United States"
        assert resolve_name("IRGC") == "IRGC"

    def test_resolve_enrichment_normalizes_entity_names(self):
        from social_listen.analysis.entity_resolver import resolve_enrichment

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

    def test_resolve_enrichment_normalizes_claim_fields(self):
        from social_listen.analysis.entity_resolver import resolve_enrichment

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
        claim = resolved.claims[0]
        assert claim.actor == "Donald Trump"
        assert claim.target == "Benjamin Netanyahu"
        assert claim.location == "Middle East"

    def test_resolve_enrichment_does_not_mutate_original(self):
        from social_listen.analysis.entity_resolver import resolve_enrichment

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

    def test_empty_claim_fields_not_resolved(self):
        """Empty strings should stay empty, not be looked up."""
        from social_listen.analysis.entity_resolver import resolve_enrichment

        enrichment = PostEnrichment(
            entities=[],
            claims=[
                IntelligenceClaim(
                    claim_text="test",
                    actor="",
                    action="test",
                    target="",
                    location="",
                    implication="",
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
        claim = resolved.claims[0]
        assert claim.actor == ""
        assert claim.target == ""
        assert claim.location == ""

    def test_alias_map_has_no_empty_keys(self):
        from social_listen.analysis.entity_resolver import ALIAS_MAP

        for key in ALIAS_MAP:
            assert key.strip(), "Alias map should not have blank keys"
            assert len(key) > 0
