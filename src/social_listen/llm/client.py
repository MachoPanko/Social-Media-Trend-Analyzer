"""OpenAI client wrapper for structured extraction and embeddings.

Two responsibilities:
  1. extract(post) → PostEnrichment
     Uses OpenAI native structured outputs (.parse) with response_format=PostEnrichment.
     The SDK parses and validates the JSON response directly into the Pydantic model —
     no manual JSON parsing or schema wrangling.

  2. embed(texts) → list[list[float]]
     Returns raw float vectors for the embedding model (used by Block 7).
"""

from __future__ import annotations

import structlog
from openai import OpenAI
from openai.types.chat import ChatCompletion, ParsedChatCompletion
from tenacity import RetryCallState, retry, stop_after_attempt, wait_exponential

from social_listen.config import Settings
from social_listen.llm.prompts import EXTRACTION_SYSTEM_PROMPT
from social_listen.models import BlueskyPost, PostEnrichment

logger = structlog.get_logger()

# ── Retry configuration (mirrors bluesky_client.py) ─────────────────────────
# OpenAI rate limits vary by tier; this conservative backoff handles both
# transient network errors and rate-limit 429s.
#
# Backoff sequence:
#   attempt 1 fail → wait  4s
#   attempt 2 fail → wait  8s
#   attempt 3 fail → wait 16s
#   attempt 4 fail → wait 32s
RETRY_MAX_ATTEMPTS = 4
RETRY_MULTIPLIER = 2
RETRY_MIN_WAIT = 4
RETRY_MAX_WAIT = 120

# Embedding batch size — OpenAI accepts up to 2048 inputs per call;
# we cap lower to keep request payload size manageable.
EMBED_BATCH_SIZE = 100

# GPT-4o-mini pricing per token (as of gpt-4o-mini-2024-07-18).
# Used only for cost estimation — not billing-accurate.
COST_PER_INPUT_TOKEN = 0.000_000_150  # $0.150 / 1M input tokens
COST_PER_OUTPUT_TOKEN = 0.000_000_600  # $0.600 / 1M output tokens


def _log_retry(state: RetryCallState) -> None:
    logger.warning(
        "openai_retry",
        attempt=state.attempt_number,
        wait=getattr(state.next_action, "sleep", None),
        error=str(state.outcome.exception()) if state.outcome else None,
    )


_RETRY_DECORATOR = retry(
    stop=stop_after_attempt(RETRY_MAX_ATTEMPTS),
    wait=wait_exponential(multiplier=RETRY_MULTIPLIER, min=RETRY_MIN_WAIT, max=RETRY_MAX_WAIT),
    before_sleep=_log_retry,
    reraise=True,
)


class LLMClient:
    """Typed wrapper around openai.OpenAI for extraction and embeddings."""

    def __init__(self, settings: Settings) -> None:
        self._extraction_model = settings.openai_extraction_model
        self._embedding_model = settings.openai_embedding_model
        self._client = OpenAI(api_key=settings.openai_api_key)
        logger.info(
            "llm_client_initialized",
            extraction_model=self._extraction_model,
            embedding_model=self._embedding_model,
        )

    def extract(self, post: BlueskyPost) -> tuple[PostEnrichment, float]:
        """Extract structured intelligence from a single post.

        Uses OpenAI structured outputs (response_format=PostEnrichment).
        The SDK guarantees the response matches the Pydantic schema —
        if the model fails to produce valid JSON, openai raises ParseError
        rather than silently returning malformed data.

        Returns
        -------
        enrichment : PostEnrichment
            Extracted entities, claims, and classification.
        cost_usd : float
            Estimated token cost for this call.
        """
        response: ParsedChatCompletion[PostEnrichment] = self._extract_with_retry(post.text)
        enrichment = response.choices[0].message.parsed

        # Fallback: if model refused or returned null (should not happen with structured outputs)
        if enrichment is None:
            logger.warning("extraction_returned_null", uri=post.uri)
            enrichment = PostEnrichment()

        usage = response.usage
        cost = 0.0
        if usage:
            cost = usage.prompt_tokens * COST_PER_INPUT_TOKEN + usage.completion_tokens * COST_PER_OUTPUT_TOKEN

        logger.info(
            "post_extracted",
            uri=post.uri,
            entities=len(enrichment.entities),
            claims=len(enrichment.claims),
            urgency=enrichment.classification.urgency,
            escalation=enrichment.classification.escalation_direction,
            cost_usd=round(cost, 6),
        )
        return enrichment, cost

    @_RETRY_DECORATOR
    def _extract_with_retry(self, text: str) -> ParsedChatCompletion[PostEnrichment]:
        return self._client.beta.chat.completions.parse(
            model=self._extraction_model,
            messages=[
                {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
                {"role": "user", "content": text},
            ],
            response_format=PostEnrichment,
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of texts, returning one float vector per text.

        Processes in batches of EMBED_BATCH_SIZE to stay within API limits.
        """
        all_vectors: list[list[float]] = []
        for i in range(0, len(texts), EMBED_BATCH_SIZE):
            batch = texts[i : i + EMBED_BATCH_SIZE]
            vectors = self._embed_batch_with_retry(batch)
            all_vectors.extend(vectors)
        logger.info("texts_embedded", count=len(texts))
        return all_vectors

    @_RETRY_DECORATOR
    def _embed_batch_with_retry(self, texts: list[str]) -> list[list[float]]:
        response = self._client.embeddings.create(
            model=self._embedding_model,
            input=texts,
        )
        # SDK returns items sorted by index — safe to extract in order
        return [item.embedding for item in sorted(response.data, key=lambda x: x.index)]

    def summarize(self, system: str, user: str, max_tokens: int = 1024) -> str:
        """Generate a short free-text completion (no structured output)."""
        response = self._summarize_with_retry(system, user, max_tokens)
        return (response.choices[0].message.content or "").strip()

    @_RETRY_DECORATOR
    def _summarize_with_retry(self, system: str, user: str, max_tokens: int) -> ChatCompletion:
        return self._client.chat.completions.create(
            model=self._extraction_model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_completion_tokens=max_tokens,
        )
