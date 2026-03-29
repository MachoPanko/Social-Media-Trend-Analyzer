"""Embed post texts via OpenAI and return a URI-keyed vector dictionary.

One API call per batch of EMBED_BATCH_SIZE texts (handled internally by
LLMClient.embed).  The caller passes the post list and receives back a
dict mapping each post URI to its float vector — ready for clustering.
"""

from __future__ import annotations

import numpy as np
import structlog

from social_listen.llm.client import LLMClient
from social_listen.models import BlueskyPost

logger = structlog.get_logger()


def embed_posts(
    posts: list[BlueskyPost],
    llm_client: LLMClient,
) -> dict[str, np.ndarray]:
    """Embed every post's text and return {uri: vector}.

    Parameters
    ----------
    posts : list[BlueskyPost]
        Posts whose `.text` will be embedded.
    llm_client : LLMClient
        Injected client (never instantiated here).

    Returns
    -------
    dict[str, np.ndarray]
        Mapping of post URI → embedding vector (float32).
    """
    if not posts:
        return {}

    texts = [p.text for p in posts]
    vectors = llm_client.embed(texts)

    embeddings: dict[str, np.ndarray] = {}
    for post, vec in zip(posts, vectors, strict=True):
        embeddings[post.uri] = np.asarray(vec, dtype=np.float32)

    logger.info("posts_embedded", count=len(embeddings), dim=len(vectors[0]))
    return embeddings
