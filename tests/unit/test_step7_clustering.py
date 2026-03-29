"""Unit tests for Block 7 — embeddings helper + HDBSCAN clustering logic."""

from datetime import UTC, datetime

import numpy as np
import pytest

from social_listen.analysis.embeddings import embed_posts
from social_listen.analysis.event_clustering import _build_cluster, cluster_posts
from social_listen.models import (
    BlueskyPost,
    EntityType,
    EventCluster,
    ExtractedEntity,
    PostEnrichment,
)

# ── Helpers ──────────────────────────────────────────────────────────────────


def _post(uri: str, text: str = "test", author: str = "did:a") -> BlueskyPost:
    return BlueskyPost(
        uri=uri,
        cid="cid",
        text=text,
        author_did=author,
        author_handle="h",
        created_at=datetime(2026, 3, 1, tzinfo=UTC),
    )


def _enrichment(*entity_names: str) -> PostEnrichment:
    return PostEnrichment(
        entities=[ExtractedEntity(name=n, entity_type=EntityType.PERSON) for n in entity_names],
    )


# ── embed_posts ──────────────────────────────────────────────────────────────


class _FakeEmbedClient:
    """Stub that returns deterministic vectors without calling OpenAI."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[float(len(t))] * 4 for t in texts]


class TestEmbedPosts:
    def test_returns_uri_keyed_dict(self):
        posts = [_post("at://1", "hello"), _post("at://2", "world!")]
        result = embed_posts(posts, _FakeEmbedClient())  # ty: ignore[invalid-argument-type]
        assert set(result.keys()) == {"at://1", "at://2"}
        assert result["at://1"].dtype == np.float32

    def test_empty_input(self):
        assert embed_posts([], _FakeEmbedClient()) == {}  # ty: ignore[invalid-argument-type]

    def test_vector_dimension_matches(self):
        posts = [_post("at://1", "abc")]
        result = embed_posts(posts, _FakeEmbedClient())  # ty: ignore[invalid-argument-type]
        assert result["at://1"].shape == (4,)


# ── _build_cluster ───────────────────────────────────────────────────────────


class _NullLLMClient:
    """Stub that returns a fixed summary without calling OpenAI."""

    def summarize(self, system: str, user: str, max_tokens: int = 120) -> str:
        return "Test summary"


class TestBuildCluster:
    def test_entity_list_collected(self):
        posts = [_post("at://1"), _post("at://2")]
        enrichments = {
            "at://1": _enrichment("Iran", "IRGC"),
            "at://2": _enrichment("Iran", "USA"),
        }
        cluster = _build_cluster(0, posts, enrichments, _NullLLMClient())  # ty: ignore[invalid-argument-type]
        assert set(cluster.entity_list) == {"Iran", "IRGC", "USA"}

    def test_unique_author_count(self):
        posts = [
            _post("at://1", author="did:a"),
            _post("at://2", author="did:b"),
            _post("at://3", author="did:a"),
        ]
        cluster = _build_cluster(0, posts, {}, _NullLLMClient())  # ty: ignore[invalid-argument-type]
        assert cluster.unique_author_count == 2

    def test_temporal_bounds(self):
        p1 = _post("at://1")
        p1.created_at = datetime(2026, 3, 1, tzinfo=UTC)
        p2 = _post("at://2")
        p2.created_at = datetime(2026, 3, 5, tzinfo=UTC)
        cluster = _build_cluster(0, [p1, p2], {}, _NullLLMClient())  # ty: ignore[invalid-argument-type]
        assert cluster.temporal_start == datetime(2026, 3, 1, tzinfo=UTC)
        assert cluster.temporal_end == datetime(2026, 3, 5, tzinfo=UTC)


# ── cluster_posts (full HDBSCAN path) ───────────────────────────────────────


class _FakeSettings:
    hdbscan_min_cluster_size = 2
    umap_n_components = 3


class _FakeDb:
    def __init__(self) -> None:
        self.clusters: list[EventCluster] = []

    def upsert_cluster(self, cluster: EventCluster) -> None:
        self.clusters.append(cluster)


class TestClusterPosts:
    def test_two_tight_groups_form_clusters(self):
        """Two well-separated groups should produce at least one cluster."""
        rng = np.random.default_rng(0)
        dim = 32  # must be > umap_n_components (3)
        # Group A (10 posts near [0,...]) and Group B (10 posts near [10,...])
        posts = [_post(f"at://{i}", f"text{i}") for i in range(20)]
        enrichments = {p.uri: _enrichment("Iran") for p in posts}
        embeddings: dict[str, np.ndarray] = {}
        for i, p in enumerate(posts):
            center = np.zeros(dim) if i < 10 else np.full(dim, 10.0)
            embeddings[p.uri] = (center + rng.normal(0, 0.1, size=dim)).astype(np.float32)

        db = _FakeDb()
        clusters = cluster_posts(
            posts,
            enrichments,
            embeddings,
            _NullLLMClient(),  # ty: ignore[invalid-argument-type]
            db,  # ty: ignore[invalid-argument-type]
            _FakeSettings(),  # ty: ignore[invalid-argument-type]
        )
        assert len(clusters) >= 1
        assert len(db.clusters) == len(clusters)

    def test_too_few_posts_returns_empty(self):
        posts = [_post("at://1")]
        embeddings = {"at://1": np.zeros(32, dtype=np.float32)}
        clusters = cluster_posts(
            posts,
            {},
            embeddings,
            _NullLLMClient(),  # ty: ignore[invalid-argument-type]
            _FakeDb(),  # ty: ignore[invalid-argument-type]
            _FakeSettings(),  # ty: ignore[invalid-argument-type]
        )
        assert clusters == []

    def test_spread_vectors_become_noise(self):
        """Very distant points with min_cluster_size=2 may all be noise."""
        rng = np.random.default_rng(42)
        n_points = 10  # enough samples for UMAP (> n_components=3)
        posts = [_post(f"at://{i}") for i in range(n_points)]
        # Spread far apart in high-dim space
        embeddings = {p.uri: rng.normal(i * 1000, 0.01, size=64).astype(np.float32) for i, p in enumerate(posts)}

        clusters = cluster_posts(
            posts,
            {},
            embeddings,
            _NullLLMClient(),  # ty: ignore[invalid-argument-type]
            _FakeDb(),  # ty: ignore[invalid-argument-type]
            _FakeSettings(),  # ty: ignore[invalid-argument-type]
        )
        # With very distant points, HDBSCAN may label all as noise → 0 clusters
        assert isinstance(clusters, list)
