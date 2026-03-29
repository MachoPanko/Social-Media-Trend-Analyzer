"""SQLite storage layer for the pipeline.

Handles schema creation, upserts (dedup by primary key), and querying.
All data is stored as JSON-serialized Pydantic models where structured
fields are needed, or as flat columns for queryable fields.

ACID hardening:
  - PRAGMA foreign_keys = ON  (SQLite ignores FK constraints by default)
  - ON CONFLICT DO UPDATE instead of INSERT OR REPLACE (avoids internal delete+reinsert
    that can cascade-delete child rows when FK CASCADE is present)
  - Batch operations use a single transaction (with self._conn:) instead of per-row commits
"""

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import structlog

from social_listen.models import (
    AuthorProfile,
    AuthorReliabilityScore,
    BlueskyPost,
    EventCluster,
    PipelineRunMetadata,
    PostEnrichment,
    TotalEnergiesRelevance,
)

logger = structlog.get_logger()

_SCHEMA = """
CREATE TABLE IF NOT EXISTS posts (
    uri TEXT PRIMARY KEY,
    cid TEXT NOT NULL,
    text TEXT NOT NULL,
    author_did TEXT NOT NULL,
    author_handle TEXT NOT NULL,
    author_display_name TEXT DEFAULT '',
    created_at TEXT NOT NULL,
    like_count INTEGER DEFAULT 0,
    repost_count INTEGER DEFAULT 0,
    reply_count INTEGER DEFAULT 0,
    langs TEXT DEFAULT '[]',
    labels TEXT DEFAULT '[]',
    indexed_at TEXT,
    embed_urls TEXT DEFAULT '[]',
    ingested_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS authors (
    did TEXT PRIMARY KEY,
    handle TEXT NOT NULL,
    display_name TEXT DEFAULT '',
    description TEXT DEFAULT '',
    followers_count INTEGER DEFAULT 0,
    follows_count INTEGER DEFAULT 0,
    posts_count INTEGER DEFAULT 0,
    created_at TEXT,
    labels TEXT DEFAULT '[]',
    associated_feedgens INTEGER DEFAULT 0,
    associated_lists INTEGER DEFAULT 0,
    associated_starter_packs INTEGER DEFAULT 0,
    fetched_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS author_scores (
    author_did TEXT PRIMARY KEY,
    score REAL NOT NULL,
    feature_breakdown TEXT DEFAULT '{}',
    passes_threshold INTEGER DEFAULT 0,
    scored_at TEXT NOT NULL,
    FOREIGN KEY (author_did) REFERENCES authors(did)
);

CREATE TABLE IF NOT EXISTS enrichments (
    post_uri TEXT PRIMARY KEY,
    entities TEXT DEFAULT '[]',
    claims TEXT DEFAULT '[]',
    classification TEXT DEFAULT '{}',
    enriched_at TEXT NOT NULL,
    FOREIGN KEY (post_uri) REFERENCES posts(uri)
);

CREATE TABLE IF NOT EXISTS event_clusters (
    cluster_id INTEGER PRIMARY KEY,
    post_uris TEXT DEFAULT '[]',
    summary TEXT DEFAULT '',
    entity_list TEXT DEFAULT '[]',
    unique_author_count INTEGER DEFAULT 0,
    corroboration_score REAL DEFAULT 0.0,
    escalation_trajectory TEXT DEFAULT '',
    confidence_score REAL DEFAULT 0.0,
    temporal_start TEXT,
    temporal_end TEXT,
    detected_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS relevance_scores (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    target_type TEXT NOT NULL,
    target_id TEXT NOT NULL,
    matched_concern TEXT NOT NULL,
    cosine_similarity REAL DEFAULT 0.0,
    concern_description TEXT DEFAULT '',
    scored_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pipeline_runs (
    run_id TEXT PRIMARY KEY,
    started_at TEXT NOT NULL,
    completed_at TEXT,
    posts_ingested INTEGER DEFAULT 0,
    posts_filtered INTEGER DEFAULT 0,
    posts_enriched INTEGER DEFAULT 0,
    clusters_found INTEGER DEFAULT 0,
    total_cost_usd REAL DEFAULT 0.0
);
"""


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


class Database:
    """SQLite database for pipeline storage."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._db_path))
        self._conn.row_factory = sqlite3.Row
        # FK constraints are OFF by default in SQLite — enable them per-connection
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._init_schema()
        logger.info("database_initialized", path=str(self._db_path))

    def _init_schema(self) -> None:
        self._conn.executescript(_SCHEMA)
        self._migrate_schema()
        self._conn.commit()

    def _migrate_schema(self) -> None:
        """Add columns introduced after initial schema creation."""
        existing = {row[1] for row in self._conn.execute("PRAGMA table_info(event_clusters)").fetchall()}
        if "entity_list" not in existing:
            self._conn.execute("ALTER TABLE event_clusters ADD COLUMN entity_list TEXT DEFAULT '[]'")
        if "unique_author_count" not in existing:
            self._conn.execute("ALTER TABLE event_clusters ADD COLUMN unique_author_count INTEGER DEFAULT 0")
        if "confidence_score" not in existing:
            self._conn.execute("ALTER TABLE event_clusters ADD COLUMN confidence_score REAL DEFAULT 0.0")

    def close(self) -> None:
        self._conn.close()

    # ── Posts ────────────────────────────────────────────────────────────

    def upsert_post(self, post: BlueskyPost) -> bool:
        """Insert a post if it doesn't exist (dedup by URI). Returns True if inserted.

        Uses INSERT OR IGNORE — safe because posts table has no child FK references
        pointing at it with ON DELETE CASCADE, and we genuinely want to skip duplicates
        rather than update existing rows.
        """
        sql = """
            INSERT OR IGNORE INTO posts
            (uri, cid, text, author_did, author_handle, author_display_name,
             created_at, like_count, repost_count, reply_count,
             langs, labels, indexed_at, embed_urls, ingested_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        cursor = self._conn.execute(
            sql,
            (
                post.uri,
                post.cid,
                post.text,
                post.author_did,
                post.author_handle,
                post.author_display_name,
                post.created_at.isoformat(),
                post.like_count,
                post.repost_count,
                post.reply_count,
                json.dumps(post.langs),
                json.dumps(post.labels),
                post.indexed_at.isoformat() if post.indexed_at else None,
                json.dumps(post.embed_urls),
                _now_iso(),
            ),
        )
        # Don't commit here — caller or batch method manages the transaction
        return cursor.rowcount > 0

    def upsert_posts(self, posts: list[BlueskyPost]) -> int:
        """Batch upsert posts in a single transaction. Returns count of newly inserted."""
        with self._conn:  # single transaction — atomic, one fsync
            inserted = sum(1 for p in posts if self.upsert_post(p))
        logger.info("posts_upserted", total=len(posts), new=inserted)
        return inserted

    def get_all_posts(self) -> list[BlueskyPost]:
        """Retrieve all posts from the database."""
        rows = self._conn.execute("SELECT * FROM posts ORDER BY created_at DESC").fetchall()
        return [self._row_to_post(row) for row in rows]

    def get_post_count(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) as cnt FROM posts").fetchone()
        return row["cnt"]

    def _row_to_post(self, row: sqlite3.Row) -> BlueskyPost:
        return BlueskyPost(
            uri=row["uri"],
            cid=row["cid"],
            text=row["text"],
            author_did=row["author_did"],
            author_handle=row["author_handle"],
            author_display_name=row["author_display_name"],
            created_at=row["created_at"],
            like_count=row["like_count"],
            repost_count=row["repost_count"],
            reply_count=row["reply_count"],
            langs=json.loads(row["langs"]),
            labels=json.loads(row["labels"]),
            indexed_at=row["indexed_at"],
            embed_urls=json.loads(row["embed_urls"]),
        )

    # ── Authors ──────────────────────────────────────────────────────────

    def upsert_author(self, profile: AuthorProfile) -> None:
        """Upsert an author profile using ON CONFLICT DO UPDATE.

        ON CONFLICT DO UPDATE is an in-place update (no delete+reinsert),
        so it cannot trigger ON DELETE CASCADE on child tables like author_scores.
        """
        sql = """
            INSERT INTO authors
            (did, handle, display_name, description, followers_count,
             follows_count, posts_count, created_at, labels,
             associated_feedgens, associated_lists, associated_starter_packs, fetched_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(did) DO UPDATE SET
                handle=excluded.handle,
                display_name=excluded.display_name,
                description=excluded.description,
                followers_count=excluded.followers_count,
                follows_count=excluded.follows_count,
                posts_count=excluded.posts_count,
                created_at=excluded.created_at,
                labels=excluded.labels,
                associated_feedgens=excluded.associated_feedgens,
                associated_lists=excluded.associated_lists,
                associated_starter_packs=excluded.associated_starter_packs,
                fetched_at=excluded.fetched_at
        """
        self._conn.execute(
            sql,
            (
                profile.did,
                profile.handle,
                profile.display_name,
                profile.description,
                profile.followers_count,
                profile.follows_count,
                profile.posts_count,
                profile.created_at.isoformat() if profile.created_at else None,
                json.dumps(profile.labels),
                profile.associated_feedgens,
                profile.associated_lists,
                profile.associated_starter_packs,
                _now_iso(),
            ),
        )

    def upsert_authors(self, profiles: list[AuthorProfile]) -> None:
        """Batch upsert author profiles in a single transaction."""
        with self._conn:
            for p in profiles:
                self.upsert_author(p)
        logger.info("authors_upserted", count=len(profiles))

    # ── Author Scores ────────────────────────────────────────────────────

    def upsert_author_score(self, score: AuthorReliabilityScore) -> None:
        sql = """
            INSERT INTO author_scores
            (author_did, score, feature_breakdown, passes_threshold, scored_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(author_did) DO UPDATE SET
                score=excluded.score,
                feature_breakdown=excluded.feature_breakdown,
                passes_threshold=excluded.passes_threshold,
                scored_at=excluded.scored_at
        """
        with self._conn:
            self._conn.execute(
                sql,
                (
                    score.author_did,
                    score.score,
                    json.dumps(score.feature_breakdown),
                    int(score.passes_threshold),
                    _now_iso(),
                ),
            )

    # ── Enrichments ──────────────────────────────────────────────────────

    def upsert_enrichment(self, post_uri: str, enrichment: PostEnrichment) -> None:
        sql = """
            INSERT INTO enrichments
            (post_uri, entities, claims, classification, enriched_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(post_uri) DO UPDATE SET
                entities=excluded.entities,
                claims=excluded.claims,
                classification=excluded.classification,
                enriched_at=excluded.enriched_at
        """
        with self._conn:
            self._conn.execute(
                sql,
                (
                    post_uri,
                    json.dumps([e.model_dump() for e in enrichment.entities]),
                    json.dumps([c.model_dump() for c in enrichment.claims]),
                    json.dumps(enrichment.classification.model_dump()),
                    _now_iso(),
                ),
            )

    # ── Event Clusters ───────────────────────────────────────────────────

    def upsert_cluster(self, cluster: EventCluster) -> None:
        sql = """
            INSERT INTO event_clusters
            (cluster_id, post_uris, summary, entity_list, unique_author_count,
             corroboration_score, escalation_trajectory, confidence_score,
             temporal_start, temporal_end, detected_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(cluster_id) DO UPDATE SET
                post_uris=excluded.post_uris,
                summary=excluded.summary,
                entity_list=excluded.entity_list,
                unique_author_count=excluded.unique_author_count,
                corroboration_score=excluded.corroboration_score,
                escalation_trajectory=excluded.escalation_trajectory,
                confidence_score=excluded.confidence_score,
                temporal_start=excluded.temporal_start,
                temporal_end=excluded.temporal_end,
                detected_at=excluded.detected_at
        """
        with self._conn:
            self._conn.execute(
                sql,
                (
                    cluster.cluster_id,
                    json.dumps(cluster.post_uris),
                    cluster.summary,
                    json.dumps(cluster.entity_list),
                    cluster.unique_author_count,
                    cluster.corroboration_score,
                    cluster.escalation_trajectory,
                    cluster.confidence_score,
                    cluster.temporal_start.isoformat() if cluster.temporal_start else None,
                    cluster.temporal_end.isoformat() if cluster.temporal_end else None,
                    _now_iso(),
                ),
            )

    # ── Relevance Scores ─────────────────────────────────────────────────

    def insert_relevance(self, relevance: TotalEnergiesRelevance) -> None:
        sql = """
            INSERT INTO relevance_scores
            (target_type, target_id, matched_concern, cosine_similarity, concern_description, scored_at)
            VALUES (?, ?, ?, ?, ?, ?)
        """
        with self._conn:
            self._conn.execute(
                sql,
                (
                    relevance.target_type,
                    relevance.target_id,
                    relevance.matched_concern,
                    relevance.cosine_similarity,
                    relevance.concern_description,
                    _now_iso(),
                ),
            )

    # ── Pipeline Runs ────────────────────────────────────────────────────

    def insert_run(self, run: PipelineRunMetadata) -> None:
        sql = """
            INSERT INTO pipeline_runs
            (run_id, started_at, completed_at, posts_ingested, posts_filtered,
             posts_enriched, clusters_found, total_cost_usd)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
                completed_at=excluded.completed_at,
                posts_ingested=excluded.posts_ingested,
                posts_filtered=excluded.posts_filtered,
                posts_enriched=excluded.posts_enriched,
                clusters_found=excluded.clusters_found,
                total_cost_usd=excluded.total_cost_usd
        """
        with self._conn:
            self._conn.execute(
                sql,
                (
                    run.run_id,
                    run.started_at.isoformat(),
                    run.completed_at.isoformat() if run.completed_at else None,
                    run.posts_ingested,
                    run.posts_filtered,
                    run.posts_enriched,
                    run.clusters_found,
                    run.total_cost_usd,
                ),
            )

    def get_latest_run(self) -> PipelineRunMetadata | None:
        row = self._conn.execute("SELECT * FROM pipeline_runs ORDER BY started_at DESC LIMIT 1").fetchone()
        if not row:
            return None
        return PipelineRunMetadata(
            run_id=row["run_id"],
            started_at=row["started_at"],
            completed_at=row["completed_at"],
            posts_ingested=row["posts_ingested"],
            posts_filtered=row["posts_filtered"],
            posts_enriched=row["posts_enriched"],
            clusters_found=row["clusters_found"],
            total_cost_usd=row["total_cost_usd"],
        )
