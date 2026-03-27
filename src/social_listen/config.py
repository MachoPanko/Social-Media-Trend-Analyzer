"""Application configuration loaded from environment variables and .env file."""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# ── Domain allowlist (high-confidence news outlets) ──────────────────────────
TRUSTED_DOMAINS: list[str] = [
    "reuters.com",
    "bbc.co.uk",
    "aljazeera.com",
    "apnews.com",
    "ft.com",
    "bloomberg.com",
    "crisisgroup.org",
    "iiss.org",
    "middleeasteye.net",
    "iranintl.com",
    "nytimes.com",
    "theguardian.com",
    "washingtonpost.com",
    "economist.com",
    "foreignpolicy.com",
]


class Settings(BaseSettings):
    """Pipeline settings loaded from .env / environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── Bluesky credentials ──────────────────────────────────────────────
    bluesky_handle: str = ""
    bluesky_app_password: str = ""

    # ── OpenAI ───────────────────────────────────────────────────────────
    openai_api_key: str = ""
    openai_extraction_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"

    # ── Ingestion ────────────────────────────────────────────────────────
    # 200 posts is enough for a walking skeleton while staying well within API rate limits
    max_posts_per_run: int = 200
    # en=English, fa=Farsi, ar=Arabic — primary languages for Iran-conflict OSINT
    search_languages: list[str] = Field(default_factory=lambda: ["en", "fa", "ar"])

    # ── Filtering thresholds ─────────────────────────────────────────────
    # 15 chars drops ultra-short noise ("lol", "ok") while keeping concise intel notes
    min_text_length: int = 15
    # 0.3 is conservative — keeps ~70% of authors; tune upward as data quality improves
    author_score_threshold: float = 0.3
    # 0.9 Jaccard similarity — collapses near-exact copypastes without merging related posts
    near_duplicate_threshold: float = 0.9

    # ── Storage ──────────────────────────────────────────────────────────
    db_path: Path = Path("data/social_listen.db")

    # ── Clustering ───────────────────────────────────────────────────────
    # 3 = minimum posts to form a cluster; lower catches small events, higher reduces noise
    hdbscan_min_cluster_size: int = 3


def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
