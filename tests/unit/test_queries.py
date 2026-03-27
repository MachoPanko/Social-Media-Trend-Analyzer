"""Unit tests for ingestion query builder."""

import json
from pathlib import Path

from social_listen.config import TRUSTED_DOMAINS, Settings
from social_listen.ingestion.queries import SearchQuery, build_queries

OUTPUTS_DIR = Path(__file__).resolve().parent.parent / "outputs"


class TestBuildQueries:
    """Tests for build_queries()."""

    def test_returns_nonempty_list(self) -> None:
        queries = build_queries(Settings())
        assert len(queries) > 0

    def test_all_items_are_search_query(self) -> None:
        queries = build_queries(Settings())
        assert all(isinstance(q, SearchQuery) for q in queries)

    def test_every_query_has_q_and_lang(self) -> None:
        queries = build_queries(Settings())
        for q in queries:
            assert q.q, "Every query must have a non-empty search term"
            assert q.lang, "Every query must have a language"

    def test_themed_groups_cover_all_languages(self) -> None:
        settings = Settings()
        queries = build_queries(settings)
        themed = [q for q in queries if q.group != "domain"]
        langs_seen = {q.lang for q in themed}
        assert langs_seen == set(settings.search_languages)

    def test_domain_lane_uses_trusted_domains(self) -> None:
        queries = build_queries(Settings())
        domain_queries = [q for q in queries if q.group == "domain"]
        domains_queried = {q.domain for q in domain_queries}
        assert domains_queried == set(TRUSTED_DOMAINS)

    def test_domain_lane_is_english_only(self) -> None:
        queries = build_queries(Settings())
        domain_queries = [q for q in queries if q.group == "domain"]
        assert all(q.lang == "en" for q in domain_queries)

    def test_themed_queries_have_no_domain(self) -> None:
        queries = build_queries(Settings())
        themed = [q for q in queries if q.group != "domain"]
        assert all(q.domain is None for q in themed)

    def test_all_five_groups_present(self) -> None:
        queries = build_queries(Settings())
        groups = {q.group for q in queries}
        assert {"military", "energy", "sanctions", "proxy", "market"}.issubset(groups)

    def test_custom_languages_respected(self) -> None:
        settings = Settings(search_languages=["en"])
        queries = build_queries(settings)
        themed = [q for q in queries if q.group != "domain"]
        assert all(q.lang == "en" for q in themed)

    def test_query_count_is_deterministic(self) -> None:
        """Same settings → same count, no randomness."""
        s = Settings()
        assert len(build_queries(s)) == len(build_queries(s))

    def test_snapshot_queries_to_outputs(self) -> None:
        """Dump full query list to tests/outputs/ for inspection."""
        queries = build_queries(Settings())
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        payload = [{"q": q.q, "lang": q.lang, "domain": q.domain, "group": q.group} for q in queries]
        out = OUTPUTS_DIR / "query_builder_output.json"
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        assert out.exists()
        assert len(payload) == len(queries)
