"""Streamlit dashboard — CCTV-style grid intelligence briefing.

Single-page grid overview of all analysis panels. Click any tile to
drill into full detail. Designed for non-technical decision-makers.
"""

from __future__ import annotations

import io
import json
import math
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import streamlit as st  # ty: ignore[import]

# ── Concern vector labels & descriptions ─────────────────────────────────────

CONCERN_LABELS: dict[str, str] = {
    "hormuz_shipping": "Strait of Hormuz Shipping",
    "oil_price_volatility": "Oil & Gas Price Volatility",
    "sanctions_risk": "Sanctions & Trade Risk",
    "personnel_safety": "Personnel & Facility Safety",
    "gas_supply_stability": "LNG & Gas Supply Stability",
    "proxy_conflict_spread": "Proxy Conflict Expansion",
    "nuclear_escalation": "Nuclear Escalation Risk",
}

CONCERN_DESCRIPTIONS: dict[str, str] = {
    "hormuz_shipping": (
        "Risk of disruption to LNG and oil tanker routes through the "
        "Strait of Hormuz — naval mines, vessel seizures, GPS jamming."
    ),
    "oil_price_volatility": (
        "Sudden energy price spikes driven by Gulf military escalation "
        "or supply disruptions."
    ),
    "sanctions_risk": (
        "Changes in sanctions on Iran, Russia, or Gulf states that "
        "could affect energy trade and export licensing."
    ),
    "personnel_safety": (
        "Threats to workers and facilities in the Middle East from "
        "missile strikes, drone attacks, or ground operations."
    ),
    "gas_supply_stability": (
        "Disruption to LNG supply from Qatar and the Gulf — damage "
        "to gas fields, export terminals, or pipelines."
    ),
    "proxy_conflict_spread": (
        "Expansion of proxy warfare by Iran-backed groups (Hezbollah, "
        "Houthis, Iraqi militias) threatening Gulf states or shipping."
    ),
    "nuclear_escalation": (
        "Escalation involving nuclear facilities, enrichment programmes, "
        "or nuclear threats by any regional state actor."
    ),
}

TRAJECTORY_CONFIG: dict[str, dict[str, str]] = {
    "rising": {"label": "Escalating", "colour": "#e74c3c", "icon": "🔴"},
    "stable": {"label": "Stable", "colour": "#f39c12", "icon": "🟡"},
    "declining": {"label": "De-escalating", "colour": "#27ae60", "icon": "🟢"},
}

OUTPUT_PATH = Path("data/outputs/pipeline_output.json")

# Panel definitions for the CCTV grid
PANELS = [
    {
        "id": "events",
        "icon": "📡",
        "title": "Detected Events",
        "subtitle": "Event intelligence feed",
        "desc": "AI-detected events from social media, grouped by topic. Colour-coded by trend.",
        "tech": "UMAP dimensionality reduction + HDBSCAN density clustering on AI embeddings.",
        "colour": "#3498db",
    },
    {
        "id": "actors",
        "icon": "🎭",
        "title": "Key Actors",
        "subtitle": "Who is doing what to whom",
        "desc": "The most prominent actors and their targets extracted from all intelligence posts.",
        "tech": "Named entity extraction + actor-action-target triple mining via LLM.",
        "colour": "#9b59b6",
    },
    {
        "id": "patterns",
        "icon": "🔍",
        "title": "Recurring Patterns",
        "subtitle": "Hidden correlations in the data",
        "desc": '"When X appears, Y tends to follow" — patterns humans miss when reading individually.',
        "tech": "FP-Growth association rule mining on enrichment features.",
        "colour": "#1abc9c",
    },
    {
        "id": "warnings",
        "icon": "⚡",
        "title": "Early Warnings",
        "subtitle": "Leading indicators before escalation",
        "desc": "Entities whose mentions spike before major escalation events — predictive signals.",
        "tech": "Temporal lag analysis + precision scoring on entity mention timeseries.",
        "colour": "#e74c3c",
    },
    {
        "id": "relationships",
        "icon": "🔗",
        "title": "Entity Links",
        "subtitle": "Frequently co-mentioned entities",
        "desc": "Which people, countries, and organisations keep appearing together in reports.",
        "tech": "Entity co-occurrence network with edge-weight aggregation across posts.",
        "colour": "#e67e22",
    },
    {
        "id": "risk_overview",
        "icon": "🛡️",
        "title": "Risk Overview",
        "subtitle": "Business risk heat-map",
        "desc": "Which TotalEnergies risk areas are most active right now, ranked by severity.",
        "tech": "AI semantic similarity scoring against predefined risk vectors.",
        "colour": "#e74c3c",
    },
]


# ── Helpers ──────────────────────────────────────────────────────────────────


def _load_data() -> dict:
    if not OUTPUT_PATH.exists():
        st.error(
            "No pipeline data found. Run the pipeline first:\n\n"
            "```\nuv run python scripts/run_pipeline.py\n```"
        )
        st.stop()
    return json.loads(OUTPUT_PATH.read_text())


def _fmt_date(iso: str | None) -> str:
    if not iso:
        return "—"
    try:
        return datetime.fromisoformat(iso).strftime("%b %d, %Y %H:%M UTC")
    except (ValueError, TypeError):
        return "—"


def _fmt_date_short(iso: str | None) -> str:
    if not iso:
        return "—"
    try:
        return datetime.fromisoformat(iso).strftime("%b %d")
    except (ValueError, TypeError):
        return "—"


def _score_to_level(score: float) -> tuple[str, str]:
    if score >= 0.6:
        return "High", "#e74c3c"
    if score >= 0.45:
        return "Moderate", "#f39c12"
    return "Low", "#27ae60"


def _pct(val: float) -> str:
    return f"{val * 100:.0f}%"


def _confidence_label(score: float) -> str:
    if score >= 0.7:
        return "High confidence"
    if score >= 0.5:
        return "Moderate confidence"
    return "Low confidence"


def _corroboration_label(score: float) -> str:
    if score >= 0.7:
        return "Well-verified (multiple independent sources)"
    if score >= 0.4:
        return "Partially verified (some independent sources)"
    return "Weakly verified (limited sources)"


def _humanize_rule_items(raw: str) -> str:
    if not raw:
        return "unknown"
    parts = [p.strip() for p in raw.split(",")]
    labels = []
    for part in parts:
        if ":" in part:
            prefix, value = part.split(":", 1)
            prefix = prefix.strip().lower()
            value = value.strip()
            if prefix == "entity":
                labels.append(value)
            elif prefix == "urgency":
                labels.append(f"{value} news")
            elif prefix == "content":
                labels.append(value.replace("_", " "))
            elif prefix == "escalation":
                labels.append(f"{value} tone")
            elif prefix == "source_quality":
                labels.append(value.replace("_", " "))
            else:
                labels.append(value)
        else:
            labels.append(part)
    return " + ".join(labels)


def _compute_concern_scores(clusters: list[dict]) -> dict[str, float]:
    """Top-quartile weighted average with calibration boost.

    Instead of averaging across ALL clusters (which dilutes scores when
    most events are unrelated), we take the top-quartile of scores per
    concern, weight by confidence, then apply a power calibration so
    the display range better reflects real risk intensity.
    """
    concern_data: dict[str, list[tuple[float, float]]] = {}
    for cluster in clusters:
        conf = cluster.get("confidence", 0.5)
        for rel in cluster.get("relevance", []):
            k = rel["concern"]
            concern_data.setdefault(k, []).append((rel["score"], conf))

    result: dict[str, float] = {}
    for k, pairs in concern_data.items():
        pairs_sorted = sorted(pairs, key=lambda x: x[0], reverse=True)
        top_n = max(3, len(pairs_sorted) // 4)
        top_pairs = pairs_sorted[:top_n]
        total = sum(s * w for s, w in top_pairs)
        weight_sum = sum(w for _, w in top_pairs)
        raw_avg = total / weight_sum if weight_sum > 0 else 0.0
        result[k] = raw_avg ** 0.65
    return result


def _get_top_concern(data: dict) -> tuple[str, str, float]:
    clusters = data.get("clusters", [])
    if not clusters:
        return "No data", "#999", 0.0
    scores = _compute_concern_scores(clusters)
    if not scores:
        return "No data", "#999", 0.0
    best_key = max(scores, key=scores.get)  # type: ignore[arg-type]
    best_score = scores[best_key]
    label = CONCERN_LABELS.get(best_key, best_key)
    _, colour = _score_to_level(best_score)
    return label, colour, best_score


# ── CSS ──────────────────────────────────────────────────────────────────────

_CSS = """
<style>
/* ── Kill Streamlit's white header / toolbar / deploy bar ── */
header[data-testid="stHeader"] { display: none !important; }
#MainMenu { visibility: hidden !important; }
footer { visibility: hidden !important; }
[data-testid="stToolbar"] { display: none !important; }
[data-testid="stDecoration"] { display: none !important; }
.block-container { padding-top: 1rem !important; }

/* ── Grid tile card ── */
.grid-tile {
    border: 1px solid #e0e0e0;
    border-radius: 14px;
    padding: 1.2rem 1.3rem;
    background: linear-gradient(135deg, #fafafa 0%, #ffffff 100%);
    min-height: 190px;
    transition: box-shadow 0.2s, transform 0.15s;
    position: relative;
    pointer-events: none;
}
.grid-tile .tile-icon { font-size: 1.8rem; margin-bottom: 0.3rem; }
.grid-tile .tile-title { font-size: 1.05rem; font-weight: 700; margin: 0.2rem 0 0.1rem 0; }
.grid-tile .tile-subtitle { font-size: 0.78rem; color: #888; margin-bottom: 0.5rem; }
.grid-tile .tile-stat { font-size: 1.4rem; font-weight: 700; margin: 0.3rem 0 0.1rem 0; }
.grid-tile .tile-stat-label { font-size: 0.78rem; color: #666; }
.grid-tile .tile-accent {
    position: absolute; top: 0; left: 0; width: 100%; height: 5px;
    border-radius: 14px 14px 0 0;
}

/* ── Overlay button on card: target the element-container holding the
   button that immediately follows the element-container holding the card ── */
[data-testid="stElementContainer"]:has(.grid-tile) + [data-testid="stElementContainer"] {
    margin-top: -240px;
    position: relative;
    z-index: 5;
    height: 240px;
}
[data-testid="stElementContainer"]:has(.grid-tile) + [data-testid="stElementContainer"] button {
    height: 240px !important;
    width: 100% !important;
    background: transparent !important;
    border: none !important;
    color: transparent !important;
    cursor: pointer !important;
    box-shadow: none !important;
    outline: none !important;
    padding: 0 !important;
}
[data-testid="stElementContainer"]:has(.grid-tile) + [data-testid="stElementContainer"] button:hover,
[data-testid="stElementContainer"]:has(.grid-tile) + [data-testid="stElementContainer"] button:focus,
[data-testid="stElementContainer"]:has(.grid-tile) + [data-testid="stElementContainer"] button:active {
    background: transparent !important;
    border: none !important;
    color: transparent !important;
    box-shadow: none !important;
    outline: none !important;
}
/* Hover effect via the parent column: when hovering over the button area, highlight the card */
[data-testid="stElementContainer"]:has(.grid-tile) + [data-testid="stElementContainer"]:hover ~ [data-testid="stElementContainer"] .grid-tile,
[data-testid="column"]:hover .grid-tile {
    box-shadow: 0 6px 24px rgba(0,0,0,0.12);
    transform: translateY(-3px);
    border-color: #ccc;
}
[data-testid="column"]:hover .grid-tile .tile-cta {
    filter: brightness(0.92);
}

/* ── Event cards ── */
.event-card {
    border: 1px solid #e0e0e0;
    border-radius: 12px;
    padding: 1.2rem 1.3rem;
    margin-bottom: 1rem;
    background: linear-gradient(135deg, #fafafa 0%, #ffffff 100%);
    transition: box-shadow 0.15s;
}
.event-card:hover {
    box-shadow: 0 2px 12px rgba(0,0,0,0.06);
}
.metric-badge {
    display: inline-block;
    padding: 0.25rem 0.6rem;
    border-radius: 12px;
    font-size: 0.82rem;
    font-weight: 600;
    margin-right: 0.35rem;
    color: white;
}
.concern-bar {
    height: 22px;
    border-radius: 6px;
    margin-bottom: 4px;
}
.section-help {
    color: #666;
    font-size: 0.9rem;
    margin-bottom: 1rem;
}
</style>
"""


# ── Main ─────────────────────────────────────────────────────────────────────


def main() -> None:
    st.set_page_config(
        page_title="Iran Conflict — Intelligence Briefing",
        page_icon="🌍",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(_CSS, unsafe_allow_html=True)

    if "active_panel" not in st.session_state:
        st.session_state.active_panel = None

    data = _load_data()

    if st.session_state.active_panel is None:
        _render_grid_overview(data)
    else:
        _render_detail_view(data, st.session_state.active_panel)


# ── Grid Overview (home page) ────────────────────────────────────────────────


def _render_grid_overview(data: dict) -> None:
    st.title("🌍 Iran Conflict — Intelligence Briefing")
    st.markdown(
        '<p class="section-help">'
        "Your AI-powered intelligence command centre. We've analysed thousands of "
        "social media signals and distilled them into actionable insights — so you "
        "don't have to. Click any panel to dive deeper."
        "</p>",
        unsafe_allow_html=True,
    )

    clusters = data.get("clusters", [])
    rising = sum(1 for c in clusters if c.get("trajectory") == "rising")
    stable = sum(1 for c in clusters if c.get("trajectory") == "stable")
    declining = sum(1 for c in clusters if c.get("trajectory") == "declining")

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Events Detected", len(clusters))
    k2.metric("Posts Analysed", data.get("posts_enriched", 0))
    k3.metric("🔴 Escalating", rising)
    k4.metric("🟡 Stable", stable)
    k5.metric("🟢 De-escalating", declining)
    st.caption(f"Last updated: {_fmt_date(data.get('started_at'))}")
    st.divider()

    _render_tile_grid(data)

    st.divider()
    _render_methodology(data)


def _render_tile_grid(data: dict) -> None:
    tile_stats = _compute_tile_stats(data)

    row1 = st.columns(3, gap="medium")
    row2 = st.columns(3, gap="medium")
    rows = [row1, row2]

    for idx, panel in enumerate(PANELS):
        col = rows[idx // 3][idx % 3]
        stat_value, stat_label = tile_stats.get(panel["id"], ("—", ""))
        with col:
            st.markdown(
                f"""<div class="grid-tile">
                <div class="tile-accent" style="background: linear-gradient(90deg, {panel['colour']}, {panel['colour']}88);"></div>
                <div class="tile-icon">{panel['icon']}</div>
                <div class="tile-title">{panel['title']}</div>
                <div class="tile-subtitle">{panel['subtitle']}</div>
                <div class="tile-stat" style="color: {panel['colour']};">{stat_value}</div>
                <div class="tile-stat-label">{stat_label}</div>
                <div style="margin-top:0.6rem;font-size:0.78rem;color:#999;line-height:1.4;">{panel['desc']}</div>
                <div style="margin-top:0.8rem;padding:6px 0;text-align:center;border-radius:8px;font-size:0.82rem;font-weight:600;color:{panel['colour']};background:{panel['colour']}11;border:1px solid {panel['colour']}33;letter-spacing:0.02em;">Explore {panel['title']} →</div>
                </div>""",
                unsafe_allow_html=True,
            )
            if st.button(
                f"Explore {panel['title']}",
                key=f"btn_{panel['id']}",
                use_container_width=True,
            ):
                st.session_state.active_panel = panel["id"]
                st.rerun()


def _compute_tile_stats(data: dict) -> dict[str, tuple[str, str]]:
    clusters = data.get("clusters", [])
    actor_network = data.get("actor_network", [])
    entity_network = data.get("entity_network", [])
    rules = data.get("association_rules", [])
    precursors = data.get("precursors", [])

    stats: dict[str, tuple[str, str]] = {}

    top_label, _, top_score = _get_top_concern(data)
    stats["risk_overview"] = (_pct(top_score), f"Top risk: {top_label}")

    rising = sum(1 for c in clusters if c.get("trajectory") == "rising")
    stats["events"] = (str(len(clusters)), f"events ({rising} escalating)")

    if actor_network:
        top = max(actor_network, key=lambda a: a.get("total_weight", 0))
        stats["actors"] = (
            f"{top.get('actor', '?')} → {top.get('target', '?')}",
            f"most prominent ({top.get('total_weight', 0)} mentions)",
        )
    else:
        stats["actors"] = ("—", "no data")

    if entity_network:
        top_e = max(entity_network, key=lambda e: e.get("weight", 0))
        stats["relationships"] = (
            f"{top_e.get('entity_a', '?')} — {top_e.get('entity_b', '?')}",
            f"strongest link ({top_e.get('weight', 0)} co-mentions)",
        )
    else:
        stats["relationships"] = ("—", "no data")

    stats["patterns"] = (str(len(rules)), "recurring patterns found")

    if precursors:
        best = max(precursors, key=lambda p: p.get("precision", 0))
        stats["warnings"] = (
            _pct(best.get("precision", 0)),
            f"accuracy — \"{best.get('entity', '?')}\" as leading signal",
        )
    else:
        stats["warnings"] = ("—", "insufficient data")

    return stats


# ── Detail View ──────────────────────────────────────────────────────────────


def _render_detail_view(data: dict, panel_id: str) -> None:
    if st.button("← Back to Overview", key="back_btn"):
        st.session_state.active_panel = None
        st.rerun()

    panel = next((p for p in PANELS if p["id"] == panel_id), None)
    if panel:
        st.title(f"{panel['icon']} {panel['title']}")
        st.markdown(
            f'<p class="section-help">{panel["desc"]}</p>',
            unsafe_allow_html=True,
        )
        with st.expander("🔬 How this analysis works"):
            st.markdown(panel["tech"])

    renderers: dict[str, object] = {
        "risk_overview": _detail_risk_overview,
        "events": _detail_events,
        "actors": _detail_actors,
        "relationships": _detail_relationships,
        "patterns": _detail_patterns,
        "warnings": _detail_warnings,
    }
    renderer = renderers.get(panel_id)
    if renderer:
        renderer(data)  # type: ignore[operator]
    else:
        st.warning("Unknown panel.")


# ── Detail: Risk Overview ────────────────────────────────────────────────────


def _detail_risk_overview(data: dict) -> None:
    clusters = data.get("clusters", [])
    if not clusters:
        st.info("No events detected in the latest pipeline run.")
        return

    concern_scores = _compute_concern_scores(clusters)
    sorted_concerns = sorted(concern_scores.items(), key=lambda x: x[1], reverse=True)

    for concern_key, avg_score in sorted_concerns:
        label = CONCERN_LABELS.get(concern_key, concern_key)
        level, colour = _score_to_level(avg_score)
        desc = CONCERN_DESCRIPTIONS.get(concern_key, "")

        col_label, col_bar, col_level = st.columns([3, 6, 2])
        with col_label:
            st.markdown(f"**{label}**")
        with col_bar:
            pct_width = max(5, int(avg_score * 100))
            st.markdown(
                f'<div class="concern-bar" style="width: {pct_width}%; '
                f'background: {colour};"></div>',
                unsafe_allow_html=True,
            )
        with col_level:
            st.markdown(
                f'<span class="metric-badge" style="background: {colour};">'
                f"{level} ({_pct(avg_score)})</span>",
                unsafe_allow_html=True,
            )
        if desc:
            st.caption(f"  _{desc}_")

    with st.expander("ℹ️ How is this calculated?"):
        st.markdown(
            "Each detected event is scored against predefined risk categories "
            "using AI semantic similarity. The bars show the **weighted average** "
            "across all events — higher-confidence events contribute more. "
            "A score above 60% means multiple verified events are strongly "
            "relevant to that risk."
        )


# ── Detail: Events ───────────────────────────────────────────────────────────


def _detail_events(data: dict) -> None:
    clusters = data.get("clusters", [])
    if not clusters:
        st.info("No events detected.")
        return

    sorted_clusters = sorted(clusters, key=lambda c: c.get("confidence", 0), reverse=True)

    col_f1, col_f2, col_f3, _ = st.columns([2, 2, 2, 2])
    with col_f1:
        trajectory_filter = st.selectbox(
            "Filter by trend",
            ["All", "Escalating", "Stable", "De-escalating"],
            help="Show only events with a specific trend direction.",
        )
    with col_f2:
        confidence_filter = st.selectbox(
            "Minimum confidence",
            ["Any", "High (70%+)", "Moderate (50%+)"],
            help="Show only events above a certain confidence level.",
        )
    with col_f3:
        show_count = st.selectbox(
            "Show",
            ["Top 5", "Top 10", "All"],
            help="How many events to display.",
        )

    filtered = sorted_clusters
    if trajectory_filter != "All":
        traj_map = {"Escalating": "rising", "Stable": "stable", "De-escalating": "declining"}
        filtered = [c for c in filtered if c.get("trajectory") == traj_map.get(trajectory_filter)]
    if confidence_filter == "High (70%+)":
        filtered = [c for c in filtered if c.get("confidence", 0) >= 0.7]
    elif confidence_filter == "Moderate (50%+)":
        filtered = [c for c in filtered if c.get("confidence", 0) >= 0.5]

    limit = 5 if show_count == "Top 5" else 10 if show_count == "Top 10" else len(filtered)
    display = filtered[:limit]

    st.caption(f"Showing top {len(display)} of {len(sorted_clusters)} events, ranked by confidence")

    for rank, cluster in enumerate(display, 1):
        _render_event_card(cluster, rank)


def _render_event_card(cluster: dict, rank: int = 0) -> None:
    trajectory = cluster.get("trajectory", "stable")
    traj_cfg = TRAJECTORY_CONFIG.get(trajectory, TRAJECTORY_CONFIG["stable"])
    confidence = cluster.get("confidence", 0)
    corroboration = cluster.get("corroboration", 0)
    post_count = cluster.get("post_count", 0)
    summary = cluster.get("summary", "No summary available.")
    date_start = _fmt_date_short(cluster.get("temporal_start"))
    date_end = _fmt_date_short(cluster.get("temporal_end"))

    conf_label = _confidence_label(confidence)
    corrob_label = _corroboration_label(corroboration)

    # Top 3 risk tags
    relevance = sorted(cluster.get("relevance", []), key=lambda r: r["score"], reverse=True)
    top_risks = relevance[:3]
    extra_risks = relevance[3:]
    risk_tags_html = ""
    for rel in top_risks:
        label = CONCERN_LABELS.get(rel["concern"], rel["concern"])
        _, colour = _score_to_level(rel["score"])
        risk_tags_html += (
            f'<span style="display:inline-block;padding:2px 8px;border-radius:10px;'
            f'font-size:0.72rem;font-weight:600;margin:2px 3px;'
            f'background:{colour}22;color:{colour};border:1px solid {colour}44;">'
            f'{label}</span>'
        )
    if extra_risks:
        risk_tags_html += (
            f'<span style="display:inline-block;padding:2px 8px;border-radius:10px;'
            f'font-size:0.72rem;color:#888;margin:2px 3px;">+{len(extra_risks)} more</span>'
        )

    # Entity tags (top 5)
    entities = cluster.get("entities", [])
    entity_tags_html = ""
    for ent in entities[:5]:
        entity_tags_html += (
            f'<span style="display:inline-block;padding:2px 8px;border-radius:10px;'
            f'font-size:0.72rem;font-weight:500;margin:2px 3px;'
            f'background:#f0f2f6;color:#333;border:1px solid #ddd;">'
            f'{ent}</span>'
        )
    if len(entities) > 5:
        entity_tags_html += (
            f'<span style="display:inline-block;padding:2px 8px;border-radius:10px;'
            f'font-size:0.72rem;color:#888;margin:2px 3px;">+{len(entities) - 5} more</span>'
        )

    rank_html = ""
    if rank > 0:
        rank_colour = "#e74c3c" if rank <= 3 else "#f39c12" if rank <= 5 else "#888"
        rank_html = (
            f'<span style="display:inline-flex;align-items:center;justify-content:center;'
            f'width:28px;height:28px;border-radius:50%;font-size:0.85rem;font-weight:700;'
            f'background:{rank_colour};color:white;margin-right:10px;flex-shrink:0;">'
            f'{rank}</span>'
        )

    st.markdown(
        f"""<div class="event-card">
        <div style="display: flex; align-items: flex-start;">
            {rank_html}
            <div style="flex: 1; min-width: 0;">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px;">
                    <div>
                        <span class="metric-badge" style="background: {traj_cfg['colour']};">{traj_cfg['icon']} {traj_cfg['label']}</span>
                        <span style="font-size:0.78rem;color:#666;margin-left:6px;">
                            {_pct(confidence)} confidence · {_pct(corroboration)} verified
                        </span>
                    </div>
                    <span style="font-size: 0.8rem; color: #888;">{date_start} — {date_end} · {post_count} posts</span>
                </div>
                <p style="margin: 0.5rem 0 0.5rem 0; font-size: 0.95rem; line-height: 1.5;">{summary}</p>
                <div style="margin-bottom: 4px;">{risk_tags_html}</div>
                <div>{entity_tags_html}</div>
            </div>
        </div>
        </div>""",
        unsafe_allow_html=True,
    )

    cluster_id = cluster.get("summary", "")[:30]
    with st.expander("View full details", key=f"evt_{rank}_{hash(cluster_id) % 10000}"):
        d1, d2 = st.columns(2)
        with d1:
            st.markdown("**All relevant risks:**")
            for rel in relevance:
                label = CONCERN_LABELS.get(rel["concern"], rel["concern"])
                level, colour = _score_to_level(rel["score"])
                st.markdown(
                    f'<span class="metric-badge" style="background: {colour}; '
                    f'font-size: 0.78rem;">{label}: {level} ({_pct(rel["score"])})</span>',
                    unsafe_allow_html=True,
                )
        with d2:
            st.markdown("**All entities mentioned:**")
            if entities:
                st.write(", ".join(entities))

        st.markdown("---")
        st.caption(
            f"**Confidence** ({_pct(confidence)}): {conf_label} — "
            "reliability based on source verification, recency, and volume."
        )
        st.caption(
            f"**Verification** ({_pct(corroboration)}): {corrob_label}"
        )


# ── Detail: Actors ───────────────────────────────────────────────────────────


def _detail_actors(data: dict) -> None:
    actor_network = data.get("actor_network", [])
    if not actor_network:
        st.info("No actor relationships detected.")
        return

    sorted_actors = sorted(actor_network, key=lambda a: a.get("total_weight", 0), reverse=True)

    # ── NetworkX graph ───────────────────────────────────────────────────
    st.subheader("Actor Network Graph")
    st.caption(
        "Node size = total mentions across all relationships.  "
        "Edge darkness & thickness = relationship strength.  "
        "Arrows point from actor → target."
    )

    _render_actor_graph(sorted_actors)

    st.divider()

    # ── Table listing ────────────────────────────────────────────────────
    st.subheader("All Actor Relationships")

    for rank, edge in enumerate(sorted_actors[:15], 1):
        actor = edge.get("actor", "Unknown")
        target = edge.get("target", "Unknown")
        actions = edge.get("actions", {})
        total = edge.get("total_weight", 0)

        sorted_actions = sorted(actions.items(), key=lambda x: x[1], reverse=True)
        top_verbs = [verb for verb, _ in sorted_actions[:3]]
        verb_str = ", ".join(top_verbs) if top_verbs else "interacted with"
        mention_word = "mention" if total == 1 else "mentions"

        # Colour by weight
        if total >= 10:
            badge_colour = "#e74c3c"
        elif total >= 5:
            badge_colour = "#f39c12"
        else:
            badge_colour = "#888"

        st.markdown(
            f'<span class="metric-badge" style="background:{badge_colour};'
            f'font-size:0.75rem;padding:2px 8px;">{total}</span> '
            f"**{actor}** → **{target}** — _{verb_str}_",
            unsafe_allow_html=True,
        )

    if len(sorted_actors) > 15:
        with st.expander(f"Show all {len(sorted_actors)} actor relationships"):
            for edge in sorted_actors[15:]:
                actor = edge.get("actor", "Unknown")
                target = edge.get("target", "Unknown")
                actions = edge.get("actions", {})
                total = edge.get("total_weight", 0)
                sorted_actions = sorted(actions.items(), key=lambda x: x[1], reverse=True)
                top_verbs = [verb for verb, _ in sorted_actions[:3]]
                verb_str = ", ".join(top_verbs) if top_verbs else "interacted with"
                st.markdown(
                    f'<span class="metric-badge" style="background:#888;'
                    f'font-size:0.75rem;padding:2px 8px;">{total}</span> '
                    f"**{actor}** → **{target}** — _{verb_str}_",
                    unsafe_allow_html=True,
                )

    with st.expander("ℹ️ What does this mean?"):
        st.markdown(
            "Our AI reads every post and extracts **who** is doing **what** "
            "to **whom**. For example, if 10 posts say 'Trump threatens Iran', "
            "that becomes **Trump → Iran** with action **threaten**. "
            "The mention count shows how prominently this relationship features. "
            "In the graph, thicker/darker arrows represent stronger relationships."
        )


def _render_actor_graph(sorted_actors: list[dict]) -> None:
    """Render a directed NetworkX graph of actor relationships."""
    G = nx.DiGraph()

    # Aggregate node weights (total mentions per actor/target)
    node_weights: dict[str, int] = {}
    for edge in sorted_actors:
        actor = edge.get("actor", "Unknown")
        target = edge.get("target", "Unknown")
        w = edge.get("total_weight", 1)
        node_weights[actor] = node_weights.get(actor, 0) + w
        node_weights[target] = node_weights.get(target, 0) + w

    # Only show top edges to keep graph readable
    display_edges = sorted_actors[:25]
    max_w = max(e.get("total_weight", 1) for e in display_edges)

    for edge in display_edges:
        actor = edge.get("actor", "Unknown")
        target = edge.get("target", "Unknown")
        w = edge.get("total_weight", 1)
        actions = edge.get("actions", {})
        top_verb = max(actions, key=actions.get) if actions else ""  # type: ignore[arg-type]
        G.add_edge(actor, target, weight=w, label=top_verb)

    if not G.nodes:
        return

    # Layout
    pos = nx.spring_layout(G, k=2.5 / math.sqrt(max(len(G.nodes), 1)), iterations=60, seed=42)

    # Node sizes proportional to total mention weight
    nodes = list(G.nodes)
    node_sizes = [300 + node_weights.get(n, 1) * 50 for n in nodes]

    # Node colours: top actors red, mid orange, rest grey-blue
    sorted_by_weight = sorted(nodes, key=lambda n: node_weights.get(n, 0), reverse=True)
    top3 = set(sorted_by_weight[:3])
    mid5 = set(sorted_by_weight[3:8])
    node_colours = []
    for n in nodes:
        if n in top3:
            node_colours.append("#e74c3c")
        elif n in mid5:
            node_colours.append("#f39c12")
        else:
            node_colours.append("#5dade2")

    # Edge widths & colours (darker = heavier)
    edges = list(G.edges(data=True))
    edge_widths = [0.5 + 4.0 * (d.get("weight", 1) / max_w) for _, _, d in edges]
    edge_alphas = [0.25 + 0.75 * (d.get("weight", 1) / max_w) for _, _, d in edges]
    edge_colours = [(0.2, 0.2, 0.2, a) for a in edge_alphas]

    fig, ax = plt.subplots(figsize=(12, 8), facecolor="#fafafa")
    ax.set_facecolor("#fafafa")

    # Draw edges
    nx.draw_networkx_edges(
        G, pos, ax=ax,
        edgelist=[(u, v) for u, v, _ in edges],
        width=edge_widths,
        edge_color=edge_colours,
        arrows=True,
        arrowsize=18,
        arrowstyle="-|>",
        connectionstyle="arc3,rad=0.08",
        min_source_margin=15,
        min_target_margin=15,
    )

    # Draw nodes
    nx.draw_networkx_nodes(
        G, pos, ax=ax,
        nodelist=nodes,
        node_size=node_sizes,
        node_color=node_colours,
        edgecolors="#ffffff",
        linewidths=2,
        alpha=0.92,
    )

    # Labels
    nx.draw_networkx_labels(
        G, pos, ax=ax,
        font_size=8,
        font_weight="bold",
        font_color="#222",
    )

    # Edge labels (top verb) — only for heavier edges
    edge_labels = {
        (u, v): d.get("label", "")
        for u, v, d in edges
        if d.get("weight", 0) >= max_w * 0.25
    }
    nx.draw_networkx_edge_labels(
        G, pos, ax=ax,
        edge_labels=edge_labels,
        font_size=7,
        font_color="#666",
        label_pos=0.35,
    )

    ax.axis("off")
    fig.tight_layout(pad=0.5)

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


# ── Detail: Relationships ────────────────────────────────────────────────────


def _detail_relationships(data: dict) -> None:
    entity_network = data.get("entity_network", [])
    if not entity_network:
        st.info("No entity relationships detected.")
        return

    sorted_edges = sorted(entity_network, key=lambda e: e.get("weight", 0), reverse=True)
    top_edges = sorted_edges[:15]
    max_weight = max(e.get("weight", 1) for e in top_edges) if top_edges else 1

    for edge in top_edges:
        entity_a = edge.get("entity_a", "")
        entity_b = edge.get("entity_b", "")
        weight = edge.get("weight", 0)
        bar_pct = max(5, int((weight / max_weight) * 100))

        col_pair, col_bar, col_count = st.columns([4, 5, 1])
        with col_pair:
            st.markdown(f"**{entity_a}** — **{entity_b}**")
        with col_bar:
            colour = "#3498db" if bar_pct < 50 else "#e67e22" if bar_pct < 80 else "#e74c3c"
            st.markdown(
                f'<div class="concern-bar" style="width: {bar_pct}%; '
                f'background: {colour};"></div>',
                unsafe_allow_html=True,
            )
        with col_count:
            st.caption(str(weight))

    if len(sorted_edges) > 15:
        with st.expander(f"Show all {len(sorted_edges)} entity pairs"):
            for edge in sorted_edges[15:]:
                st.markdown(
                    f"**{edge.get('entity_a', '')}** — "
                    f"**{edge.get('entity_b', '')}** ({edge.get('weight', 0)})"
                )

    with st.expander("ℹ️ What does this mean?"):
        st.markdown(
            "When two entities appear in the same post, they get linked. "
            "The more posts they co-appear in, the stronger the link. "
            "**Strong links reveal which actors and places are most "
            "intertwined in the current conflict.**"
        )


# ── Detail: Patterns ─────────────────────────────────────────────────────────


def _detail_patterns(data: dict) -> None:
    rules = data.get("association_rules", [])
    if not rules:
        st.info("Not enough data to detect patterns.")
        return

    sorted_rules = sorted(
        rules,
        key=lambda r: (r.get("confidence", 0), r.get("lift", 0)),
        reverse=True,
    )

    # ── Tier the patterns by confidence ──────────────────────────────────
    tiers: list[tuple[str, str, str, float, float]] = [
        ("🏆 Perfect Patterns", "These patterns hold **100% of the time** in our data — the strongest signals.", "#e74c3c", 1.0, 1.0),
        ("🔴 Very High Confidence (90%+)", "Patterns that occur **9 out of 10 times** — highly reliable.", "#e74c3c", 0.9, 0.99),
        ("🟠 High Confidence (70–90%)", "Patterns that occur **7–9 out of 10 times** — strong signals worth monitoring.", "#f39c12", 0.7, 0.89),
        ("🟡 Moderate Confidence (50–70%)", "Patterns that occur about **half the time** — weaker but still noteworthy.", "#f1c40f", 0.5, 0.69),
    ]

    # Top Patterns spotlight
    top_3 = sorted_rules[:3]
    st.subheader("⭐ Top 3 Patterns")
    st.caption("The strongest correlations detected across all intelligence posts.")
    for idx, rule in enumerate(top_3, 1):
        antecedents = _humanize_rule_items(rule.get("antecedents", ""))
        consequents = _humanize_rule_items(rule.get("consequents", ""))
        confidence = rule.get("confidence", 0)
        lift = rule.get("lift", 0)
        conf_colour = "#e74c3c" if confidence >= 0.9 else "#f39c12" if confidence >= 0.7 else "#f1c40f"

        st.markdown(
            f"""<div class="event-card" style="border-left: 4px solid {conf_colour};">
            <div style="display:flex;align-items:flex-start;gap:12px;">
                <span style="display:inline-flex;align-items:center;justify-content:center;
                    width:32px;height:32px;border-radius:50%;font-size:0.95rem;font-weight:700;
                    background:{conf_colour};color:white;flex-shrink:0;">{idx}</span>
                <div style="flex:1;">
                    <div style="font-size:0.95rem;line-height:1.5;">
                        When <strong>{antecedents}</strong> appear →
                        <strong>{consequents}</strong> typically follow
                    </div>
                    <div style="margin-top:6px;">
                        <span class="metric-badge" style="background:{conf_colour};">{_pct(confidence)} accuracy</span>
                        <span style="font-size:0.78rem;color:#666;margin-left:6px;">
                            {lift:.1f}× more likely than random chance
                        </span>
                    </div>
                </div>
            </div>
            </div>""",
            unsafe_allow_html=True,
        )

    st.divider()

    # Tiered sections
    for tier_title, tier_desc, tier_colour, tier_min, tier_max in tiers:
        tier_rules = [
            r for r in sorted_rules
            if tier_min <= r.get("confidence", 0) <= tier_max + 0.005
        ]
        if not tier_rules:
            continue

        st.subheader(tier_title)
        st.markdown(f'<p class="section-help">{tier_desc}</p>', unsafe_allow_html=True)
        st.caption(f"{len(tier_rules)} pattern{'s' if len(tier_rules) != 1 else ''} in this tier")

        for rule in tier_rules:
            antecedents = _humanize_rule_items(rule.get("antecedents", ""))
            consequents = _humanize_rule_items(rule.get("consequents", ""))
            confidence = rule.get("confidence", 0)
            lift = rule.get("lift", 0)
            support = rule.get("support", 0)

            col_main, col_stats = st.columns([7, 3])
            with col_main:
                st.markdown(
                    f"When **{antecedents}** appear → **{consequents}** typically follow"
                )
            with col_stats:
                st.markdown(
                    f'<span class="metric-badge" style="background:{tier_colour};'
                    f'font-size:0.75rem;">{_pct(confidence)}</span> '
                    f'<span style="font-size:0.78rem;color:#666;">'
                    f'{lift:.1f}× lift · {_pct(support)} support</span>',
                    unsafe_allow_html=True,
                )

    with st.expander("ℹ️ What does this mean?"):
        st.markdown(
            "The system finds items (entities, topics, urgency levels) that "
            "frequently appear together.\n\n"
            "- **Accuracy (confidence):** How often the pattern holds — "
            "100% means it was always true in our data.\n"
            "- **Lift:** How much more likely this pairing is compared to "
            "random chance. A lift of 4× means these items appear together "
            "4 times more often than you'd expect.\n"
            "- **Support:** What fraction of all posts contain this pattern.\n\n"
            "Patterns are grouped into tiers so you can focus on the most "
            "reliable signals first."
        )


# ── Detail: Early Warnings ───────────────────────────────────────────────────


def _detail_warnings(data: dict) -> None:
    precursors = data.get("precursors", [])
    if not precursors:
        st.info("Not enough historical data to detect precursor signals.")
        return

    entity_best: dict[str, dict] = {}
    for p in precursors:
        entity = p.get("entity", "")
        precision = p.get("precision", 0)
        if entity not in entity_best or precision > entity_best[entity].get("precision", 0):
            entity_best[entity] = p

    sorted_signals = sorted(
        entity_best.values(), key=lambda p: p.get("precision", 0), reverse=True
    )

    for signal in sorted_signals[:10]:
        entity = signal.get("entity", "")
        lag_hours = signal.get("lag_hours", 0)
        precision = signal.get("precision", 0)

        if lag_hours >= 72:
            time_str = f"{lag_hours // 24} days"
        elif lag_hours >= 24:
            time_str = f"{lag_hours // 24} day{'s' if lag_hours >= 48 else ''}"
        else:
            time_str = f"{lag_hours} hours"

        _, colour = _score_to_level(precision)
        st.markdown(
            f'<span class="metric-badge" style="background: {colour};">'
            f"{_pct(precision)} accurate</span> "
            f"Mentions of **{entity}** tend to spike **{time_str} before** "
            f"an escalation event.",
            unsafe_allow_html=True,
        )

    with st.expander("ℹ️ What does this mean?"):
        st.markdown(
            "The system analyses **timing patterns**. If mentions of an entity "
            "consistently increase before a major escalation, it becomes a "
            "**leading indicator** — like a weather front before a storm. "
            "The accuracy shows how reliably this pattern held."
        )


# ── Methodology (collapsed) ─────────────────────────────────────────────────


def _render_methodology(data: dict) -> None:
    with st.expander("📊 Methodology & Data Sources"):
        st.markdown(
            f"""
**Data Source:** Bluesky social media platform (AT Protocol)

**Coverage:** {data.get('posts_ingested', 0)} posts collected,
{data.get('posts_filtered', 0)} passed quality filters,
{data.get('posts_enriched', 0)} analysed by AI.

**Languages:** English, Farsi, Arabic

**How events are detected:**
Posts are converted to numerical representations (embeddings) by AI,
then grouped by semantic similarity. Each group becomes an "event."

**How confidence is calculated:**
- 40% source verification (multiple independent authors)
- 30% AI extraction confidence
- 15% recency · 15% volume

**How risks are scored:**
Each event summary is compared against predefined descriptions of
TotalEnergies' key risk areas using AI semantic similarity.

**How trends are determined:**
Posts within each event are split by time. If later posts are more
escalatory → "Escalating." If less → "De-escalating." Otherwise → "Stable."
"""
        )


# ── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    main()
