"""Streamlit dashboard — read-only visualization of pipeline outputs.

Launch:
    uv run streamlit run src/social_listen/output/dashboard.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

OUTPUT_FILE = Path("data/outputs/pipeline_output.json")

st.set_page_config(page_title="Social Listen — TotalEnergies OSINT", layout="wide")
st.title("Social Listen — TotalEnergies OSINT Dashboard")


@st.cache_data
def load_data() -> dict:
    if not OUTPUT_FILE.exists():
        return {}
    return json.loads(OUTPUT_FILE.read_text())


data = load_data()

if not data:
    st.warning(
        "No pipeline output found. Run the pipeline first:\n\n"
        "```\nuv run python scripts/run_pipeline.py --skip-ingestion\n```"
    )
    st.stop()

# ── Sidebar — Run Summary ────────────────────────────────────────────────────

with st.sidebar:
    st.header("Run Summary")
    st.metric("Posts Ingested", data.get("posts_ingested", 0))
    st.metric("Posts Filtered", data.get("posts_filtered", 0))
    st.metric("Posts Enriched", data.get("posts_enriched", 0))
    st.metric("Clusters Found", data.get("clusters_found", 0))
    st.metric("API Cost (USD)", f"${data.get('total_cost_usd', 0):.4f}")
    st.caption(f"Run ID: {data.get('run_id', 'N/A')}")
    st.caption(f"Completed: {data.get('completed_at', 'N/A')}")

# ── Tab Layout ───────────────────────────────────────────────────────────────

tab_clusters, tab_entities, tab_actors, tab_rules, tab_precursors = st.tabs(
    ["Event Clusters", "Entity Network", "Actor Network", "Association Rules", "Precursors"]
)

# ── Tab 1: Event Clusters ────────────────────────────────────────────────────

with tab_clusters:
    st.header("Event Clusters")
    clusters = data.get("clusters", [])
    if not clusters:
        st.info("No clusters found.")
    else:
        # Sort by confidence descending
        clusters_sorted = sorted(clusters, key=lambda c: c.get("confidence", 0), reverse=True)
        for c in clusters_sorted:
            with st.expander(
                f"Cluster {c['cluster_id']} — {c.get('post_count', 0)} posts "
                f"| Confidence: {c.get('confidence', 0):.2f} "
                f"| Trajectory: {c.get('trajectory', 'N/A')}"
            ):
                st.write(c.get("summary", "No summary"))
                col1, col2, col3 = st.columns(3)
                col1.metric("Corroboration", f"{c.get('corroboration', 0):.2f}")
                col2.metric("Confidence", f"{c.get('confidence', 0):.2f}")
                col3.metric("Trajectory", c.get("trajectory", "N/A"))

                if c.get("entities"):
                    st.write("**Entities:**", ", ".join(c["entities"]))

                rels = c.get("relevance", [])
                if rels:
                    rel_df = pd.DataFrame(rels)
                    rel_df = rel_df.sort_values("score", ascending=False)
                    st.bar_chart(rel_df.set_index("concern")["score"])

# ── Tab 2: Entity Network ───────────────────────────────────────────────────

with tab_entities:
    st.header("Entity Co-occurrence Network")
    edges = data.get("entity_network", [])
    if not edges:
        st.info("No entity co-occurrence edges found.")
    else:
        df = pd.DataFrame(edges)
        st.dataframe(df, use_container_width=True)
        st.bar_chart(df.set_index(df["entity_a"] + " — " + df["entity_b"])["weight"].head(20))

# ── Tab 3: Actor Network ────────────────────────────────────────────────────

with tab_actors:
    st.header("Actor-Action-Target Network")
    actor_edges = data.get("actor_network", [])
    if not actor_edges:
        st.info("No actor network edges found.")
    else:
        rows = []
        for e in actor_edges:
            for action, count in e.get("actions", {}).items():
                rows.append(
                    {
                        "actor": e["actor"],
                        "action": action,
                        "target": e["target"],
                        "count": count,
                        "total": e["total_weight"],
                    }
                )
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True)

# ── Tab 4: Association Rules ─────────────────────────────────────────────────

with tab_rules:
    st.header("Association Rules (FP-Growth)")
    rules = data.get("association_rules", [])
    if not rules:
        st.info("No association rules found above threshold.")
    else:
        df = pd.DataFrame(rules)
        # Convert frozensets stored as strings back to readable form
        for col in ["antecedents", "consequents"]:
            if col in df.columns:
                df[col] = df[col].astype(str)
        display_cols = [c for c in ["antecedents", "consequents", "support", "confidence", "lift"] if c in df.columns]
        st.dataframe(df[display_cols], use_container_width=True)

# ── Tab 5: Precursor Patterns ───────────────────────────────────────────────

with tab_precursors:
    st.header("Escalation Precursor Patterns")
    precursors = data.get("precursors", [])
    if not precursors:
        st.info("No precursor patterns detected.")
    else:
        df = pd.DataFrame(precursors)
        st.dataframe(df, use_container_width=True)
        if "precision" in df.columns:
            st.bar_chart(df.set_index("entity")["precision"].head(15))
