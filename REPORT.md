# Social Listen — Bluesky OSINT Intelligence Pipeline

**Post-Mortem & System Proposal**

---

## 1. Problem Understanding & Breakdown

### The Brief

An energy company — TotalEnergies — needs geopolitical situational awareness around the Iran conflict. Open-source intelligence (OSINT) from social media can surface signals before they hit traditional news wires: troop movements reported by local journalists, sanctions chatter from policy analysts, shipping disruption rumours from maritime watchers. The task: build a pipeline that ingests this raw signal from Bluesky, separates signal from noise, extracts structured intelligence, and presents it in a form that a board-level audience can act on.

### Decomposition

I broke the problem into five discrete stages, each with a clear contract boundary:

1. **Ingestion** — Pull posts from Bluesky's AT Protocol `searchPosts` API using themed keyword queries across five risk dimensions (military/conflict, energy/shipping, sanctions/diplomacy, proxy/regional, market impact) plus a trusted-domain lane scoped to 15 vetted news outlets. Queries are issued across English, Farsi, and Arabic. Target: ~500 unique posts per run.

2. **Noise Filtering** — Three deterministic tiers (moderation labels → post-level rules → author reliability scoring) that discard spam, ultra-short content, near-duplicates, and low-credibility authors *without* spending LLM tokens.

3. **Per-Post Enrichment (Stage A)** — A single structured LLM call per surviving post extracts named entities, intelligence claims (actor → action → target triples with source quality ratings), and a classification tuple (escalation direction, content type, urgency, confidence).

4. **Cross-Post Analysis (Stage B)** — Embedding-based event clustering (UMAP + HDBSCAN), temporal escalation tracking, multi-source corroboration scoring, semantic relevance mapping, entity co-occurrence network, association rule mining, actor-target directed graph, and temporal precursor detection.

5. **Presentation (Stage C)** — A read-only Streamlit intelligence briefing dashboard. No LLM-generated recommendations — the system acts as a data-science team providing processed intelligence, not a strategy advisor.

### Key Scoping Decisions

| Decision | Choice | Why |
|---|---|---|
| Ingestion API | `searchPosts` (not Jetstream firehose) | Simpler, returns engagement metadata, supports historical queries. Firehose streams hundreds of events/sec — overkill for an MVP. |
| LLM for filtering | None | Every token spent filtering is a token not spent analysing. Deterministic rules handle noise at zero marginal cost. |
| Language scope | Multilingual (en, fa, ar) | Farsi and Arabic sources carry higher OSINT value as primary-language reporting. The LLM handles translation implicitly during extraction. |
| Author reliability | Composite score, hard threshold | Below-threshold authors are dropped. Score breakdown is stored for auditability and threshold tuning. |
| AI role | Insights, not directives | We present "escalation velocity increased 40% in the last 6 hours." We do not say "TotalEnergies should divest from Qatar." |

---

## 2. Architectural Choices

### Technology Stack

| Layer | Choice | Rationale |
|---|---|---|
| Language | Python 3.12 | Ecosystem maturity for NLP/data pipelines. Modern type syntax. |
| Toolchain | uv + ruff + ty (all Astral/Rust) | Fast, modern, zero-config. ty gives type safety without mypy's startup cost. |
| Bluesky SDK | `atproto` | Official AT Protocol Python SDK. Covers `searchPosts`, `getProfiles`, `getFollowers` with typed responses. |
| LLM | gpt-4o-mini (extraction), text-embedding-3-small (embeddings) | Cost-effective models sufficient for structured extraction and clustering. ~$0.08–0.10 per full pipeline run. |
| Storage | SQLite | Zero-dependency, single-file, sufficient for MVP. Tables for posts, authors, enrichments, clusters, relevance scores, and pipeline run metadata. The DB file is intentionally excluded from version control — it is regenerated on each run. |
| Data models | Pydantic v2 + pydantic-settings | Runtime validation, serialisation, and `.env` config loading in one dependency. Every data boundary has a typed model defined in `models.py`. |
| Dimensionality reduction | UMAP (1536d → 15d, cosine) | Reduces high-dimensional embedding space before clustering. See § 5 for limitations. |
| Clustering | sklearn HDBSCAN | Density-based — no need to pre-specify cluster count. Handles noise points naturally. |
| Pattern mining | mlxtend FP-Growth | Efficient frequent itemset mining over the enrichment transaction database. |
| Dashboard | Streamlit | Fastest path to an interactive read-only dashboard. No frontend build step. |

### Pipeline Architecture

The pipeline is a sequential orchestrator (`scripts/run_pipeline.py`) that chains six phases with typed intermediate contracts:

```
Phase 1  searchPosts × 115 queries → [BlueskyPost] → SQLite
Phase 2  label_filter → post_filter → author_scorer → [filtered posts]
Phase 3  llm_enrichment (per-post) + entity_resolver → [PostEnrichment] → SQLite
Phase 4  embed_posts → UMAP → HDBSCAN → cluster_scoring → [EventCluster] → SQLite
Phase 5  relevance_scoring (cosine sim vs concern vectors) → [TotalEnergiesRelevance]
Phase 6  entity_network + association_rules + actor_network + sequential_patterns
         → pipeline_output.json → Streamlit dashboard
```

Phases 1–5 persist results to SQLite incrementally (resumable). Phase 3 enrichment is memoised — re-running with `--skip-ingestion` re-uses persisted enrichments and skips all OpenAI calls except for any new posts.

### Analysis Layer — Module-by-Module

The analysis folder (`src/social_listen/analysis/`) contains eight modules. Each was designed to answer one discrete intelligence question at zero marginal API cost after Stage A enrichment.

#### `embeddings.py` — Post Vectorisation
Calls `text-embedding-3-small` on each post's text and maps the result to a 1536-d `float32` numpy array keyed by post URI. This single representation is consumed by both the clustering pipeline and the relevance scoring module, so the embedding cost is paid once.

#### `event_clustering.py` — UMAP + HDBSCAN
Transforms the 1536-d embedding matrix through UMAP (`n_components=15, metric="cosine", random_state=42`) before running HDBSCAN (`min_cluster_size=3, metric="euclidean"`). UMAP is required because HDBSCAN degrades badly in high-dimensional spaces due to the curse of dimensionality — distances become uniformly large, destroying local density structure. GPT generated a short one-sentence summary per cluster using up to ten representative posts.

#### `cluster_scoring.py` — Corroboration, Trajectory, Confidence
Three independent scoring passes over each cluster:
- **Corroboration** — weighted three-factor composite: author diversity (50%, saturation at 5 unique authors), source quality average (30%, drawn from LLM-assigned `SourceQuality` enum), and quality-type diversity bonus (20%, bonus when ≥3 distinct quality levels are present).
- **Escalation trajectory** — splits the cluster's posts into an early and late temporal half, computes the fraction of escalatory classifications in each half, and emits `rising` / `stable` / `declining` based on the direction and magnitude of the delta (threshold 0.2).
- **Confidence calibration** — transparent 4-factor composite: 40% corroboration, 30% average LLM extraction confidence, 15% recency (fraction of posts in the last 48 hours), 15% volume (saturation at 10 posts). This is what appears on the dashboard as the "confidence" badge.

#### `entity_resolver.py` — Name Canonicalisation
A hardcoded alias dictionary (96 canonical entries, ~200 alias variants) resolves common spelling drift before any network analysis. "Trump", "Donald Trump", "D. Trump" all resolve to `Donald Trump`. This was added iteratively after observing that naive string matching in the co-occurrence graph created phantom duplicate nodes (see § 5). Resolved names are backfilled to the database so all downstream modules share the same canonical strings.

#### `relevance_scoring.py` — TotalEnergies Concern Vectors
Seven concern descriptions (Hormuz shipping disruption, oil price volatility, sanctions risk, personnel safety, gas supply stability, proxy conflict spread, nuclear escalation) are embedded with the same `text-embedding-3-small` model. Cosine similarity between each cluster's summary embedding and each concern embedding determines relevance. The result is a ranked list of concerns per event. This module was designed so that concern vectors are a *configuration input* — swapping in expert-curated vectors requires no code change.

#### `entity_network.py` — Co-Occurrence Graph
For each enriched post, all pairs of entity names are enumerated (using `combinations(sorted_names, 2)`) and their edge weight incremented. Edges with weight < 2 are discarded. The alphabetical pair sorting ensures that `(Iran, Israel)` and `(Israel, Iran)` are merged. The result is a ranked list of `EntityCooccurrenceEdgeOutput` objects consumed directly by the NetworkX graph panel on the dashboard.

#### `actor_network.py` — Actor-Target Directed Graph
Aggregates the `IntelligenceClaim` triples (actor, action, target) extracted by Stage A into a directed, labelled multigraph. For each unique (actor, target) pair, all action verbs are counted into a frequency dictionary. Edges with total weight < 2 are suppressed. Output is a ranked list of `ActorTargetRelationshipOutput` objects. This module was added to answer the question that entity co-occurrence cannot: not just *who appears together*, but *who does what to whom*.

#### `association_rules.py` — FP-Growth Pattern Mining
Constructs a transaction database where each "transaction" is one post's enrichment features: entity names, escalation direction label, content type label, and urgency label (prefixed with their dimension, e.g., `entity:Iran`, `escalation:escalatory`). FP-Growth with `min_support=0.03`, `min_confidence=0.5`, `min_lift=1.2` discovers frequent co-occurrence patterns. Example: `{entity:Hezbollah} → {entity:Iran, entity:Israel, escalation:escalatory}` with confidence=1.0, lift=4.2.

#### `sequential_patterns.py` — Temporal Timeseries & Precursor Detection
**Entity timeseries**: rolls a 24-hour sliding window over each entity's post appearances, counting frequency per window. Spikes are flagged when a window's count exceeds `mean × 2.0`.

**Precursor detection**: identifies entities that systematically appear in windows *before* an escalation spike (defined as a window where >50% of posts are classified `escalatory`). For each candidate entity, the module tests lag windows of 24h, 48h, and 72h and computes precision = (windows where entity co-occurs with a subsequent spike / total spike windows). This answers the question: "what should we watch for as an early warning signal?"

---

## 3. Mapping to TotalEnergies Business Value

### Why This Matters to TotalEnergies

TotalEnergies operates LNG infrastructure in Qatar, has joint ventures across the Middle East, and is exposed to oil price volatility driven by Persian Gulf escalation. Board-level decisions — hedging positions, personnel evacuation timelines, supply chain re-routing — depend on situational awareness that traditional news wires deliver hours late.

### How Each Pipeline Stage Delivers Value

| Stage | Business Value |
|---|---|
| Themed query ingestion | Coverage across the five risk dimensions that matter to an energy major. |
| Multilingual ingestion | Farsi and Arabic sources surface primary-language reporting *before* English-language media picks it up. This is where the time advantage lives. |
| Author reliability scoring | Separates a Reuters correspondent's thread from a random account's speculation. |
| Structured claim extraction | Converts unstructured text into intelligence atoms: *who* did *what*, *where*, with what *implication*, at what *source quality*. |
| Event clustering | Groups 270+ posts into ~35 coherent events — reduces analyst cognitive load by an order of magnitude. |
| Temporal trajectory | Answers "is this getting worse?" with a quantified, auditable signal. |
| Source corroboration | Answers "should we trust this?" Multiple independent authors filing on the same event boosts corroboration; single-source amplification is explicitly flagged. |
| Semantic relevance scoring | Maps each event to TotalEnergies-specific concern vectors. The board sees which *of their* risks are currently active, not a generic news feed. |
| Confidence calibration | Transparent 4-factor score (observable, auditable, not a black-box LLM opinion). Decision-makers can filter by confidence level. |
| Entity co-occurrence network | Discovers structural relationships across posts — reveals that e.g. IRGC and Hormuz consistently appear together even before any single post makes that link explicit. |
| Association rule mining | Surfaces statistical patterns: "when Iran + breaking urgency appear together, Israel and escalatory appear in 70% of cases." |
| Actor-target graph | Identifies most active conflict actors, their targets, and the distribution of action verbs — enables tracking of initiative concentration. |
| Precursor detection | Provides early-warning signals: entities that appear in the data consistently *before* an escalation spike, enabling proactive rather than reactive decisions. |

### Cost Efficiency

At ~$0.08–0.10 per pipeline run, the system can run 50+ times within a $5 prototype budget. Analysis phases 6 (entity network, association rules, actor network, sequential patterns) cost $0 — all operate purely on data already materialized from Stage A.

---

## 4. Plan for Scaling to Production

### Ingestion Completeness
- **Jetstream/Firehose integration**: `searchPosts` is best-effort and does not guarantee complete result sets. Production would add a Jetstream WebSocket consumer for continuous, complete coverage, with `searchPosts` as historical backfill.
- **Multi-platform**: Extend ingestion to X/Twitter, Telegram channels, and RSS feeds. The filtering and analysis stages are platform-agnostic by design — they operate on Pydantic models, not Bluesky-specific objects.
- **Expanded domain allowlist**: The MVP uses 15 domains. Production would maintain a curated, versioned allowlist of 50–100 high-value sources reviewed by the intelligence team.

### Storage & Infrastructure
- **PostgreSQL** replaces SQLite: concurrent access, proper indexing, `pgvector` for native embedding storage and similarity search.
- **Scheduled execution**: Celery or Prefect runs the pipeline at configurable intervals (hourly during active crisis, daily during calm periods).
- **Containerisation**: Docker image for reproducible deployment. FastAPI wrapper in front of the pipeline for on-demand triggering, status queries, and webhook alerting.
- **Alerting**: Push Slack/email notifications when a high-confidence, high-relevance, escalatory cluster is first detected.

### Analysis Depth
- **Expert-curated concern vectors**: Replace the MVP's generic TotalEnergies concern descriptions with vectors authored by the company's economic, legal, and operational risk teams. This is the highest-leverage production enhancement — it is a configuration change, not a code change.
- **Cross-run temporal analysis**: Compare event clusters across runs. Track narrative persistence over weeks. Detect slow-burn escalation that single-run analysis misses.
- **Author graph**: Build an author interaction graph from follower/following data across runs. Identify information propagation paths and key amplifier nodes.
- **Fine-tuned classification**: The accumulated labeled enrichments (human-validated) can fine-tune a smaller, cheaper model for Stage A classification, replacing gpt-4o-mini for routine runs at lower latency and cost.
- **Feedback loop**: Analysts mark events as "relevant" or "noise" in the dashboard. Feedback re-calibrates author scores and filter thresholds over time.

---

## 5. Implementation Challenges & Proposed Workarounds

### UMAP + HDBSCAN: Dimensionality Trade-off

**Challenge**: HDBSCAN cannot operate directly on 1536-dimensional embeddings. In high-dimensional spaces, the ratio of maximum to minimum pairwise distance approaches 1 (all points become approximately equidistant), destroying the density structure that HDBSCAN depends on. Running HDBSCAN on raw OpenAI embeddings produces either one giant cluster or pure noise.

**Workaround (MVP)**: UMAP reduces 1536d → 15d using cosine metric (appropriate for embedding vectors). HDBSCAN then runs in the 15d Euclidean space where density gradients are recoverable. The random seed is fixed (`random_state=42`) for reproducibility.

**Remaining limitation**: UMAP is a stochastic algorithm — different random seeds produce different projections, and thus different cluster assignments. The 15-component target was chosen empirically: too few loses discriminative structure; too many reintroduces sparsity. A more principled approach would use PCA to find the elbow in explained variance, or use a cosine-based HDBSCAN variant that avoids UMAP entirely. This is a known production risk.

### Entity Canonicalisation (Post-Initial Implementation)

**Challenge**: LLM extraction produces orthographic variants of the same entity across different posts ("IRGC", "the Islamic Revolutionary Guard Corps", "Iran's Revolutionary Guards"). Without resolution, these appear as separate nodes in the co-occurrence and actor-target graphs, producing a fragmented, misleading picture.

**Workaround**: The `entity_resolver.py` module was added after the initial implementation, once the fragmentation was observed in test pipeline outputs. It applies a 96-entry alias dictionary before any network analysis. Resolved names are backfilled to the SQLite `enrichments` table so all downstream modules share canonical strings. This is a brittle solution — a missed alias creates a ghost node. Production should use fuzzy matching (edit distance + embedding similarity threshold) or a dedicated NER disambiguation service.

### Association Rule Quality: High-Frequency Entity Stoplist

**Challenge**: High-frequency entities (Iran, Israel, United States, escalatory) appear in nearly every transaction, generating many rules where these entities are trivially present — not because of a meaningful pattern, but because they dominate the corpus. Rules like `{entity:Iran} → {escalation:escalatory}` with confidence=0.95 are technically valid but analytically uninformative for a corpus that is, by construction, about the Iran conflict.

**Workaround (MVP)**: Minimum lift threshold of 1.2 partially suppresses ubiquitous pairs (a rule with lift=1 is statistically independent; lift=1.2 requires at least 20% enrichment above the baseline). This reduces but does not eliminate noise. The dashboard ranks by lift descending to surface the most surprising patterns first.

**Future solution**: A configurable entity stoplist (`ASSOCIATION_RULE_STOPLIST = {"Iran", "Israel", ...}`) would exclude high-frequency entities from transactions before mining, producing sparser but more meaningful rules. This was not implemented in the MVP to preserve the full rule set for demonstration purposes.

### Precursor Precision vs. Corpus Size

**Challenge**: Precursor detection relies on co-occurrence statistics over 24h windows. With only ~270 posts spanning two months, most entities appear in very few windows, making the precision signal extremely noisy. An entity appearing in 2 windows before 2 escalation spikes has "precision=1.0" statistically, but this is meaningless at such small sample sizes.

**Workaround**: The module outputs both `precision` and `co_occurrence_count` fields. The dashboard displays both, allowing analysts to mentally discount high-precision, low-count signals. A minimum co-occurrence floor (e.g., ≥5) would be the correct production gate.

### `conviction` field = NaN when confidence = 1.0

**Challenge**: mlxtend computes `conviction = (1 − P(C)) / (1 − confidence)`. When `confidence = 1.0`, this is division by zero, producing IEEE 754 `NaN`. Python's `json.dumps` serialises `NaN` as the bare token `NaN`, which is not valid JSON per RFC 8259.

**Workaround**: A `_sanitize_floats()` pass recursively replaces `float('nan')` and `float('inf')` with `None` before the final `json.dumps` call in `run_pipeline.py`. All affected `conviction` values in the output are `null`. `conviction=NaN` is semantically correct (undefined for a perfect rule), so `null` is the accurate JSON representation.

### searchPosts Completeness

**Challenge**: Bluesky's `searchPosts` documentation explicitly states it "may not allow scrolling through entire result set" — there is no completeness guarantee. Some high-value posts may not have appeared in any of our 115+ queries.

**Workaround**: Accept incomplete coverage. Themed multi-query ingestion across five query groups provides overlapping coverage that mitigates single-query blind spots. Production would add Jetstream for complete, real-time coverage.

### Author Reliability Cold Start

**Challenge**: On the first run, there is no historical author data. Every author is equally unknown.

**Workaround**: Author scoring uses profile metadata (followers, bio, account age, feed generator ownership) that is available on first fetch — no prior pipeline runs are required. The system bootstraps from publicly available profile features.

### Multilingual Extraction Quality

**Challenge**: While gpt-4o-mini handles Farsi and Arabic adequately, entity extraction from transliterated names or code-switched text (common in Iranian social media) can produce inconsistencies.

**Workaround (MVP)**: Accept extraction noise. HDBSCAN operates on semantic embeddings, not entity strings — a post with a misspelled entity name still clusters correctly with related posts. Post-extraction entity resolution also catches many common variants.

**Future**: Dedicated NER models for Farsi/Arabic (e.g., CAMeL Tools for Arabic) with LLM extraction as fallback.

---

## 6. Implementation Status

All 15 blocks from the development plan are implemented and tested:

| Block | Module | Status |
|---|---|---|
| 0–3 | Ingestion, queries, Bluesky client | ✅ |
| 4 | Label filter, post filter | ✅ |
| 5 | Author reliability scoring | ✅ |
| 6 | LLM enrichment + entity resolver | ✅ |
| 7 | Embeddings + UMAP + HDBSCAN clustering | ✅ |
| 8 | Temporal escalation tracking (cluster_scoring) | ✅ |
| 9 | Multi-source corroboration + confidence calibration | ✅ |
| 10 | Entity co-occurrence network | ✅ |
| 11 | Association rule mining (FP-Growth) | ✅ |
| 12 | Actor-action-target network | ✅ |
| 13 | Sequential pattern mining + precursor detection | ✅ |
| 14 | Pipeline orchestrator + Streamlit dashboard | ✅ |

**Test coverage**: 122 unit tests + integration test scaffolds. All passing.  
**Quality gates**: ruff lint + format, ty type checking — all clean.

*Built with Python 3.12, the Astral toolchain (uv, ruff, ty), OpenAI gpt-4o-mini + text-embedding-3-small, UMAP, scikit-learn HDBSCAN, mlxtend FP-Growth, NetworkX, and the AT Protocol.*