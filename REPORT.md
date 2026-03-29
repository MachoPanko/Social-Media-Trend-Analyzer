# Social Listen — Bluesky OSINT Intelligence Pipeline

**Post-Mortem & System Proposal**

---

## 1. Problem Understanding & Breakdown

### The Brief

An energy company — TotalEnergies — needs geopolitical situational awareness around the Iran conflict. Open-source intelligence (OSINT) from social media can surface signals before they hit traditional news wires: troop movements reported by local journalists, sanctions chatter from policy analysts, shipping disruption rumours from maritime watchers. The task: build a pipeline that ingests this raw signal from Bluesky, separates signal from noise, extracts structured intelligence, and presents it in a form that a board-level audience can act on.

### Decomposition

I broke the problem into five discrete stages, each with a clear contract boundary:

1. **Ingestion** — Pull posts from Bluesky's AT Protocol `searchPosts` API using themed keyword queries (military/conflict, energy/shipping, sanctions/diplomacy, proxy/regional, market impact). Target ~200 posts per run across English, Farsi, and Arabic.
2. **Noise Filtering** — Three deterministic tiers (moderation labels → post-level rules → author reliability scoring) that discard spam, ultra-short content, and low-credibility authors *without* spending LLM tokens.
3. **Per-Post Enrichment (Stage A)** — A single structured LLM call per batch extracts named entities, intelligence claims, and escalation/urgency classification from each surviving post.
4. **Cross-Post Analysis (Stage B)** — Embedding-based event clustering (HDBSCAN), temporal escalation tracking, multi-source corroboration scoring, and semantic relevance mapping to TotalEnergies-specific concern vectors.
5. **Presentation (Stage C)** — A read-only Streamlit dashboard that surfaces facts, trends, and confidence scores. No LLM-generated recommendations — the system acts as a data-science team providing processed intelligence, not a strategy advisor.

### Key Scoping Decisions

| Decision | Choice | Why |
|---|---|---|
| Ingestion API | `searchPosts` (not Jetstream firehose) | Simpler, returns engagement metadata, supports historical queries. Jetstream streams hundreds of events/sec — overkill for an MVP pulling ~200 posts. |
| LLM for filtering | None | Every token spent filtering is a token not spent analysing. Deterministic rules handle noise at zero marginal cost. |
| Language scope | Multilingual (en, fa, ar) | Farsi and Arabic sources carry higher OSINT value as primary-language reporting. The LLM handles translation implicitly during extraction. |
| Author reliability | Hard threshold filter | Below-threshold authors are dropped entirely. Score breakdown is stored for auditability and threshold tuning. |
| AI role | Insights, not directives | We present "escalation velocity increased 40% in the last 6 hours." We do not say "TotalEnergies should divest from Qatar." |

---

## 2. Architectural Choices

### Technology Stack

| Layer | Choice | Rationale |
|---|---|---|
| Language | Python 3.12 | Ecosystem maturity for NLP/data pipelines. Modern syntax (type unions, structural pattern matching). |
| Toolchain | uv + ruff + ty (all Astral/Rust) | Fast, modern, zero-config. ty gives type safety without mypy's startup cost. |
| Bluesky SDK | `atproto` | Official AT Protocol Python SDK. Covers `searchPosts`, `getProfiles`, `getFollowers` with typed responses. |
| LLM | OpenAI gpt-5-mini (extraction), text-embedding-3-small (embeddings) | Cost-effective models sufficient for structured extraction and clustering. ~$0.08–0.10 per full pipeline run, well within a $5 prototype budget. |
| Storage | SQLite (stdlib) | Zero-dependency, single-file, sufficient for MVP. Tables for posts, authors, enrichments, clusters, relevance scores, and pipeline run metadata. |
| Data models | Pydantic + pydantic-settings | Runtime validation, serialization, and `.env` config loading in one dependency. Every data boundary has a typed model. |
| Dimensionality reduction | UMAP (1536d → 15d, cosine metric) | Embeds 1536-dimensional OpenAI vectors into a 15-dimensional space where HDBSCAN performs much better. |
| Clustering | sklearn HDBSCAN | Density-based — no need to pre-specify cluster count. Naturally handles noise points (posts that don't belong to any event). |
| Dashboard | Streamlit | Fastest path to an interactive read-only dashboard. No frontend build step. |

### Pipeline Architecture

The pipeline is a sequential orchestrator (`scripts/run_pipeline.py`) that chains six phases with clear intermediate data contracts:

```
Phase 1: searchPosts → [BlueskyPost] → SQLite
Phase 2: label_filter → post_filter → author_scorer → [filtered posts]
Phase 3: llm_enrichment (extract + entity_resolver) → [PostEnrichment]
Phase 4: embed_posts → UMAP → HDBSCAN → cluster_scoring → [EventCluster]
Phase 5: relevance_scoring → [TotalEnergiesRelevance]
Phase 6: entity_network + association_rules + actor_network + sequential_patterns
    → pipeline_output.json → Streamlit dashboard
```

Each stage reads typed Pydantic models and emits typed Pydantic models. Failures in any stage are logged and the pipeline continues with available data — partial intelligence is better than no intelligence.

### Filtering Philosophy

Filtering is the most cost-sensitive decision in the pipeline. I designed a three-tier funnel:

- **Tier 0 (Labels):** Bluesky's built-in moderation labels (`spam`, `!hide`) provide a free, platform-maintained first pass. Bot labels are preserved as a feature — some bots are valuable news aggregators.
- **Tier 1 (Post Rules):** Minimum text length (15 chars), negative keyword denylist (crypto spam, memes), near-duplicate collapse (>90% text overlap), repost deduplication.
- **Tier 2 (Author Scoring):** Weighted composite of log-followers, follower/following ratio, bio keyword matching (journalist, analyst, OSINT, think-tank affiliations), feed generator ownership, and posting consistency. Hard threshold — below it the post is dropped. Account age is included at very low weight: it's the weakest signal because journalists frequently migrate platforms.

This funnel ensures that by the time posts reach the LLM, every token is spent on genuinely relevant content.

---

## 3. Mapping to TotalEnergies Business Value

### Why This Matters to TotalEnergies

TotalEnergies operates LNG infrastructure in Qatar (shared maritime corridor through the Strait of Hormuz), has joint ventures across the Middle East, and is exposed to oil price volatility driven by Persian Gulf escalation. Board-level decisions — hedging positions, personnel evacuation timelines, supply chain re-routing — depend on situational awareness that traditional news wires deliver hours late.

### How Each Pipeline Stage Delivers Value

| Stage | Business Value |
|---|---|
| **Themed query ingestion** | Ensures coverage across the five risk dimensions that matter to an energy major: military escalation, energy infrastructure threats, sanctions evolution, proxy conflict spread, and direct market impact. |
| **Multilingual ingestion** | Farsi and Arabic sources surface primary-language reporting before English-language media picks it up. This is where the time advantage lives. |
| **Author reliability scoring** | Separates a Reuters correspondent's thread from a random account's speculation. Confidence in the signal is as important as the signal itself. |
| **Structured claim extraction** | Converts unstructured social media text into actionable intelligence atoms: *who* did *what*, *where*, with what *implication*, at what *source quality*. This is the format a risk analyst can triage. |
| **Event clustering** | UMAP dimensionality reduction (1536d → 15d) followed by HDBSCAN. Groups related posts into coherent events. "Iran missile test" is one event regardless of whether 30 different accounts reported it. Reduces cognitive load from 200 posts to ~35 events. |
| **Temporal escalation tracking** | Answers "is this getting worse?" with data. Compares early vs late halves of a cluster's posts — rising post volume + shifting escalatory direction = quantified escalation trajectory (rising/stable/declining). |
| **Source corroboration** | Answers "should we trust this?" Multiple independent authors reporting the same event (not just retweeting each other) dramatically increases confidence. Single-source amplification is explicitly flagged. |
| **Semantic relevance scoring** | Maps each event to pre-defined TotalEnergies concern vectors (Hormuz shipping disruption, sanctions risk, oil price volatility, personnel safety, gas supply stability). An event about Houthi attacks on Red Sea shipping scores high on "Hormuz shipping disruption." An event about JCPOA negotiations scores high on "sanctions risk." The board sees which of *their* risks are currently active. |
| **Confidence calibration** | Every event carries a transparent, auditable confidence score: 40% corroboration + 30% LLM confidence + 15% recency + 15% volume — not an LLM's subjective opinion. Decision-makers can filter by confidence level. |
| **Entity co-occurrence network** | Discovers which entities frequently appear together across posts (e.g., IRGC + Hormuz). Reveals structural relationships the LLM didn't explicitly extract. |
| **Association rule mining** | FP-Growth discovers frequent itemsets and rules (e.g., {IRGC, missile} → {escalatory} with support/confidence/lift). Surfaces hidden patterns across the enrichment data. |
| **Actor-action-target network** | Directed graph of *who* does *what* to *whom* from claim triples. Identifies the most active actor-target pairs and dominant action types. |
| **Escalation precursor detection** | Lag analysis: which entities tend to appear in the window *before* an escalation spike? Early warning signals for the risk team. |

### Cost Efficiency

At ~$0.08–0.10 per pipeline run, the system can run 50+ times within a $5 prototype budget. A production deployment at hourly cadence would cost roughly $2–3/day in LLM API fees.

---

## 4. Plan for Scaling to Production

The MVP is a walking skeleton — it proves the architecture end-to-end. A production deployment (targeting the assignment's $300/month budget) would evolve along these axes:

### Ingestion Completeness
- **Jetstream/Firehose integration**: `searchPosts` is best-effort and may not return complete results. Production would add a Jetstream WebSocket consumer for continuous, complete coverage, with `searchPosts` as a complementary historical backfill mechanism.
- **Expanded domain allowlist**: MVP uses ~15 domains. Production would maintain a curated, regularly updated allowlist of 50–100 high-value sources, versioned and reviewed by the intelligence team.
- **Multi-platform**: Extend ingestion to X/Twitter, Telegram channels, and RSS feeds from key outlets. The filtering and analysis stages are platform-agnostic by design — they operate on Pydantic models, not Bluesky-specific objects.

### Storage & Infrastructure
- **PostgreSQL** replaces SQLite for concurrent access, proper indexing, and `pgvector` for native embedding storage and similarity search.
- **Scheduled execution**: Cron or a task scheduler (Celery, Prefect) runs the pipeline at configurable intervals (hourly during crisis, daily during calm).
- **Containerization**: Docker image for reproducible deployment. API layer (FastAPI) in front of the pipeline for on-demand triggering and status queries.

### Analysis Depth
- **Expert-curated concern vectors**: The MVP's generic TotalEnergies concern vectors would be replaced with vectors authored by the company's economic, legal, and operational risk teams. This is the highest-leverage production enhancement.
- **Cross-run temporal analysis**: Compare today's event clusters against yesterday's. Track narratives over weeks. Detect slow-burn escalation that single-run analysis misses.
- **Graph analysis**: Build an author interaction graph from follower/following data across runs. Identify information propagation paths and key amplifier nodes.
- **Fine-tuned classification**: If the pipeline runs long enough, the accumulated labeled data (human-validated enrichments) can fine-tune a smaller, cheaper model for classification, replacing GPT-4o-mini for Stage A at lower latency and cost.

### Operational Maturity
- **Alerting**: Push notifications (Slack, email) when a high-confidence, high-relevance, escalatory event is first detected.
- **Feedback loop**: Analysts mark events as "relevant" or "noise" in the dashboard. This feedback re-calibrates author scores and filter thresholds over time.
- **Audit trail**: Every pipeline run is logged with full provenance — which posts were ingested, which were filtered (and why), which claims were extracted, how clusters formed. Reproducibility is non-negotiable for intelligence products.
- **Cost monitoring**: Track OpenAI API spend per run and alert on anomalies. At $300/month, budget for ~100 runs/day at current cost rates, or fewer runs with GPT-4o for higher-quality synthesis.

---

## 5. Implementation Challenges & Workarounds

### searchPosts Completeness

**Challenge**: Bluesky's `searchPosts` documentation states it "may not allow scrolling through entire result set." This means our ingestion has no completeness guarantee — we might miss relevant posts that the search index didn't surface.

**Workaround (MVP)**: Accept incomplete coverage. The pipeline is designed to extract value from *whatever* it finds, not to guarantee exhaustive monitoring. Themed multi-query ingestion (5 query groups × multiple keywords) provides overlapping coverage that mitigates single-query blind spots.

**Future**: Add Jetstream consumer for complete, real-time coverage.

### Third-Party Type Stubs

**Challenge**: Key dependencies (`atproto`, `streamlit`, `mlxtend`) lack complete type stubs. The `ty` type checker would flag every import as an error.

**Workaround**: ty's `replace-imports-with-any` configuration treats these imports as `Any`, allowing our own code to be fully typed and checked without fighting upstream stub gaps. Targeted `# ty: ignore[invalid-argument-type]` annotations are used where library types are incomplete but usage is correct.

### Author Reliability Cold Start

**Challenge**: On the first run, we have no historical author data. Every author is equally unknown.

**Workaround**: Author scoring uses profile metadata (followers, bio, account age) that's available on first fetch — no historical pipeline data required. Over multiple runs, the stored author scores accumulate into a richer picture. The system bootstraps from publicly available profile features, not from prior pipeline state.

### Concern Vector Generality

**Challenge**: The MVP's TotalEnergies concern vectors ("Disruption to LNG shipping through Strait of Hormuz," etc.) are educated guesses, not expert-validated risk definitions.

**Workaround**: The relevance scoring module is designed with concern vectors as a configurable input, not hardcoded logic. Swapping in expert-curated vectors is a configuration change, not a code change. The MVP demonstrates the *mechanism*; production delivers the *precision*.

### Multilingual Extraction Quality

**Challenge**: gpt-5-mini handles Farsi and Arabic well but not perfectly. Entity extraction from transliterated names or code-switched text (common in Iranian social media) may produce inconsistencies.

**Workaround (MVP)**: Accept extraction noise. The clustering stage (HDBSCAN over embeddings) is robust to individual extraction errors because it operates on semantic similarity, not exact entity matches. A post with a slightly misspelled entity name still clusters correctly with related posts.

**Future**: Dedicated NER models for Farsi/Arabic (e.g., CAMeL Tools for Arabic), with LLM extraction as a fallback for languages without specialized models.

### Rate Limiting & API Reliability

**Challenge**: Bluesky's public API rate limit is 3,000 requests per 5 minutes. A single pipeline run uses ~30–50 API calls (search + profile batches + follower samples), well within limits. But burst runs during a developing crisis could hit the ceiling.

**Workaround**: `tenacity` retry with exponential backoff handles transient 429s. The pipeline logs remaining rate limit budget after each stage. Production would add request queuing and spread calls across the 5-minute window.

---

---

## 6. Implementation Status

All 15 blocks from the development plan are implemented and tested:

| Block | Module | Status |
|---|---|---|
| 0-3 | Ingestion, queries, Bluesky client | ✅ Complete |
| 4 | Label filter, post filter | ✅ Complete |
| 5 | Author reliability scoring | ✅ Complete |
| 6 | LLM enrichment + entity resolver | ✅ Complete |
| 7 | Embeddings + UMAP + HDBSCAN clustering | ✅ Complete |
| 8 | Temporal escalation tracking | ✅ Complete (cluster_scoring.py) |
| 9 | Multi-source corroboration + confidence | ✅ Complete (cluster_scoring.py) |
| 10 | Entity co-occurrence network | ✅ Complete |
| 11 | Association rule mining (FP-Growth) | ✅ Complete |
| 12 | Actor-action-target network | ✅ Complete |
| 13 | Sequential pattern mining + precursors | ✅ Complete |
| 14 | Pipeline orchestrator + Streamlit dashboard | ✅ Complete |

**Test coverage**: 122 unit tests + integration test scaffolds. All passing.
**Quality gates**: ruff lint + format, ty type checking — all clean.

*Built with Python 3.12, the Astral toolchain (uv, ruff, ty), OpenAI gpt-5-mini, UMAP, scikit-learn HDBSCAN, mlxtend, and the AT Protocol.*