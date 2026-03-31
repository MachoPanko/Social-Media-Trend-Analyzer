# Social Listen — Bluesky OSINT Intelligence Pipeline

**Post-Mortem & System Proposal**

---

## Table of Contents

1. [Problem Understanding & Breakdown](#1-problem-understanding--breakdown)
   - [The Core Misconception to Avoid](#the-core-misconception-to-avoid)
   - [The Actual Problem](#the-actual-problem)
   - [Our Positioning](#our-positioning)
   - [What We Actually Deliver](#what-we-actually-deliver)
   - [Functional Breakdown of the System](#functional-breakdown-of-the-system)
   - [Key Scoping Decisions](#key-scoping-decisions)
2. [Mapping to TotalEnergies Business Value](#2-mapping-to-totalenergies-business-value)
   - [Why This Matters to Energy Companies](#why-this-matters-to-energy-companies)
   - [Value Proposition](#value-proposition)
   - [How Each Pipeline Stage Delivers Value](#how-each-pipeline-stage-delivers-value)
   - [Concrete Business Impact](#concrete-business-impact)
   - [Cost Efficiency](#cost-efficiency)
   - [Dashboard Screenshots](#suggested-dashboard-screenshots)
3. [Architecture Choices](#3-architecture-choices)
   - [High-Level Architecture](#high-level-architecture)
   - [Design Principles](#design-principles)
   - [Technology Stack](#technology-stack)
   - [Pipeline Architecture](#pipeline-architecture)
   - [Analysis Layer](#analysis-layer)
   - [Engineering Best Practices](#engineering-best-practices)
4. [Plan for Scaling to Production](#4-plan-for-scaling-to-production)
   - [Production Requirements](#production-requirements)
   - [Proposed Infrastructure & Scaling Strategy](#proposed-infrastructure--scaling-strategy)
   - [Reliability Considerations](#reliability-considerations)
   - [Recommended Production Enhancements](#recommended-production-enhancements)
5. [Implementation Challenges & Proposed Workarounds](#5-implementation-challenges--proposed-workarounds)
   - [UMAP + HDBSCAN: Dimensionality Trade-off](#umap--hdbscan-dimensionality-trade-off)
   - [Entity Canonicalisation](#entity-canonicalisation-post-initial-implementation)
   - [Association Rule Quality: High-Frequency Entity Stoplist](#association-rule-quality-high-frequency-entity-stoplist)
   - [Precursor Precision vs. Corpus Size](#precursor-precision-vs-corpus-size)
   - [`conviction` Field = NaN when confidence = 1.0](#conviction-field--nan-when-confidence--10)
   - [searchPosts Completeness](#searchposts-completeness)
   - [Author Reliability Cold Start](#author-reliability-cold-start)
   - [Multilingual Extraction Quality](#multilingual-extraction-quality)

---

## 1. Problem Understanding & Breakdown

### The Core Misconception to Avoid

A naive interpretation of this problem would be: use social media data to predict market movements such as whether oil prices will rise or fall.

That is not the goal. It would be unreliable, high-risk, and misaligned with how large energy companies actually operate. Social media is not ground truth, and this system should not be positioned as a forecasting or trading engine.

### The Actual Problem

Large energy companies operate in high-uncertainty geopolitical environments. Conflict, sanctions, shipping disruption, proxy activity, and energy infrastructure risk can change quickly, and the operational impact often appears before a clean consensus forms in traditional reporting.

These firms already have internal analysts, macro models, and proprietary data. What they often lack is a real-time, structured understanding of emerging narratives and weak signals from open-source intelligence, especially social media.

This is the gap the system addresses.

### Our Positioning

The system is not a predictor. It is an OSINT intelligence layer that transforms noisy, high-volume social media into structured, digestible situational awareness.

The clearest framing is this:

- Social media is fast and real-time, but noisy.
- Traditional news is more accurate, but slower.
- This system operates in the middle ground: it processes fast signals, removes noise, and turns early chatter into analyst-ready context.

In other words, it is the bleeding edge between speed and reliability.

### What We Actually Deliver

The output is not a market prediction such as "oil prices will increase."

The output is an intelligence statement such as: "Mentions of Strait of Hormuz disruption increased sharply in the past 6 hours, driven by maritime analysts and regional journalists, with corroborating discussion across multiple sources."

That distinction matters. We are not giving answers. We are giving structured context. Or more sharply: we give them the dots, their analysts connect them.

### Functional Breakdown of the System

The system performs automated intelligence distillation in five stages:

1. **Data ingestion** - Pull live and recent posts from Bluesky using themed keyword queries across five risk dimensions: military conflict, energy and shipping, sanctions and diplomacy, proxy and regional activity, and market impact. A trusted-domain lane covers vetted news outlets, and queries span English, Farsi, and Arabic.

2. **Noise filtering** - Apply three deterministic layers: moderation label filtering, post-level filtering, and author reliability scoring. This removes spam, repost noise, ultra-short content, and weak-signal accounts before any LLM spend.

3. **Signal extraction** - Run structured per-post enrichment to extract named entities, actor-action-target claims, source quality, escalation direction, urgency, content type, and model confidence.

4. **Cross-post analysis** - Use multiple analysis methods to turn isolated posts into intelligence: event clustering, corroboration scoring, temporal escalation tracking, relevance scoring against TotalEnergies concern vectors, entity co-occurrence analysis, actor-target graph construction, association rule mining, and temporal precursor detection.

5. **Insight aggregation and presentation** - Convert raw OSINT signals into summaries, ranked event clusters, network views, trend indicators, and dashboard-ready outputs that analysts can review quickly.

### Key Scoping Decisions

| Decision | Choice | Why |
|---|---|---|
| System role | Intelligence support, not prediction | Keeps the product aligned with board-level risk awareness rather than speculative forecasting. |
| Ingestion API | `searchPosts` for MVP | Simple historical search with engagement metadata, sufficient for a prototype without firehose complexity. |
| LLM use | Extraction and structuring, not filtering | Deterministic filters handle noise cheaply; model budget is reserved for higher-value intelligence extraction. |
| Language scope | Multilingual (`en`, `fa`, `ar`) | Primary-language reporting often surfaces signals before English-language coverage. |
| AI output | Context, not directives | The system surfaces escalation, corroboration, and relevance. Human analysts remain responsible for operational decisions. |

---

## 2. Mapping to TotalEnergies Business Value

### Why This Matters to Energy Companies

Energy companies are highly sensitive to geopolitical instability, sanctions, shipping disruption, infrastructure threats, and public narrative shifts. TotalEnergies in particular has exposure across the Middle East, LNG infrastructure, shipping lanes, and commodity price volatility tied to Persian Gulf escalation.

The business problem is not lack of information. It is the mismatch between speed and usability:

- News is relatively accurate, but slow.
- Social media is immediate, but chaotic.
- Analysts can be overwhelmed by volume before they can extract what matters.

The value of this system is that it closes that gap.

### Value Proposition

This pipeline augments, not replaces, existing analytical teams by surfacing high-signal intelligence from open-source data.

| Problem | Our Solution |
|---|---|
| Too much unstructured data | Automated filtering, clustering, and summarisation reduce analyst triage effort. |
| Hard to identify credible sources | Author reliability scoring and source-quality tagging help separate signal from speculation. |
| Slow awareness of emerging events | Multilingual ingestion and near-real-time processing surface narratives before they consolidate into news coverage. |
| Analysts overwhelmed by volume | Clustered event views, network graphs, and ranked relevance outputs provide pre-digested intelligence. |
| Weak connection to company-specific risk | Concern-vector relevance scoring maps each event to TotalEnergies-specific operational exposure. |

### How Each Pipeline Stage Delivers Value

| Stage | Business Value |
|---|---|
| Themed query ingestion | Covers the risk dimensions that matter to an energy major rather than collecting a generic crisis feed. |
| Multilingual ingestion | Captures earlier primary-language reporting from regional journalists and analysts. |
| Author reliability scoring | Distinguishes credible domain voices from rumor-driven or low-quality accounts. |
| Structured claim extraction | Converts posts into intelligence atoms: who did what to whom, where, and with what source quality. |
| Event clustering | Compresses hundreds of posts into a manageable set of coherent events. |
| Temporal trajectory | Quantifies whether a narrative is accelerating, stabilising, or fading. |
| Corroboration scoring | Shows whether an event is supported by multiple independent sources or driven by a single amplifier. |
| Relevance scoring | Connects each event to TotalEnergies concerns such as Hormuz disruption, sanctions exposure, or personnel safety. |
| Entity and actor networks | Reveal persistent relationships and conflict structure that single posts do not show clearly. |
| Sequential patterns | Surface possible early-warning signals that tend to appear before escalation spikes. |

### Concrete Business Impact

The result is faster situational awareness, better analyst efficiency, and stronger decision confidence. The platform does not replace expert judgement. It improves the speed and structure of the inputs feeding that judgement.

### Cost Efficiency

At roughly $0.50-$1.00 per pipeline run, the prototype is cheap enough to run repeatedly during a live crisis. The downstream analysis modules operate on already materialised data, so several of the most useful intelligence views have effectively zero marginal API cost.

---
### Suggested Dashboard Screenshots

Because the available visuals come from the dashboard, the strongest approach is to present them as a single evidence set showing how the product delivers value to analysts and decision-makers. The screenshots work best here, in the business-value section, because they demonstrate what the user actually receives.


<img width="1851" height="928" alt="image" src="https://github.com/user-attachments/assets/af9b1b74-38ef-4810-b2a2-17f38081e694" />

*Figure 1. Dashboard overview. The main intelligence briefing interface presents the full set of analysis panels in one place, giving decision-makers a fast, structured view of the current signal landscape.*

<img width="1793" height="886" alt="image" src="https://github.com/user-attachments/assets/0edffaac-d90d-4cce-b6bb-804de22dff49" />


*Figure 2. Detected Events panel. Event clustering compresses a large volume of raw posts into a manageable set of coherent developments, reducing analyst triage time and highlighting which narratives are escalating.*

<img width="1460" height="975" alt="image" src="https://github.com/user-attachments/assets/61833a56-d9a3-418d-8ccd-ae509caa688e" />


*Figure 3. Key Actors panel. Actor-target extraction surfaces who is doing what to whom, helping analysts move from unstructured discussion to operationally relevant conflict relationships.*

<img width="1572" height="844" alt="image" src="https://github.com/user-attachments/assets/eaa28165-e259-4428-8f29-24e4577f1af1" />


*Figure 4. Recurring Patterns panel. Association-rule analysis identifies recurring combinations of entities, urgency, and escalation signals that would be difficult to detect by manual reading alone.*

<img width="621" height="606" alt="image" src="https://github.com/user-attachments/assets/9d80b212-e2a0-462f-b127-9a886fa83a01" />


*Figure 5. Early Warnings panel. Temporal precursor analysis highlights entities and signals that tend to appear before escalation spikes, giving analysts a structured early-warning view rather than a reactive feed.*

<img width="1794" height="828" alt="image" src="https://github.com/user-attachments/assets/7294373e-be78-424c-89e7-1aa94039d9e6" />


*Figure 6. Entity Links panel. The co-occurrence network reveals which actors, countries, and organisations repeatedly appear together, exposing structural relationships across the conversation.*

<img width="1749" height="734" alt="image" src="https://github.com/user-attachments/assets/a511552c-4439-43c6-a28a-c83addc4bb04" />


*Figure 7. Risk Overview panel. Relevance scoring maps detected thematic events to TotalEnergies-specific concern areas, showing which business risks are highest.*

---
## 3. Architecture Choices

### High-Level Architecture

The system is designed as a modular pipeline:

```
[Data Sources]
    ->
[Ingestion Layer]
    ->
[Processing and Filtering]
    ->
[Analysis Engine]
    ->
[Storage]
    ->
[Dashboard]
```

In the MVP, this is implemented as a sequential orchestrator in `scripts/run_pipeline.py` with typed handoffs between stages and incremental persistence in SQLite.

### Design Principles

- **Modularity** - Each stage has a clear contract boundary, and each analysis method is implemented as an independent module.
- **Extensibility** - New analysis methods can be added without redesigning ingestion or storage.
- **Auditability** - Intermediate outputs are typed, persisted, and inspectable rather than hidden inside a single opaque model call.
- **Near-real-time usefulness** - The architecture is optimized for turning fresh posts into usable signals quickly, even in a prototype setting.

### Technology Stack

| Layer | Choice | Rationale |
|---|---|---|
| Core language | Python 3.12 | Strong ecosystem for NLP, data processing, and pipeline orchestration. |
| Package and env management | `uv` | Fast, reproducible dependency management. |
| Linting and formatting | `ruff` | Fast quality checks with minimal tooling overhead. |
| Type checking | `ty` | Lightweight static type validation consistent with the modern Python toolchain. |
| Bluesky integration | `atproto` | Official SDK with typed responses for search and profile retrieval. |
| LLM extraction | `gpt-4o-mini` | Cost-effective structured extraction for entities, claims, and classification. |
| Embeddings | `text-embedding-3-small` | Shared vector representation for clustering and relevance scoring. |
| Validation and config | Pydantic v2 + `pydantic-settings` | Typed data contracts and environment-backed settings. |
| Storage | SQLite | Sufficient for a single-node MVP with resumable runs and simple persistence. |
| Clustering stack | UMAP + HDBSCAN | Effective event discovery from dense social signal without predefining cluster counts. |
| Pattern mining | `mlxtend` FP-Growth | Efficient discovery of frequent co-occurrence patterns. |
| Presentation | Streamlit | Fastest way to ship an interactive read-only intelligence dashboard. |

### Pipeline Architecture

The pipeline currently runs in six phases:

```
Phase 1  searchPosts x themed queries -> [BlueskyPost] -> SQLite
Phase 2  label_filter -> post_filter -> author_scorer -> [filtered posts]
Phase 3  llm_enrichment + entity_resolver -> [PostEnrichment] -> SQLite
Phase 4  embed_posts -> UMAP -> HDBSCAN -> cluster_scoring -> [EventCluster] -> SQLite
Phase 5  relevance_scoring -> [TotalEnergiesRelevance]
Phase 6  entity_network + association_rules + actor_network + sequential_patterns
       -> pipeline_output.json -> Streamlit dashboard
```

Phases 1-5 persist results incrementally, which makes the workflow resumable. Enrichment is memoised, so reruns can reuse prior post analysis and avoid repeated LLM cost.

### Analysis Layer

The analysis engine is intentionally multi-method rather than single-model. Each module answers a different intelligence question:

- **Embeddings and clustering** - What events are being discussed?
- **Corroboration and confidence scoring** - Which events appear better supported?
- **Temporal trajectory** - Is the situation escalating, stabilising, or declining?
- **Entity resolution and co-occurrence** - Which actors, locations, and organisations consistently appear together?
- **Actor-target graphing** - Who is doing what to whom?
- **Association rule mining** - Which patterns recur more often than chance would suggest?
- **Sequential patterns** - What tends to appear before escalation spikes?
- **Relevance scoring** - Which events matter most to TotalEnergies specifically?

### Engineering Best Practices

The implementation follows a modern Python workflow:

- Reproducible environments through `uv`
- Fast linting and formatting with `ruff`
- Static type checking with `ty`
- Pydantic models at data boundaries to reduce schema drift
- Deterministic settings where possible, including fixed random seeds in clustering
- Clear module boundaries

---

## 4. Plan for Scaling to Production

### Production Requirements

A production version of this system would need to:

- Handle higher-volume real-time streams reliably
- Support concurrent analysts and consumers
- Deliver low-latency updates during active geopolitical events
- Preserve auditability and traceability for downstream decision support

### Proposed Infrastructure & Scaling Strategy
One realistic production shape would look like this:

- **Ingestion** - Kafka or AWS Kinesis for real-time stream intake, with Bluesky Jetstream for complete coverage and `searchPosts` retained as historical backfill.
- **Processing** - Containerised workers in Docker, orchestrated with Kubernetes or AWS EKS, handling filtering, enrichment, and analysis asynchronously.
- **Raw storage** - S3 for immutable raw payload retention and replay.
- **Structured storage** - PostgreSQL for transactional metadata and `pgvector` or Elasticsearch for efficient similarity search and event retrieval.
- **API layer** - FastAPI service in front of the pipeline for run triggering, status inspection, alert delivery, and dashboard consumption.
- **Frontend** - Streamlit for the prototype, with the option to move to a dedicated frontend hosted behind CloudFront or Vercel if product requirements expand.


#### These infrastructure would enable and support the following methods for scaling:
- **Horizontal scaling** - Add workers for ingestion, enrichment, and analysis independently.
- **Stream partitioning** - Split workloads by source, language, or time window.
- **Async model workloads** - Decouple heavy NLP and embedding work from ingestion so bursts do not block collection.
- **Caching** - Reuse embeddings, enrichments, and concern-vector calculations wherever possible.

### Reliability Considerations

- **Fault-tolerant ingestion** with replayable queues
- **Retry mechanisms** around external APIs and model calls
- **Monitoring and alerting** through CloudWatch, Prometheus, or equivalent
- **Structured logging** for pipeline observability and incident debugging
- **Access control and auditing** for any analyst-facing production deployment

### Recommended Production Enhancements

- **Multi-platform ingestion** - Extend beyond Bluesky to X, Telegram, RSS, and curated domain feeds.
- **Expanded source curation** - Maintain a reviewed, versioned allowlist of high-value outlets and expert accounts.
- **Expert-authored concern vectors** - Replace generic concern descriptions with risk definitions written by domain specialists.
- **Feedback loop** - Let analysts mark clusters as useful or noisy, then use that signal to improve ranking, filtering, and author scoring.
- **Alerting layer** - Trigger notifications when a cluster is simultaneously high-confidence, high-relevance, and escalatory.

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

**Test coverage**: 122 unit tests + integration tests. All passing.  
**Quality gates**: ruff lint + format, ty type checking — all clean.

*Built with Python 3.12, the Astral toolchain (uv, ruff, ty), OpenAI gpt-5-mini + text-embedding-3-small, UMAP, scikit-learn HDBSCAN, mlxtend FP-Growth, NetworkX, and the AT Protocol.*
