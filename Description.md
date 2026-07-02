# PhysicsAI — Complete System Description

> An autonomous, multi-agent research platform for physics students and researchers.
> Built to do what chat assistants cannot: maintain persistent state across agents,
> verify claims against real literature, and compound knowledge over time.

---

## Table of Contents

1. [What it is](#1-what-it-is)
2. [System Architecture](#2-system-architecture)
3. [The 12 Agents](#3-the-12-agents)
4. [DAG Orchestration](#4-dag-orchestration)
5. [Memory System](#5-memory-system)
6. [Model Usage & Routing](#6-model-usage--routing)
7. [Data Layer](#7-data-layer)
8. [API Surface](#8-api-surface)
9. [Frontend Design & Journey](#9-frontend-design--journey)
10. [WebSocket Streaming](#10-websocket-streaming)
11. [Feedback & Self-Improvement](#11-feedback--self-improvement)
12. [Context Window Management](#12-context-window-management)
13. [Known Gaps & Audit Findings](#13-known-gaps--audit-findings)
14. [Running the Stack](#14-running-the-stack)

---

## 1. What it is

PhysicsAI is not a chatbot wrapper. It is a pipeline of specialized agents that share state,
verify each other's output, and build a compounding knowledge base across research sessions.

The core premise: a chat assistant answers one prompt at a time from a frozen context window.
This platform's advantage is that agents share state — literature findings inform hypotheses,
hypotheses get checked against verification, verified claims flow into reports — automatically,
without the user re-pasting context.

### What it can do that ChatGPT/Claude cannot

| Capability | Chat assistant | PhysicsAI |
|---|---|---|
| Cite a specific paper section | No (hallucinated) | Yes (arXiv ID from vector store) |
| Remember what you researched last week | No | Yes (episodic memory in PostgreSQL) |
| Detect contradictions between two papers | No | Yes (ContradictionAgent in DAG) |
| Verify a claim symbolically + against literature | No | Yes (SymPy + CrossReferencer) |
| Run a parametric physics simulation | No | Yes (4 simulation domains) |
| Flag research gaps not covered by any paper | No | Yes (GapDiscoveryAgent + Neo4j graph) |
| Self-revise a generated report | No | Yes (Writer → Reviewer → Rewriter loop) |
| Adapt teaching to what you already know | No | Yes (Notebook-aware teaching agent) |

---

## 2. System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        CLIENT LAYER                              │
│   Bootstrap 5.3 SPA (frontend-bs/)  ←→  WebSocket + REST        │
└─────────────────────────┬───────────────────────────────────────┘
                          │  HTTP :8000 / WS :8000/ws/{clientId}
┌─────────────────────────▼───────────────────────────────────────┐
│                       FASTAPI LAYER                              │
│   28 router modules  ·  RequestTimingMiddleware  ·  CORS         │
│   Lifespan: DB init → VectorStore → GraphStore → ModelRegistry   │
│             → BackgroundCurator → MemoryCleanup                  │
└──────┬──────────┬─────────────┬──────────────┬──────────────────┘
       │          │             │              │
┌──────▼──┐  ┌───▼────┐  ┌────▼─────┐  ┌────▼──────────────────┐
│AGENT    │  │MEMORY  │  │ RETRIEVAL│  │ SERVICES               │
│LAYER    │  │LAYER   │  │ LAYER    │  │                        │
│         │  │        │  │          │  │ BackgroundCurator      │
│12 agents│  │Episodic│  │ BM25     │  │ (continuous arXiv scan)│
│Director │  │Semantic│  │ ChromaDB │  │                        │
│(DAG     │  │Proced- │  │ Hybrid   │  │ ObservabilityMiddleware │
│orchestr)│  │ural    │  │ Fusion   │  │ SLO tracker            │
│         │  │LongTerm│  │ Reranker │  │ MetricsRegistry        │
└──────┬──┘  └───┬────┘  └────┬─────┘  └────────────────────────┘
       │          │             │
┌──────▼──────────▼─────────────▼───────────────────────────────┐
│                        DATA LAYER                               │
│                                                                 │
│   PostgreSQL 18          ChromaDB (embedded)    Neo4j           │
│   ─────────────          ─────────────────────  ─────────────  │
│   projects               paper embeddings       concept graph   │
│   papers                 chunk vectors          relation graph  │
│   research_tasks         semantic memories      gap detection   │
│   hypotheses                                    ontology        │
│   research_reports                                              │
│   experimental_data                                             │
│   agent_memories                                                │
│   episodic_memories                                             │
│   performance_logs                                              │
│   experiment_runs                                               │
│   notebook_entries                                              │
│   feedback_submissions                                          │
│   provenance_statements                                         │
└────────────────────────────────────────────────────────────────┘
                          │
┌─────────────────────────▼──────────────────────────────────────┐
│                     INFERENCE LAYER                              │
│                                                                  │
│   Ollama (local)                                                 │
│   ─────────────────────────────────────────────────────────     │
│   ModelRouter: capability-based dispatch                         │
│   ModelRegistry: health checks, benchmark tracking              │
│   Capabilities: reasoning, summarization, math, code,           │
│                 classification, extraction, creative             │
└────────────────────────────────────────────────────────────────┘
```

### Key architectural decisions

**DAG over linear chains.** The literature review runs search, knowledge extraction,
contradiction detection, and gap discovery in parallel, then fans back in to the report writer.
This halves wall-clock time vs. a sequential pipeline.

**Embedded ChromaDB, not a cloud vector store.** Zero network latency for retrieval.
The trade-off is single-machine scale — acceptable for a research workstation.

**Ollama for local inference.** No API keys, no data leaving the machine, no rate limits.
The ModelRouter discovers what models are available at startup and routes by capability,
so swapping models is a config change, not a code change.

**PostgreSQL as the event store.** Episodic memory, notebook entries, provenance statements,
and feedback all land in Postgres. This makes them queryable with SQL and durable across restarts.

**WebSocket for streaming.** The ResearchDirector emits `agent_update`, `stream_token`,
and `progress` events over a persistent WebSocket connection, giving the frontend a live view
of what each agent is doing as it happens.

---

## 3. The 12 Agents

### 3.1 ResearchDirector (`agents/director.py`)
The orchestrator. Does not perform research itself — builds and executes a TaskGraph
(DAG) of the right sub-agents for the requested action. Handles three modes:
- `literature_review` — 7-node DAG
- `generate_paper` — sequential chain with a self-revision loop
- `generate_hypotheses` — gap-first, then hypothesis generation

Before starting any research, the Director queries all three memory tiers for prior work
on the same topic. After finishing, it writes findings back to memory so future sessions
compound on prior work.

### 3.2 SearchAgent (`agents/search.py`)
Searches arXiv (live API) and the local ChromaDB vector store simultaneously.
Deduplicates results by arXiv ID. Stores new papers to PostgreSQL and indexes chunks
into ChromaDB. Emits progress events so the frontend can show papers as they arrive.

### 3.3 ReaderAgent (`agents/reader.py`)
Downloads and parses PDFs from arXiv. Extracts full text, splits into chunks with overlap,
and runs each chunk through the LLM for key-claim extraction. Feeds extracted text into
the vector store for retrieval.

### 3.4 KnowledgeExtractorAgent (`agents/knowledge_extractor.py`)
Runs over the paper set from SearchAgent. Extracts structured knowledge:
concepts, methods, experimental setups, key claims, and relations between papers.
Writes extracted concepts and relations into the Neo4j graph store.

### 3.5 ContradictionAgent (`agents/contradiction.py`)
Takes the paper set, pre-filters to topically overlapping pairs, and calls the LLM
to identify genuine contradictions (not just different approaches — actual conflicting findings).
Returns structured `{paper1, paper2, conflict, severity}` objects that flow into the report.

### 3.6 GapDiscoveryAgent (`agents/gap_discovery.py`)
Two-stage: first queries Neo4j for concepts with few papers (graph-based gaps),
then falls back to an LLM pass when the graph is sparse.
Returns `{gap, type, opportunity, priority}` objects categorized as
experimental / theoretical / methodological / application gaps.

### 3.7 HypothesisAgent (`agents/hypothesis.py`)
Receives the gap list from GapDiscoveryAgent. For each gap, generates testable hypotheses
with separate `novelty_score`, `feasibility_score`, and `impact_score` fields.
Sorts hypotheses by combined novelty + impact before returning.
**Known gap: does not run hypotheses through ClaimVerification before presenting them.**

### 3.8 ReportWriterAgent (`agents/report_writer.py`)
Consumes papers, contradictions, gaps, and evidence from upstream agents.
Writes literature reviews or full research papers in Markdown or LaTeX.
Has a `rewrite()` method called by the Director when the ReviewerAgent flags quality < 7.0.

### 3.9 ReviewerAgent (`agents/reviewer.py`)
Performs structural checks (word count, citation presence, section completeness) before
calling the LLM for a content-level critique. Returns `{score, needs_rewrite, strengths,
weaknesses, suggestions}`. Triggers the Rewriter when score < 7.0.

### 3.10 ReflectionAgent (`agents/reflection.py`)
Post-process agent. Runs after the full report is produced. Computes a `quality_score`
(0–10) from paper count, depth, breadth, and originality metrics. Returns strengths
and weaknesses without calling the LLM (deterministic scoring).

### 3.11 StatisticalAnalysisAgent (`agents/statistical_analysis.py`)
Processes uploaded experimental data (CSV / JSON). Computes descriptive stats,
correlation matrices, and distribution fits. Feeds results into the paper-writing
workflow when experimental data is uploaded alongside a research topic.

### 3.12 RetrievalReasoningAgent (`agents/retrieval_reasoning.py`)
Hybrid retrieval (BM25 + vector) with query expansion and cross-encoder reranking.
Called before report writing to surface the most relevant paper chunks for the specific
topic, rather than relying on the raw search results alone.

---

## 4. DAG Orchestration

The `execution/dag.py` implements a lightweight directed-acyclic-graph scheduler.
Tasks declare their dependencies; the scheduler runs all tasks whose dependencies are
satisfied concurrently, waits for them, then unblocks the next tier.

### Literature review DAG

```
search ──────────────────────────────────┐
  │                                      │
  ├──► extract_knowledge                 │
  │                                      │
  ├──► contradiction                     ├──► report ──► plagiarism ──► reflection
  │                                      │
  └──► gap_discovery ────────────────────┘
```

Wall-clock time: `max(search) + max(extract, contradiction, gap) + report + plagiarism`
rather than the sum of all steps.

### Paper-writing chain

```
search ──► [stats if data] ──► retrieval_reasoning ──► writer ──► reviewer
                                                                        │
                               rewriter ◄──── (if score < 7.0) ────────┘
```

The feedback loop runs at most once to avoid infinite revision cycles.

---

## 5. Memory System

Four tiers, each serving a different time horizon:

### 5.1 Episodic memory (`memory/episodic.py`)
**What:** Timestamped event log in PostgreSQL (`episodic_memories` table).
**Stores:** Search queries, paper sets found, agent actions, errors.
**Used for:** "What did I search for last Tuesday?" — surfaces prior searches on the same topic
before starting new research, so the Director skips re-fetching already-known papers.
**Retention:** Auto-pruned after 30 days.

### 5.2 Semantic memory (`memory/semantic.py`)
**What:** Concept embeddings in ChromaDB.
**Stores:** Extracted concepts, report summaries, key findings — each as a vector.
**Used for:** "Find everything related to topological insulators" — cross-session concept linking.
**Retention:** Permanent until manually cleared.

### 5.3 Procedural memory (`memory/procedural.py`)
**What:** Strategy performance records.
**Stores:** Which retrieval strategies, model choices, and prompt approaches performed well
on which types of topics.
**Used for:** Routing future tasks to the strategy that worked best in the past.

### 5.4 Long-term memory (`memory/long_term.py`)
**What:** High-value distilled knowledge in PostgreSQL (`agent_memories` table).
**Stores:** Verified facts, confirmed hypotheses, key paper findings explicitly saved by the user.
**Retention:** Permanent, never auto-pruned.

### 5.5 MemoryManager (`memory/memory_manager.py`)
Unified interface. `recall_for_topic(topic)` fires all four queries concurrently
and returns a merged dict. `remember_*()` methods write to the appropriate tier.
The Director calls both at the start and end of every research session.

---

## 6. Model Usage & Routing

### ModelRouter (`utils/model_router.py`)
At startup, pings Ollama to discover what models are installed. Maintains a
capability → model mapping. Routes each task to the best available model for that
capability type:

| Capability | Typical model | Used by |
|---|---|---|
| `reasoning` | `llama3:70b` or best available | Director, Hypothesis, Reviewer |
| `summarization` | `llama3:8b` | ReportWriter prose |
| `math` | `deepseek-coder` or `mistral` | Math Solver, Verification |
| `code` | `deepseek-coder` | Simulation parameter parsing |
| `classification` | `llama3:8b` | ContradictionAgent stance |
| `extraction` | `llama3:8b` | KnowledgeExtractor, Reader |
| `creative` | `llama3:70b` | HypothesisAgent |

### ModelRegistry (`registry/model_registry.py`)
Tracks health, benchmark scores, and latency for every model.
Exposes `/api/registry/capabilities/{capability}` so the frontend can show
which model is handling each task.

### Fallback logic
If the preferred model is unavailable, ModelRouter falls back through a priority list
to any model that satisfies the capability. If no model satisfies it, the agent
raises a `ModelUnavailableError` which the Director surfaces as a structured error
(not a silent failure).

---

## 7. Data Layer

### PostgreSQL 18 (primary store)
Core tables: `projects`, `papers`, `research_tasks`, `hypotheses`,
`research_reports`, `experimental_data`.

Runtime tables (created at startup if absent):
`agent_memories`, `episodic_memories`, `performance_logs`,
`experiment_runs`, `research_notebook_entries`,
`feedback_submissions`, `provenance_statements`.

All async via SQLAlchemy + asyncpg.

### ChromaDB (vector store, embedded)
Two collections:
- `paper_chunks` — 512-token overlapping chunks from paper PDFs and abstracts
- `semantic_memories` — concept embeddings from KnowledgeExtractor

Retrieval pipeline: query expansion (3 variants) → BM25 + vector hybrid search
→ cross-encoder reranking → top-k to agent.

### Neo4j (graph store)
Nodes: `Concept`, `Paper`, `Method`, `Finding`.
Edges: `RELATED_TO`, `CONTRADICTS`, `USES_METHOD`, `SUPPORTS`, `CITES`.
Used by: GapDiscoveryAgent (sparse concept detection), OntologyAPI (physics taxonomy),
KnowledgeGraphPage (frontend visualization).

### In-memory cache (`cache/manager.py`)
LRU cache for expensive computed results (paper embeddings, frequent API responses).
Backed by no external service — lives in process memory and resets on restart.

---

## 8. API Surface

28 router modules, 140+ endpoints. All open (no auth). Base URL: `http://localhost:8000`.

### Core research

| Method | Path | What it does |
|---|---|---|
| `POST` | `/api/research/search` | Search arXiv + local library for a topic |
| `GET` | `/api/research/tasks` | List past research task records |
| `GET` | `/api/agents/status` | Ollama status + all agent health |
| `WS` | `/ws/{clientId}` | Bidirectional: send task, receive streaming updates |

### Projects

| Method | Path | What it does |
|---|---|---|
| `POST` | `/api/projects/` | Create project (name, topic, description) |
| `GET` | `/api/projects/` | List all projects |
| `GET` | `/api/projects/{id}` | Get single project |
| `DELETE` | `/api/projects/{id}` | Delete project |

### Papers

| Method | Path | What it does |
|---|---|---|
| `GET` | `/api/papers/` | List papers (filter by project, source, limit) |
| `GET` | `/api/papers/{id}` | Full paper record including extracted concepts |

### Upload

| Method | Path | What it does |
|---|---|---|
| `POST` | `/api/upload/paper` | Upload PDF, extract text, store to DB |
| `POST` | `/api/upload/experimental-data` | Upload CSV/JSON experimental data |
| `POST` | `/api/upload/index-paper/{id}` | Index a paper's chunks into ChromaDB |

### Math

| Method | Path | What it does |
|---|---|---|
| `POST` | `/api/math/extract` | Extract LaTeX equations from a block of text |
| `POST` | `/api/math/solve` | Symbolically solve equation for a variable (SymPy) |
| `POST` | `/api/math/simplify` | Simplify a LaTeX expression |
| `POST` | `/api/math/expand` | Expand a LaTeX expression |
| `POST` | `/api/math/factor` | Factor a LaTeX expression |
| `POST` | `/api/math/symbols` | Return free symbols in an expression |
| `POST` | `/api/math/equivalent` | Check if two expressions are symbolically equal |
| `POST` | `/api/math/extract-from-image` | OCR + LaTeX extraction from a PNG/JPEG |
| `GET` | `/api/math/constants` | Physics constants reference table |
| `GET` | `/api/math/engine/status` | SymPy availability check |

### Teaching

| Method | Path | What it does |
|---|---|---|
| `POST` | `/api/teaching/explain` | Explain a concept at a given level |
| `POST` | `/api/teaching/analogy` | Generate an analogy for a concept |
| `POST` | `/api/teaching/questions` | Generate Socratic questions |
| `POST` | `/api/teaching/exercises` | Generate exercises for a topic |
| `POST` | `/api/teaching/exercises/check` | Grade a student's solution |
| `POST` | `/api/teaching/learning-path` | Ordered learning path to reach a concept |
| `POST` | `/api/teaching/lesson-plan` | Structured lesson plan with objectives |
| `GET` | `/api/teaching/prerequisites/{concept}` | Tiered prerequisites tree |
| `GET` | `/api/teaching/related/{concept}` | Related concepts and relationships |

### Simulation

| Method | Path | What it does |
|---|---|---|
| `GET` | `/api/simulation/catalog` | List all simulations (filter by category) |
| `GET` | `/api/simulation/catalog/{name}` | Simulation metadata and parameter schema |
| `POST` | `/api/simulation/run/{name}` | Execute simulation, return time-series + scalars |

Simulation categories: `classical` (damped oscillator, projectile, pendulum),
`quantum` (particle in box, harmonic oscillator, hydrogen atom),
`waves` (standing waves, interference, Doppler),
`thermodynamics` (ideal gas, heat engine, Carnot).

### Verification

| Method | Path | What it does |
|---|---|---|
| `POST` | `/api/verification/claim` | Verify a claim against paper library + consistency checks |
| `POST` | `/api/verification/paper` | Verify all claims in a paper excerpt |
| `POST` | `/api/verification/equations` | Check equations against physics constants |
| `POST` | `/api/verification/consistency` | Deterministic internal consistency checks |

### Discovery & Hypotheses

| Method | Path | What it does |
|---|---|---|
| `GET` | `/api/discovery/hypotheses` | List stored hypotheses (filter by status) |
| `POST` | `/api/discovery/hypotheses/generate` | Generate a hypothesis bridging two concepts |
| `GET` | `/api/discovery/frontiers` | Detected research frontiers (from graph analysis) |
| `GET` | `/api/discovery/frontiers/seeded` | Pre-seeded frontiers (fast, no computation) |
| `POST` | `/api/discovery/bridge` | Find conceptual bridges between two domains |
| `POST` | `/api/discovery/explore` | Full frontier exploration (slow, comprehensive) |
| `GET` | `/api/discovery/model` | World model summary (concepts, laws, relations) |

### Notebook

| Method | Path | What it does |
|---|---|---|
| `POST` | `/api/notebook/entries` | Create entry (note, equation, hypothesis, observation) |
| `GET` | `/api/notebook/entries` | Search and filter entries |
| `GET` | `/api/notebook/entries/{id}` | Get single entry with related entries |
| `PUT` | `/api/notebook/entries/{id}` | Update content or tags |
| `DELETE` | `/api/notebook/entries/{id}` | Archive entry |
| `GET` | `/api/notebook/stats` | Entry counts by type and project |
| `GET` | `/api/notebook/types` | Available entry type enum values |

### Provenance

| Method | Path | What it does |
|---|---|---|
| `POST` | `/api/provenance/track` | Record a statement with source paper and reasoning chain |
| `GET` | `/api/provenance/search` | Search tracked statements by text or agent |
| `GET` | `/api/provenance/{id}` | Full provenance chain for a statement |
| `POST` | `/api/provenance/annotate` | Annotate text with provenance inline |

### Workflows

| Method | Path | What it does |
|---|---|---|
| `GET` | `/api/workflows/` | List all DAG workflow runs |
| `GET` | `/api/workflows/{id}` | Status, results, and timing for a run |
| `POST` | `/api/workflows/{id}/cancel` | Cancel a running workflow |
| `GET` | `/api/workflows/{id}/checkpoints` | Mid-run checkpoints for recovery |

### Artifacts

| Method | Path | What it does |
|---|---|---|
| `POST` | `/api/artifacts/` | Store a versioned artifact (report, dataset, figure) |
| `GET` | `/api/artifacts/` | List artifacts (filter by type, project, tags) |
| `GET` | `/api/artifacts/{id}` | Get artifact with full version history |
| `PUT` | `/api/artifacts/{id}` | Update artifact content (creates new version) |
| `DELETE` | `/api/artifacts/{id}` | Delete artifact |

### Experiment Tracking

| Method | Path | What it does |
|---|---|---|
| `POST` | `/api/experiment/runs` | Start an experiment run (model, strategy, prompt version) |
| `GET` | `/api/experiment/runs` | List runs with filtering |
| `POST` | `/api/experiment/runs/{id}/scores` | Record a benchmark score for a run |
| `POST` | `/api/experiment/compare` | Side-by-side comparison of multiple runs |
| `GET` | `/api/experiment/summary` | Aggregate stats across all runs |

### Evaluation

| Method | Path | What it does |
|---|---|---|
| `GET` | `/api/evaluation/categories` | Available benchmark categories |
| `GET` | `/api/evaluation/datasets/{category}` | Dataset items for a category |
| `POST` | `/api/evaluation/run` | Run benchmarks for a model across categories |
| `POST` | `/api/evaluation/compare` | Compare multiple models on benchmarks |

### Observability

| Method | Path | What it does |
|---|---|---|
| `GET` | `/api/observability/metrics` | Full in-process metrics snapshot |
| `GET` | `/api/observability/health` | Deep active-probe health for all subsystems |
| `GET` | `/api/observability/slo` | SLO status (green/amber/red) per service |
| `GET` | `/api/observability/logs` | Ring-buffer of recent structured logs |
| `GET` | `/api/observability/dashboard` | Aggregated monitoring view |

### Dashboard

| Method | Path | What it does |
|---|---|---|
| `GET` | `/api/dashboard/overview` | System overview: CPU, RAM, cache stats |
| `GET` | `/api/dashboard/agents` | Per-agent performance cards |
| `GET` | `/api/dashboard/models` | Model analytics (requests, latency) |
| `GET` | `/api/dashboard/workflow-timeline` | Recent workflow runs with timing |
| `GET` | `/api/dashboard/logs` | Recent log entries from ring buffer |

### Curator (continuous discovery)

| Method | Path | What it does |
|---|---|---|
| `POST` | `/api/curator/watch` | Register a topic for continuous arXiv monitoring |
| `DELETE` | `/api/curator/watch/{id}` | Stop watching a topic |
| `GET` | `/api/curator/watched` | List watched topics for a project |
| `GET` | `/api/curator/discoveries` | Recent papers found by the background curator |
| `POST` | `/api/curator/trigger` | Manually trigger a curator scan cycle |
| `GET` | `/api/curator/status` | Curator service health and last-run stats |

### Protocol / Message Bus

| Method | Path | What it does |
|---|---|---|
| `GET` | `/api/protocol/history` | Full agent message history (filter by agent, request) |
| `GET` | `/api/protocol/stats` | Message bus statistics |
| `POST` | `/api/protocol/publish` | Manually publish a message to the bus |

### Ontology

| Method | Path | What it does |
|---|---|---|
| `GET` | `/api/ontology/nodes` | Physics ontology nodes (filter by type, search) |
| `POST` | `/api/ontology/nodes` | Add a new concept to the ontology |
| `GET` | `/api/ontology/path` | Shortest path between two concepts |
| `GET` | `/api/ontology/neighborhood/{id}` | Concept neighborhood graph |

### Reporting

| Method | Path | What it does |
|---|---|---|
| `POST` | `/api/reporting/generate` | Generate a structured report (system metrics, research, etc.) |
| `POST` | `/api/reporting/export` | Export report as CSV / Markdown / JSON |
| `GET` | `/api/reporting/history` | Report generation history |

### Plugins

| Method | Path | What it does |
|---|---|---|
| `GET` | `/api/plugins/` | List installed plugins |
| `POST` | `/api/plugins/install` | Install a plugin from a module path |
| `POST` | `/api/plugins/{name}/execute` | Execute a plugin with input data |
| `GET` | `/api/plugins/{name}/health` | Plugin health check |

### Feedback & Self-Improvement

| Method | Path | What it does |
|---|---|---|
| `POST` | `/api/feedback/` | Submit feedback on an agent response |
| `GET` | `/api/feedback/aggregate` | Aggregated scores by agent, task type, date |
| `GET` | `/api/feedback/recommendations` | LLM-generated improvement recommendations |
| `GET` | `/api/improvement/performance` | Per-operation performance metrics |
| `GET` | `/api/improvement/weaknesses` | Detected weak areas by topic/operation |
| `POST` | `/api/improvement/optimize` | Run strategy optimizer and return suggestions |
| `POST` | `/api/improvement/assess` | Full self-assessment report |

### Health

| Method | Path | What it does |
|---|---|---|
| `GET` | `/health` | Simple ping — `{status: "ok"}` |
| `GET` | `/api/health` | Detailed: DB, vector store, graph store, model router |
| `GET` | `/metrics` | Full metrics snapshot for monitoring |

---

## 9. Frontend Design & Journey

### Technology
- **Bootstrap 5.3** via CDN — no build step, no PostCSS, opens by serving a folder
- **Vanilla ES modules** — no framework lock-in
- **Bootstrap Icons 1.11** — consistent iconography across all pages
- **Google Fonts CDN** — Source Serif 4 (hero/editorial moments) + Inter (UI)
- **Chart.js 4.4** — lazy-loaded only on the Simulation page

### Design system
All colour and spacing tokens live in a single `:root` block in `styles/main.css`.
No hardcoded hex values appear in components — every colour references a CSS variable.

```css
--bg:            #0d0f14   /* page background */
--surface-1:     #151820   /* cards, sidebar */
--surface-2:     #1e2230   /* inputs, code blocks */
--accent:        #6c8aff   /* one colour, used sparingly */
--text-primary:  #e8eaf0
--text-secondary:#8b90a0
--border:        rgba(255,255,255,.07)
```

### User journey

**Landing page** (`index.html`)
Animated canvas particle field in the hero (floating dots + connecting lines + shooting stars,
mouse-reactive). Serif headline. Feature grid. Architecture explainer (3-step). Stack pills.
CTA → `app.html`.

**App shell** (`app.html`)
Persistent sidebar with active-state highlighting, project switcher, and a live connection
status indicator (dot + text) driven by a health-check ping every 15 seconds.
Collapses to Bootstrap Offcanvas on mobile (< 768px).

**Research Chat** — primary workflow. Three mode cards (literature review / write paper /
hypotheses). Topic input. "Run Research" button sends action over WebSocket. Agent updates
arrive as `agent_update` messages; response tokens arrive as `stream_token` messages and
are appended to the streaming bubble character-by-character. Thinking indicator shown while
waiting for first token.

**Papers Library** — grid/list toggle, search filter (local, no API call), source filter
dropdown. Paper detail modal shows abstract, extracted concepts, and external links.

**Teaching Agent** — concept + level input. Five actions: explain, analogy, exercises,
Socratic questions, learning path. Prerequisites and related concepts auto-load in the
right sidebar when a concept is entered.

**Math Solver** — tabbed: text input or image upload. Actions: extract, simplify, expand,
factor, solve (with variable input), symbols. "Use this" button on extracted equations
pre-fills the input and switches tabs.

**Simulation** — category filter → simulation catalog list → dynamic parameter input
(auto-generated from the server's parameter schema) → run → Chart.js line chart
(lazy-loaded) + scalar results grid.

**Verification** — three tabs: claim / paper text / consistency. Verdict rendered as
pass/fail/uncertain badge with evidence score bar and supporting evidence cards.

**Hypotheses** — concept A + concept B inputs, generate button. Library of stored
hypotheses with expand/collapse, status filter, and score bars (novelty, feasibility, impact).
Research frontiers shortcut fills concept A.

**Notebook** — two-panel editor. Entry list (searchable, filterable by type) on the left.
Full CRUD editor on the right with title, type selector, content area, and tag input.

**Upload** — drag-and-drop PDF with animated progress bar. CSV/JSON upload for
experimental data. Recent uploads list showing indexing status.

**Dashboard** — system overview metrics (CPU, RAM, cache), agent performance cards,
model analytics, workflow timeline, live log tail with auto-scroll.

### Routing
Hash-based (`#research`, `#papers`, etc.). Each page is a JS module with a `render(container, context)` export. The router dynamically imports the module on navigation and renders into `#page-content`. No page reloads.

---

## 10. WebSocket Streaming

**Endpoint:** `ws://localhost:8000/ws/{clientId}`

The client generates a unique `clientId` at startup and reuses it across the session.
The WebSocket manager (`js/websocket.js`) auto-reconnects after 3 seconds on disconnect.

### Message types (server → client)

```jsonc
// Agent lifecycle event
{
  "type": "agent_update",
  "agent": "search",          // which agent
  "status": "running",        // running | done | error
  "message": "Found 14 papers on quantum tunnelling",
  "data": { ... }             // structured payload (papers, scores, etc.)
}

// Token streaming (LLM output)
{
  "type": "stream_token",
  "token": "The",             // one token
  "done": false               // true on final token
}

// Progress bar
{
  "type": "progress",
  "step": 3,
  "total": 7,
  "progress": 3
}
```

### Message types (client → server)

```jsonc
{
  "action": "literature_review",   // | "generate_paper" | "generate_hypotheses"
  "topic": "quantum error correction",
  "project_id": "uuid",
  "max_results": 20
}
```

---

## 11. Feedback & Self-Improvement

### Feedback collection (`api/feedback.py`)
Users can submit ratings (correctness, completeness, helpfulness) on any agent response
via `POST /api/feedback/`. Feedback is linked to `request_id` and `agent_name`.

### Aggregation & recommendations
`GET /api/feedback/recommendations` calls the LLM to generate actionable improvement
suggestions from aggregated feedback scores per agent. These are not yet wired back into
agent prompts automatically.

### Self-improvement loop (`improvement/`)
`PerformanceTracker` logs every agent operation: success/failure, latency, topic, score.
`WeaknessDetector` identifies operations and topics with below-average scores.
`StrategyOptimizer` reads the weakness profile and suggests which retrieval strategies,
model choices, or prompt approaches to change.
`SelfAssessor` synthesizes all of this into a human-readable report available at
`POST /api/improvement/assess`.

**Current status:** The loop computes recommendations but does not automatically
apply them. The next step is closing the loop — having the ModelRouter consult
`StrategyOptimizer` at routing time rather than only on demand.

---

## 12. Context Window Management

### The problem
Ollama models have fixed context windows (typically 4k–32k tokens depending on model).
A full literature review over 20 papers can exceed this easily if all paper text is
concatenated naively.

### Current strategies

**Chunked retrieval.** Papers are split into 512-token chunks with 64-token overlap.
The RetrievalReasoningAgent retrieves the top-k most relevant chunks for the specific
topic rather than full papers, keeping the prompt well within the context window.

**Summarize-then-reason.** ReaderAgent extracts key claims from each paper chunk
rather than passing raw text to later agents. The report writer receives structured
claim objects, not full-text papers.

**DAG parallelism.** Each agent works on its slice independently. ContradictionAgent
receives only the 8 most topically relevant papers (pre-filtered). GapDiscoveryAgent
uses the Neo4j graph first and only calls the LLM when the graph is sparse.

**Progressive truncation.** When the paper set exceeds the context budget, the
ReportWriter truncates abstracts to 200 characters and limits author lists to 3.

### Known limitations
- No cross-session compaction. If a project accumulates hundreds of papers,
  retrieval quality depends entirely on the embedding model's ability to separate them.
- The teaching agent and math solver do not consult the notebook before responding,
  so they may re-explain material the user already understands.
- The report writer has no hard budget enforcer — a very large paper set can still
  overflow a smaller model's context.

---

## 13. Known Gaps & Audit Findings

Findings from a structured audit against research-quality principles:

| Area | Status | Gap |
|---|---|---|
| Citation tracing | Partial | arXiv IDs captured but not enforced in LLM prose |
| Confidence in prose | Partial | Scores computed, stay in JSON metadata, not shown to user |
| Shared memory | Implemented | Director reads/writes all memory tiers before/after research |
| Self-correction (reports) | Implemented | Writer→Reviewer→Rewriter loop, triggers at quality < 7.0 |
| Self-correction (hypotheses) | Missing | Hypotheses not verified before being shown as "novel" |
| Contradiction detection | Implemented | Full DAG integration with severity ratings |
| Hypothesis grounding | Partial | Scored but gaps not linked to source paper IDs |
| Falsifiability rating | Missing | Mentioned in prompt, not a separate scored field |
| Claim verification — math | Missing | `check_equivalent()` exists in SymPy module, never called |
| Math intermediate steps | Missing | Solver returns final answer only, no step-by-step working |
| Simulation assumption warnings | Missing | Parameter validation only, no physics validity envelope |
| Teaching personalisation | Missing | Does not query notebook before explaining |
| Report citation enforcement | Partial | LLM instructed to cite, not constrained to verified claims only |

---

## 14. Running the Stack

### Prerequisites
- Python 3.12
- PostgreSQL 18 on port 5432
- Neo4j (optional — graph features degrade gracefully without it)
- Ollama with at least one model installed (`ollama pull llama3`)
- Node.js (for `npx serve` in the frontend)

### Start the backend

```bash
cd backend
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

API docs: `http://localhost:8000/docs`

### Start the frontend

```bash
cd frontend-bs
npm run dev
# Opens http://localhost:4000
```

### Environment variables (`.env` at project root)

```env
DATABASE_URL=postgresql+asyncpg://user:pass@localhost:5432/physicsai
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=password
OLLAMA_BASE_URL=http://localhost:11434
```

### One-command start (Docker Compose)

```bash
docker-compose up -d
# Backend: localhost:8000
# Frontend (React original): localhost:3000
# PostgreSQL: localhost:5432
# Neo4j: localhost:7474
```
