# Current Architecture — PhysicsResearch AI

_Produced by architectural review on 2026-06-24_

---

## 1. System Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────┐
│                          Browser (React + Vite)                          │
│  ┌───────────────┐  ┌───────────────┐  ┌──────────────┐  ┌──────────┐  │
│  │ ResearchPage  │  │  PapersPage   │  │HypothesesPage│  │UploadPage│  │
│  └───────┬───────┘  └───────────────┘  └──────────────┘  └────┬─────┘  │
│          │  Zustand store (projects, papers, stream, results)  │        │
│          ▼                                                      ▼        │
│  ┌───────────────────────────────────────────────────────────────────┐  │
│  │  useWebSocket hook  ←──── WS events ────┐   Axios REST calls      │  │
│  └───────────────────────────────────────────────────────────────────┘  │
└───────────────────────────┬──────────────────────────┬──────────────────┘
                            │ ws://host/ws/{client_id} │ HTTP /api/*
                            ▼                          ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                       FastAPI Backend (uvicorn)                          │
│  ┌─────────────────────┐    ┌──────────────────────────────────────┐   │
│  │ RequestTimingMiddle │    │  APIRouters                          │   │
│  │ ware (telemetry)    │    │  /api/projects  /api/papers          │   │
│  └─────────────────────┘    │  /api/research  /api/upload          │   │
│                              │  /api/agents    /metrics  /health   │   │
│  ┌──────────────────────┐   └──────────────────────────────────────┘   │
│  │  WebSocket endpoint  │                                               │
│  │  /ws/{client_id}     │◄──► ConnectionManager (in-memory map)        │
│  └──────────┬───────────┘                                               │
│             │ asyncio.create_task                                        │
│             ▼                                                            │
│  ┌───────────────────────────────────────────────────────────────────┐  │
│  │                    ResearchDirector                                │  │
│  │   _route() → deterministic keyword routing (no LLM)               │  │
│  │   run_literature_review()   run_paper_writing()                   │  │
│  │   run_hypothesis_generation() run_data_analysis()                 │  │
│  └───────────────────────────────────────────────────────────────────┘  │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │
                    ┌────────────────┼─────────────────┐
                    ▼                ▼                  ▼
          ┌──────────────┐  ┌─────────────┐  ┌────────────────┐
          │  Agent Fleet │  │  Data Layer │  │   LLM Runtime  │
          └──────────────┘  └─────────────┘  └────────────────┘
```

---

## 2. Agent Fleet

```
ResearchDirector
│
├── SearchAgent           ← arXiv + Semantic Scholar + OpenAlex (asyncio.gather)
├── ReaderAgent           ← PDF parsing + chunking + vector indexing
├── KnowledgeExtractorAgent ← LLM extraction (3 concurrent, semaphore-guarded)
│
├── ContradictionAgent    ← REASONING_MODEL (DeepSeek-R1)
├── GapDiscoveryAgent     ← Graph query + PRIMARY_MODEL (Qwen2.5)
│
├── RetrievalReasoningAgent ← VectorSearch + GraphSearch + PRIMARY_MODEL synthesis
├── HypothesisAgent       ← REASONING_MODEL at temp 0.6
│
├── ReportWriterAgent     ← REASONING_MODEL streaming (literature review / full paper)
├── ReviewerAgent         ← Structural checks + PRIMARY_MODEL critique
├── ReflectionAgent       ← Fully deterministic scoring (no LLM)
│
└── StatisticalAnalysisAgent ← scipy stats (fully deterministic)
```

### Agent Interaction Diagram — Literature Review

```
Director
  │
  ├─[1]─► SearchAgent ──────────────────────────────────────────────────┐
  │         arXiv │ S2 │ OpenAlex (gathered)                            │
  │         → 20 papers                                                 │
  │                                                                     │
  ├─[2]─► KnowledgeExtractorAgent ◄───────────────────────────────── papers
  │         LLM×10 (3-concurrent) + vector upsert + graph add          │
  │         → concepts, methods, findings                               │
  │                                                                     │
  ├─[3+4]─► ContradictionAgent ─┐  (asyncio.gather)                   │
  │           LLM×1            │                                       │
  │         GapDiscoveryAgent ──┘                                      │
  │           GraphQuery + LLM×1                                       │
  │                                                                     │
  ├─[5]─► ReportWriterAgent (streaming)                               │
  │         REASONING_MODEL, streaming via WebSocket                   │
  │                                                                     │
  └─[6+7]─► VectorStore.plagiarism_check ─┐  (asyncio.gather)
             ReflectionAgent ─────────────┘
               (deterministic)
```

---

## 3. Dependency Graph

```
main.py
  ├── db.database          (SQLAlchemy async, PostgreSQL)
  ├── memory.vector_store  (ChromaDB embedded or HTTP)
  ├── memory.graph_store   (Neo4j async driver)
  ├── memory.long_term     (PostgreSQL agent_memories table)
  ├── cache.manager        (in-process TTL/LRU cache)
  ├── monitoring.telemetry (in-process metrics registry)
  ├── monitoring.middleware (Starlette request timing)
  └── api.*                (FastAPI routers)

agents.director
  ├── agents.search        → utils.llm, memory.vector_store, memory.graph_store
  ├── agents.reader        → utils.parsers, memory.vector_store, memory.graph_store
  ├── agents.knowledge_extractor → utils.llm, memory.vector_store, memory.graph_store
  ├── agents.contradiction → utils.llm
  ├── agents.gap_discovery → utils.llm, memory.graph_store
  ├── agents.retrieval_reasoning → utils.llm, memory.vector_store, memory.graph_store
  ├── agents.hypothesis    → utils.llm
  ├── agents.report_writer → utils.llm, memory.vector_store
  ├── agents.reviewer      → utils.llm
  ├── agents.reflection    (no external deps — deterministic)
  └── agents.statistical_analysis (scipy — no LLM)

utils.llm
  ├── httpx (Ollama HTTP)
  ├── _CircuitBreaker (in-process)
  └── _llm_cache (in-process TTL dict)
```

---

## 4. Request Lifecycle

### 4a. REST Request (e.g. GET /api/papers)

```
Browser → HTTP GET /api/papers?project_id=xxx
  → CORS middleware
  → RequestTimingMiddleware (start timer)
  → FastAPI router (api/papers.py)
  → SQLAlchemy AsyncSession (asyncpg → PostgreSQL)
  → JSON response
  → RequestTimingMiddleware (record duration)
  → Browser
```

### 4b. WebSocket Research Request

```
Browser (useWebSocket.send)
  → JSON: {action:"literature_review", payload:{topic, project_id}}
  → /ws/{client_id} endpoint in main.py
  → asyncio.create_task(director.handle(msg))   ← non-blocking
  → Director.run_literature_review(payload)
      [many async steps, emitting ws events throughout]
  → ws.send_agent_update(client_id, agent, status, message, data)
  → ws.send_stream_token(client_id, token, done)
  → Browser (useWebSocket.handleMessage)
      → Zustand store update
      → React re-render
```

---

## 5. Agent Lifecycle

```
1. Director instantiation
   ResearchDirector(vector_store, graph_store, ws_manager, client_id)
   NOTE: New instance created for EVERY WebSocket message — no reuse.

2. Routing
   director._route(request) → keyword matching → plan list + objective

3. Step execution
   Agents instantiated inline:
     agent = SearchAgent(vector_store, graph_store)
     papers = await agent.search(...)
   No pooling or reuse.

4. WebSocket emission
   await self.emit(agent_name, status, message, data)
   Sends JSON over active WebSocket connection.

5. Completion
   director goes out of scope → garbage collected
   Results delivered via final emit("director", "done", ..., results)
```

---

## 6. Data Flow

### Ingest (Upload)
```
PDF file
  → POST /api/upload/paper
  → parse_pdf() → title, abstract, full_text, sections, references
  → PostgreSQL INSERT (Paper row, source='upload')
  → POST /api/upload/index-paper/{id}
  → ReaderAgent.process_pdf()
  → chunk_text(full_text, 800, 150) → up to 20 chunks
  → for each chunk: OllamaEmbedder.embed() → ChromaDB upsert  ← SEQUENTIAL
  → GraphStore.add_paper(paper_id, title, year, authors, concepts, methods)
```

### Search
```
topic
  → SearchAgent.search(topic)
  → asyncio.gather(search_arxiv, search_semantic_scholar, search_openalex)
  → deduplicate by title_key
  → for each paper: VectorStore.upsert_paper()  ← SEQUENTIAL embedding calls
  → GraphStore.add_paper()                       ← SEQUENTIAL graph writes
  → return papers[]
```

### Knowledge Extraction
```
papers[]
  → KnowledgeExtractorAgent.extract_from_papers(papers[:10])
  → asyncio.Semaphore(3)
  → 3 concurrent LLM calls (ollama_chat with PRIMARY_MODEL)
  → for each result: vector upsert concepts, GraphStore.add_paper
  → aggregate: concepts, methods, key_findings, open_questions
```

### Report Writing (streaming)
```
topic + papers + contradictions + gaps
  → ReportWriterAgent.write_literature_review()
  → Build 2000-char paper summary block
  → ollama_stream(REASONING_MODEL, temp=0.3)
  → async for token in stream:
      ws_manager.send_stream_token(client_id, token)
      → Browser appends to streamText
  → _markdown_to_latex(content)
  → return {title, content, latex, references, word_count}
```

---

## 7. Memory Architecture (Current)

```
┌─────────────────────────────────────────────────────────┐
│                    Three-Store Memory                    │
│                                                         │
│  PostgreSQL (SQLAlchemy async)                          │
│  ├── projects, papers, research_tasks                   │
│  ├── hypotheses, research_reports, experimental_data    │
│  └── agent_memories (LongTermMemory — UNDERUSED)        │
│                                                         │
│  ChromaDB (embedded PersistentClient or HTTP)           │
│  ├── papers     (BGE-M3 1024-dim, cosine)               │
│  ├── concepts                                           │
│  ├── hypotheses                                         │
│  └── experimental_data                                  │
│                                                         │
│  Neo4j (async driver)                                   │
│  ├── Paper → COVERS → Concept                          │
│  ├── Paper → USES → Method                             │
│  ├── Author → AUTHORED → Paper                         │
│  └── Paper → CITES → Paper                             │
└─────────────────────────────────────────────────────────┘
```

**CRITICAL GAP**: `LongTermMemory` and `CacheManager` are instantiated but the
`ResearchDirector` **never imports or uses either**. All cross-session knowledge
is silently discarded.

---

## 8. Bottlenecks

| # | Location | Type | Description | Severity |
|---|----------|------|-------------|----------|
| B1 | `OllamaEmbedder.embed()` | Performance | Sequential HTTP calls per text — no batching. For 20 papers × 20 chunks = 400 individual `/api/embeddings` calls | **CRITICAL** |
| B2 | `KnowledgeExtractorAgent` | Throughput | 10 LLM calls per review (3-concurrent). At 5–30s each this is 17–100s minimum | **HIGH** |
| B3 | Director instantiation | Design | `ResearchDirector` created fresh on every WebSocket message — imports happen inside the hot path | **HIGH** |
| B4 | `httpx.AsyncClient` | Performance | New client created per LLM call — no keep-alive connection reuse | **HIGH** |
| B5 | `LongTermMemory` unused | Correctness | Director never uses memory — identical searches repeat full pipeline | **HIGH** |
| B6 | `CacheManager` unused by agents | Correctness | Search results never cached — same topic re-fetches from APIs | **HIGH** |
| B7 | `ReviewerAgent` disconnected | Correctness | Reviewer exists but is never called in the director pipeline | **MEDIUM** |
| B8 | Graph stats query | Performance | Three separate MATCH statements in one Cypher query — counts run sequentially | **MEDIUM** |
| B9 | `chunk_text` sequential upsert | Performance | Reader upserts each chunk one-at-a-time; 20 chunks = 20 serial embedding calls | **MEDIUM** |
| B10 | No execution/DAG engine | Maintainability | Director flows are hardcoded per action type — adding a new workflow requires editing director.py | **MEDIUM** |
| B11 | `eval()` in reviewer.py | Security | `eval(clean)` used to parse JSON response from LLM — code injection risk | **MEDIUM** |
| B12 | No evaluation framework | Observability | No automated benchmarks for retrieval quality, hallucination, citation accuracy | **LOW** |
| B13 | CORS `allow_origins=["*"]` | Security | Overly permissive in production | **LOW** |

---

## 9. Technical Debt

| # | File | Issue | Priority |
|---|------|-------|----------|
| TD1 | `agents/reviewer.py:95` | `eval(clean)` instead of `json.loads()` — RCE vector if LLM is untrusted | **FIX NOW** |
| TD2 | `main.py:80-81` | Director import inside WebSocket hot path — re-imports module on every message | **FIX NOW** |
| TD3 | `agents/director.py` | LongTermMemory never used — cross-session continuity broken | **HIGH** |
| TD4 | `cache/manager.py` | CacheManager never injected into agents — built but not wired | **HIGH** |
| TD5 | `memory/vector_store.py` | `embed()` loops with `for text in texts` — must batch | **HIGH** |
| TD6 | `utils/llm.py:134` | `httpx.AsyncClient` created per call — should be module-level singleton | **HIGH** |
| TD7 | `db/database.py` | No connection pool size configured (asyncpg default = 5) | **MEDIUM** |
| TD8 | `agents/gap_discovery.py` | Graph knowledge gaps called before LLM even though they're independent | **MEDIUM** |
| TD9 | `docker-compose.yml` | Default passwords (`research123`) in committed config | **MEDIUM** |
| TD10 | `agents/knowledge_extractor.py` | LLM called for every paper even when abstract is tiny (<50 words) | **MEDIUM** |
| TD11 | All agents | `trace_agent` / `traced` decorators defined but not applied anywhere | **LOW** |
| TD12 | `monitoring/telemetry.py` | Token counting only estimates from `response_chars` — no actual token count | **LOW** |
