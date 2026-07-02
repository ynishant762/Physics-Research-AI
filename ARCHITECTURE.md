# System Architecture — PhysicsResearch AI

## Overview

PhysicsResearch AI is a hierarchical multi-agent system. The **Research Director** is the only agent the user interacts with directly. It interprets requests, builds a minimal execution DAG, and dispatches to specialist agents on demand. Every agent reads/writes to the shared memory layer.

---

## Component Diagram

```
┌────────────────────────────────────────────────────────────────────┐
│                         React Frontend                              │
│  ResearchPage │ UploadPage │ PapersPage │ HypothesesPage           │
└──────────────────────┬─────────────────────────────────────────────┘
                       │  REST API + WebSocket (real-time streaming)
┌──────────────────────▼─────────────────────────────────────────────┐
│                     FastAPI Backend                                  │
│  /api/projects  /api/papers  /api/upload  /api/research  /ws/{id}  │
└──────────────────────┬─────────────────────────────────────────────┘
                       │
┌──────────────────────▼─────────────────────────────────────────────┐
│                  Research Director Agent                             │
│         Parses intent → builds DAG → dispatches agents             │
└──┬──────┬──────┬──────┬───────┬──────┬──────┬──────┬──────────────┘
   │      │      │      │       │      │      │      │
   ▼      ▼      ▼      ▼       ▼      ▼      ▼      ▼
Search  Reader  KE    Contra  Gap   Hypo  Writer Reflect
Agent   Agent  Agent  Agent  Agent  Agent  Agent  Agent
                              
         Statistical  Retrieval
         Analysis     & Reasoning
         Agent        Agent
   │      │      │      │       │      │      │      │
└──┴──────┴──────┴──────┴───────┴──────┴──────┴──────┴──────────────┘
                       │
┌──────────────────────▼─────────────────────────────────────────────┐
│                    Shared Memory Layer                               │
│                                                                      │
│  ChromaDB (Vector)    Neo4j (Graph)     PostgreSQL (Relational)     │
│  ─ papers collection  ─ Paper nodes     ─ projects table           │
│  ─ concepts           ─ Concept nodes   ─ papers table             │
│  ─ hypotheses         ─ Author nodes    ─ research_tasks           │
│  ─ experimental_data  ─ CITES edges     ─ hypotheses               │
│                       ─ COVERS edges    ─ research_reports         │
│                       ─ USES edges      ─ experimental_data        │
└────────────────────────────────────────────────────────────────────┘
```

---

## Agent Descriptions

### Research Director
- **Model**: Qwen2.5 7B (fast)
- **Role**: Parses user intent via LLM, builds minimal task execution plan, dispatches sub-agents, streams progress via WebSocket
- **Key logic**: `agents/director.py` → `plan()` → task list → sequential agent calls with real-time WS updates

### Search Agent
- **Model**: None (API calls)
- **Sources**: arXiv API, Semantic Scholar Graph API, OpenAlex API
- **Output**: Deduplicated paper list, auto-indexed into ChromaDB + Neo4j

### Reader Agent
- **Model**: PyMuPDF + Tesseract OCR fallback
- **Input**: Uploaded PDFs
- **Output**: Structured {title, abstract, sections, references, full_text}, chunked into vector store

### Knowledge Extractor Agent
- **Model**: Qwen2.5 7B
- **Input**: Paper title + abstract
- **Output**: {concepts, methods, datasets, key_findings, equations, open_questions}
- **Side effect**: Updates Neo4j concept/method nodes

### Retrieval & Reasoning Agent
- **Model**: Qwen2.5 7B
- **Input**: Query
- **Process**: Semantic vector search + Neo4j concept traversal → LLM synthesis
- **Output**: Evidence package with cited synthesis

### Contradiction Agent
- **Model**: DeepSeek-R1 14B (reasoning)
- **Input**: Paper abstracts
- **Output**: Conflict list with severity ratings

### Gap Discovery Agent
- **Model**: Qwen2.5 7B + Neo4j query
- **Output**: Gap list with type (experimental/theoretical), priority, opportunity description

### Hypothesis Agent
- **Model**: DeepSeek-R1 14B (reasoning, higher temperature)
- **Input**: Topic + gaps
- **Output**: Ranked hypotheses with novelty/feasibility/impact scores

### Report Writer Agent
- **Model**: DeepSeek-R1 14B (streamed)
- **Modes**: `write_literature_review` / `write_full_paper`
- **Output**: Markdown + LaTeX (BibTeX references)

### Statistical Analysis Agent
- **Model**: None (scipy + pandas)
- **Input**: Parsed CSV/JSON/Excel
- **Output**: Descriptive stats, Pearson correlation, Shapiro-Wilk normality test

### Reflection Agent
- **Model**: Qwen2.5 7B
- **Input**: Task output summary
- **Output**: Quality score (1-10), strengths, weaknesses, hallucination risk

### Plagiarism Check
- **Model**: BGE-M3 embeddings (via ChromaDB)
- **Process**: Cosine similarity of report chunks against indexed paper corpus
- **Output**: Similarity score, matched sources

---

## Memory Architecture

### Vector Store (ChromaDB)
| Collection | Content | Use |
|---|---|---|
| `papers` | Title + abstract chunks | Semantic search, RAG |
| `concepts` | Extracted concept strings | Concept similarity |
| `hypotheses` | Hypothesis text | Deduplication |
| `experimental_data` | OCR/parsed data chunks | Context injection |

### Graph Store (Neo4j)
| Node | Properties |
|---|---|
| Paper | id, title, year |
| Concept | name |
| Method | name |
| Author | name |

| Relationship | Meaning |
|---|---|
| (Paper)-[:CITES]->(Paper) | Citation |
| (Paper)-[:COVERS]->(Concept) | Topic coverage |
| (Paper)-[:USES]->(Method) | Methodology |
| (Author)-[:AUTHORED]->(Paper) | Authorship |

### Relational DB (PostgreSQL)
Primary source of truth for all user data — projects, uploaded papers, tasks, reports, experimental data.

---

## Model Selection Rationale

| Task | Model | Why |
|---|---|---|
| Orchestration, extraction | Qwen2.5 7B Q4 | Fast, fits in ~5GB VRAM, good instruction following |
| Reasoning, hypothesis, writing | DeepSeek-R1 14B Q4 | Chain-of-thought reasoning, better long-form output |
| Embeddings | BGE-M3 | State-of-the-art retrieval, multilingual, 1024-dim |

All models run locally via Ollama — no API keys, no cost, no data leaving your machine.

---

## Data Flow: Literature Review

```
User: "Review quantum error correction in topological qubits"
   │
   ▼
Director.plan()  →  ["search_literature", "extract_knowledge",
                      "contradiction_check", "gap_discovery",
                      "write_report", "plagiarism_check", "reflection"]
   │
   ├─► SearchAgent.search("quantum error correction topological qubits")
   │     arXiv → 10 papers
   │     SemanticScholar → 10 papers
   │     OpenAlex → 10 papers
   │     → dedup → 20 unique papers
   │     → ChromaDB.upsert_paper() × 20
   │     → Neo4j.add_paper() × 20
   │
   ├─► KnowledgeExtractorAgent.extract_from_papers(papers)
   │     → LLM extracts {concepts, methods, findings} per paper
   │     → Neo4j.add_concept() for each concept
   │
   ├─► ContradictionAgent.check(papers)
   │     → LLM identifies conflicting findings
   │
   ├─► GapDiscoveryAgent.find_gaps(topic, papers)
   │     → LLM + Neo4j.get_knowledge_gaps()
   │
   ├─► ReportWriterAgent.write_literature_review()
   │     → DeepSeek-R1 streams full review
   │     → WebSocket streams tokens to frontend in real-time
   │
   ├─► VectorStore.plagiarism_check(report_text)
   │     → BGE-M3 embeds report chunks
   │     → Cosine similarity vs paper corpus
   │
   └─► ReflectionAgent.evaluate(output)
         → Quality score, hallucination risk

WS events streamed throughout: agent_update, stream_token, progress
```

---

## Scaling Notes

**16GB Laptop (current target)**
- Qwen2.5 7B Q4: ~5GB VRAM or runs on CPU
- DeepSeek-R1 14B Q4: ~9GB VRAM or CPU (slower)
- ChromaDB: in-memory + disk
- Neo4j: ~512MB RAM
- PostgreSQL: ~256MB RAM

**Scale-up path**
- Replace Ollama with vLLM on multi-GPU node
- Switch ChromaDB HTTP client to Qdrant cluster
- Neo4j → Neo4j Aura (managed cloud)
- Add Celery + Redis for async task queue
- Add Prometheus + Grafana (ports already in docker-compose, add exporters)
