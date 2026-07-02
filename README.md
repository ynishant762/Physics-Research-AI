# 🔬 PhysicsResearch AI — Autonomous Research Scientist Agent

An autonomous multi-agent AI research assistant designed for MSc/PhD Physics students. Upload papers, add experimental data, and get full literature reviews, hypothesis generation, and publication-ready research paper drafts — all locally, all free.

---

## ✨ Features

- **Literature Discovery** — Search arXiv, Semantic Scholar, OpenAlex, PubMed automatically
- **PDF Upload & Analysis** — Upload research papers and experimental data (CSV, images, PDF)
- **Intelligent Literature Review** — RAG-powered synthesis with proper citations
- **Research Paper Writer** — Generate full drafts with LaTeX export
- **Plagiarism Check** — Similarity detection against indexed corpus
- **Hypothesis Generation** — Gap discovery and novel hypothesis ranking
- **Knowledge Graph** — Persistent concept/citation graph (Neo4j)
- **Local LLMs** — Runs on a 16GB laptop (Qwen3 8B, DeepSeek-R1 14B via Ollama)
- **Self-Reflection** — Every agent evaluates its own output quality

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────┐
│                  React Frontend (Vite)               │
└────────────────────┬────────────────────────────────┘
                     │ REST + WebSocket (FastAPI)
┌────────────────────▼────────────────────────────────┐
│              Research Director Agent                  │
│         (Orchestration + Task DAG)                   │
└─┬──────┬──────┬──────┬──────┬──────┬────────────────┘
  │      │      │      │      │      │
Search Reading  KE   Hypo  Writer Reflection
Agent  Agent  Agent  Agent  Agent  Agent
  │      │      │      │      │      │
┌─▼──────▼──────▼──────▼──────▼──────▼────────────────┐
│              Shared Memory Layer                      │
│   ChromaDB (Vector) │ Neo4j (Graph) │ PostgreSQL     │
└─────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start

### Prerequisites

- Docker & Docker Compose
- [Ollama](https://ollama.ai) installed locally
- 16GB RAM, 20GB disk space

### 1. Pull Required Models

```bash
ollama pull qwen2.5:7b-instruct-q4_K_M
ollama pull deepseek-r1:14b-qwen-distill-q4_K_M
ollama pull bge-m3
```

### 2. Clone & Configure

```bash
git clone https://github.com/YOUR_USERNAME/physics-research-ai
cd physics-research-ai
cp .env.example .env
# Edit .env if needed (defaults work out of the box)
```

### 3. Start All Services

```bash
docker-compose up -d
```

### 4. Open the App

Visit [http://localhost:3000](http://localhost:3000)

---

## 📁 Project Structure

```
├── backend/
│   ├── agents/          # All AI agents
│   ├── memory/          # Vector, graph, episodic memory
│   ├── db/              # PostgreSQL models & migrations
│   ├── api/             # FastAPI routes
│   └── utils/           # PDF parsing, OCR, helpers
├── frontend/
│   └── src/
│       ├── components/  # UI components
│       ├── pages/       # App pages
│       └── hooks/       # React hooks
├── docker/              # Dockerfiles
├── scripts/             # Init & seed scripts
└── docker-compose.yml
```

---

## 🧠 Agent Roster

| Agent | Model | Role |
|-------|-------|------|
| Research Director | Qwen3 8B | Orchestration, task DAG |
| Search Agent | — | arXiv, Semantic Scholar, OpenAlex |
| Reading Agent | — | PDF parsing, PyMuPDF + OCR |
| Knowledge Extraction | Qwen3 8B | Concepts, methods, claims |
| Retrieval & Reasoning | Qwen3 8B | Hybrid RAG + graph traversal |
| Contradiction Agent | DeepSeek-R1 14B | Evidence conflict detection |
| Gap Discovery | Qwen3 8B | Underexplored areas |
| Hypothesis Agent | DeepSeek-R1 14B | Novel hypothesis generation |
| Experiment Design | Qwen3 8B | Protocol generation |
| Statistical Analysis | — | Scipy-based significance tests |
| Report Writer | DeepSeek-R1 14B | Full paper drafts |
| Reflection Agent | Qwen3 8B | Output quality evaluation |
| Plagiarism Agent | BGE-M3 | Similarity detection |

---

## 📄 License

MIT — Free for academic use.
