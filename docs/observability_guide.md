# Observability Guide — PhysicsResearch AI

_Phase 3 implementation — 2026-06-24_

---

## Overview

The system exposes a single metrics endpoint that aggregates all instrumented data:

```
GET http://localhost:8000/metrics
```

Returns JSON with two top-level keys: `metrics` (telemetry) and `cache` (cache sizes).

---

## Metrics Structure

```json
{
  "metrics": {
    "counters": { ... },
    "histograms": { ... }
  },
  "cache": {
    "search_results": 14,
    "embeddings": 203,
    "llm_responses": 41,
    "graph_queries": 9,
    "vector_queries": 7
  }
}
```

---

## Counter Keys

All counters are cumulative since server start.

| Key pattern | Meaning |
|-------------|---------|
| `agent.calls{agent=search}` | Total invocations of SearchAgent.search() |
| `agent.calls{agent=reader}` | Total invocations of ReaderAgent.process_pdf() |
| `agent.calls{agent=knowledge_extraction}` | KnowledgeExtractorAgent.extract_from_papers() |
| `agent.calls{agent=contradiction}` | ContradictionAgent.check() |
| `agent.calls{agent=gap_discovery}` | GapDiscoveryAgent.find_gaps() |
| `agent.calls{agent=retrieval_reasoning}` | RetrievalReasoningAgent.retrieve_and_reason() |
| `agent.calls{agent=hypothesis}` | HypothesisAgent.generate() |
| `agent.calls{agent=report_writer}` | ReportWriterAgent.write_literature_review() |
| `agent.calls{agent=report_writer_full_paper}` | ReportWriterAgent.write_full_paper() |
| `agent.calls{agent=reflection}` | ReflectionAgent.evaluate() |
| `agent.calls{agent=reviewer}` | ReviewerAgent.review() |
| `agent.errors{agent=<name>}` | Failures for that agent |
| `llm.calls{model=ollama}` | Total ollama_chat() calls |
| `llm.errors{model=ollama}` | Failed LLM calls |
| `db.calls{db=neo4j,op=find_by_concept}` | Neo4j concept queries |
| `db.calls{db=neo4j,op=knowledge_gaps}` | Neo4j gap queries |
| `db.calls{db=neo4j,op=find_related}` | Neo4j related-paper traversals |
| `db.calls{db=neo4j,op=stats}` | Neo4j stats queries |
| `db.calls{db=chroma,op=search_papers}` | ChromaDB semantic searches |
| `db.calls{db=chroma,op=upsert_paper}` | ChromaDB paper upserts |
| `db.calls{db=chroma,op=plagiarism_check}` | ChromaDB plagiarism checks |
| `db.errors{db=<type>,op=<op>}` | DB failures |
| `ws.connections_total` | All-time WebSocket connections |
| `ws.messages_sent{event=agent_update}` | Agent lifecycle events sent |
| `ws.messages_sent{event=stream_token}` | Streaming tokens sent |
| `ws.stream_tokens_sent` | Total stream tokens emitted |
| `ws.send_errors` | Failed WebSocket sends |
| `ws.agent_updates{agent=<name>,status=done}` | Agent completions per type |
| `http.requests{method=GET,path=/api/papers,status=200}` | HTTP request counters |

---

## Histogram Keys

Histograms report `count`, `mean`, `p50`, `p95`, `p99`, `max` (all in ms unless noted).

| Key pattern | What it measures |
|-------------|-----------------|
| `agent.duration_ms{agent=search}` | End-to-end SearchAgent wall time |
| `agent.duration_ms{agent=report_writer}` | Full report generation time (including stream) |
| `llm.duration_ms{model=ollama}` | Per-call LLM latency |
| `llm.input_tokens{model=ollama}` | Estimated prompt token count |
| `llm.output_tokens{model=ollama}` | Estimated response token count |
| `llm.estimated_cost_usd{model=ollama}` | Cost ($0 for local Ollama; ready for cloud) |
| `llm.stream_tokens{model=<name>}` | Tokens yielded by streaming calls |
| `db.duration_ms{db=neo4j,op=find_by_concept}` | Neo4j query latency |
| `db.duration_ms{db=chroma,op=search_papers}` | ChromaDB search latency |
| `ws.send_duration_ms{event=agent_update}` | WebSocket send latency per event type |
| `ws.stream_token_duration_ms` | Latency of individual stream token sends |
| `http.request_duration_ms{method=POST,path=...}` | HTTP endpoint latency |

---

## Token Estimation

Tokens are estimated using the **chars ÷ 4 heuristic** (accurate to ±15% for English text).

To switch to exact counts when tiktoken is available:

```python
# In monitoring/telemetry.py, replace estimate_tokens() with:
import tiktoken
_enc = tiktoken.get_encoding("cl100k_base")

def estimate_tokens(text: str) -> int:
    return len(_enc.encode(text))
```

---

## Diagnosing Performance Problems

### Is LLM the bottleneck?

```bash
curl -s http://localhost:8000/metrics | python -m json.tool | grep "llm.duration_ms"
```

Look at `p95` — if > 30,000ms (30s), the model is running on CPU. Consider:
- Switching to `qwen2.5:7b` for non-reasoning tasks
- Enabling GPU offload in Ollama

### Are embeddings slow?

```bash
curl -s http://localhost:8000/metrics | python -m json.tool | grep "chroma.upsert_paper"
```

High `count` with high `mean` indicates the sequential embedding bottleneck.
Phase 5 (parallelization) will fix this.

### Is the cache working?

```bash
curl -s http://localhost:8000/metrics | python -m json.tool | grep '"cache"'
```

Check that `llm_responses` and `search_results` grow over time. If they stay at 0,
the CacheManager is not yet wired into the agents (Phase 7 work).

### Is Neo4j responsive?

```bash
curl -s http://localhost:8000/metrics | python -m json.tool | grep "neo4j"
```

`db.duration_ms{db=neo4j,...}` mean > 500ms indicates Neo4j connection issues.

### Which agent is the slowest?

```bash
curl -s http://localhost:8000/metrics | python -m json.tool | grep "agent.duration_ms"
```

Compare `p95` values. Expected order (slowest to fastest):
1. `report_writer` — 60,000–600,000ms (streaming LLM)
2. `knowledge_extraction` — 15,000–100,000ms (10 LLM calls)
3. `contradiction` — 10,000–60,000ms (1 reasoning LLM call)
4. `search` — 5,000–30,000ms (3 API calls + embedding)
5. `gap_discovery` — 5,000–20,000ms (graph + LLM)
6. `hypothesis` — 5,000–20,000ms (1 LLM call)
7. `retrieval_reasoning` — 5,000–20,000ms (vector + graph + LLM)
8. `reader` — 500–5,000ms (PDF parse + sequential chunk embed)
9. `statistical_analysis` — 10–200ms (pure computation)
10. `reflection` — <1ms (pure computation)

---

## Health Check

```
GET http://localhost:8000/health
→ {"status": "ok", "service": "PhysicsResearch AI"}
```

---

## Adding New Instrumentation

### New agent method:
```python
from monitoring.telemetry import trace_agent

class MyAgent:
    @trace_agent("my_agent_name")
    async def run(self, ...):
        ...
```

### New database call:
```python
from monitoring.telemetry import trace_db

@trace_db("postgres", "insert_paper")
async def insert_paper(self, ...):
    ...
```

### New LLM call:
```python
from monitoring.telemetry import trace_llm

@trace_llm("qwen2.5")
async def my_llm_call(prompt, ...):
    ...
```

### One-off timing in a function body:
```python
from monitoring.telemetry import get_metrics
import time

registry = get_metrics()
t0 = time.monotonic()
# ... do work ...
await registry.record("my_operation.duration_ms", (time.monotonic() - t0) * 1000)
await registry.increment("my_operation.calls")
```
