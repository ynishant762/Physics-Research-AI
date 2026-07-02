# Reliability Guide — PhysicsResearch AI

_Phase 7 implementation — 2026-06-24_

---

## Overview

The system depends on four I/O backends. Each can fail independently.
This document describes failure modes, circuit-breaker configuration,
timeout budgets, graceful degradation, and recovery procedures.

| Backend    | Role                          | CB threshold | Recovery | Timeout budget |
|------------|-------------------------------|--------------|----------|----------------|
| Ollama     | LLM inference + embeddings    | 5 failures   | 60 s     | 300 s (chat), 60 s (embed) |
| ChromaDB   | Vector store (SQLite)         | 5 failures   | 30 s     | 60 s (upsert), 30 s (query) |
| Neo4j      | Knowledge graph               | 5 failures   | 60 s     | 60 s (write), 30 s (read) |
| PostgreSQL | Long-term memory              | —            | —        | 5 s (recall), 10 s (store) |

---

## Circuit Breaker Architecture

All write paths through `CircuitBreaker` in `backend/utils/circuit_breaker.py`.

### States

```
                  threshold failures
CLOSED ──────────────────────────────► OPEN
  ▲                                      │
  │ probe succeeds                       │ recovery_secs elapsed
  │                                      ▼
  └──────────────────────────────── HALF_OPEN
           probe fails → back to OPEN
```

### Configured instances

| Instance     | File                        | threshold | recovery |
|--------------|-----------------------------|-----------|----------|
| `_cb`        | `utils/llm.py`              | 5         | 60 s     |
| `_chroma_cb` | `memory/vector_store.py`    | 5         | 30 s     |
| `_neo4j_cb`  | `memory/graph_store.py`     | 5         | 60 s     |

### Inspecting breaker state at runtime

```bash
GET /metrics
```

Returns JSON including `ollama.circuit_breaker_state` (already instrumented).
ChromaDB and Neo4j breaker states are logged at `WARNING` level when they open
and at `INFO` level when they enter HALF_OPEN.

---

## Backend 1 — Ollama (LLM + Embeddings)

### Failure modes

| Failure | Symptom | Root cause |
|---------|---------|------------|
| Process not running | `ConnectionRefused` | Ollama service stopped |
| Model not loaded | `404 model not found` | `ollama pull` needed |
| GPU OOM | Timeout after 300 s | Model too large for VRAM |
| Slow inference | Timeout after 300 s | Other process using GPU |
| Embedding timeout | `ReadTimeout` after 60 s | bge-m3 overloaded |

### Degradation strategy

```
ollama_chat() failure path:
  attempt 1 → wait 2s → attempt 2 → wait 4s → attempt 3
  all fail → circuit breaker records failure
  breaker OPEN → returns "[LLM Unavailable: circuit breaker open]"

embed() failure path:
  HTTP error → returns [0.0] * 1024 (zero vector)
  Zero vector causes chromadb to index the chunk with no useful similarity
  — the paper is still indexed (not lost), just not semantically searchable
  until re-indexed
```

### Timeout budget

| Call type      | httpx timeout          | asyncio.wait_for |
|----------------|------------------------|------------------|
| `ollama_chat`  | read=300s, connect=10s | none (CB handles) |
| `embed()`      | read=60s, connect=10s  | none (CB handles) |
| `ollama_stream`| read=300s (streaming)  | none             |

### Recovery

```bash
# Check Ollama is running
ollama list

# Pull missing model
ollama pull qwen2.5:latest
ollama pull bge-m3

# Circuit breaker auto-recovers after 60s — no restart needed
```

---

## Backend 2 — ChromaDB (Vector Store)

### Failure modes

| Failure | Symptom | Root cause |
|---------|---------|------------|
| SQLite lock | `database is locked` | Concurrent write contention |
| Disk full | `disk I/O error` | `chroma_data/` partition full |
| Corrupt HNSW index | `Internal error` | Unclean shutdown |
| Collection missing | `Collection not found` | First run, needs init |

### Degradation strategy

```
upsert_paper() failure path (circuit-breaker protected):
  attempt 1 → wait 2s → attempt 2
  both fail → paper NOT indexed in vector store
  → paper still indexed in Neo4j (independent operation)
  → search will miss this paper until re-indexed
  → pipeline continues (return_exceptions=True in asyncio.gather)

search_papers() failure path (no circuit breaker on reads):
  exception caught → logger.error → returns []
  → retrieval agents return empty results
  → report quality degrades but pipeline completes
```

**Key invariant:** `upsert_paper` and `add_paper` run in parallel via `asyncio.gather(..., return_exceptions=True)` in `SearchAgent._index_papers_parallel()`. A ChromaDB failure does not abort the Neo4j write and vice versa.

### Timeout budget

| Operation        | Typical | Budget   |
|------------------|---------|----------|
| `upsert` (sync)  | 10ms    | 2s (× 2 retries) |
| `query`          | 20ms    | 30s (httpx read)  |

### SQLite lock prevention

The `_CHUNK_SEM = asyncio.Semaphore(4)` in `ReaderAgent` limits concurrent upserts
to 4, preventing the SQLite write lock contention that occurs at higher concurrency.

### Recovery

```bash
# Check disk space
df -h ./chroma_data/

# If corrupt, reset the collection (data loss — last resort)
rm -rf ./chroma_data/
# Restart backend — VectorStore.initialize() recreates collections
```

---

## Backend 3 — Neo4j (Knowledge Graph)

### Failure modes

| Failure | Symptom | Root cause |
|---------|---------|------------|
| Service not running | `ServiceUnavailable` | Neo4j stopped |
| Authentication failure | `AuthError` | Wrong password in `.env` |
| Transaction timeout | `ClientError` | Deadlock or long query |
| Constraint violation | `ConstraintError` | Duplicate insert (safe, `MERGE` handles it) |
| Connection pool exhausted | Hang | Too many concurrent sessions |

### Degradation strategy

```
add_paper() failure path (circuit-breaker protected):
  attempt 1 → wait 2s → attempt 2
  both fail → paper NOT in graph
  → paper still indexed in ChromaDB
  → GapDiscoveryAgent will use LLM path (fewer graph gaps available)
  → ContradictionAgent still works (uses papers list, not graph)
  → pipeline continues

Read query failure path (no circuit breaker):
  exception → returns [] or {}
  → GapDiscoveryAgent: falls back to LLM gap discovery
  → GraphStats: returns empty dict → dashboard shows 0 nodes
```

### Timeout budget

| Operation        | Typical | Budget        |
|------------------|---------|---------------|
| `add_paper` tx   | 50ms    | 60s (× 2 retries) |
| `find_related`   | 20ms    | 30s           |
| `get_knowledge_gaps` | 50ms | 30s          |
| `get_graph_stats` | 100ms  | 30s           |

### Neo4j connection cap

The Neo4j async driver maintains a connection pool internally. With the DAG running
up to 5 papers in parallel (each calling `add_paper`), we spawn at most 5 concurrent
sessions. Neo4j's default pool size (100) is well above this.

### Recovery

```bash
# Check Neo4j is running (Windows service)
# Start → Services → Neo4j
# Or: neo4j console (from Neo4j install dir)

# Check password in .env
grep NEO4J_PASSWORD .env  # should match Neo4j browser password

# Circuit breaker auto-recovers after 60s
```

---

## Backend 4 — PostgreSQL (Long-Term Memory)

### Failure modes

| Failure | Symptom | Root cause |
|---------|---------|------------|
| Service not running | `ConnectionRefused` | PostgreSQL service stopped |
| Auth failure | `authentication failed` | Wrong creds in `.env` |
| Table missing | `relation does not exist` | First run before `_ensure_table()` |

### Degradation strategy

PostgreSQL is **only used by `LongTermMemory`**. Long-term memory is explicitly
non-critical — all calls are wrapped in try/except and failures are logged at DEBUG level.

```
recall_prior_searches() failure path:
  asyncio.wait_for(timeout=5s) → TimeoutError caught → prior = []
  → no prior context shown → pipeline starts fresh, no degradation

_save_to_memory() failure path:
  asyncio.create_task() — background task
  exception caught inside _save_to_memory() → logger.debug
  → research results still delivered to user via WebSocket
  → memory not persisted for this session
```

**The entire literature review pipeline completes correctly even if PostgreSQL is down.**
Long-term memory degrades gracefully to stateless mode.

### Timeout budget

| Operation              | asyncio.wait_for |
|------------------------|------------------|
| `recall_prior_searches` | 5 s             |
| `_save_to_memory` (task) | no limit — background |

### Recovery

```bash
# Check PostgreSQL service (Windows)
# Start → Services → postgresql-x64-18

# Or via pg_ctl
pg_ctl start -D "C:\Program Files\PostgreSQL\18\data"
```

---

## End-to-End Failure Matrix

| Failure scenario | Impact | Pipeline outcome |
|-----------------|--------|-----------------|
| Ollama down | No LLM/embeddings | Zero vectors indexed; report = error stub; pipeline "completes" with empty results |
| ChromaDB locked | upsert fails | Papers not vector-indexed; semantic search returns []; report has no retrieved passages |
| Neo4j down | graph writes fail | Knowledge graph empty; gap discovery uses LLM path; contradictions still work |
| PostgreSQL down | LTM unavailable | No prior context; memory not saved; full pipeline completes normally |
| ChromaDB + Neo4j down | Both indexing paths fail | Papers fetched from API but not stored; report generated from paper list only |
| All backends down | Everything fails | DAG tasks fail/skip; director emits `"dag_summary"` with failure counts; no crash |

---

## Retry Budget Summary

All retries use exponential backoff: `sleep = min(2^attempt, 8)`.

| Backend    | Max retries | Total max wait | Notes |
|------------|-------------|----------------|-------|
| Ollama (chat) | 3 | 2 + 4 = 6 s  | In `llm.py` |
| Ollama (embed) | 1 | 0 s (logs + returns zero vector) | In `vector_store.py` |
| ChromaDB write | 2 | 2 s | Via `_chroma_cb.call()` |
| Neo4j write  | 2 | 2 s | Via `_neo4j_cb.call()` |
| LTM recall   | 0 | 5 s timeout | `asyncio.wait_for` |
| LTM store    | 0 | Background task | `asyncio.create_task` |

---

## Observability

Circuit breaker state changes are logged:

```
WARNING  [cb:chroma] OPEN after 5 consecutive failures
INFO     [cb:chroma] HALF-OPEN — probe allowed
```

Retry attempts are logged at WARNING:

```
WARNING  [cb:neo4j] attempt 1/2 failed: ServiceUnavailable: ...
WARNING  [cb:neo4j] all 2 attempts exhausted — returning fallback
```

DAG execution failures surface in the `dag_summary` response field:

```json
{
  "dag_summary": {
    "total": 7,
    "completed": 5,
    "failed": 1,
    "skipped": 1,
    "elapsed_ms": 12450.3
  }
}
```

`failed` > 0 means at least one task exhausted its retries. `skipped` > 0 means a
downstream task was auto-skipped because its dependency failed.

---

## Testing Failure Modes

```bash
# Test Ollama circuit breaker: stop Ollama, trigger a request, watch logs
ollama stop  # or kill the process

# Test ChromaDB circuit breaker: simulate lock by setting chroma_data/ read-only
icacls chroma_data /deny Everyone:W

# Test Neo4j circuit breaker: stop Neo4j service, trigger a search

# Test LTM degradation: stop PostgreSQL, run a literature review
# → should complete normally with no prior context
```
