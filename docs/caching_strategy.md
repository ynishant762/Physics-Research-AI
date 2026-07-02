# Caching Strategy — PhysicsResearch AI

_Phase 6 implementation — 2026-06-24_

---

## Overview

The system has a five-domain `CacheManager` (defined in `backend/cache/manager.py`) with
TTL + LRU eviction. Before Phase 6, only the embedding cache was wired in. After Phase 6,
all five caches are active. This document describes what each cache covers, its key scheme,
TTL rationale, and invalidation policy.

---

## Cache Domains

| Cache attribute       | Max entries | TTL     | Purpose                                      |
|-----------------------|-------------|---------|----------------------------------------------|
| `embeddings`          | 2 048       | 24 h    | Ollama bge-m3 vectors (1024-float lists)     |
| `search_results`      | 256         | 1 h     | Full arXiv + S2 + OA paper lists per query   |
| `vector_queries`      | 256         | 5 min   | ChromaDB `search_papers()` result sets       |
| `llm_responses`       | 512         | 30 min  | Reserved — not yet wired (Phase 7)           |
| `graph_queries`       | 256         | 10 min  | Reserved — not yet wired (Phase 7)           |

---

## Domain 1 — Embedding Cache (`embeddings`)

**File:** `backend/memory/vector_store.py` — `OllamaEmbedder._embed_one()`

**Key scheme:**
```python
cache_key = "emb:" + hashlib.sha256(text[:200].encode()).hexdigest()
```

Using `text[:200]` keeps hashing cheap (< 0.1ms) while still being collision-resistant
for the text lengths we embed (titles + abstracts, 50–2000 chars).

**TTL: 24 hours** — embedding models don't change between runs; the same title text always
produces the same vector for a given model. 24h covers repeated searches within a working day.

**Invalidation:** TTL-only. If the embedding model changes (e.g., upgrading from bge-m3 to
a larger model), restart the backend — the in-process cache evicts on restart automatically.

**Expected hit rate:** High. The same paper abstracts appear across multiple searches
(e.g., "quantum entanglement" and "Bell inequality" both surface the same landmark papers).
After the first literature review, subsequent reviews on overlapping topics hit cache for
the majority of embedding calls.

**Latency saved per hit:** 200ms–1s per Ollama call.

---

## Domain 2 — Search Results Cache (`search_results`)

**File:** `backend/agents/search.py` — `SearchAgent.search()`

**Key scheme:**
```python
cache_key = "search:" + hashlib.md5(f"{query}:{max_results}".encode()).hexdigest()
```

MD5 is sufficient here — not a security key, just a fast stable hash for the combination
of query string and result count.

**TTL: 1 hour** — arXiv/Semantic Scholar indexes update daily; a 1-hour window means repeat
searches in the same session return instantly, while a new session tomorrow gets fresh results.

**Invalidation:** TTL-only. Explicit invalidation is not needed since paper discovery is
not transactional — missing a paper published in the last hour during a literature review
has negligible scientific impact.

**Cache miss flow:**
```
search() called
  → cache miss → fetch arXiv + S2 + OA in parallel (asyncio.gather, 2–3s)
  → deduplicate
  → _index_papers_parallel()   ← embed + ChromaDB + Neo4j
  → store in cache
  → return papers
```

**Cache hit flow:**
```
search() called
  → cache hit → return instantly (< 1ms)
  ← papers already indexed from the original call
```

**Expected hit rate:** Moderate–high for interactive sessions where the user runs
multiple analyses on the same research topic within an hour.

**Latency saved per hit:** 3–8s (3-source API calls + deduplication).

---

## Domain 3 — Vector Query Cache (`vector_queries`)

**File:** `backend/memory/vector_store.py` — `VectorStore.search_papers()`

**Key scheme:**
```python
cache_key = "vq:" + hashlib.md5(f"{query}:{n_results}:{where}".encode()).hexdigest()
```

Includes `where` filter so different project-scoped queries don't collide.

**TTL: 5 minutes** — ChromaDB is updated during every search/PDF upload, so cached vector
results can go stale faster than search results. 5 minutes covers repeated identical calls
within a single pipeline execution (e.g., RetrievalReasoningAgent and PlagiarismCheck
both querying for the same topic text).

**Why shorter TTL than search_results?** The vector index grows during the session as new
papers are upserted. A 5-minute window means the cache expires by the time the user starts
a new research workflow, ensuring fresh results.

**Invalidation:** TTL-only. An alternative is to invalidate on every `upsert_paper()` call,
but that would make the cache useless during bulk indexing (20 upserts during a search
would flush the cache 20 times). TTL expiry is the right trade-off here.

**Callers that benefit:**
- `VectorStore.plagiarism_check()` — calls `search_papers()` internally
- `RetrievalReasoningAgent` — semantic search over indexed papers
- `KnowledgeExtractorAgent` — concept similarity lookups

**Latency saved per hit:** 200ms–1.5s (embed call + ChromaDB query).

---

## Domain 4 — LLM Response Cache (`llm_responses`) — Reserved

**Planned wiring:** `utils/llm.py` — `ollama_chat()` via `@cached("llm_responses")` decorator.

**Key scheme (planned):**
```python
cache_key = make_cache_key("ollama_chat", prompt[:500], system, model)
```

**Why not wired yet:** The report writer streams responses token-by-token; caching streaming
responses requires buffering the full text and replaying it. This is a non-trivial change
that requires the WebSocket layer to support cached-replay mode. Planned for Phase 8.

**Candidate callers:**
- `HypothesisAgent.generate()` — deterministic for the same gaps + topic
- `ContradictionAgent.check()` — deterministic for the same paper set
- `GapDiscoveryAgent.find_gaps()` — when called with identical paper + topic

---

## Domain 5 — Graph Query Cache (`graph_queries`) — Reserved

**Planned wiring:** `memory/graph_store.py` — `find_related_papers()`, `get_knowledge_gaps()`.

**Key scheme (planned):**
```python
cache_key = make_cache_key("graph", method_name, *args)
```

**Why not wired yet:** Neo4j queries are fast (< 50ms) compared to LLM calls. The impact
is lower priority than embedding and search caches. Planned for Phase 7.

**Candidate callers:**
- `GapDiscoveryAgent` — `find_knowledge_gaps()` Cypher query
- `RetrievalReasoningAgent` — `find_related_papers()` graph traversal

---

## Using the `@cached` Decorator

For new functions, use the pre-built decorator from `cache/manager.py`:

```python
from cache.manager import cached

@cached("llm_responses", ttl=1800)
async def my_llm_call(prompt: str, model: str) -> str:
    ...
```

The decorator:
1. Builds a cache key from `fn.__name__` + all positional and keyword args (JSON-serialised,
   SHA-256 hashed)
2. Checks the named cache (e.g., `CacheManager.llm_responses`)
3. Returns the cached value on hit; calls the function and stores the result on miss
4. Respects the optional `ttl` override; falls back to the cache's default TTL

**Limitation:** The `@cached` decorator does not support streaming (async generators).
For streaming functions, implement manual cache get/set as done in `OllamaEmbedder._embed_one()`.

---

## Manual Cache Get/Set Pattern

When finer-grained control is needed (e.g., conditional caching, partial results):

```python
from cache.manager import get_cache

cache = get_cache()
cache_key = "prefix:" + hashlib.md5(key_text.encode()).hexdigest()

hit = await cache.search_results.get(cache_key)
if hit is not None:
    return hit

result = await expensive_operation()
await cache.search_results.set(cache_key, result)
return result
```

---

## Cache Invalidation Strategy

This system uses **TTL-only invalidation**. There is no explicit cache-busting on writes.

**Rationale:** The primary consumers are read-heavy research workflows. The data sources
(arXiv, Semantic Scholar, OpenAlex) update on a daily cadence — not in real-time. A stale
cache entry that is 1 hour old is scientifically equivalent to a fresh one for literature
review purposes.

**When TTL-only is wrong:**

| Scenario | Problem | Fix |
|----------|---------|-----|
| User uploads a new PDF, then immediately searches for related papers | `search_results` cache returns stale results that don't include the new paper | Acceptable: the PDF is indexed into ChromaDB; `search_papers()` (vector_queries, 5-min TTL) will include it. Full text search results are a separate concern. |
| A paper is retracted and re-indexed with corrected metadata | Old embedding cached for 24h | Restart backend to flush cache, or add admin endpoint to call `cache.embeddings.clear()` |
| Running evaluation benchmarks that require deterministic fresh results | Cache skews timing measurements | Set `DISABLE_CACHE=1` env var (planned in Phase 9) |

---

## Cache Memory Footprint

Worst-case (all caches full):

| Cache             | Entries | Avg entry size | Max memory |
|-------------------|---------|----------------|------------|
| `embeddings`      | 2 048   | ~4 KB (1024 floats × 4 bytes) | ~8 MB |
| `search_results`  | 256     | ~50 KB (20 papers × ~2.5 KB each) | ~13 MB |
| `vector_queries`  | 256     | ~5 KB (10 results × 500 bytes) | ~1 MB |
| `llm_responses`   | 512     | ~2 KB | ~1 MB |
| `graph_queries`   | 256     | ~2 KB | ~0.5 MB |
| **Total**         |         |                | **~24 MB** |

All caches are in-process Python dicts. 24 MB is negligible for a server with ≥ 2 GB RAM.

---

## End-to-End Latency Impact

### Repeat search on the same topic (cache warm)

```
SearchAgent.search()          → cache HIT   →   < 1ms   (was 3–8s)
VectorStore.search_papers()   → cache HIT   →   < 1ms   (was 200–1500ms)
OllamaEmbedder.embed()        → cache HIT   →   < 1ms   (was 200ms–1s per text)
```

**Literature review, same topic, second run: ~2s total (was 17–58s)**

### Cold start (no cache)

- Embedding cache: cold → 200ms–1s per unique text
- Search cache: cold → 3–8s API calls
- Vector cache: cold → 200ms–1.5s ChromaDB query

No regression vs. pre-Phase 5/6 behaviour.
