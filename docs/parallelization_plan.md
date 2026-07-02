# Parallelization Plan — PhysicsResearch AI

_Phase 5 implementation — 2026-06-24_

---

## Executive Summary

The single largest latency bottleneck in the entire system is **sequential embedding calls**.
Every `upsert_paper()` call embeds one text, waits for the HTTP response, then moves to
the next. For 20 search results × 20 PDF chunks = 400 sequential HTTP calls to Ollama.

At 200ms–1s per embedding call, this alone causes **40–400 seconds of pure waiting**.
After Phase 5, that collapses to **3–15 seconds** via concurrent execution and caching.

---

## Bottleneck 1 — `OllamaEmbedder.embed()`

### Current Flow

```python
async def embed(self, texts):
    async with httpx.AsyncClient(timeout=60.0) as client:   # new client per call
        for text in texts:                                   # SEQUENTIAL
            resp = await client.post("/api/embeddings", ...)
            embeddings.append(resp.json()["embedding"])
    return embeddings
```

Each call in the outer loop waits for the previous to complete.
Called by `upsert_paper()` for every single paper chunk, every single search result.

| Scenario | Calls | Sequential time | Parallel time (8-concurrent) | Speedup |
|----------|-------|-----------------|-------------------------------|---------|
| 20 search results | 20 | 4–20s | 0.5–3s | **7–8×** |
| 20 PDF chunks | 20 | 4–20s | 0.5–3s | **7–8×** |
| 10 papers × knowledge extraction (5 concepts each) | 50 | 10–50s | 1–7s | **7–8×** |
| Full literature review (search + extraction) | ~90 | 18–90s | 2–13s | **7–8×** |

### Parallel Flow

```python
_embed_sem = asyncio.Semaphore(8)   # cap concurrent Ollama embedding calls

async def embed(self, texts):
    cache = get_cache()

    async def _one(text):
        key = "emb:" + sha256(text[:200])
        hit = await cache.embeddings.get(key)
        if hit:
            return hit                              # cache hit: 0ms

        async with _embed_sem:                      # cap concurrency
            resp = await _client.post("/api/embeddings", ...)
            emb = resp.json()["embedding"]

        await cache.embeddings.set(key, emb)        # 24h TTL
        return emb

    return await asyncio.gather(*[_one(t) for t in texts])
```

All texts submitted simultaneously; semaphore caps at 8 concurrent Ollama calls.
Cache hit (same text seen in a prior run) returns instantly with zero HTTP cost.

---

## Bottleneck 2 — `SearchAgent.search()` indexing loop

### Current Flow

```
search_arxiv ─┐
search_s2    ─┼─ asyncio.gather ─► 20 unique papers
search_oa   ─┘
                │
                ▼
for paper in unique:           ← SEQUENTIAL — 20 iterations
    await upsert_paper(paper)  ← embed (200ms–1s) + ChromaDB write (10ms)
    await add_paper(paper)     ← Neo4j write (50ms)
                               ← Total: 20 × 250ms–1050ms = 5–21s SEQUENTIAL
```

### Parallel Flow

```
search_arxiv ─┐
search_s2    ─┼─ asyncio.gather ─► 20 unique papers
search_oa   ─┘
                │
                ▼
asyncio.gather(                    ← ALL papers in parallel
    _index_paper(p1),              ← embed + chroma + neo4j
    _index_paper(p2),              ← embed + chroma + neo4j
    ...                            each paper's vector + graph write
    semaphore=5                    run at most 5 papers simultaneously
)
```

Per paper: `upsert_paper` (embed + ChromaDB) and `add_paper` (Neo4j) run **in parallel**
since they target independent systems. 5 papers × 2 concurrent ops = 10 simultaneous I/O ops.

| Metric | Sequential | Parallel (sem=5) | With cache hits |
|--------|-----------|------------------|-----------------|
| 20 papers, cold | 5–21s | 2–5s | — |
| 20 papers, warm | 5–21s | 1–3s | ~0.5s |

**Expected speedup: 4–10× on indexing step.**

---

## Bottleneck 3 — `ReaderAgent.process_pdf()` chunk loop

### Current Flow

```
parse_pdf()
    │
    ▼
chunk_text() → 20 chunks
    │
    ▼
for i, chunk in enumerate(chunks[:20]):    ← SEQUENTIAL
    await upsert_paper(f"{id}_chunk{i}")   ← embed (200ms–1s) + ChromaDB write
    ...
await add_paper(id, ...)                   ← Neo4j write (once, at end)

Total chunk indexing: 20 × 250ms–1050ms = 5–21s SEQUENTIAL
```

### Parallel Flow

```
parse_pdf()
    │
    ▼
chunk_text() → 20 chunks
    │
    ▼
asyncio.gather(                            ← ALL chunks in parallel
    _upsert_chunk(0, chunk0),              ← embed + ChromaDB (cap=4)
    _upsert_chunk(1, chunk1),
    ...
    semaphore=4                            ← limit ChromaDB write pressure
)
await add_paper(id, ...)                   ← Neo4j write (after all chunks)

Total: ceil(20/4) × max(embed, write) = 5 × 500ms = 2.5s max
```

Lower semaphore cap (4 vs 8) because ChromaDB's embedded mode uses a single SQLite
backend that doesn't benefit as much from high write concurrency.

| Metric | Sequential | Parallel (sem=4) |
|--------|-----------|------------------|
| 20 chunks, cold | 5–21s | 1.5–4s |
| 20 chunks, warm (cache) | 5–21s | ~0.5s |

**Expected speedup: 4–8× on chunk indexing.**

---

## End-to-End Impact on Literature Review

### Before Phase 5

```
Step                          | Time
------------------------------|-------
3 source API calls (parallel) |  2–3s
Index 20 papers (SEQUENTIAL)  | 15–60s  ← bottleneck
Knowledge extraction (3-conc) | 15–60s
Contradiction + Gap (parallel)|  5–30s
Report writing (streaming)    | 60–600s
Plagiarism + Reflection (par) |  3–5s
──────────────────────────────|─────────
Total (excluding report)      | 40–158s
```

### After Phase 5

```
Step                          | Time
------------------------------|-------
3 source API calls (parallel) |  2–3s
Index 20 papers (parallel+cache)|  1–5s  ← was 15–60s
Knowledge extraction (3-conc) |  8–30s  ← Phase 4 already reduced LLM calls
Contradiction + Gap (parallel)|  3–15s
Report writing (streaming)    | 60–600s ← unchanged (inherently sequential)
Plagiarism + Reflection (par) |  3–5s
──────────────────────────────|─────────
Total (excluding report)      | 17–58s  ← was 40–158s
```

**Pre-report pipeline: 40–158s → 17–58s (2–3× overall speedup)**

On repeat queries for the same topic (cache warm): **17–58s → 5–15s**

---

## Concurrency Cap Rationale

| Component | Semaphore | Reason |
|-----------|-----------|--------|
| `OllamaEmbedder.embed()` | 8 | Ollama handles ~8 concurrent inference requests before queuing; beyond this, total throughput doesn't increase |
| `SearchAgent` paper indexing | 5 | Balances ChromaDB + Neo4j write pressure; 5 papers × 2 concurrent ops = 10 simultaneous I/O |
| `ReaderAgent` chunk upserts | 4 | ChromaDB embedded uses SQLite; lower concurrency avoids write contention |

---

## Dependency Graph — Literature Review DAG

```
                    ┌─────────────────────┐
                    │   SearchAgent       │
                    │ arXiv + S2 + OA     │ ← 3-way parallel
                    └──────────┬──────────┘
                               │
                    ┌──────────▼──────────┐
                    │  Index papers       │ ← 5-way parallel per paper
                    │  (vector + graph)   │   both ops per paper in parallel
                    └──────────┬──────────┘
                               │
          ┌────────────────────┤
          │                    │
┌─────────▼────────┐  ┌────────▼──────────┐
│ KnowledgeExtract │  │  ContradictionAgent│  ← these two are independent
│ (3-concurrent)   │  │  (pre-filtered)   │     run in parallel in director
└─────────┬────────┘  └────────┬──────────┘
          │                    │
          └─────────┬──────────┘
                    │
          ┌─────────▼──────────┐
          │  GapDiscoveryAgent │
          └─────────┬──────────┘
                    │
          ┌─────────▼──────────┐
          │  ReportWriterAgent │ ← streaming, inherently sequential
          └─────────┬──────────┘
                    │
     ┌──────────────┤
     │              │
┌────▼─────┐  ┌─────▼──────┐
│Plagiarism│  │ Reflection │ ← independent, already parallel in director
└──────────┘  └────────────┘
```

Operations that **cannot** be parallelized (data dependency):
- Index → Extract: KE needs papers from the index step
- Extract → Contradiction: Contradiction needs extracted paper list
- Contradiction → Report: Report needs contradiction findings
- Any step → Gap: Gap discovery uses graph state populated by indexing

Operations that **can** be parallelized and **are**:
- Three API sources (already parallel)
- Per-paper: vector upsert + graph write (Phase 5)
- Per-chunk: all chunk upserts (Phase 5)  
- Contradiction + Gap discovery (already parallel in director)
- Plagiarism + Reflection (already parallel in director)
