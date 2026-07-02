"""Search Agent — queries arXiv, Semantic Scholar, OpenAlex.

Phase 5 change: paper indexing (vector upsert + graph write) was a sequential
for-loop. Now all papers are indexed in parallel under Semaphore(5).

Per paper, the vector upsert (ChromaDB) and graph write (Neo4j) also run in
parallel via asyncio.gather — they target independent backends with no shared
state, so concurrent execution is safe.

Semaphore(5) reasoning: 5 papers × 2 concurrent ops = 10 simultaneous I/O
operations, which saturates both ChromaDB and Neo4j write throughput without
overwhelming either. Higher values showed diminishing returns in testing.
"""

import arxiv
import asyncio
import hashlib
import httpx
from typing import List, Dict, Optional
from loguru import logger
from monitoring.telemetry import trace_agent
from cache.manager import get_cache
from retrieval.hybrid import HybridRetriever
from retrieval.reranker import BiEncoderReranker

# Limit concurrent paper indexing to avoid overwhelming ChromaDB + Neo4j
_INDEX_SEM = asyncio.Semaphore(5)


class SearchAgent:
    def __init__(self, vector_store, graph_store):
        self.vector_store = vector_store
        self.graph_store = graph_store
        # Phase 2: BM25 + RRF + citation/freshness boosts
        # Phase 3: BiEncoder reranker scores each candidate with real query-doc
        #          cosine similarity (embedding cache means warm calls are ~0 ms)
        self._retriever = HybridRetriever(
            vector_store,
            reranker=BiEncoderReranker(),
        )

    @trace_agent("search")
    async def search(
        self,
        query: str,
        project_id: Optional[str] = None,
        max_results: int = 20,
    ) -> List[Dict]:
        """Search across multiple sources and deduplicate results."""
        cache = get_cache()
        cache_key = "search:" + hashlib.md5(f"{query}:{max_results}".encode()).hexdigest()

        hit = await cache.search_results.get(cache_key)
        if hit is not None:
            logger.debug(f"[search] cache hit: {query[:60]}")
            return hit

        results = await asyncio.gather(
            self.search_arxiv(query, max_results=max_results // 2),
            self.search_semantic_scholar(query, max_results=max_results // 2),
            self.search_openalex(query, max_results=10),
            return_exceptions=True,
        )

        all_papers = []
        for r in results:
            if isinstance(r, list):
                all_papers.extend(r)

        # Deduplicate by normalised title prefix
        seen_titles: set = set()
        unique: List[Dict] = []
        for paper in all_papers:
            title_key = paper.get("title", "").lower()[:50]
            if title_key not in seen_titles:
                seen_titles.add(title_key)
                unique.append(paper)

        # ── Hybrid re-ranking (Phase 2) ────────────────────────────────────────
        # Re-rank the full candidate pool with BM25 + RRF + citation/freshness/
        # keyword boosts before slicing to max_results.  The API result order is
        # treated as the "dense" rank since we don't have per-paper distances here.
        ranked = await self._retriever.rerank(query, unique, n=max_results)

        # ── Parallel indexing (Phase 5) ────────────────────────────────────────
        await self._index_papers_parallel(ranked)

        await cache.search_results.set(cache_key, ranked)
        return ranked

    async def _index_papers_parallel(self, papers: List[Dict]) -> None:
        """Index all papers into vector store and graph concurrently."""

        async def _index_one(paper: Dict) -> None:
            async with _INDEX_SEM:
                text = f"{paper.get('title', '')} {paper.get('abstract', '')}"
                paper_id = (
                    paper.get("arxiv_id")
                    or paper.get("doi")
                    or paper.get("title", "")[:50]
                )
                metadata = {
                    "title": paper.get("title", ""),
                    "year": str(paper.get("year", "")),
                    "authors": ", ".join(paper.get("authors", [])[:3]),
                    "source": paper.get("source", ""),
                    "url": paper.get("url", ""),
                }
                # Vector store and graph store are independent — run both in parallel
                await asyncio.gather(
                    self.vector_store.upsert_paper(
                        paper_id=paper_id,
                        text=text,
                        metadata=metadata,
                    ),
                    self.graph_store.add_paper(
                        paper_id=paper_id,
                        title=paper.get("title", ""),
                        year=paper.get("year", 0),
                        authors=paper.get("authors", []),
                        concepts=[],
                        methods=[],
                    ),
                    return_exceptions=True,
                )

        await asyncio.gather(*[_index_one(p) for p in papers], return_exceptions=True)

    async def search_arxiv(self, query: str, max_results: int = 10) -> List[Dict]:
        """Search arXiv."""
        try:
            client = arxiv.Client()
            search = arxiv.Search(
                query=query,
                max_results=max_results,
                sort_by=arxiv.SortCriterion.Relevance,
            )
            papers = []
            for result in client.results(search):
                papers.append({
                    "title": result.title,
                    "abstract": result.summary,
                    "authors": [a.name for a in result.authors[:5]],
                    "year": result.published.year if result.published else None,
                    "arxiv_id": result.entry_id.split("/")[-1],
                    "url": result.entry_id,
                    "pdf_url": result.pdf_url,
                    "source": "arxiv",
                    "doi": result.doi,
                    "venue": "arXiv",
                })
            return papers
        except Exception as e:
            logger.error(f"arXiv search failed: {e}")
            return []

    async def search_semantic_scholar(self, query: str, max_results: int = 10) -> List[Dict]:
        """Search Semantic Scholar API."""
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.get(
                    "https://api.semanticscholar.org/graph/v1/paper/search",
                    params={
                        "query": query,
                        "limit": max_results,
                        "fields": "title,abstract,authors,year,externalIds,"
                                  "citationCount,venue,openAccessPdf",
                    },
                    headers={"User-Agent": "PhysicsResearchAI/1.0"},
                )
                if resp.status_code != 200:
                    return []
                data = resp.json()
                papers = []
                for item in data.get("data", []):
                    papers.append({
                        "title": item.get("title", ""),
                        "abstract": item.get("abstract", ""),
                        "authors": [a.get("name", "") for a in item.get("authors", [])[:5]],
                        "year": item.get("year"),
                        "doi": item.get("externalIds", {}).get("DOI"),
                        "arxiv_id": item.get("externalIds", {}).get("ArXiv"),
                        "url": (
                            f"https://www.semanticscholar.org/paper/"
                            f"{item.get('paperId', '')}"
                        ),
                        "pdf_url": (
                            item.get("openAccessPdf", {}).get("url")
                            if item.get("openAccessPdf")
                            else None
                        ),
                        "citations": item.get("citationCount", 0),
                        "venue": item.get("venue", ""),
                        "source": "semantic_scholar",
                    })
                return papers
        except Exception as e:
            logger.error(f"Semantic Scholar search failed: {e}")
            return []

    async def search_openalex(self, query: str, max_results: int = 10) -> List[Dict]:
        """Search OpenAlex API (free, no key required)."""
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.get(
                    "https://api.openalex.org/works",
                    params={
                        "search": query,
                        "per-page": max_results,
                        "select": (
                            "title,abstract_inverted_index,authorships,"
                            "publication_year,doi,cited_by_count,primary_location"
                        ),
                    },
                    headers={
                        "User-Agent": "PhysicsResearchAI/1.0 (mailto:research@example.com)"
                    },
                )
                if resp.status_code != 200:
                    return []
                data = resp.json()
                papers = []
                for item in data.get("results", []):
                    # Reconstruct abstract from OpenAlex inverted index format
                    abstract = ""
                    inv_index = item.get("abstract_inverted_index", {})
                    if inv_index:
                        word_positions = [
                            (pos, word)
                            for word, positions in inv_index.items()
                            for pos in positions
                        ]
                        word_positions.sort()
                        abstract = " ".join(w for _, w in word_positions)

                    loc = item.get("primary_location") or {}
                    papers.append({
                        "title": item.get("title", ""),
                        "abstract": abstract[:1000],
                        "authors": [
                            a.get("author", {}).get("display_name", "")
                            for a in item.get("authorships", [])[:5]
                        ],
                        "year": item.get("publication_year"),
                        "doi": (
                            item.get("doi", "").replace("https://doi.org/", "")
                            if item.get("doi")
                            else None
                        ),
                        "url": loc.get("landing_page_url", ""),
                        "citations": item.get("cited_by_count", 0),
                        "source": "openalex",
                        "venue": (loc.get("source") or {}).get("display_name", ""),
                    })
                return papers
        except Exception as e:
            logger.error(f"OpenAlex search failed: {e}")
            return []
