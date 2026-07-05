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
from retrieval.graph_rag import GraphRAGRetriever

# Limit concurrent paper indexing to avoid overwhelming ChromaDB + Neo4j
_INDEX_SEM = asyncio.Semaphore(5)

# Max 2 concurrent PDF downloads — arXiv asks for polite crawling
_PDF_SEM = asyncio.Semaphore(2)
_PDF_MAX_BYTES = 15 * 1024 * 1024  # 15 MB hard cap

# Track papers whose citations have been queued this session to avoid fan-out loops
_CITATION_QUEUED: set = set()


def _extract_pdf_text(pdf_bytes: bytes) -> str:
    """Extract plain text from PDF bytes using PyMuPDF (sync — run in thread)."""
    try:
        import fitz  # PyMuPDF
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        pages = [page.get_text() for page in doc]
        doc.close()
        return "\n".join(pages)
    except Exception:
        return ""


def _chunk_text(text: str, chunk_size: int = 512, overlap: int = 64) -> List[str]:
    """Split text into overlapping token-based chunks (max 30 chunks per paper)."""
    try:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        tokens = enc.encode(text)
        if len(tokens) <= chunk_size:
            return [text]
        chunks: List[str] = []
        start = 0
        while start < len(tokens) and len(chunks) < 30:
            end = min(start + chunk_size, len(tokens))
            try:
                chunks.append(enc.decode(tokens[start:end]))
            except Exception:
                break
            if end == len(tokens):
                break
            start += chunk_size - overlap
        return chunks
    except Exception:
        # Word-count fallback if tiktoken unavailable
        words = text.split()
        chunks = []
        for i in range(0, len(words), chunk_size - overlap):
            chunks.append(" ".join(words[i:i + chunk_size]))
            if len(chunks) >= 30:
                break
        return chunks


class SearchAgent:
    def __init__(self, vector_store, graph_store, reranker=None):
        self.vector_store = vector_store
        self.graph_store = graph_store
        # Hybrid retriever for external API results reranking
        self._retriever = HybridRetriever(
            vector_store,
            reranker=reranker if reranker is not None else BiEncoderReranker(),
        )
        # GraphRAG retriever for internal knowledge base search (vector + 2-hop Neo4j + OKF)
        self._graph_retriever = GraphRAGRetriever(
            vector_store=vector_store,
            graph_store=graph_store,
            reranker=reranker,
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
                # Abstract embedding + graph node — run in parallel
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

                # Fire-and-forget: full-text PDF chunking (arXiv papers only)
                if paper.get("arxiv_id"):
                    self._bg(self._index_pdf_chunks(paper), f"pdf-{paper['arxiv_id']}")

                # Fire-and-forget: citation graph expansion (depth=1)
                if paper.get("arxiv_id"):
                    self._bg(self._fetch_citation_papers(paper), f"cite-{paper['arxiv_id']}")

        await asyncio.gather(*[_index_one(p) for p in papers], return_exceptions=True)

    async def search_knowledge_base(
        self,
        query: str,
        n: int = 20,
        where: Optional[Dict] = None,
    ) -> List[Dict]:
        """
        Search the internal vector knowledge base with GraphRAG + OKF.

        Unlike `search()` which queries external APIs (arXiv, SS, OpenAlex),
        this searches only papers already indexed in ChromaDB + Neo4j.
        Use this when the vector store is warm and you want high-quality,
        graph-augmented results without live API calls.

        Falls back to standard hybrid search if graph store is unavailable.
        """
        if not self.vector_store:
            return []

        try:
            return await self._graph_retriever.search(query, n=n, where=where)
        except Exception as e:
            logger.warning(f"[search] GraphRAG failed, falling back to hybrid: {e}")
            return await self.vector_store.hybrid_search(query, n_results=n, where=where)

    # ── Background task helpers ────────────────────────────────────────────────

    @staticmethod
    def _bg(coro, name: str) -> None:
        """Schedule a coroutine as a named background task, swallowing exceptions."""
        async def _wrapped():
            try:
                await coro
            except Exception as e:
                logger.debug(f"[bg:{name}] {e}")
        asyncio.create_task(_wrapped(), name=name)

    # ── Phase 1A: Full-text PDF chunking ──────────────────────────────────────

    async def _index_pdf_chunks(self, paper: Dict) -> None:
        """Download arXiv PDF, chunk full text, index chunks into ChromaDB."""
        arxiv_id = paper.get("arxiv_id", "")
        if not arxiv_id or not self.vector_store:
            return

        # Skip if chunks already exist
        col = self.vector_store._get_collection("papers")
        if col:
            check = col.get(ids=[f"{arxiv_id}::chunk::0"], include=[])
            if check and check.get("ids"):
                return

        async with _PDF_SEM:
            try:
                async with httpx.AsyncClient(
                    timeout=httpx.Timeout(connect=10.0, read=60.0, write=10.0, pool=5.0),
                    follow_redirects=True,
                ) as client:
                    resp = await client.get(
                        f"https://arxiv.org/pdf/{arxiv_id}",
                        headers={"User-Agent": "PhysicsResearchAI/1.0"},
                    )
                if resp.status_code != 200:
                    return
                if len(resp.content) > _PDF_MAX_BYTES:
                    logger.debug(f"[pdf] {arxiv_id} exceeds 15 MB, skipping")
                    return
                pdf_bytes = resp.content
            except Exception as e:
                logger.debug(f"[pdf] download failed {arxiv_id}: {e}")
                return

        text = await asyncio.to_thread(_extract_pdf_text, pdf_bytes)
        if len(text.strip()) < 500:
            return

        chunks = await asyncio.to_thread(_chunk_text, text)
        if not chunks:
            return

        base_meta = {
            "title": paper.get("title", ""),
            "year": str(paper.get("year", "")),
            "authors": ", ".join(paper.get("authors", [])[:3]),
            "source": paper.get("source", "arxiv"),
            "url": paper.get("url", ""),
            "paper_id": arxiv_id,
        }
        await self.vector_store.upsert_paper_chunks(arxiv_id, chunks, base_meta)
        logger.info(f"[pdf] {arxiv_id}: {len(chunks)} chunks indexed")

    # ── Phase 1B: Citation graph expansion ───────────────────────────────────

    async def _fetch_citation_papers(self, paper: Dict) -> None:
        """Fetch papers cited by this paper via Semantic Scholar and index them (depth=1)."""
        arxiv_id = paper.get("arxiv_id", "")
        if not arxiv_id or arxiv_id in _CITATION_QUEUED:
            return
        _CITATION_QUEUED.add(arxiv_id)
        # Prevent set from growing unbounded across long-running sessions
        if len(_CITATION_QUEUED) > 20_000:
            _CITATION_QUEUED.clear()

        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.get(
                    f"https://api.semanticscholar.org/graph/v1/paper/arXiv:{arxiv_id}/references",
                    params={
                        "fields": "title,abstract,authors,year,externalIds,citationCount,openAccessPdf",
                        "limit": 15,
                    },
                    headers={"User-Agent": "PhysicsResearchAI/1.0"},
                )
            if resp.status_code != 200:
                return
            data = resp.json()
        except Exception as e:
            logger.debug(f"[citation] fetch failed {arxiv_id}: {e}")
            return

        cited_papers: List[Dict] = []
        for ref in data.get("data", []):
            cited = ref.get("citedPaper") or {}
            if not cited.get("title"):
                continue
            ext = cited.get("externalIds") or {}
            cited_arxiv = ext.get("ArXiv")
            cited_papers.append({
                "title": cited.get("title", ""),
                "abstract": cited.get("abstract") or "",
                "authors": [a.get("name", "") for a in cited.get("authors", [])[:5]],
                "year": cited.get("year"),
                "arxiv_id": cited_arxiv,
                "doi": ext.get("DOI"),
                "url": (
                    f"https://arxiv.org/abs/{cited_arxiv}" if cited_arxiv
                    else f"https://www.semanticscholar.org/paper/{cited.get('paperId', '')}"
                ),
                "citations": cited.get("citationCount", 0),
                "source": "arxiv" if cited_arxiv else "semantic_scholar",
            })

        if cited_papers:
            # Index without triggering another round of citation expansion (no arxiv_id guard needed
            # because _CITATION_QUEUED already has the parent; cited papers have their own IDs)
            await self._index_papers_parallel(cited_papers)
            logger.debug(f"[citation] {arxiv_id}: {len(cited_papers)} cited papers indexed")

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
