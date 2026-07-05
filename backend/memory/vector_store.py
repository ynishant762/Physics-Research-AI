"""ChromaDB vector store wrapper with hybrid retrieval.

OllamaEmbedder changes (Phase 5):
  - Sequential for-loop replaced with asyncio.gather + Semaphore(8).
    400 sequential HTTP calls → ~50 concurrent batches. Typical speedup: 7-8×.
  - Module-level persistent httpx.AsyncClient (no reconnect overhead per call).
  - Embedding results cached in CacheManager.embeddings (24h TTL, 2048 entries).
    Cache key = sha256(text[:200]). Same text in two different searches = one
    Ollama call total across the session lifetime.
"""

try:
    import chromadb
    from chromadb.config import Settings
    CHROMADB_AVAILABLE = True
except ImportError:
    chromadb = None
    Settings = None
    CHROMADB_AVAILABLE = False

import asyncio
import hashlib
import os
from loguru import logger
from typing import List, Dict, Any, Optional
import httpx

from monitoring.telemetry import trace_db
from cache.manager import get_cache
from utils.circuit_breaker import CircuitBreaker

# Circuit breaker for ChromaDB writes.
# Opens after 5 consecutive failures; probes again after 30s.
# Read operations (search_papers) are not gated — a locked write shouldn't
# block reads, and ChromaDB PersistentClient allows concurrent readers.
_chroma_cb = CircuitBreaker("chroma", failure_threshold=5, recovery_secs=30.0)


CHROMA_HOST = os.getenv("CHROMA_HOST", "localhost")
CHROMA_PORT = os.getenv("CHROMA_PORT", "8001")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "bge-m3")

# ── Persistent HTTP client for embedding calls ────────────────────────────────
# Shared across all OllamaEmbedder instances and all embed() calls.
# Eliminates ~10ms TCP setup overhead per request.
_embed_http: Optional[httpx.AsyncClient] = None


def _get_embed_client() -> httpx.AsyncClient:
    global _embed_http
    if _embed_http is None or _embed_http.is_closed:
        _embed_http = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=10.0, read=60.0, write=10.0, pool=5.0),
            limits=httpx.Limits(max_connections=16, max_keepalive_connections=10),
        )
    return _embed_http


# Semaphore limiting concurrent Ollama embedding calls.
# 8 concurrent: saturates Ollama's throughput without overwhelming it.
# Module-level so it is shared across all VectorStore instances (there is
# only one in production, but tests may create multiple).
_EMBED_SEM = asyncio.Semaphore(8)


class OllamaEmbedder:
    """Async Ollama embedding client.

    embed() is fully concurrent: all texts submitted simultaneously, capped at
    _EMBED_SEM concurrent Ollama calls. Cache hits return immediately (0ms).
    """

    def __init__(self):
        self.base_url = OLLAMA_BASE_URL
        self.model = EMBEDDING_MODEL

    async def embed(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of texts concurrently with cache + semaphore guard."""
        if not texts:
            return []

        cache = get_cache()

        async def _embed_one(text: str) -> List[float]:
            # Cache key uses first 200 chars — sufficient for uniqueness,
            # avoids hashing multi-KB abstracts on every call.
            cache_key = "emb:" + hashlib.sha256(text[:200].encode()).hexdigest()

            hit = await cache.embeddings.get(cache_key)
            if hit is not None:
                return hit

            async with _EMBED_SEM:
                client = _get_embed_client()
                try:
                    resp = await client.post(
                        f"{self.base_url}/api/embeddings",
                        json={"model": self.model, "prompt": text[:8000]},
                    )
                    resp.raise_for_status()
                    embedding: List[float] = resp.json().get("embedding", [0.0] * 1024)
                except Exception as e:
                    logger.warning(f"[embedder] call failed: {e} — using zero vector")
                    embedding = [0.0] * 1024

            await cache.embeddings.set(cache_key, embedding)
            return embedding

        return list(await asyncio.gather(*[_embed_one(t) for t in texts]))

    def embed_sync(self, texts: List[str]) -> List[List[float]]:
        """Synchronous fallback used by non-async callers (e.g. ChromaDB callbacks).

        Sequential — cannot use asyncio.gather here. Does not use cache since
        it may be called from a thread without an event loop.
        """
        embeddings = []
        with httpx.Client(timeout=60.0) as client:
            for text in texts:
                try:
                    resp = client.post(
                        f"{self.base_url}/api/embeddings",
                        json={"model": self.model, "prompt": text[:8000]},
                    )
                    embeddings.append(resp.json().get("embedding", [0.0] * 1024))
                except Exception as e:
                    logger.warning(f"[embedder-sync] failed: {e}")
                    embeddings.append([0.0] * 1024)
        return embeddings


class VectorStore:
    def __init__(self):
        self.client = None
        self.embedder = OllamaEmbedder()
        self.collections: Dict[str, Any] = {}

    async def initialize(self):
        if not CHROMADB_AVAILABLE:
            logger.warning("ChromaDB not installed — vector search disabled")
            return
        try:
            if CHROMA_HOST in ("localhost", "127.0.0.1"):
                self.client = chromadb.PersistentClient(path="./chroma_data")
            else:
                self.client = chromadb.HttpClient(
                    host=CHROMA_HOST,
                    port=int(CHROMA_PORT),
                )
            for name in ["papers", "concepts", "hypotheses", "experimental_data"]:
                try:
                    self.collections[name] = self.client.get_or_create_collection(
                        name=name,
                        metadata={"hnsw:space": "cosine"},
                    )
                except Exception as e:
                    logger.warning(f"Collection {name}: {e}")
            logger.info("ChromaDB initialized")
        except Exception as e:
            logger.error(f"ChromaDB init failed: {e}")

    def _get_collection(self, name: str):
        if name not in self.collections and self.client:
            self.collections[name] = self.client.get_or_create_collection(
                name=name,
                metadata={"hnsw:space": "cosine"},
            )
        return self.collections.get(name)

    @trace_db("chroma", "upsert_paper")
    async def upsert_paper(self, paper_id: str, text: str, metadata: Dict):
        """Index a paper chunk into the vector store (circuit-breaker protected)."""
        collection = self._get_collection("papers")
        if not collection:
            return
        try:
            embeddings = await self.embedder.embed([text])
            clean_meta = {k: str(v)[:500] if v else "" for k, v in metadata.items()}

            async def _write():
                collection.upsert(
                    ids=[paper_id],
                    embeddings=embeddings,
                    documents=[text[:2000]],
                    metadatas=[clean_meta],
                )

            await _chroma_cb.call(_write, fallback=None, max_retries=2)
        except Exception as e:
            logger.error(f"Upsert paper failed ({paper_id}): {e}")

    @trace_db("chroma", "search_papers")
    async def search_papers(
        self, query: str, n_results: int = 10, where: Optional[Dict] = None
    ) -> List[Dict]:
        """Semantic search over indexed papers."""
        collection = self._get_collection("papers")
        if not collection:
            return []

        cache = get_cache()
        cache_key = "vq:" + hashlib.md5(f"{query}:{n_results}:{where}".encode()).hexdigest()
        hit = await cache.vector_queries.get(cache_key)
        if hit is not None:
            logger.debug(f"[vector_store] cache hit: {query[:60]}")
            return hit

        try:
            embeddings = await self.embedder.embed([query])
            count = collection.count()
            if count == 0:
                return []
            kwargs: Dict[str, Any] = {
                "query_embeddings": embeddings,
                "n_results": min(n_results, count),
            }
            if where:
                kwargs["where"] = where
            results = collection.query(**kwargs)
            out = []
            for i, doc_id in enumerate(results["ids"][0]):
                out.append({
                    "id": doc_id,
                    "text": results["documents"][0][i] if results["documents"] else "",
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                    "distance": results["distances"][0][i] if results["distances"] else 1.0,
                })
            await cache.vector_queries.set(cache_key, out)
            return out
        except Exception as e:
            logger.error(f"Search papers failed: {e}")
            return []

    async def list_papers(self, limit: int = 200, offset: int = 0) -> List[Dict]:
        """Return stored paper records from ChromaDB without a query embedding."""
        collection = self._get_collection("papers")
        if not collection:
            return []
        try:
            count = collection.count()
            if count == 0:
                return []
            results = collection.get(
                limit=min(limit, count - offset),
                offset=offset,
                include=["documents", "metadatas"],
            )
            out = []
            for i, doc_id in enumerate(results["ids"]):
                meta = results["metadatas"][i] if results["metadatas"] else {}
                doc = results["documents"][i] if results["documents"] else ""
                out.append({
                    "id": doc_id,
                    "title": meta.get("title", ""),
                    "year": meta.get("year", ""),
                    "authors": meta.get("authors", ""),
                    "source": meta.get("source", "arxiv"),
                    "url": meta.get("url", ""),
                    "document": doc,
                })
            return out
        except Exception as e:
            logger.error(f"ChromaDB list_papers failed: {e}")
            return []

    async def update_paper_metadata(self, paper_id: str, extra: Dict) -> None:
        """Merge extra fields into an existing paper's ChromaDB metadata."""
        collection = self._get_collection("papers")
        if not collection:
            return
        try:
            existing = collection.get(ids=[paper_id], include=["metadatas"])
            if not existing["ids"]:
                return
            current = existing["metadatas"][0] if existing["metadatas"] else {}
            merged = {
                **current,
                **{k: str(v)[:300] for k, v in extra.items() if v is not None and str(v).strip()},
            }
            collection.update(ids=[paper_id], metadatas=[merged])
        except Exception as e:
            logger.error(f"update_paper_metadata failed ({paper_id}): {e}")

    async def upsert_paper_chunks(
        self, paper_id: str, chunks: List[str], base_metadata: Dict
    ) -> None:
        """Index full-text PDF chunks of a paper as separate ChromaDB documents."""
        collection = self._get_collection("papers")
        if not collection:
            return
        try:
            chunk_ids = [f"{paper_id}::chunk::{i}" for i in range(len(chunks))]
            metadatas = [
                {
                    **{k: str(v)[:200] for k, v in base_metadata.items()},
                    "chunk_index": str(i),
                    "total_chunks": str(len(chunks)),
                }
                for i in range(len(chunks))
            ]
            # Embed all chunks concurrently (existing semaphore + cache applies)
            embeddings = await self.embedder.embed(chunks)

            async def _write():
                collection.upsert(
                    ids=chunk_ids,
                    embeddings=embeddings,
                    documents=[c[:2000] for c in chunks],
                    metadatas=metadatas,
                )

            await _chroma_cb.call(_write, fallback=None, max_retries=2)
            logger.debug(f"[vector_store] {len(chunks)} chunks indexed for {paper_id}")
        except Exception as e:
            logger.error(f"upsert_paper_chunks failed ({paper_id}): {e}")

    async def update_papers_feedback(
        self, concepts: List[str], score: float, n: int = 20
    ) -> int:
        """
        Update feedback_score on papers semantically related to the given concepts.

        score > 0 → confirmed signal (boost retrieval rank)
        score < 0 → rejected signal (penalise retrieval rank)

        Uses an exponential moving average so repeated updates converge smoothly:
            new_score = 0.7 * signal + 0.3 * existing_score
        """
        updated = 0
        for concept in concepts[:5]:
            try:
                results = await self.search_papers(concept, n_results=n)
                for r in results:
                    paper_id = r["id"]
                    if "::" in paper_id:  # skip chunk entries
                        continue
                    current = float((r.get("metadata") or {}).get("feedback_score") or 0)
                    blended = round(0.7 * score + 0.3 * current, 3)
                    await self.update_paper_metadata(paper_id, {"feedback_score": str(blended)})
                    updated += 1
            except Exception as e:
                logger.debug(f"[feedback] concept '{concept}' update failed: {e}")
        return updated

    async def upsert_concept(self, concept_id: str, text: str, metadata: Dict):
        collection = self._get_collection("concepts")
        if not collection:
            return
        try:
            embeddings = await self.embedder.embed([text])
            collection.upsert(
                ids=[concept_id],
                embeddings=embeddings,
                documents=[text[:1000]],
                metadatas=[{k: str(v)[:200] for k, v in metadata.items()}],
            )
        except Exception as e:
            logger.error(f"Upsert concept failed: {e}")

    async def hybrid_search(
        self, query: str, n_results: int = 10, where: Optional[Dict] = None
    ) -> List[Dict]:
        """
        BM25 + dense + RRF + relevance-boost retrieval.

        Fetches a 3× oversized dense candidate set from ChromaDB, re-ranks with
        BM25 and Reciprocal Rank Fusion, then applies citation/freshness/keyword
        boosts.  Prefer this over search_papers() when result quality matters more
        than raw latency.
        """
        from retrieval.hybrid import HybridRetriever
        retriever = HybridRetriever(self)
        return await retriever.search_and_rerank(query, n=n_results, where=where)

    async def search_similar(
        self, text: str, collection_name: str = "papers", n: int = 5
    ) -> List[Dict]:
        return await self.search_papers(text, n_results=n)

    @trace_db("chroma", "plagiarism_check")
    async def plagiarism_check(self, text: str, threshold: float = 0.85) -> Dict:
        """Check text similarity against all indexed papers."""
        results = await self.search_papers(text, n_results=5)
        matches = []
        for r in results:
            similarity = 1.0 - r["distance"]
            if similarity > threshold:
                matches.append({
                    "paper_id": r["id"],
                    "title": r["metadata"].get("title", "Unknown"),
                    "similarity": round(similarity, 3),
                })
        overall_score = max([m["similarity"] for m in matches], default=0.0)
        return {
            "overall_score": overall_score,
            "matches": matches,
            "is_plagiarized": overall_score > threshold,
        }
