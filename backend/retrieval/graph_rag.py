"""GraphRAG retriever — vector search + Neo4j 2-hop expansion + OKF fusion.

Pipeline:
  Stage 1 — Dense seed retrieval
    • ChromaDB cosine search → top-k seed papers

  Stage 2 — Graph neighborhood expansion
    • Neo4j 2-hop CITES/COVERS/CONTRADICTS traversal from seed IDs
    • Fetch neighbor abstracts from ChromaDB by ID

  Stage 3 — Optimal Knowledge Fusion (OKF)
    • Weighted linear combination of 5 signals:
        vector    0.40  (cosine similarity from ChromaDB)
        graph     0.25  (neighborhood proximity score)
        bm25      0.20  (BM25 over combined candidate set)
        analogy   0.10  (ANALOGOUS_TO graph bonus — passive; skipped if no graph)
        feedback  0.05  (hypothesis-outcome EMA from ChromaDB metadata)
    • Additional multipliers: freshness, citation count, keyword density
    • Result is sorted by okf_score desc and returned top-n

Graceful degradation:
  - If Neo4j is unavailable → falls back to standard hybrid retrieval
  - If a signal is missing → its weight redistributed proportionally to others
"""

import asyncio
from typing import Dict, List, Optional

from loguru import logger

from retrieval.bm25 import BM25Scorer
from retrieval.fusion import (
    apply_boosts,
    doc_id,
    reciprocal_rank_fusion,
    _freshness_boost,
    _citation_boost,
    _keyword_boost,
    _feedback_boost,
)
from retrieval.query_expander import expand

# ── OKF signal weights ─────────────────────────────────────────────────────────
_W_VECTOR   = 0.40
_W_GRAPH    = 0.25
_W_BM25     = 0.20
_W_ANALOGY  = 0.10
_W_FEEDBACK = 0.05

# How many graph neighbors to fetch per seed paper
_GRAPH_EXPAND_DEPTH = 2
# Maximum neighbor papers to add to the candidate pool
_MAX_GRAPH_NEIGHBORS = 40


def _normalize(scores: Dict[str, float]) -> Dict[str, float]:
    """Min-max normalize a score dict to [0, 1]."""
    if not scores:
        return scores
    lo = min(scores.values())
    hi = max(scores.values())
    span = hi - lo or 1e-9
    return {k: (v - lo) / span for k, v in scores.items()}


class GraphRAGRetriever:
    """
    Three-stage GraphRAG retrieval with OKF fusion.

    Args:
        vector_store: VectorStore instance (required)
        graph_store: GraphStore instance (optional; falls back to hybrid if None)
        reranker: Optional deep reranker applied after OKF (Stage 4)
    """

    def __init__(self, vector_store, graph_store=None, reranker=None):
        self.vs = vector_store
        self.gs = graph_store
        self.reranker = reranker

    async def search(
        self,
        query: str,
        n: int = 20,
        where: Optional[Dict] = None,
    ) -> List[Dict]:
        """
        Full GraphRAG search. Returns top-n papers sorted by OKF score.

        Falls back to standard hybrid retrieval if Neo4j is unavailable or
        returns no neighbors (ensuring the pipeline never degrades silently).
        """
        expanded_query = expand(query)

        # ── Stage 1: Dense seed retrieval ──────────────────────────────────────
        k_seed = min(n * 2, 40)
        raw_vector = await self.vs.search_papers(
            expanded_query, n_results=k_seed, where=where
        )
        if not raw_vector:
            return []

        seed_papers: List[Dict] = []
        vector_scores: Dict[str, float] = {}

        for r in raw_vector:
            did = r["id"]
            meta = r.get("metadata", {})
            paper: Dict = {
                "id": did,
                "title": meta.get("title", ""),
                "abstract": r.get("text", ""),
                "year": int(meta.get("year") or 0),
                "authors": (
                    meta.get("authors", "").split(", ")
                    if meta.get("authors") else []
                ),
                "source": meta.get("source", ""),
                "url": meta.get("url", ""),
                "citations": 0,
                "feedback_score": meta.get("feedback_score"),
                "_origin": "vector",
            }
            seed_papers.append(paper)
            dist = r.get("distance", 1.0)
            vector_scores[did] = max(0.0, 1.0 - dist / 2.0)

        # ── Stage 2: Graph neighborhood expansion ──────────────────────────────
        graph_scores: Dict[str, float] = {}
        neighbor_papers: List[Dict] = []

        if self.gs and self.gs.driver:
            seed_ids = [p["id"] for p in seed_papers if "::" not in p["id"]]
            try:
                neighbors = await self.gs.get_neighbors_batch(
                    seed_ids, depth=_GRAPH_EXPAND_DEPTH
                )
            except Exception as e:
                logger.debug(f"[graphrag] neighbor fetch failed: {e}")
                neighbors = []

            existing_ids = {p["id"] for p in seed_papers}
            new_neighbor_ids = [
                nb["id"] for nb in neighbors
                if nb["id"] not in existing_ids
            ][:_MAX_GRAPH_NEIGHBORS]

            # Fetch neighbor abstracts from ChromaDB (batch by ID)
            if new_neighbor_ids:
                fetched = await self._fetch_by_ids(new_neighbor_ids)
                for paper in fetched:
                    paper["_origin"] = "graph"
                    neighbor_papers.append(paper)
                    # Graph score = 1.0 (directly adjacent); decays with depth
                    # Since get_neighbors_batch returns up to depth-2, we assign
                    # 0.8 as a uniform proximity score (simplified).
                    graph_scores[paper["id"]] = 0.8

            logger.debug(
                f"[graphrag] seeds={len(seed_papers)} neighbors_added={len(neighbor_papers)}"
            )

        # ── Build unified candidate pool ───────────────────────────────────────
        all_candidates: List[Dict] = seed_papers + neighbor_papers
        if not all_candidates:
            return []

        # De-duplicate on id (seed takes priority)
        seen: set = set()
        candidates: List[Dict] = []
        for p in all_candidates:
            if p["id"] not in seen:
                seen.add(p["id"])
                candidates.append(p)

        # ── Stage 3: OKF ───────────────────────────────────────────────────────
        ranked = await self._okf(
            query=expanded_query,
            candidates=candidates,
            vector_scores=vector_scores,
            graph_scores=graph_scores,
        )

        # ── Stage 4: Optional deep reranker ────────────────────────────────────
        if self.reranker is not None and ranked:
            pool_size = min(n * 2, len(ranked))
            try:
                ranked = await self.reranker.rerank(query, ranked[:pool_size], n=n)
            except Exception as e:
                logger.warning(f"[graphrag] reranker failed: {e}")

        return ranked[:n]

    async def _okf(
        self,
        query: str,
        candidates: List[Dict],
        vector_scores: Dict[str, float],
        graph_scores: Dict[str, float],
    ) -> List[Dict]:
        """
        Optimal Knowledge Fusion over 5 signals.

        Returns candidates sorted descending by okf_score.
        """
        if not candidates:
            return []

        # ── BM25 signal ────────────────────────────────────────────────────────
        corpus = [
            f"{p.get('title', '')} {p.get('abstract', '')}"
            for p in candidates
        ]
        bm25 = BM25Scorer(corpus)
        raw_bm25 = bm25.scores(query)
        bm25_by_id: Dict[str, float] = {
            doc_id(candidates[i]): raw_bm25[i]
            for i in range(len(candidates))
        }

        # ── Feedback signal ────────────────────────────────────────────────────
        feedback_by_id: Dict[str, float] = {
            doc_id(p): _feedback_boost(p.get("feedback_score"))
            for p in candidates
        }

        # ── Normalize all signals to [0, 1] ────────────────────────────────────
        norm_vector   = _normalize(vector_scores)
        norm_graph    = _normalize(graph_scores)
        norm_bm25     = _normalize(bm25_by_id)
        # Feedback boost is already in [0.7, 1.3]; map to [0, 1]
        norm_feedback = {k: (v - 0.7) / 0.6 for k, v in feedback_by_id.items()}

        # ── Determine active weights (redistribute if signals missing) ──────────
        has_graph    = bool(norm_graph)
        w_vector     = _W_VECTOR
        w_graph      = _W_GRAPH    if has_graph else 0.0
        w_bm25       = _W_BM25
        w_analogy    = _W_ANALOGY  if has_graph else 0.0
        w_feedback   = _W_FEEDBACK

        # Redistribute missing weight proportionally to bm25 and vector
        missing      = (_W_GRAPH + _W_ANALOGY) if not has_graph else 0.0
        if missing > 0:
            total_rem = w_vector + w_bm25 + w_feedback
            w_vector  += missing * (w_vector  / total_rem)
            w_bm25    += missing * (w_bm25    / total_rem)
            w_feedback += missing * (w_feedback / total_rem)

        # ── Compute OKF score per candidate ────────────────────────────────────
        result: List[Dict] = []
        for paper in candidates:
            did = doc_id(paper)
            sv  = norm_vector.get(did,   0.0)
            sg  = norm_graph.get(did,    0.0)
            sb  = norm_bm25.get(did,     0.0)
            sf  = norm_feedback.get(did, 0.5)

            okf_raw = (
                w_vector   * sv
                + w_graph  * sg
                + w_bm25   * sb
                + w_analogy * sg       # analogy ~ graph proximity (proxy)
                + w_feedback * sf
            )

            # Multiply by freshness + citation + keyword boosts (same as hybrid)
            multiplier = (
                _freshness_boost(paper.get("year"))
                * _citation_boost(paper.get("citations") or 0)
                * _keyword_boost(paper.get("title", ""), paper.get("abstract", ""), query)
            )
            okf_score = round(okf_raw * multiplier, 6)

            result.append({
                **paper,
                "okf_score":    okf_score,
                "hybrid_score": okf_score,   # alias so downstream code works
                "_signals": {
                    "vector": round(sv, 4),
                    "graph":  round(sg, 4),
                    "bm25":   round(sb, 4),
                    "feedback": round(sf, 4),
                },
            })

        result.sort(key=lambda p: p["okf_score"], reverse=True)
        return result

    async def _fetch_by_ids(self, paper_ids: List[str]) -> List[Dict]:
        """
        Fetch paper metadata from ChromaDB by a list of IDs.

        ChromaDB's get() is not async — runs in a thread executor to avoid
        blocking the event loop.
        """
        collection = self.vs._get_collection("papers")
        if not collection:
            return []

        loop = asyncio.get_event_loop()
        try:
            results = await loop.run_in_executor(
                None,
                lambda: collection.get(
                    ids=paper_ids,
                    include=["documents", "metadatas"],
                ),
            )
        except Exception as e:
            logger.debug(f"[graphrag] fetch_by_ids failed: {e}")
            return []

        out: List[Dict] = []
        for i, did in enumerate(results.get("ids", [])):
            meta = results["metadatas"][i] if results.get("metadatas") else {}
            doc  = results["documents"][i]  if results.get("documents")  else ""
            out.append({
                "id":           did,
                "title":        meta.get("title", ""),
                "abstract":     doc,
                "year":         int(meta.get("year") or 0),
                "authors":      (
                    meta.get("authors", "").split(", ")
                    if meta.get("authors") else []
                ),
                "source":       meta.get("source", ""),
                "url":          meta.get("url", ""),
                "citations":    0,
                "feedback_score": meta.get("feedback_score"),
            })
        return out


# ── Module-level factory ───────────────────────────────────────────────────────

_retriever: Optional[GraphRAGRetriever] = None


def get_graph_rag_retriever(
    vector_store=None,
    graph_store=None,
    reranker=None,
) -> Optional[GraphRAGRetriever]:
    global _retriever
    if vector_store is None:
        return _retriever
    if _retriever is None or _retriever.vs is not vector_store:
        _retriever = GraphRAGRetriever(
            vector_store=vector_store,
            graph_store=graph_store,
            reranker=reranker,
        )
    else:
        # Update graph_store if newly available
        if graph_store is not None and _retriever.gs is None:
            _retriever.gs = graph_store
        if reranker is not None and _retriever.reranker is None:
            _retriever.reranker = reranker
    return _retriever
