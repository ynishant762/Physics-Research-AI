"""HybridRetriever — BM25 + dense + Reciprocal Rank Fusion + relevance boosting.

Three-stage pipeline (Phase 2 + Phase 3):

  Stage 1 — Candidate scoring
    • Sparse : BM25Okapi over candidate title+abstract (query-expanded)
    • Dense  : ChromaDB cosine distances (when available) or API source order

  Stage 2 — Score fusion + signal boosting
    • RRF(sparse_ranks, dense_ranks) → base score
    • Multiply by freshness, citation, and keyword boosts

  Stage 3 — Optional deep reranker (Phase 3)
    • Any BaseReranker implementation (BiEncoder, BM25, LLMCross, Ensemble)
    • Runs on the Stage-2 top-K to apply a higher-quality signal
    • Adds rerank_score and rerank_confidence fields to each paper dict
"""

from typing import TYPE_CHECKING, Dict, List, Optional

from loguru import logger

from retrieval.bm25 import BM25Scorer
from retrieval.fusion import apply_boosts, doc_id, reciprocal_rank_fusion
from retrieval.query_expander import expand

if TYPE_CHECKING:
    from retrieval.reranker import BaseReranker


class HybridRetriever:
    """
    Three-stage hybrid retrieval + optional deep reranker.

    Stages 1–2 run on every call (~1 ms for 60 candidates).
    Stage 3 only runs when `reranker` is provided at construction time.
    """

    def __init__(self, vector_store=None, reranker: "Optional[BaseReranker]" = None):
        self.vector_store = vector_store
        self.reranker = reranker

    async def rerank(
        self,
        query: str,
        candidates: List[Dict],
        dense_distances: Optional[Dict[str, float]] = None,
        n: int = 20,
    ) -> List[Dict]:
        """
        Re-rank `candidates` and return top-n sorted by hybrid score.

        Args:
            query: Search query (expanded internally before scoring).
            candidates: Paper dicts; each must have 'title' and 'abstract'.
            dense_distances: Optional {doc_id → ChromaDB distance}. Distance 0
                             means identical; 2 means maximally dissimilar.
                             When omitted, API source order is used as the dense rank.
            n: Maximum number of papers to return.
        """
        if not candidates:
            return []

        expanded_query = expand(query)

        # ── Sparse (BM25) ranking ─────────────────────────────────────────────
        corpus = [
            f"{p.get('title', '')} {p.get('abstract', '')}"
            for p in candidates
        ]
        bm25 = BM25Scorer(corpus)
        raw_bm25 = bm25.scores(expanded_query)
        bm25_ranked: List[str] = [
            doc_id(candidates[i])
            for i in sorted(range(len(raw_bm25)), key=lambda x: raw_bm25[x], reverse=True)
        ]

        # ── Dense ranking ─────────────────────────────────────────────────────
        dense_scores: Dict[str, float] = {}
        if dense_distances:
            # Convert ChromaDB cosine distance to similarity score [0, 1]
            for did, dist in dense_distances.items():
                dense_scores[did] = max(0.0, 1.0 - dist / 2.0)
            dense_ranked: List[str] = sorted(
                dense_scores, key=lambda k: dense_scores[k], reverse=True
            )
        else:
            # No dense distances — treat source order as pseudo-dense rank
            dense_ranked = [doc_id(p) for p in candidates]

        # ── Reciprocal Rank Fusion ────────────────────────────────────────────
        fused = reciprocal_rank_fusion(
            bm25_ranked,
            dense_ranked,
            dense_scores=dense_scores if dense_scores else None,
        )

        # ── Stage 2: Boosting ─────────────────────────────────────────────────
        stage2 = apply_boosts(candidates, fused, query)

        # ── Stage 3: Deep reranker (optional) ─────────────────────────────────
        if self.reranker is not None and stage2:
            # Feed the reranker an oversized pool so it can re-order freely;
            # it returns its own top-n which becomes our final result.
            pool_size = min(n * 2, len(stage2))
            try:
                stage3 = await self.reranker.rerank(query, stage2[:pool_size], n=n)
                logger.debug(
                    f"[hybrid/{self.reranker.name}] query='{query[:50]}' "
                    f"pool={pool_size} returned={len(stage3)}"
                )
                return stage3
            except Exception as e:
                logger.warning(f"[hybrid] reranker {self.reranker.name} failed: {e} — using stage-2 result")

        logger.debug(
            f"[hybrid] query='{query[:60]}' candidates={len(candidates)} "
            f"returned={min(n, len(stage2))}"
        )
        return stage2[:n]

    async def search_and_rerank(
        self,
        query: str,
        n: int = 20,
        where: Optional[Dict] = None,
    ) -> List[Dict]:
        """
        Fetch a 3× oversized dense candidate set from VectorStore, then re-rank
        with BM25 + RRF + boosts.  Returns top-n hybrid-ranked papers.

        Use this when the caller wants an integrated hybrid vector search
        (as opposed to re-ranking an externally fetched candidate list).
        """
        if not self.vector_store:
            return []

        k = min(n * 3, 60)
        raw = await self.vector_store.search_papers(query, n_results=k, where=where)
        if not raw:
            return []

        candidates: List[Dict] = []
        dense_distances: Dict[str, float] = {}

        for r in raw:
            did = r["id"]
            meta = r.get("metadata", {})
            paper: Dict = {
                "id": did,
                "title": meta.get("title", ""),
                "abstract": r.get("text", ""),
                "year": int(meta.get("year") or 0),
                "authors": (
                    meta.get("authors", "").split(", ")
                    if meta.get("authors")
                    else []
                ),
                "source": meta.get("source", ""),
                "url": meta.get("url", ""),
                "citations": 0,
                "feedback_score": meta.get("feedback_score"),
            }
            candidates.append(paper)
            dense_distances[did] = r.get("distance", 1.0)

        return await self.rerank(query, candidates, dense_distances=dense_distances, n=n)
