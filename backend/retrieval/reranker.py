"""Reranker interface and implementations.

BaseReranker defines the contract. Concrete implementations:

  BM25Reranker         Sparse BM25 scoring.  ~0–2 ms per call. Baseline.
  BiEncoderReranker    Dense cosine similarity via Ollama embeddings (bge-m3).
                       ~50–200 ms for 20 docs (embedding cache halves this).
                       Best all-round default.
  LLMCrossReranker     LLM scores each query–document pair individually.
                       ~2–5 s for 10 docs. Highest quality; use on small sets only.
  EnsembleReranker     Weighted average of calibrated scores from N rerankers.
                       Quality = best constituent; latency = slowest constituent.

All implementations:
  • Return calibrated scores in [0, 1] via retrieval.calibration.calibrate()
  • Attach 'rerank_score' and 'rerank_confidence' to each paper dict
  • Support benchmark() for p50/p95 latency measurement
"""

import asyncio
import statistics
import time
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple

from loguru import logger

from retrieval.bm25 import BM25Scorer
from retrieval.calibration import batch_confidence, calibrate
from retrieval.fusion import doc_id
from retrieval.query_expander import expand


# ── Shared utilities ──────────────────────────────────────────────────────────

def _cosine(a: List[float], b: List[float]) -> float:
    """Cosine similarity between two equal-length vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    mag_a = sum(x * x for x in a) ** 0.5
    mag_b = sum(x * x for x in b) ** 0.5
    if mag_a < 1e-9 or mag_b < 1e-9:
        return 0.0
    return dot / (mag_a * mag_b)


def _attach_scores(
    papers: List[Dict],
    scores: List[float],
    confidences: List[float],
) -> List[Dict]:
    """Return copies of papers with rerank_score and rerank_confidence added."""
    result = []
    for paper, score, conf in zip(papers, scores, confidences):
        result.append({**paper, "rerank_score": round(score, 4), "rerank_confidence": round(conf, 4)})
    return result


# ── Base class ────────────────────────────────────────────────────────────────

class BaseReranker(ABC):
    name: str = "base"

    @abstractmethod
    async def rerank(
        self,
        query: str,
        candidates: List[Dict],
        n: int = 20,
    ) -> List[Dict]:
        """
        Re-rank `candidates` for `query` and return the top-n.

        Returned papers are sorted descending by rerank_score.  Each paper dict
        gains two new fields:
          rerank_score       float [0, 1] — calibrated relevance
          rerank_confidence  float [0, 1] — confidence in the ranking position
        """

    async def benchmark(
        self,
        queries: List[str],
        candidates_per_query: List[List[Dict]],
    ) -> Dict:
        """
        Run each (query, candidates) pair once and report latency statistics.

        Returns:
            reranker, n_queries, mean_ms, median_ms, p95_ms, p99_ms
        """
        latencies: List[float] = []
        for query, candidates in zip(queries, candidates_per_query):
            t0 = time.monotonic()
            await self.rerank(query, candidates)
            latencies.append((time.monotonic() - t0) * 1000.0)

        if not latencies:
            return {"reranker": self.name, "n_queries": 0}

        sorted_lat = sorted(latencies)
        n = len(sorted_lat)
        return {
            "reranker": self.name,
            "n_queries": n,
            "mean_ms": round(statistics.mean(latencies), 1),
            "median_ms": round(statistics.median(latencies), 1),
            "p95_ms": round(sorted_lat[min(int(0.95 * n), n - 1)], 1),
            "p99_ms": round(sorted_lat[min(int(0.99 * n), n - 1)], 1),
        }


# ── BM25 reranker ─────────────────────────────────────────────────────────────

class BM25Reranker(BaseReranker):
    """
    Sparse BM25Okapi reranker over candidate title+abstract.

    Fastest option (~0 ms).  Good for keyword-heavy physics queries.
    Doesn't understand synonyms or paraphrases.
    """

    name = "bm25"

    async def rerank(
        self,
        query: str,
        candidates: List[Dict],
        n: int = 20,
    ) -> List[Dict]:
        if not candidates:
            return []

        corpus = [
            f"{p.get('title', '')} {p.get('abstract', '')}"
            for p in candidates
        ]
        scorer = BM25Scorer(corpus)
        raw = scorer.scores(expand(query))
        cal = calibrate(raw)
        conf = batch_confidence(cal)

        order = sorted(range(len(cal)), key=lambda i: cal[i], reverse=True)
        sorted_papers = [candidates[i] for i in order]
        sorted_cal = [cal[i] for i in order]
        sorted_conf = [conf[i] for i in order]

        return _attach_scores(sorted_papers[:n], sorted_cal[:n], sorted_conf[:n])


# ── BiEncoder reranker ────────────────────────────────────────────────────────

class BiEncoderReranker(BaseReranker):
    """
    Dense cosine-similarity reranker using Ollama embeddings (bge-m3).

    Embeds query and all candidates concurrently.  Embedding cache means
    repeated documents are free.  Typical latency: 50–150 ms cold,
    <5 ms warm (fully cached).

    Best default choice: semantic understanding, embedding cache, fast enough
    for every search call.
    """

    name = "bi_encoder"

    def __init__(self):
        self._embedder = None

    async def _get_embedder(self):
        if self._embedder is None:
            from memory.vector_store import OllamaEmbedder
            self._embedder = OllamaEmbedder()
        return self._embedder

    async def rerank(
        self,
        query: str,
        candidates: List[Dict],
        n: int = 20,
    ) -> List[Dict]:
        if not candidates:
            return []

        embedder = await self._get_embedder()

        doc_texts = [
            f"{p.get('title', '')} {p.get('abstract', '')[:500]}"
            for p in candidates
        ]
        all_texts = [query] + doc_texts

        try:
            embeddings = await embedder.embed(all_texts)
        except Exception as e:
            logger.warning(f"[BiEncoderReranker] embedding failed: {e} — falling back to original order")
            return candidates[:n]

        query_emb = embeddings[0]
        doc_embs = embeddings[1:]

        raw = [_cosine(query_emb, doc_emb) for doc_emb in doc_embs]
        cal = calibrate(raw)
        conf = batch_confidence(cal)

        order = sorted(range(len(cal)), key=lambda i: cal[i], reverse=True)
        sorted_papers = [candidates[i] for i in order]
        sorted_cal = [cal[i] for i in order]
        sorted_conf = [conf[i] for i in order]

        logger.debug(
            f"[bi_encoder] query='{query[:50]}' scored={len(candidates)} "
            f"top_score={sorted_cal[0]:.3f} conf={sorted_conf[0]:.3f}"
        )
        return _attach_scores(sorted_papers[:n], sorted_cal[:n], sorted_conf[:n])


# ── LLM cross-attention reranker ──────────────────────────────────────────────

_CROSS_PROMPT = """\
You are a physics literature relevance judge.

Search query: {query}

Paper title: {title}
Paper abstract (first 300 words): {abstract}

Task: Output ONLY a single decimal number between 0.00 and 1.00.
0.00 = completely irrelevant to the query.
1.00 = directly answers or is highly relevant to the query.

Relevance score:"""


class LLMCrossReranker(BaseReranker):
    """
    LLM-based cross-attention reranker: scores each query–document pair
    independently using Ollama.

    Highest quality — the LLM can reason about paraphrase, domain relevance,
    and recency of claimed contributions.  Very slow (~2–5 s per 10 docs).

    Use only on small sets (≤15 candidates) or in low-latency-tolerance paths.
    """

    name = "llm_cross"

    def __init__(self, model: Optional[str] = None, max_candidates: int = 15):
        self._model = model
        self.max_candidates = max_candidates

    async def _score_one(self, query: str, paper: Dict) -> float:
        from utils.llm import ollama_chat
        prompt = _CROSS_PROMPT.format(
            query=query,
            title=paper.get("title", ""),
            abstract=(paper.get("abstract", "") or "")[:1200],
        )
        try:
            # Use explicit model if provided; otherwise route through "relevance_scoring"
            # (FAST tier — a small model is sufficient for binary 0-1 scoring)
            resp = await ollama_chat(
                prompt=prompt,
                model=self._model,          # None → router picks FAST tier model
                task_type="relevance_scoring" if self._model is None else None,
                temperature=0.0,
            )
            raw = resp.strip().split()[0].rstrip(".")
            return max(0.0, min(1.0, float(raw)))
        except Exception:
            return 0.5  # neutral fallback on parse failure

    async def rerank(
        self,
        query: str,
        candidates: List[Dict],
        n: int = 20,
    ) -> List[Dict]:
        if not candidates:
            return []

        # Hard cap — LLM scoring is expensive; caller should pre-filter
        pool = candidates[: self.max_candidates]

        raw = await asyncio.gather(*[self._score_one(query, p) for p in pool])
        raw_list = list(raw)
        cal = calibrate(raw_list)
        conf = batch_confidence(cal)

        order = sorted(range(len(cal)), key=lambda i: cal[i], reverse=True)
        sorted_papers = [pool[i] for i in order]
        sorted_cal = [cal[i] for i in order]
        sorted_conf = [conf[i] for i in order]

        logger.debug(
            f"[llm_cross] query='{query[:50]}' scored={len(pool)} "
            f"top_score={sorted_cal[0]:.3f}"
        )
        return _attach_scores(sorted_papers[:n], sorted_cal[:n], sorted_conf[:n])


# ── Ensemble reranker ─────────────────────────────────────────────────────────

class EnsembleReranker(BaseReranker):
    """
    Weighted average of calibrated scores from multiple rerankers.

    All constituent rerankers run concurrently.  If one fails, its weight is
    redistributed proportionally across the surviving rerankers so the result
    is always valid.

    Example:
        EnsembleReranker([
            (BiEncoderReranker(), 0.6),
            (BM25Reranker(),      0.4),
        ])
    """

    name = "ensemble"

    def __init__(self, rerankers: List[Tuple[BaseReranker, float]]):
        if not rerankers:
            raise ValueError("EnsembleReranker requires at least one constituent reranker")
        self.rerankers = rerankers

    async def rerank(
        self,
        query: str,
        candidates: List[Dict],
        n: int = 20,
    ) -> List[Dict]:
        if not candidates:
            return []

        # Run all rerankers concurrently over the full candidate pool
        tasks = [r.rerank(query, candidates, n=len(candidates)) for r, _ in self.rerankers]
        outputs = await asyncio.gather(*tasks, return_exceptions=True)

        # Build doc_id → weighted score sum
        id_to_paper: Dict[str, Dict] = {}
        id_to_score: Dict[str, float] = {}
        total_weight = 0.0

        for (reranker, weight), result in zip(self.rerankers, outputs):
            if isinstance(result, Exception):
                logger.warning(f"[ensemble] {reranker.name} failed: {result}")
                continue
            total_weight += weight
            for paper in result:
                did = doc_id(paper)
                if did not in id_to_paper:
                    id_to_paper[did] = paper
                id_to_score[did] = (
                    id_to_score.get(did, 0.0) + paper.get("rerank_score", 0.5) * weight
                )

        if total_weight < 1e-9 or not id_to_score:
            return candidates[:n]

        # Normalise by actual weight sum (handles partial failures)
        for did in id_to_score:
            id_to_score[did] /= total_weight

        scores_list = list(id_to_score.values())
        conf_list = batch_confidence(scores_list)
        did_list = list(id_to_score.keys())

        order = sorted(range(len(scores_list)), key=lambda i: scores_list[i], reverse=True)
        sorted_papers = [id_to_paper[did_list[i]] for i in order]
        sorted_cal = [scores_list[i] for i in order]
        sorted_conf = [conf_list[i] for i in order]

        logger.debug(
            f"[ensemble] query='{query[:50]}' n_rerankers={len(self.rerankers)} "
            f"returned={min(n, len(sorted_papers))}"
        )
        return _attach_scores(sorted_papers[:n], sorted_cal[:n], sorted_conf[:n])
