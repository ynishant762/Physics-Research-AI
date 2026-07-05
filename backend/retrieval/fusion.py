"""Score fusion utilities — Reciprocal Rank Fusion and relevance boosting."""

import math
from datetime import datetime
from typing import Dict, List, Optional


_RRF_K = 60  # standard RRF constant; lower values make top ranks dominate more
_CURRENT_YEAR = datetime.utcnow().year


def doc_id(paper: Dict) -> str:
    """Canonical identifier for a paper dict — used as RRF key."""
    return (
        paper.get("arxiv_id")
        or paper.get("doi")
        or paper.get("id")
        or paper.get("title", "")[:50]
    )


def reciprocal_rank_fusion(
    *ranked_lists: List[str],
    dense_scores: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """
    Fuse multiple ranked document-ID lists via Reciprocal Rank Fusion.

    RRF score for document d across ranked lists L1…Ln:
        rrf(d) = Σ_i 1 / (k + rank_i(d))

    Documents absent from a list are not penalised — they simply receive no
    contribution from that list.

    `dense_scores` (doc_id → cosine similarity in [0,1]) are added as a
    normalised additive bonus (weight 0.3) so high-confidence dense matches
    are not fully flattened by the rank-based RRF.
    """
    rrf: Dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, did in enumerate(ranked, start=1):
            rrf[did] = rrf.get(did, 0.0) + 1.0 / (_RRF_K + rank)

    if dense_scores:
        max_score = max(dense_scores.values(), default=1.0) or 1.0
        for did, s in dense_scores.items():
            rrf[did] = rrf.get(did, 0.0) + (s / max_score) * 0.3

    return rrf


def _freshness_boost(year: Optional[int]) -> float:
    """
    Linear decay: 1.0 for the current year, 0.5 at 10 years old.
    Papers with unknown year receive 0.75 (neutral-ish).
    """
    if not year:
        return 0.75
    age = max(0, _CURRENT_YEAR - int(year))
    return max(0.5, 1.0 - age * 0.05)


def _citation_boost(citations: int) -> float:
    """
    Log-scaled citation boost.
    0 citations → 1.0 (no boost), 400 citations → ~1.45 (near cap of 1.5).
    """
    return 1.0 + min(0.5, math.log1p(max(0, citations)) / 20.0)


def _keyword_boost(title: str, abstract: str, query: str) -> float:
    """
    Fraction of query tokens found in title+abstract, scaled to [1.0, 1.3].
    Title matches are weighted 2× abstract matches.
    """
    q_terms = [t for t in query.lower().split() if len(t) > 2]
    if not q_terms:
        return 1.0
    title_lower = title.lower()
    abstract_lower = abstract.lower()
    hits = sum(
        2 if t in title_lower else (1 if t in abstract_lower else 0)
        for t in q_terms
    )
    max_hits = 2 * len(q_terms)
    return 1.0 + min(0.3, (hits / max_hits) * 0.3)


def _feedback_boost(feedback_score) -> float:
    """
    Multiplier derived from hypothesis-outcome feedback stored in ChromaDB metadata.

    confirmed (score > 0) → boost up to 1.3×
    rejected  (score < 0) → penalty down to 0.7×
    no signal (score = 0 or absent) → 1.0× (neutral)
    """
    try:
        s = float(feedback_score or 0)
    except (TypeError, ValueError):
        return 1.0
    if s > 0:
        return 1.0 + min(0.3, s * 0.3)
    if s < 0:
        return max(0.7, 1.0 + s * 0.3)
    return 1.0


def apply_boosts(
    papers: List[Dict],
    base_scores: Dict[str, float],
    query: str,
) -> List[Dict]:
    """
    Apply citation-count, freshness, keyword-density, and hypothesis-feedback
    boosts to RRF base scores.

    Returns papers sorted descending by `hybrid_score`, with `hybrid_score`
    added to each paper dict.
    Papers not present in `base_scores` receive a score of 0 and sort last.
    """
    boosted: List[Dict] = []
    for paper in papers:
        did = doc_id(paper)
        base = base_scores.get(did, 0.0)
        score = (
            base
            * _freshness_boost(paper.get("year"))
            * _citation_boost(paper.get("citations") or 0)
            * _keyword_boost(paper.get("title", ""), paper.get("abstract", ""), query)
            * _feedback_boost(paper.get("feedback_score"))
        )
        boosted.append({**paper, "hybrid_score": round(score, 6)})

    boosted.sort(key=lambda p: p["hybrid_score"], reverse=True)
    return boosted
