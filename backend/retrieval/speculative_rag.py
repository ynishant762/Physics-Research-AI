"""SpeculativeRAG — generate multiple candidate answers and select the best-supported one.

Pipeline:
  1. Generate N candidate answers using slightly different prompts / temperatures
  2. For each candidate, score it against the retrieved evidence using:
       - BM25 overlap between answer and supporting papers
       - Claim density (more specific factual claims = more informative)
       - Self-consistency score (do candidates agree?)
  3. Return the highest-scoring candidate with its evidence score

Used for HYPOTHESIS and EXPLANATION intents where answer quality matters most
and an extra 2-3 LLM calls are acceptable.

N defaults to 3 (configurable). Each call is independent → run concurrently.
"""

import asyncio
import re
from typing import Dict, List, Optional, Tuple

from loguru import logger

from utils.llm import ollama_chat


_N_CANDIDATES = 3

_CANDIDATE_SYSTEMS = [
    # Variant A — analytical, equation-forward
    """You are a physics theorist. Answer the question analytically, prioritising
mathematical structure and equations. Be precise and cite the papers provided.""",

    # Variant B — intuitive, explanation-forward
    """You are a physics professor explaining to a PhD student. Answer intuitively,
building from first principles to the specific phenomenon. Use the provided papers.""",

    # Variant C — critical, evidence-forward
    """You are a scientific reviewer. Answer the question by evaluating the evidence
in the provided papers. Distinguish between well-established facts and open questions.""",
]

_SCORE_SYSTEM = """You are evaluating the quality of a physics answer.
Given the answer and the supporting evidence, rate the answer on:
  1. Factual accuracy (does it align with the evidence?)
  2. Specificity (equations, numbers, named laws vs vague descriptions)
  3. Completeness (covers the key aspects of the question)

Return ONLY valid JSON:
{"factual": 0.0-1.0, "specific": 0.0-1.0, "complete": 0.0-1.0, "overall": 0.0-1.0}"""


def _bm25_overlap_score(candidate: str, papers: List[Dict]) -> float:
    """Score how well the candidate answer is supported by the retrieved papers."""
    if not papers:
        return 0.5

    candidate_words = set(re.findall(r"\b\w{4,}\b", candidate.lower()))
    if not candidate_words:
        return 0.5

    paper_words: set = set()
    for p in papers[:5]:
        text = f"{p.get('title', '')} {p.get('abstract', '')}".lower()
        paper_words.update(re.findall(r"\b\w{4,}\b", text))

    if not paper_words:
        return 0.5

    overlap = candidate_words & paper_words
    return min(1.0, len(overlap) / max(len(candidate_words) * 0.5, 1))


def _claim_density(candidate: str) -> float:
    """Score based on how many specific factual claims the answer makes."""
    claim_signals = re.findall(
        r"\b(\d+\.?\d*\s*(%|eV|GeV|K|J|m|s|kg|Pa|Hz|nm|MeV|TeV|kJ)|"
        r"equation|formula|law|theorem|constant|≈|=)\b",
        candidate,
    )
    latex_count = len(re.findall(r"\$[^$]+\$|\\\[[^\]]+\\\]", candidate))
    word_count = max(len(candidate.split()), 1)
    density = (len(claim_signals) + latex_count * 2) / word_count * 100
    return min(1.0, density / 5.0)


def _self_consistency(candidates: List[str]) -> float:
    """
    Simple word-overlap consistency check between candidates.
    High consistency = they roughly agree on key terms.
    """
    if len(candidates) < 2:
        return 1.0

    word_sets = [
        set(re.findall(r"\b\w{5,}\b", c.lower()))
        for c in candidates
    ]
    # Average pairwise Jaccard
    total, count = 0.0, 0
    for i in range(len(word_sets)):
        for j in range(i + 1, len(word_sets)):
            a, b = word_sets[i], word_sets[j]
            union = a | b
            if union:
                total += len(a & b) / len(union)
                count += 1
    return total / count if count else 1.0


async def _generate_candidate(
    context: str,
    query: str,
    system: str,
    temperature: float,
    sem: asyncio.Semaphore,
) -> str:
    async with sem:
        try:
            return await ollama_chat(
                prompt=f"{context}\n\nAnswer the following question:\n{query}",
                system=system,
                temperature=temperature,
                task_type="synthesis",
            )
        except Exception as e:
            logger.debug(f"[speculative_rag] candidate generation failed: {e}")
            return ""


async def _score_candidate_llm(
    candidate: str,
    query: str,
    papers: List[Dict],
    sem: asyncio.Semaphore,
) -> float:
    """Use LLM to score a candidate answer (optional — only for top candidates)."""
    async with sem:
        evidence = " | ".join(p.get("title", "") for p in papers[:3])
        prompt = (
            f"Question: {query}\n\n"
            f"Supporting papers: {evidence}\n\n"
            f"Answer to evaluate:\n{candidate[:800]}"
        )
        try:
            import json
            resp = await ollama_chat(
                prompt=prompt,
                system=_SCORE_SYSTEM,
                temperature=0.05,
                task_type="analysis",
            )
            clean = resp.strip().strip("```json").strip("```").strip()
            data = json.loads(clean)
            return float(data.get("overall", 0.5))
        except Exception:
            return 0.5


class SpeculativeRAG:
    """
    Generate N answer candidates and select the best-supported one.

    For each candidate:
      - BM25 evidence alignment (fast, no LLM)
      - Claim density (heuristic)
      - Self-consistency across candidates
      - Optional LLM scoring for the top candidate only

    Total extra LLM calls: N (generation) + 1 (LLM score for top). For N=3: 4 extra calls.
    Use only for high-value queries (HYPOTHESIS, EXPLANATION).
    """

    def __init__(self, n_candidates: int = _N_CANDIDATES):
        self.n = min(n_candidates, len(_CANDIDATE_SYSTEMS))

    async def generate_and_select(
        self,
        query: str,
        structured_context: str,
        papers: List[Dict],
        llm_score_top: bool = False,
    ) -> Dict:
        """
        Generate N candidates and return the best one.

        Returns:
            {
                "answer": str (best candidate),
                "score": float,
                "candidate_scores": [float],
                "consistency": float,
                "n_candidates": int,
            }
        """
        if not query.strip():
            return {"answer": "", "score": 0.0, "candidate_scores": [], "consistency": 1.0, "n_candidates": 0}

        # Trim context to fit all candidates without overwhelming the model
        context_for_gen = structured_context[:2000]

        # Generate all candidates concurrently
        sem = asyncio.Semaphore(3)
        temperatures = [0.15, 0.25, 0.35]

        raw_candidates = await asyncio.gather(
            *[
                _generate_candidate(
                    context=context_for_gen,
                    query=query,
                    system=_CANDIDATE_SYSTEMS[i % len(_CANDIDATE_SYSTEMS)],
                    temperature=temperatures[i % len(temperatures)],
                    sem=sem,
                )
                for i in range(self.n)
            ],
            return_exceptions=True,
        )

        candidates = [c for c in raw_candidates if isinstance(c, str) and c.strip()]
        if not candidates:
            return {"answer": "", "score": 0.0, "candidate_scores": [], "consistency": 0.0, "n_candidates": 0}

        # Score each candidate
        bm25_scores  = [_bm25_overlap_score(c, papers) for c in candidates]
        density_scores = [_claim_density(c) for c in candidates]
        consistency  = _self_consistency(candidates)

        # Combined heuristic score (no extra LLM call)
        heuristic_scores = [
            0.50 * bm25_scores[i] + 0.30 * density_scores[i] + 0.20 * consistency
            for i in range(len(candidates))
        ]

        best_idx = max(range(len(candidates)), key=lambda i: heuristic_scores[i])
        best_answer = candidates[best_idx]
        best_score  = heuristic_scores[best_idx]

        # Optional LLM scoring for the top candidate
        if llm_score_top and papers:
            llm_score = await _score_candidate_llm(best_answer, query, papers, sem)
            # Blend heuristic + LLM
            best_score = 0.4 * best_score + 0.6 * llm_score

        logger.debug(
            f"[speculative_rag] query='{query[:50]}' n={len(candidates)} "
            f"consistency={consistency:.2f} best_score={best_score:.3f}"
        )

        return {
            "answer": best_answer,
            "score": round(best_score, 3),
            "candidate_scores": [round(s, 3) for s in heuristic_scores],
            "consistency": round(consistency, 3),
            "n_candidates": len(candidates),
        }


_spec_rag: Optional[SpeculativeRAG] = None


def get_speculative_rag(n_candidates: int = _N_CANDIDATES) -> SpeculativeRAG:
    global _spec_rag
    if _spec_rag is None:
        _spec_rag = SpeculativeRAG(n_candidates=n_candidates)
    return _spec_rag
