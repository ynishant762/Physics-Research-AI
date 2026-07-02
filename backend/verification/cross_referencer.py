"""Cross-referencer — find supporting and contradicting papers via semantic search + LLM stance."""

import json
import re
from typing import Any, Dict, List, Optional

from loguru import logger
from utils.llm import ollama_chat

_STANCE_SYSTEM = """\
You are a scientific literature analyst.
Given a claim and an excerpt from a related paper, determine whether the paper
SUPPORTS, CONTRADICTS, or is NEUTRAL/UNRELATED to the claim.

Be strict: only mark "supports" if the paper provides clear positive evidence.
Only mark "contradicts" if there is a genuine disagreement or conflicting result.

Respond ONLY with valid JSON:
{
  "stance": "supports|contradicts|neutral",
  "confidence": 0.85,
  "reasoning": "1-2 sentence explanation",
  "relevant_quote": "the most relevant sentence from the excerpt, or empty string"
}\
"""


def _parse_json(raw: str, fallback: Dict) -> Dict:
    text = raw.strip()
    for fence in ("```json", "```"):
        if text.startswith(fence):
            text = text[len(fence):]
    if text.endswith("```"):
        text = text[:-3]
    try:
        return json.loads(text.strip())
    except Exception:
        m = re.search(r"\{[\s\S]*\}", text)
        if m:
            try:
                return json.loads(m.group())
            except Exception:
                pass
    return fallback


class CrossReferencer:
    """
    Searches the vector store for papers semantically similar to a claim,
    then uses the LLM to classify each result as supporting, contradicting,
    or neutral.
    """

    def __init__(self, vector_store=None):
        self._vs = vector_store

    def set_vector_store(self, vs) -> None:
        self._vs = vs

    async def find_evidence(
        self,
        claim: str,
        n_results: int = 5,
        task_type: str = "fast",
    ) -> Dict[str, Any]:
        """
        Return categorised evidence for a single claim.

        Returns:
          {
            "supporting":    [{title, arxiv_id, stance, confidence, reasoning, quote}],
            "contradicting": [...],
            "neutral":       [...],
            "evidence_score": float,   # 0–1 combining support strength
          }
        """
        supporting:    List[Dict] = []
        contradicting: List[Dict] = []
        neutral:       List[Dict] = []

        if self._vs is None:
            return self._empty(claim, note="Vector store not available")

        try:
            results = await self._vs.search(claim, n_results=n_results)
        except Exception as exc:
            logger.warning(f"[verification] Vector store search failed: {exc}")
            return self._empty(claim, note=str(exc))

        for paper in results:
            excerpt = self._build_excerpt(paper)
            stance_result = await self._classify_stance(claim, excerpt, task_type)
            entry = {
                "title":      paper.get("title", "Unknown"),
                "arxiv_id":   paper.get("arxiv_id", ""),
                "authors":    paper.get("authors", []),
                "stance":     stance_result.get("stance", "neutral"),
                "confidence": stance_result.get("confidence", 0.0),
                "reasoning":  stance_result.get("reasoning", ""),
                "quote":      stance_result.get("relevant_quote", ""),
            }
            stance = stance_result.get("stance", "neutral")
            if stance == "supports":
                supporting.append(entry)
            elif stance == "contradicts":
                contradicting.append(entry)
            else:
                neutral.append(entry)

        evidence_score = self._compute_evidence_score(supporting, contradicting)

        return {
            "claim":         claim,
            "supporting":    supporting,
            "contradicting": contradicting,
            "neutral":       neutral,
            "evidence_score": evidence_score,
            "papers_searched": len(results),
        }

    async def find_evidence_batch(
        self,
        claims: List[Dict[str, Any]],
        n_results: int = 3,
        task_type: str = "fast",
    ) -> List[Dict[str, Any]]:
        """Run find_evidence for multiple claims concurrently."""
        import asyncio
        tasks = [
            self.find_evidence(c.get("claim", ""), n_results=n_results, task_type=task_type)
            for c in claims
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        out = []
        for claim, res in zip(claims, results):
            if isinstance(res, Exception):
                logger.warning(f"[verification] Evidence search error: {res}")
                out.append(self._empty(claim.get("claim", ""), note=str(res)))
            else:
                out.append(res)
        return out

    # ── Helpers ────────────────────────────────────────────────────────────────

    async def _classify_stance(
        self,
        claim: str,
        excerpt: str,
        task_type: str,
    ) -> Dict[str, Any]:
        raw = await ollama_chat(
            [{"role": "user", "content": (
                f"Claim: {claim}\n\nPaper excerpt:\n{excerpt[:800]}"
            )}],
            system=_STANCE_SYSTEM,
            task_type=task_type,
        )
        return _parse_json(raw, {"stance": "neutral", "confidence": 0.0, "reasoning": "", "relevant_quote": ""})

    @staticmethod
    def _build_excerpt(paper: Dict) -> str:
        parts = []
        if paper.get("title"):
            parts.append(f"Title: {paper['title']}")
        if paper.get("abstract"):
            parts.append(f"Abstract: {paper['abstract'][:400]}")
        if paper.get("content"):
            parts.append(paper["content"][:400])
        return "\n".join(parts)

    @staticmethod
    def _compute_evidence_score(supporting: List, contradicting: List) -> float:
        if not supporting and not contradicting:
            return 0.5  # neutral / unknown
        total = len(supporting) + len(contradicting)
        support_weight = sum(e.get("confidence", 0.5) for e in supporting)
        contra_weight  = sum(e.get("confidence", 0.5) for e in contradicting)
        if support_weight + contra_weight == 0:
            return 0.5
        return round(support_weight / (support_weight + contra_weight), 3)

    @staticmethod
    def _empty(claim: str, note: str = "") -> Dict[str, Any]:
        return {
            "claim": claim,
            "supporting":    [],
            "contradicting": [],
            "neutral":       [],
            "evidence_score": 0.5,
            "papers_searched": 0,
            "note": note,
        }


_xref: Optional[CrossReferencer] = None


def get_cross_referencer(vector_store=None) -> CrossReferencer:
    global _xref
    if _xref is None:
        _xref = CrossReferencer(vector_store=vector_store)
    elif vector_store is not None and _xref._vs is None:
        _xref.set_vector_store(vector_store)
    return _xref
