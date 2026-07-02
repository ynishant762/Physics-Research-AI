"""VerificationEngine — orchestrates claim extraction, consistency checks, and cross-referencing."""

import asyncio
from typing import Any, Dict, List, Optional

from loguru import logger

from verification.claim_extractor import ClaimExtractor, get_extractor
from verification.consistency_checker import ConsistencyChecker, get_checker
from verification.cross_referencer import CrossReferencer, get_cross_referencer

_VERDICT_THRESHOLDS = {
    # evidence_score bands → claim verdict
    "supported":  0.70,
    "contested":  0.40,
    # below contested → "contradicted"
}


def _claim_verdict(evidence_score: float, consistency_ok: bool) -> str:
    if not consistency_ok:
        return "inconsistent"
    if evidence_score >= _VERDICT_THRESHOLDS["supported"]:
        return "supported"
    if evidence_score >= _VERDICT_THRESHOLDS["contested"]:
        return "contested"
    return "contradicted"


class VerificationEngine:

    def __init__(self, vector_store=None):
        self._extractor:   ClaimExtractor     = get_extractor()
        self._checker:     ConsistencyChecker = get_checker()
        self._xref:        CrossReferencer    = get_cross_referencer(vector_store)

    def set_vector_store(self, vs) -> None:
        self._xref.set_vector_store(vs)

    # ── Single claim ────────────────────────────────────────────────────────────

    async def verify_claim(
        self,
        claim: str,
        context: str = "",
        n_evidence: int = 5,
    ) -> Dict[str, Any]:
        """
        Verify a single claim. Returns verdict, evidence, and consistency assessment.
        """
        text = f"{claim}. {context}"

        # Run consistency check + evidence search concurrently
        consistency_task = asyncio.create_task(
            asyncio.to_thread(self._checker.run_all, text)
        )
        evidence_task = asyncio.create_task(
            self._xref.find_evidence(claim, n_results=n_evidence)
        )

        consistency, evidence = await asyncio.gather(consistency_task, evidence_task)

        consistency_ok = consistency["issues_found"] == 0
        verdict = _claim_verdict(evidence["evidence_score"], consistency_ok)

        return {
            "claim":          claim,
            "verdict":        verdict,
            "evidence_score": evidence["evidence_score"],
            "consistency":    consistency,
            "evidence":       evidence,
        }

    # ── Full paper ──────────────────────────────────────────────────────────────

    async def verify_paper(
        self,
        text: str,
        title: str = "",
        max_claims: int = 10,
        n_evidence: int = 3,
    ) -> Dict[str, Any]:
        """
        Extract all claims from a paper text, verify each, and return a summary.
        """
        # 1. Extract claims
        claims = await self._extractor.extract(text, max_claims=max_claims)
        if not claims:
            return {
                "title":   title,
                "claims":  [],
                "summary": {"overall_verdict": "unverified", "confidence_score": 0.0,
                            "summary": "No falsifiable claims found.", "key_supported_claims": [],
                            "key_concerns": [], "recommendation": ""},
                "consistency": self._checker.run_all(text, []),
            }

        # 2. Consistency check (synchronous, run in thread to avoid blocking)
        consistency = await asyncio.to_thread(self._checker.run_all, text, claims)

        # 3. Cross-reference all claims concurrently (capped concurrency)
        semaphore = asyncio.Semaphore(3)

        async def _bounded_verify(claim: Dict) -> Dict[str, Any]:
            async with semaphore:
                ev = await self._xref.find_evidence(
                    claim.get("claim", ""), n_results=n_evidence
                )
                consistency_ok = consistency["issues_found"] == 0
                verdict = _claim_verdict(ev["evidence_score"], consistency_ok)
                return {
                    "id":             claim.get("id"),
                    "claim":          claim.get("claim"),
                    "type":           claim.get("type"),
                    "verdict":        verdict,
                    "evidence_score": ev["evidence_score"],
                    "supporting":     ev["supporting"],
                    "contradicting":  ev["contradicting"],
                }

        verified = await asyncio.gather(*[_bounded_verify(c) for c in claims])

        # 4. LLM summary
        summary = await self._extractor.generate_summary(list(verified))

        return {
            "title":       title,
            "claims":      list(verified),
            "summary":     summary,
            "consistency": consistency,
        }

    # ── Equation batch ──────────────────────────────────────────────────────────

    async def verify_equations(
        self,
        equations: List[str],
        context: str = "",
    ) -> Dict[str, Any]:
        """
        Check a list of LaTeX equations for physics constant accuracy and
        order-of-magnitude plausibility.
        """
        combined = " ".join(equations) + " " + context
        consistency = await asyncio.to_thread(self._checker.run_all, combined)
        return {
            "equations_checked": len(equations),
            "consistency":       consistency,
        }


_engine: Optional[VerificationEngine] = None


def get_engine(vector_store=None) -> VerificationEngine:
    global _engine
    if _engine is None:
        _engine = VerificationEngine(vector_store=vector_store)
    elif vector_store is not None:
        _engine.set_vector_store(vector_store)
    return _engine
