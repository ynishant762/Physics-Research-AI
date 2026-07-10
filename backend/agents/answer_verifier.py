"""AnswerVerifier — cross-check LLM-generated answers against the knowledge base.

Pipeline:
  1. Extract atomic claims from the generated answer (LLM call)
  2. For each claim, search the `claims` table for supporting/contradicting evidence
  3. For equation claims, cross-check against `equations` table
  4. Return a verification report with per-claim confidence and flags

The verifier does NOT modify the answer — it annotates it with a confidence
score and a list of flagged claims.  The caller decides how to present flags.

Design choices:
  - Uses DB queries, not LLM calls, for most cross-checking (fast, cheap)
  - One LLM call for claim extraction, zero for DB lookups
  - Skips verification if answer is short (< 100 words) — not worth the cost
  - Max 8 claims checked per response
"""

import re
from typing import Dict, List, Optional, Tuple

from loguru import logger

from db.database import AsyncSessionLocal
from sqlalchemy import text as sa_text
from utils.llm import ollama_chat
import json


_CLAIM_EXTRACT_SYSTEM = """You are a fact extractor.
Given a physics answer, extract the 3-8 most specific factual claims made.
Each claim should be a standalone, verifiable statement.

Return ONLY valid JSON:
{"claims": ["claim 1", "claim 2", ...]}

Focus on: numerical values, named laws/equations, causal relationships, experimental results.
Do NOT include general qualitative statements like "physics is complex"."""

_MAX_CLAIMS_TO_CHECK = 8
_SIMILARITY_THRESHOLD = 0.6  # Jaccard similarity for claim matching


def _jaccard_similarity(text_a: str, text_b: str) -> float:
    """Simple word-level Jaccard similarity between two strings."""
    words_a = set(re.findall(r"\b\w{3,}\b", text_a.lower()))
    words_b = set(re.findall(r"\b\w{3,}\b", text_b.lower()))
    if not words_a or not words_b:
        return 0.0
    intersection = len(words_a & words_b)
    union = len(words_a | words_b)
    return intersection / union if union else 0.0


async def _extract_claims(answer: str) -> List[str]:
    """Extract atomic factual claims from the answer text."""
    try:
        resp = await ollama_chat(
            prompt=f"Physics answer to extract claims from:\n\n{answer[:2000]}",
            system=_CLAIM_EXTRACT_SYSTEM,
            temperature=0.05,
            task_type="extraction",
        )
        clean = resp.strip().strip("```json").strip("```").strip()
        data = json.loads(clean)
        claims = data.get("claims", [])
        return [str(c).strip() for c in claims if str(c).strip()][:_MAX_CLAIMS_TO_CHECK]
    except Exception as e:
        logger.debug(f"[verifier] claim extraction failed: {e}")
        # Fallback: extract sentences that look like factual claims
        sentences = re.split(r"(?<=[.!?])\s+", answer)
        factual = [
            s.strip() for s in sentences
            if len(s.split()) >= 6 and any(
                kw in s.lower() for kw in [
                    "is", "are", "equals", "value", "law", "equation", "energy",
                    "mass", "charge", "constant", "shows", "demonstrates", "found",
                ]
            )
        ]
        return factual[:_MAX_CLAIMS_TO_CHECK]


async def _check_claim_against_db(claim: str) -> Dict:
    """
    Look up the claim in the `claims` table for supporting or contradicting evidence.
    Returns {support_count, contradiction_count, matched_claims, verdict}
    """
    result = {
        "claim": claim,
        "support_count": 0,
        "contradiction_count": 0,
        "matched_claims": [],
        "verdict": "unverified",
    }

    try:
        # Extract key keywords (4+ chars, non-stop)
        stopwords = {"that", "this", "with", "from", "have", "been", "they", "some"}
        keywords = [
            w for w in re.findall(r"\b\w{4,}\b", claim.lower())
            if w not in stopwords
        ][:5]

        if not keywords:
            return result

        async with AsyncSessionLocal() as session:
            like_clause = " OR ".join(f"claim_text ILIKE :kw{i}" for i in range(len(keywords)))
            params = {f"kw{i}": f"%{kw}%" for i, kw in enumerate(keywords)}
            params["lim"] = 10

            rows = (await session.execute(
                sa_text(f"""
                    SELECT claim_text, claim_type, paper_id, confidence, year
                    FROM claims
                    WHERE {like_clause}
                    ORDER BY confidence DESC
                    LIMIT :lim
                """),
                params,
            )).fetchall()

        for row in rows:
            db_claim_text = row[0] or ""
            similarity = _jaccard_similarity(claim, db_claim_text)
            if similarity < 0.25:
                continue

            matched = {
                "text": db_claim_text[:200],
                "type": row[1],
                "paper_id": row[2],
                "confidence": row[3],
                "year": row[4],
                "similarity": round(similarity, 3),
            }
            result["matched_claims"].append(matched)

            # Simple heuristic: if very similar (>0.6) → supporting evidence
            if similarity > _SIMILARITY_THRESHOLD:
                result["support_count"] += 1
            # If similar but confidence is low → mild flag
            elif row[3] and row[3] < 0.3:
                result["contradiction_count"] += 1

    except Exception as e:
        logger.debug(f"[verifier] DB claim check failed: {e}")

    # Verdict
    if result["support_count"] >= 2:
        result["verdict"] = "supported"
    elif result["contradiction_count"] > result["support_count"]:
        result["verdict"] = "contested"
    elif result["matched_claims"]:
        result["verdict"] = "partial"
    else:
        result["verdict"] = "unverified"

    return result


async def _check_equation_claims(answer: str) -> List[Dict]:
    """Detect equation-like strings in the answer and check them against the equations table."""
    latex_pattern = re.compile(r"\$([^$]{3,100})\$|\\\[(.+?)\\\]", re.DOTALL)
    latex_matches = [
        (m.group(1) or m.group(2)).strip()
        for m in latex_pattern.finditer(answer)
    ][:4]

    if not latex_matches:
        return []

    results = []
    try:
        async with AsyncSessionLocal() as session:
            for latex in latex_matches:
                # Search for similar equations (first 30 chars of latex as key)
                prefix = re.sub(r"\s+", "", latex[:30])
                rows = (await session.execute(
                    sa_text("""
                        SELECT latex, physical_domain, equation_type, context
                        FROM equations
                        WHERE REPLACE(latex, ' ', '') ILIKE :prefix
                        LIMIT 3
                    """),
                    {"prefix": f"%{prefix[:15]}%"},
                )).fetchall()

                if rows:
                    results.append({
                        "latex": latex,
                        "found_in_db": True,
                        "matches": [{"latex": r[0], "domain": r[1], "type": r[2]} for r in rows],
                    })
                else:
                    results.append({"latex": latex, "found_in_db": False, "matches": []})
    except Exception as e:
        logger.debug(f"[verifier] equation check failed: {e}")

    return results


class AnswerVerifier:
    """
    Verifies a generated physics answer against the knowledge base.

    Returns a VerificationReport with overall confidence and per-claim verdicts.
    Call this after the LLM generates an answer; skip for answers < 100 words.
    """

    async def verify(self, answer: str, query: str = "") -> Dict:
        """
        Verify `answer` against the knowledge base.

        Returns:
            {
                overall_confidence: float (0–1),
                claims_checked: int,
                verdicts: {supported, contested, partial, unverified},
                claim_results: [per-claim dicts],
                equation_checks: [per-equation dicts],
                flags: [human-readable warning strings],
                trustworthiness: "high" | "medium" | "low" | "uncertain",
            }
        """
        word_count = len(answer.split())
        if word_count < 80:
            return {
                "overall_confidence": 0.7,
                "claims_checked": 0,
                "verdicts": {},
                "claim_results": [],
                "equation_checks": [],
                "flags": [],
                "trustworthiness": "uncertain",
                "note": "Answer too short for meaningful verification",
            }

        # Extract claims (one LLM call)
        claims = await _extract_claims(answer)

        # Check each claim against DB concurrently
        import asyncio
        claim_results = await asyncio.gather(
            *[_check_claim_against_db(c) for c in claims],
            return_exceptions=True,
        )
        claim_results = [r for r in claim_results if isinstance(r, dict)]

        # Check equations
        equation_checks = await _check_equation_claims(answer)

        # Tally verdicts
        verdict_counts: Dict[str, int] = {}
        for r in claim_results:
            v = r.get("verdict", "unverified")
            verdict_counts[v] = verdict_counts.get(v, 0) + 1

        # Overall confidence
        n = len(claim_results) or 1
        supported    = verdict_counts.get("supported", 0)
        contested    = verdict_counts.get("contested", 0)
        partial      = verdict_counts.get("partial", 0)
        unverified   = verdict_counts.get("unverified", 0)

        confidence = min(1.0, max(0.0,
            (supported * 1.0 + partial * 0.5 - contested * 0.5) / n
        ))

        # Build flags
        flags: List[str] = []
        if contested > 0:
            flags.append(
                f"{contested} claim(s) may be contested by existing literature — "
                "review contradictions before citing this answer."
            )
        if unverified / n > 0.6:
            flags.append(
                "Most claims could not be cross-checked against indexed papers. "
                "Knowledge base coverage may be insufficient for this topic."
            )
        for eq in equation_checks:
            if not eq["found_in_db"]:
                flags.append(
                    f"Equation '${eq['latex'][:40]}$' not found in equation database — "
                    "verify independently."
                )

        # Trustworthiness label
        if confidence >= 0.7 and contested == 0:
            trust = "high"
        elif confidence >= 0.4 or contested <= 1:
            trust = "medium"
        elif confidence < 0.2 or contested > 2:
            trust = "low"
        else:
            trust = "uncertain"

        return {
            "overall_confidence": round(confidence, 3),
            "claims_checked": len(claim_results),
            "verdicts": verdict_counts,
            "claim_results": claim_results,
            "equation_checks": equation_checks,
            "flags": flags,
            "trustworthiness": trust,
        }


_verifier: Optional[AnswerVerifier] = None


def get_answer_verifier() -> AnswerVerifier:
    global _verifier
    if _verifier is None:
        _verifier = AnswerVerifier()
    return _verifier
