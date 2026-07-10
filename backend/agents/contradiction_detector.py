"""ContradictionDetector — find and persist contradictions between paper claims.

Pipeline:
  1. Load recent claims from the `claims` PostgreSQL table
  2. Group claims by shared keywords / topic
  3. For each candidate pair in the same topic cluster, call LLM to judge
     whether they contradict each other
  4. On contradiction: persist to `contradictions` table + add CONTRADICTS
     Neo4j edge

Designed to run as a scheduled background job (called from the knowledge
ingester) and also on-demand via API.

LLM call budget:
  - Only pairs within the same topic bucket are sent to the LLM.
  - A sliding-window de-dup set (_SEEN_PAIRS) skips already-evaluated pairs
    across invocations, so repeated runs are cheap.
"""

import asyncio
import json
import re
from itertools import combinations
from typing import Dict, List, Optional, Set, Tuple

from loguru import logger

from db.database import AsyncSessionLocal, Contradiction
from sqlalchemy import text as sa_text
from utils.llm import ollama_chat

# ── De-dup set (in-process, session-lifetime) ─────────────────────────────────
# Stores frozensets of (paper_a_id, paper_b_id) already evaluated.
_SEEN_PAIRS: Set[frozenset] = set()

_JUDGE_SYSTEM = """You are a physics fact-checker comparing two scientific claims.
Given two claims from different papers on the same topic, determine whether
they are contradictory (i.e., they make incompatible quantitative or qualitative
assertions about the same phenomenon).

Return ONLY valid JSON:
{
  "contradicts": true|false,
  "severity": 0.0–1.0,
  "topic": "short topic label (≤8 words)",
  "explanation": "one sentence explaining the contradiction or why there is none"
}

severity: 0 = no contradiction, 0.3 = mild/partial, 0.7 = significant, 1.0 = direct conflict.
contradicts must be true only when severity >= 0.4."""

# Stop here if a batch run would generate more pairs than this — safety valve.
_MAX_PAIRS_PER_RUN = 60
# Maximum concurrent LLM calls for contradiction judgement
_LLM_SEM_SLOTS = 3


def _extract_topic_keywords(claim_text: str) -> Set[str]:
    """Extract a small set of physics keywords from a claim for topic bucketing."""
    # Simple approach: extract capitalized or known physics terms
    tokens = re.findall(r"\b[A-Z][a-z]{2,}|[a-z]{4,}\b", claim_text)
    stopwords = {
        "this", "that", "with", "from", "using", "used", "also", "been",
        "have", "paper", "study", "show", "shows", "result", "results",
        "where", "which", "their", "through", "about", "both", "some",
        "these", "those", "when", "than", "more", "such", "first", "second",
    }
    return {t.lower() for t in tokens if t.lower() not in stopwords}


def _share_topic(claim_a: Dict, claim_b: Dict, min_shared: int = 2) -> bool:
    """Return True if two claims share enough keywords to be about the same topic."""
    kw_a = _extract_topic_keywords(claim_a.get("claim_text", ""))
    kw_b = _extract_topic_keywords(claim_b.get("claim_text", ""))
    return len(kw_a & kw_b) >= min_shared


async def _judge_pair(
    claim_a: Dict,
    claim_b: Dict,
    sem: asyncio.Semaphore,
) -> Optional[Dict]:
    """Call LLM to judge whether two claims contradict each other."""
    async with sem:
        try:
            prompt = (
                f"Claim A (paper: {claim_a.get('paper_id', '?')}, "
                f"year: {claim_a.get('year', '?')}):\n"
                f"{claim_a.get('claim_text', '')}\n\n"
                f"Claim B (paper: {claim_b.get('paper_id', '?')}, "
                f"year: {claim_b.get('year', '?')}):\n"
                f"{claim_b.get('claim_text', '')}"
            )
            resp = await ollama_chat(
                prompt=prompt,
                system=_JUDGE_SYSTEM,
                temperature=0.05,
                task_type="analysis",
            )
            clean = resp.strip().strip("```json").strip("```").strip()
            result = json.loads(clean)
            return result
        except Exception as e:
            logger.debug(f"[cd] LLM judge failed: {e}")
            return None


class ContradictionDetector:
    """
    Detects contradictions between claims extracted from papers.

    Call `run(limit_claims)` from the knowledge ingester or on-demand.
    """

    def __init__(self, graph_store=None):
        self.graph_store = graph_store

    async def run(self, limit_claims: int = 200) -> Dict:
        """
        Load recent claims, find contradictions, persist results.

        Returns: {pairs_evaluated, contradictions_found, errors}
        """
        claims = await self._load_claims(limit_claims)
        if len(claims) < 2:
            return {"pairs_evaluated": 0, "contradictions_found": 0, "errors": 0}

        # Build candidate pairs: same-topic, different papers, not yet seen
        candidate_pairs: List[Tuple[Dict, Dict]] = []
        for ca, cb in combinations(claims, 2):
            if ca["paper_id"] == cb["paper_id"]:
                continue
            pair_key: frozenset = frozenset([ca["id"], cb["id"]])
            if pair_key in _SEEN_PAIRS:
                continue
            if not _share_topic(ca, cb):
                continue
            _SEEN_PAIRS.add(pair_key)
            candidate_pairs.append((ca, cb))
            if len(candidate_pairs) >= _MAX_PAIRS_PER_RUN:
                break

        if not candidate_pairs:
            return {"pairs_evaluated": 0, "contradictions_found": 0, "errors": 0}

        # Judge all candidate pairs (concurrent, semaphore-limited)
        sem = asyncio.Semaphore(_LLM_SEM_SLOTS)
        judgements = await asyncio.gather(
            *[_judge_pair(ca, cb, sem) for ca, cb in candidate_pairs],
            return_exceptions=True,
        )

        found = 0
        errors = 0
        for (ca, cb), judgement in zip(candidate_pairs, judgements):
            if isinstance(judgement, Exception):
                errors += 1
                continue
            if not isinstance(judgement, dict):
                continue
            if not judgement.get("contradicts"):
                continue

            severity = float(judgement.get("severity", 0.5))
            topic = judgement.get("topic", "")
            explanation = judgement.get("explanation", "")

            await self._persist_contradiction(
                paper_a_id=ca["paper_id"],
                paper_b_id=cb["paper_id"],
                claim_a_text=ca.get("claim_text", ""),
                claim_b_text=cb.get("claim_text", ""),
                topic=topic,
                severity=severity,
                context=explanation,
            )
            found += 1

        logger.info(
            f"[contradiction_detector] evaluated={len(candidate_pairs)} "
            f"found={found} errors={errors}"
        )
        return {
            "pairs_evaluated": len(candidate_pairs),
            "contradictions_found": found,
            "errors": errors,
        }

    async def check_paper_vs_corpus(
        self, paper_id: str, claims: List[str], limit_corpus: int = 100
    ) -> List[Dict]:
        """
        Check a new paper's claims against the existing claim corpus.
        Returns list of contradiction dicts found.
        """
        if not claims:
            return []

        corpus = await self._load_claims(limit_corpus)
        new_claims = [
            {"id": f"new:{i}", "paper_id": paper_id, "claim_text": c, "year": None}
            for i, c in enumerate(claims)
        ]

        sem = asyncio.Semaphore(_LLM_SEM_SLOTS)
        results = []

        for new_claim in new_claims:
            candidates = [c for c in corpus if _share_topic(new_claim, c)][:10]
            if not candidates:
                continue

            judgements = await asyncio.gather(
                *[_judge_pair(new_claim, corp_claim, sem) for corp_claim in candidates],
                return_exceptions=True,
            )
            for corp_claim, j in zip(candidates, judgements):
                if isinstance(j, dict) and j.get("contradicts"):
                    results.append({
                        "paper_a": paper_id,
                        "paper_b": corp_claim["paper_id"],
                        "topic": j.get("topic", ""),
                        "severity": j.get("severity", 0.5),
                        "explanation": j.get("explanation", ""),
                        "claim_a": new_claim["claim_text"],
                        "claim_b": corp_claim["claim_text"],
                    })

        return results

    # ── Helpers ────────────────────────────────────────────────────────────────

    async def _load_claims(self, limit: int) -> List[Dict]:
        try:
            async with AsyncSessionLocal() as session:
                rows = (await session.execute(
                    sa_text("""
                        SELECT id::text, paper_id, paper_title, claim_text,
                               claim_type, year
                        FROM claims
                        ORDER BY created_at DESC
                        LIMIT :lim
                    """),
                    {"lim": limit},
                )).fetchall()
            return [
                {
                    "id": r[0], "paper_id": r[1], "paper_title": r[2],
                    "claim_text": r[3], "claim_type": r[4], "year": r[5],
                }
                for r in rows
            ]
        except Exception as e:
            logger.debug(f"[cd] claims load failed: {e}")
            return []

    async def _persist_contradiction(
        self,
        paper_a_id: str,
        paper_b_id: str,
        claim_a_text: str,
        claim_b_text: str,
        topic: str,
        severity: float,
        context: str,
    ) -> None:
        try:
            async with AsyncSessionLocal() as session:
                await session.execute(
                    sa_text("""
                        INSERT INTO contradictions
                            (paper_a_id, paper_b_id, claim_a_text, claim_b_text,
                             topic, severity, context)
                        VALUES
                            (:pa, :pb, :ca, :cb, :topic, :sev, :ctx)
                    """),
                    {
                        "pa": paper_a_id, "pb": paper_b_id,
                        "ca": claim_a_text[:500], "cb": claim_b_text[:500],
                        "topic": topic[:300], "sev": severity,
                        "ctx": context[:500],
                    },
                )
                await session.commit()
        except Exception as e:
            logger.debug(f"[cd] contradiction persist failed: {e}")

        if self.graph_store:
            try:
                await self.graph_store.add_contradiction(
                    paper_a_id=paper_a_id,
                    paper_b_id=paper_b_id,
                    topic=topic,
                    severity=severity,
                    description=context,
                )
            except Exception as e:
                logger.debug(f"[cd] Neo4j CONTRADICTS edge failed: {e}")


# ── Module-level singleton ─────────────────────────────────────────────────────

_detector: Optional[ContradictionDetector] = None


def get_contradiction_detector(graph_store=None) -> ContradictionDetector:
    global _detector
    if _detector is None:
        _detector = ContradictionDetector(graph_store=graph_store)
    elif graph_store is not None and _detector.graph_store is None:
        _detector.graph_store = graph_store
    return _detector
