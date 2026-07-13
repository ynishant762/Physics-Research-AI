"""TemporalKnowledgeTracker — track how scientific consensus evolves over time.

Writes to the `knowledge_evolution` PostgreSQL table.

Each row captures one timestamped shift in consensus on a topic:
  - topic: e.g. "Hubble constant", "dark matter mass", "neutron star radius"
  - concept: the specific concept being tracked
  - year: year of the source paper
  - consensus_description: what the paper claims about the topic
  - source_paper_id: which paper
  - change_type: refinement | revision | paradigm_shift | new_finding

Usage:
  tracker = get_temporal_tracker()
  await tracker.record(paper_id, title, year, claims)   # from knowledge_extractor
  evolution = await tracker.get_evolution("Hubble constant")
  timeline   = await tracker.get_timeline("dark matter")

Queried by ContextBuilder to add temporal narrative to answers:
  "In 2018 the H0 tension was X; by 2024 it had grown to Y."
"""

import asyncio
import json
import re
from typing import Dict, List, Optional

from loguru import logger

from db.database import AsyncSessionLocal
from sqlalchemy import text as sa_text
from utils.llm import ollama_chat


# Topics where temporal tracking is most valuable
_TRACKED_TOPICS = {
    "hubble constant":       ["H0", "hubble", "expansion rate"],
    "dark matter":           ["dark matter", "WIMP", "axion", "WDM"],
    "neutron star":          ["neutron star", "EOS", "equation of state", "NS radius"],
    "cosmological constant": ["lambda", "dark energy", "vacuum energy"],
    "black hole":            ["black hole", "event horizon", "BH mass"],
    "higgs mass":            ["higgs", "higgs boson", "125 GeV"],
    "muon g-2":              ["muon anomalous", "g-2", "magnetic moment"],
    "quantum gravity":       ["quantum gravity", "loop quantum gravity", "string theory"],
    "superconductivity Tc":  ["critical temperature", "Tc", "room temperature SC"],
    "neutrino mass":         ["neutrino mass", "oscillation", "eV"],
}

_CLASSIFY_SYSTEM = """You are a scientific knowledge tracker.
Given a scientific claim from a paper and the topic it relates to, classify the
type of knowledge change it represents.

Return ONLY valid JSON:
{
  "topic": "canonical topic name (from the known topic list)",
  "change_type": "refinement|revision|paradigm_shift|new_finding|confirmation",
  "confidence": 0.0-1.0,
  "description": "one sentence summarising what this paper claims about the topic"
}

change_type definitions:
  refinement     — more precise value/measurement of an established quantity
  revision       — significant update to previous consensus
  paradigm_shift — fundamentally new understanding (rare)
  new_finding    — first measurement or observation of something
  confirmation   — independent confirmation of an existing result"""


def _find_tracked_topic(text: str) -> Optional[str]:
    """Return the first tracked topic found in text, or None."""
    text_lower = text.lower()
    for topic, keywords in _TRACKED_TOPICS.items():
        if any(kw.lower() in text_lower for kw in keywords):
            return topic
    return None


class TemporalKnowledgeTracker:
    """Records and queries temporal knowledge evolution."""

    async def record(
        self,
        paper_id: str,
        paper_title: str,
        year: Optional[int],
        claims: List[str],
    ) -> int:
        """
        Check if any claim relates to a tracked topic and record it.
        Returns the number of evolution records written.
        """
        written = 0
        if not claims or not year:
            return 0

        sem = asyncio.Semaphore(2)
        tasks = [
            self._process_claim(paper_id, paper_title, year, claim, sem)
            for claim in claims[:10]
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        written = sum(1 for r in results if r is True)
        return written

    async def _process_claim(
        self,
        paper_id: str,
        paper_title: str,
        year: int,
        claim: str,
        sem: asyncio.Semaphore,
    ) -> bool:
        topic = _find_tracked_topic(claim + " " + paper_title)
        if not topic:
            return False

        async with sem:
            try:
                # Use LLM to classify the change type
                prompt = (
                    f"Topic: {topic}\n"
                    f"Paper ({year}): {paper_title}\n"
                    f"Claim: {claim}"
                )
                resp = await ollama_chat(
                    prompt=prompt,
                    system=_CLASSIFY_SYSTEM,
                    temperature=0.05,
                    task_type="analysis",
                )
                clean = resp.strip().strip("```json").strip("```").strip()
                data = json.loads(clean)

                if data.get("confidence", 0) < 0.4:
                    return False

                canonical_topic = data.get("topic", topic)
                change_type     = data.get("change_type", "new_finding")
                description     = data.get("description", claim[:300])

                await self._write_evolution(
                    topic=canonical_topic,
                    concept=paper_title[:200],
                    year=year,
                    consensus_description=description,
                    source_paper_id=paper_id,
                    change_type=change_type,
                )
                return True

            except Exception as e:
                logger.debug(f"[temporal] process_claim failed: {e}")
                return False

    async def _write_evolution(
        self,
        topic: str,
        concept: str,
        year: int,
        consensus_description: str,
        source_paper_id: str,
        change_type: str,
    ) -> None:
        try:
            async with AsyncSessionLocal() as session:
                import uuid as _uuid
                await session.execute(
                    sa_text("""
                        INSERT INTO knowledge_evolution
                            (id, topic, concept, year, consensus_description,
                             source_paper_id, change_type)
                        VALUES (:id, :topic, :concept, :year, :desc, :pid, :ctype)
                    """),
                    {
                        "id":      str(_uuid.uuid4()),
                        "topic":   topic[:500],
                        "concept": concept[:200],
                        "year":    year,
                        "desc":    consensus_description[:1000],
                        "pid":     source_paper_id[:200],
                        "ctype":   change_type[:50],
                    },
                )
                await session.commit()
        except Exception as e:
            logger.debug(f"[temporal] write failed: {e}")

    async def get_evolution(self, topic: str, limit: int = 20) -> List[Dict]:
        """Return the full temporal evolution of a topic, ordered by year."""
        try:
            async with AsyncSessionLocal() as session:
                rows = (await session.execute(
                    sa_text("""
                        SELECT year, consensus_description, change_type,
                               source_paper_id, concept, created_at
                        FROM knowledge_evolution
                        WHERE topic ILIKE :topic
                        ORDER BY year ASC NULLS LAST, created_at ASC
                        LIMIT :lim
                    """),
                    {"topic": f"%{topic}%", "lim": limit},
                )).fetchall()
            return [
                {
                    "year":        r[0],
                    "description": r[1],
                    "change_type": r[2],
                    "paper_id":    r[3],
                    "concept":     r[4],
                }
                for r in rows
            ]
        except Exception as e:
            logger.debug(f"[temporal] get_evolution failed: {e}")
            return []

    async def get_timeline_summary(self, topic: str) -> str:
        """
        Return a human-readable narrative of how a topic has evolved.
        Used by ContextBuilder to enrich answers with temporal context.
        """
        records = await self.get_evolution(topic, limit=10)
        if not records:
            return ""

        lines = [f"Temporal evolution of '{topic}':"]
        for r in records:
            year = r["year"] or "unknown year"
            ctype = r["change_type"] or "update"
            desc = r["description"] or ""
            lines.append(f"  {year} [{ctype}]: {desc[:120]}")

        return "\n".join(lines)

    async def get_active_topics(self) -> List[Dict]:
        """Return topics with the most recent activity."""
        try:
            async with AsyncSessionLocal() as session:
                rows = (await session.execute(
                    sa_text("""
                        SELECT topic,
                               COUNT(*) AS record_count,
                               MAX(year) AS latest_year,
                               MAX(created_at) AS latest_update
                        FROM knowledge_evolution
                        GROUP BY topic
                        ORDER BY latest_update DESC
                        LIMIT 20
                    """),
                )).fetchall()
            return [
                {"topic": r[0], "record_count": r[1], "latest_year": r[2]}
                for r in rows
            ]
        except Exception as e:
            logger.debug(f"[temporal] get_active_topics failed: {e}")
            return []


# ── Module-level singleton ─────────────────────────────────────────────────────

_tracker: Optional[TemporalKnowledgeTracker] = None


def get_temporal_tracker() -> TemporalKnowledgeTracker:
    global _tracker
    if _tracker is None:
        _tracker = TemporalKnowledgeTracker()
    return _tracker
