"""MemoryManager — unified interface across all three memory systems.

Coordinates:
  EpisodicMemory   — time-ordered research events (what happened, when)
  SemanticMemory   — persistent facts and concepts (what is known)
  ProceduralMemory — research strategies and outcomes (what works)

Primary entry point:
  recall_for_topic(topic)  →  {episodic, semantic, procedural}

Backward-compatible helpers delegate to SemanticMemory so existing callers
that previously used LongTermMemory continue to work without changes.
"""

import asyncio
from typing import Any, Dict, List, Optional

from loguru import logger

from memory.episodic import EpisodicMemory
from memory.semantic import SemanticMemory
from memory.procedural import ProceduralMemory


class MemoryManager:
    """
    Single entry-point for all memory operations.

    Parameters
    ----------
    vector_store : optional
        Passed through to SemanticMemory for ChromaDB similarity search.
    project_id : optional str
        Scopes all three memory stores to a specific project.
    """

    def __init__(self, vector_store=None, project_id: Optional[str] = None):
        self.project_id = project_id or "global"
        self.episodic = EpisodicMemory(project_id=self.project_id)
        self.semantic = SemanticMemory(vector_store=vector_store,
                                       project_id=self.project_id)
        self.procedural = ProceduralMemory(project_id=self.project_id)

    # ── Cross-memory recall ────────────────────────────────────────────────────

    async def recall_for_topic(
        self,
        topic: str,
        *,
        episodic_hours: int = 168,   # 7 days
        semantic_n: int = 5,
        procedural_limit: int = 3,
    ) -> Dict[str, List]:
        """
        Query all three memory systems concurrently and return merged context.

        Returns
        -------
        {
          "episodic":   [...recent events related to topic...],
          "semantic":   [...similar facts from ChromaDB...],
          "procedural": [...recommended strategies...],
        }
        Any sub-query that fails returns an empty list for that key.
        """
        episodic_task = self.episodic.get_search_history(topic, limit=episodic_hours)
        semantic_task = self.semantic.find_similar(topic, n=semantic_n)
        procedural_task = self.procedural.get_relevant_strategies(topic,
                                                                   limit=procedural_limit)

        episodic_res, semantic_res, procedural_res = await asyncio.gather(
            episodic_task, semantic_task, procedural_task,
            return_exceptions=True,
        )

        return {
            "episodic":   episodic_res   if isinstance(episodic_res, list)   else [],
            "semantic":   semantic_res   if isinstance(semantic_res, list)   else [],
            "procedural": procedural_res if isinstance(procedural_res, list) else [],
        }

    # ── Episodic helpers ──────────────────────────────────────────────────────

    async def record_event(
        self,
        event_type: str,
        event_data: Dict[str, Any],
        session_id: Optional[str] = None,
    ) -> None:
        """Record a research event into episodic memory (fire-and-forget)."""
        await self.episodic.record(event_type, event_data, session_id=session_id)

    async def recall_recent_events(
        self,
        event_type: Optional[str] = None,
        limit: int = 20,
        hours: int = 168,
    ) -> List[Dict]:
        """Return recent episodic events, optionally filtered by type."""
        return await self.episodic.recall_recent(
            event_type=event_type, limit=limit, hours=hours
        )

    # ── Semantic / LongTermMemory backward-compatible helpers ─────────────────

    async def remember_search(self, query: str, results: List[Dict]) -> None:
        await self.semantic.remember_search(query, results)

    async def remember_concepts(
        self, topic: str, concepts: List[str], methods: List[str]
    ) -> None:
        await self.semantic.remember_concepts(topic, concepts, methods)

    async def remember_gaps(self, topic: str, gaps: List[Dict]) -> None:
        await self.semantic.remember_gaps(topic, gaps)

    async def remember_hypotheses(self, topic: str, hypotheses: List[Dict]) -> None:
        try:
            await self.semantic._ltm.remember_hypotheses(topic, hypotheses)
        except Exception as e:
            logger.debug(f"[memory_manager] remember_hypotheses failed: {e}")

    async def remember_report(
        self,
        topic: str,
        report_type: str,
        word_count: int,
        quality_score: float,
    ) -> None:
        await self.semantic.remember_report(topic, report_type, word_count, quality_score)

    async def recall_prior_searches(self, topic: str) -> List[Dict]:
        return await self.semantic.recall_searches(topic)

    # ── Procedural helpers ────────────────────────────────────────────────────

    async def get_strategies(self, topic: str, limit: int = 3) -> List[Dict]:
        """Return the best-matching research strategies for this topic."""
        return await self.procedural.get_relevant_strategies(topic, limit=limit)

    async def record_strategy_outcome(
        self, strategy_id: str, success: bool
    ) -> None:
        """Update rolling success rate for a strategy after use."""
        await self.procedural.mark_outcome(strategy_id, success)
