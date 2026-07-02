"""Semantic Memory — persistent facts, concepts, and knowledge fragments.

What it stores:
  Named facts extracted from papers (entities, claims, methods, constants) and
  prior search results.  Each fact is stored in PostgreSQL for exact retrieval
  and simultaneously indexed in ChromaDB (via LongTermMemory) for similarity
  search.

What it does NOT store:
  Time-ordered events (→ EpisodicMemory), research strategies (→ ProceduralMemory).

Backed by: PostgreSQL agent_memories table (memory_type = 'fact' | 'prior_search')
           plus ChromaDB concept index for find_similar().
"""

from typing import Any, Dict, List, Optional

from loguru import logger

from memory.long_term import LongTermMemory


class SemanticMemory:
    """
    Fact store for research knowledge with semantic retrieval.

    Thin wrapper over LongTermMemory (PostgreSQL + ChromaDB) that fixes the
    memory_type as 'fact' and exposes a cleaner fact-oriented API.
    """

    def __init__(self, vector_store=None, project_id: Optional[str] = None):
        self._ltm = LongTermMemory(vector_store=vector_store, project_id=project_id)
        self.project_id = project_id or "global"

    # ── Write ─────────────────────────────────────────────────────────────────

    async def store_fact(self, key: str, value: Any) -> None:
        """
        Upsert a named fact (project-scoped, persists across sessions).

        `key`   — short identifier, e.g. 'planck_constant' or 'qcd_confinement_claim'
        `value` — any JSON-serialisable object (string, dict, list, number)
        """
        try:
            await self._ltm.store("fact", key[:200], value)
        except Exception as e:
            logger.debug(f"[semantic] store_fact failed ({key}): {e}")

    # ── Read ──────────────────────────────────────────────────────────────────

    async def retrieve_fact(self, key: str) -> Optional[Any]:
        """Exact-key lookup. Returns None if not found."""
        try:
            return await self._ltm.retrieve("fact", key[:200])
        except Exception as e:
            logger.debug(f"[semantic] retrieve_fact failed ({key}): {e}")
            return None

    async def retrieve_all_facts(self, limit: int = 50) -> List[Dict]:
        """
        Return all stored facts for this project, most recently updated first.

        Each item: {key, value, updated_at}
        """
        try:
            return await self._ltm.retrieve_all("fact", limit=limit)
        except Exception as e:
            logger.debug(f"[semantic] retrieve_all_facts failed: {e}")
            return []

    async def find_similar(self, query: str, n: int = 5) -> List[Dict]:
        """
        Semantic search over stored facts using ChromaDB embeddings.

        Falls back to [] when the vector store is unavailable.
        Each item: {key, memory_type, text, relevance}
        """
        try:
            return await self._ltm.semantic_search(query, n=n)
        except Exception as e:
            logger.debug(f"[semantic] find_similar failed: {e}")
            return []

    # ── Convenience helpers (mirror LongTermMemory helpers) ───────────────────

    async def remember_search(self, query: str, results: List[Dict]) -> None:
        """Record a search query + top-result summary as a prior_search fact."""
        try:
            await self._ltm.remember_search(query, results)
        except Exception as e:
            logger.debug(f"[semantic] remember_search failed: {e}")

    async def recall_searches(self, topic: str) -> List[Dict]:
        """Return prior searches whose queries overlap with topic keywords."""
        try:
            return await self._ltm.recall_prior_searches(topic)
        except Exception as e:
            logger.debug(f"[semantic] recall_searches failed: {e}")
            return []

    async def remember_concepts(
        self, topic: str, concepts: List[str], methods: List[str]
    ) -> None:
        """Store extracted concepts and methods for a topic."""
        try:
            await self._ltm.remember_concepts(topic, concepts, methods)
        except Exception as e:
            logger.debug(f"[semantic] remember_concepts failed: {e}")

    async def remember_gaps(self, topic: str, gaps: List[Dict]) -> None:
        """Store identified research gaps for a topic."""
        try:
            await self._ltm.remember_gaps(topic, gaps)
        except Exception as e:
            logger.debug(f"[semantic] remember_gaps failed: {e}")

    async def remember_report(
        self,
        topic: str,
        report_type: str,
        word_count: int,
        quality_score: float,
    ) -> None:
        """Record metadata about a generated report."""
        try:
            await self._ltm.remember_report(topic, report_type, word_count, quality_score)
        except Exception as e:
            logger.debug(f"[semantic] remember_report failed: {e}")
