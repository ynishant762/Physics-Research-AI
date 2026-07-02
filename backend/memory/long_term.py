"""Long-term agent memory — persists research sessions, searches, and knowledge across runs."""

import json
import os
from datetime import datetime
from typing import Any, Dict, List, Optional
from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, text

# Lazy import to avoid circular dependency
_db_session_factory = None


def _get_session_factory():
    global _db_session_factory
    if _db_session_factory is None:
        from db.database import AsyncSessionLocal
        _db_session_factory = AsyncSessionLocal
    return _db_session_factory


class LongTermMemory:
    """
    Stores and retrieves research knowledge across sessions.

    Backed by PostgreSQL (agent_memories table auto-created on first use).
    Provides semantic retrieval via the vector store when available.
    """

    def __init__(self, vector_store=None, project_id: Optional[str] = None):
        self.vector_store = vector_store
        self.project_id = project_id
        self._table_ready = False

    async def _ensure_table(self):
        if self._table_ready:
            return
        factory = _get_session_factory()
        async with factory() as session:
            await session.execute(text("""
                CREATE TABLE IF NOT EXISTS agent_memories (
                    id SERIAL PRIMARY KEY,
                    project_id TEXT,
                    memory_type TEXT NOT NULL,
                    key TEXT NOT NULL,
                    value JSONB NOT NULL,
                    created_at TIMESTAMPTZ DEFAULT NOW(),
                    updated_at TIMESTAMPTZ DEFAULT NOW(),
                    UNIQUE (project_id, memory_type, key)
                )
            """))
            await session.execute(text(
                "CREATE INDEX IF NOT EXISTS idx_agent_memories_project "
                "ON agent_memories (project_id, memory_type)"
            ))
            await session.commit()
        self._table_ready = True

    async def store(self, memory_type: str, key: str, value: Any):
        """Upsert a memory entry (project-scoped)."""
        await self._ensure_table()
        factory = _get_session_factory()
        async with factory() as session:
            await session.execute(text("""
                INSERT INTO agent_memories (project_id, memory_type, key, value, updated_at)
                VALUES (:pid, :mtype, :key, CAST(:val AS jsonb), NOW())
                ON CONFLICT (project_id, memory_type, key)
                DO UPDATE SET value = CAST(:val AS jsonb), updated_at = NOW()
            """), {
                "pid": self.project_id or "global",
                "mtype": memory_type,
                "key": key,
                "val": json.dumps(value, default=str),
            })
            await session.commit()

        # Also index in vector store for semantic retrieval
        if self.vector_store and isinstance(value, (str, dict)):
            text_repr = value if isinstance(value, str) else json.dumps(value, default=str)
            try:
                await self.vector_store.upsert_concept(
                    concept_id=f"mem:{self.project_id or 'global'}:{memory_type}:{key}",
                    text=text_repr[:2000],
                    metadata={"memory_type": memory_type, "key": key,
                              "project_id": self.project_id or "global"},
                )
            except Exception as e:
                logger.debug(f"[memory] vector index failed: {e}")

    async def retrieve(self, memory_type: str, key: str) -> Optional[Any]:
        """Exact-key lookup."""
        await self._ensure_table()
        factory = _get_session_factory()
        async with factory() as session:
            result = await session.execute(text("""
                SELECT value FROM agent_memories
                WHERE project_id = :pid AND memory_type = :mtype AND key = :key
            """), {
                "pid": self.project_id or "global",
                "mtype": memory_type,
                "key": key,
            })
            row = result.fetchone()
            return row[0] if row else None

    async def retrieve_all(self, memory_type: str, limit: int = 50) -> List[Dict]:
        """Return all memories of a given type for this project."""
        await self._ensure_table()
        factory = _get_session_factory()
        async with factory() as session:
            result = await session.execute(text("""
                SELECT key, value, updated_at FROM agent_memories
                WHERE project_id = :pid AND memory_type = :mtype
                ORDER BY updated_at DESC LIMIT :lim
            """), {
                "pid": self.project_id or "global",
                "mtype": memory_type,
                "lim": limit,
            })
            rows = result.fetchall()
            return [{"key": r[0], "value": r[1], "updated_at": str(r[2])} for r in rows]

    async def semantic_search(self, query: str, n: int = 5) -> List[Dict]:
        """Find memories semantically related to the query."""
        if not self.vector_store:
            return []
        try:
            results = await self.vector_store.search_papers(query, n_results=n, where=None)
            return [
                {
                    "key": r["metadata"].get("key", ""),
                    "memory_type": r["metadata"].get("memory_type", ""),
                    "text": r.get("text", ""),
                    "relevance": 1.0 - r.get("distance", 1.0),
                }
                for r in results
                if r["metadata"].get("memory_type")
            ]
        except Exception as e:
            logger.debug(f"[memory] semantic search failed: {e}")
            return []

    # ── Convenience helpers ──────────────────────────────────────────────────

    async def remember_search(self, query: str, results: List[Dict]):
        await self.store("prior_search", query[:200], {
            "query": query,
            "result_count": len(results),
            "top_titles": [p.get("title", "")[:80] for p in results[:5]],
            "timestamp": datetime.utcnow().isoformat(),
        })

    async def remember_concepts(self, topic: str, concepts: List[str], methods: List[str]):
        await self.store("extracted_concepts", topic[:200], {
            "topic": topic,
            "concepts": concepts[:20],
            "methods": methods[:20],
            "timestamp": datetime.utcnow().isoformat(),
        })

    async def remember_gaps(self, topic: str, gaps: List[Dict]):
        await self.store("research_gaps", topic[:200], {
            "topic": topic,
            "gaps": gaps[:10],
            "timestamp": datetime.utcnow().isoformat(),
        })

    async def remember_hypotheses(self, topic: str, hypotheses: List[Dict]):
        await self.store("hypotheses", topic[:200], {
            "topic": topic,
            "hypotheses": hypotheses[:10],
            "timestamp": datetime.utcnow().isoformat(),
        })

    async def remember_report(self, topic: str, report_type: str, word_count: int, quality_score: float):
        await self.store("generated_reports", f"{report_type}:{topic[:100]}", {
            "topic": topic,
            "report_type": report_type,
            "word_count": word_count,
            "quality_score": quality_score,
            "timestamp": datetime.utcnow().isoformat(),
        })

    async def recall_prior_searches(self, topic: str) -> List[Dict]:
        """Return prior searches that overlap with topic keywords."""
        all_searches = await self.retrieve_all("prior_search", limit=100)
        topic_words = set(topic.lower().split())
        scored = []
        for entry in all_searches:
            key_words = set(entry["key"].lower().split())
            overlap = len(topic_words & key_words) / max(len(topic_words), 1)
            if overlap > 0.2:
                scored.append({**entry, "relevance": overlap})
        scored.sort(key=lambda x: x["relevance"], reverse=True)
        return scored[:5]
