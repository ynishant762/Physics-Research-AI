"""Episodic Memory — time-ordered record of research events.

What it stores:
  Every significant agent action (search performed, paper indexed, hypothesis
  generated, report produced, gap discovered) with a timestamp, project scope,
  and an optional session identifier so events from a single WebSocket session
  can be grouped and replayed.

What it does NOT store:
  Facts and concepts (→ SemanticMemory), strategies (→ ProceduralMemory).

Backed by PostgreSQL table `episodic_memories` (auto-created on first use).
Retrieval: by event type, time window, or topic keyword overlap.
Retention: rows older than 30 days are pruned at server startup (main.py).
"""

import json
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from loguru import logger
from sqlalchemy import text

_db_session_factory = None


def _get_sf():
    global _db_session_factory
    if _db_session_factory is None:
        from db.database import AsyncSessionLocal
        _db_session_factory = AsyncSessionLocal
    return _db_session_factory


class EpisodicMemory:
    """
    Time-ordered log of research events within and across sessions.

    Event types (open-ended string; recommended values):
      "search"             — web/API search performed
      "paper_indexed"      — paper vectorised into ChromaDB
      "hypothesis"         — hypothesis generated
      "report_generated"   — literature review or paper produced
      "gap_discovered"     — research gap identified
      "extraction"         — knowledge extraction run on a paper
    """

    def __init__(self, project_id: Optional[str] = None):
        self.project_id = project_id or "global"
        self._table_ready = False

    async def _ensure_table(self):
        if self._table_ready:
            return
        sf = _get_sf()
        async with sf() as session:
            await session.execute(text("""
                CREATE TABLE IF NOT EXISTS episodic_memories (
                    id          SERIAL PRIMARY KEY,
                    project_id  TEXT        NOT NULL DEFAULT 'global',
                    session_id  TEXT,
                    event_type  TEXT        NOT NULL,
                    event_data  JSONB       NOT NULL DEFAULT '{}',
                    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
            """))
            await session.execute(text(
                "CREATE INDEX IF NOT EXISTS idx_episodic_project_type "
                "ON episodic_memories (project_id, event_type, created_at DESC)"
            ))
            await session.commit()
        self._table_ready = True

    async def record(
        self,
        event_type: str,
        event_data: Dict[str, Any],
        session_id: Optional[str] = None,
    ) -> None:
        """Insert one event record (fire-and-forget; exceptions are caught and logged)."""
        try:
            await self._ensure_table()
            sf = _get_sf()
            async with sf() as session:
                await session.execute(text("""
                    INSERT INTO episodic_memories
                        (project_id, session_id, event_type, event_data)
                    VALUES (:pid, :sid, :etype, CAST(:data AS jsonb))
                """), {
                    "pid":   self.project_id,
                    "sid":   session_id,
                    "etype": event_type,
                    "data":  json.dumps(event_data, default=str),
                })
                await session.commit()
        except Exception as e:
            logger.debug(f"[episodic] record failed ({event_type}): {e}")

    async def recall_recent(
        self,
        event_type: Optional[str] = None,
        limit: int = 20,
        hours: int = 168,   # 7 days default
    ) -> List[Dict]:
        """Return recent events, optionally filtered by type."""
        try:
            await self._ensure_table()
            sf = _get_sf()
            async with sf() as session:
                if event_type:
                    result = await session.execute(text("""
                        SELECT event_type, event_data, session_id, created_at
                        FROM   episodic_memories
                        WHERE  project_id = :pid
                          AND  event_type = :etype
                          AND  created_at > NOW() - CAST(:hours AS INT) * INTERVAL '1 hour'
                        ORDER  BY created_at DESC
                        LIMIT  :lim
                    """), {"pid": self.project_id, "etype": event_type,
                           "hours": hours, "lim": limit})
                else:
                    result = await session.execute(text("""
                        SELECT event_type, event_data, session_id, created_at
                        FROM   episodic_memories
                        WHERE  project_id = :pid
                          AND  created_at > NOW() - CAST(:hours AS INT) * INTERVAL '1 hour'
                        ORDER  BY created_at DESC
                        LIMIT  :lim
                    """), {"pid": self.project_id, "hours": hours, "lim": limit})

                rows = result.fetchall()
                return [
                    {
                        "event_type": r[0],
                        "event_data": r[1],
                        "session_id": r[2],
                        "created_at": str(r[3]),
                    }
                    for r in rows
                ]
        except Exception as e:
            logger.debug(f"[episodic] recall_recent failed: {e}")
            return []

    async def get_search_history(self, topic: str, limit: int = 10) -> List[Dict]:
        """Return recent search events whose query overlaps with topic keywords."""
        events = await self.recall_recent(event_type="search", limit=100, hours=720)
        topic_words = set(topic.lower().split())
        scored = []
        for ev in events:
            data = ev.get("event_data") or {}
            query = str(data.get("query", "")).lower()
            q_words = set(query.split())
            overlap = len(topic_words & q_words) / max(len(topic_words), 1)
            if overlap > 0.15:
                scored.append({**ev, "relevance": round(overlap, 3)})
        scored.sort(key=lambda x: x["relevance"], reverse=True)
        return scored[:limit]

    async def recall_session(self, session_id: str) -> List[Dict]:
        """Return all events from a specific WebSocket session."""
        try:
            await self._ensure_table()
            sf = _get_sf()
            async with sf() as session:
                result = await session.execute(text("""
                    SELECT event_type, event_data, created_at
                    FROM   episodic_memories
                    WHERE  project_id = :pid AND session_id = :sid
                    ORDER  BY created_at ASC
                """), {"pid": self.project_id, "sid": session_id})
                rows = result.fetchall()
                return [
                    {"event_type": r[0], "event_data": r[1], "created_at": str(r[2])}
                    for r in rows
                ]
        except Exception as e:
            logger.debug(f"[episodic] recall_session failed: {e}")
            return []
