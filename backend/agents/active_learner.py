"""ActiveLearner — identify weak knowledge areas and queue targeted ingestion.

The agent monitors Q&A quality signals and decides where to prioritize
new paper ingestion so the knowledge base grows in the directions that
matter most to actual users.

Signal sources:
  1. Low-confidence answers (overall_confidence < 0.4)
  2. High "unverified" claim ratio (> 60% of claims unverified)
  3. Queries with zero supporting papers
  4. Topics with no contradictions despite existing debate (knowledge gap)

Actions:
  - Record weak query topics in PostgreSQL `active_learning_queue` table
  - BackgroundCurator: auto-watch the weak topic (12h poll)
  - KnowledgeIngester: bump arXiv crawl priority for that topic

Design: stateless-callable — call `log_response()` after every /ask response,
and `run_prioritization()` from the ingester scheduler (Phase 8, every 12h).
"""

import asyncio
import json
from datetime import datetime, timezone
from typing import Dict, List, Optional

from loguru import logger

from db.database import AsyncSessionLocal
from sqlalchemy import text as sa_text


_LOW_CONFIDENCE_THRESHOLD  = 0.40
_HIGH_UNVERIFIED_THRESHOLD = 0.60
_MIN_WATCH_INTERVAL_HOURS  = 12


async def _ensure_table() -> None:
    try:
        async with AsyncSessionLocal() as session:
            await session.execute(sa_text("""
                CREATE TABLE IF NOT EXISTS active_learning_queue (
                    id          BIGSERIAL PRIMARY KEY,
                    topic       TEXT NOT NULL,
                    signal      TEXT NOT NULL,    -- 'low_confidence' | 'no_papers' | 'unverified'
                    score       FLOAT  DEFAULT 0.5,
                    query       TEXT,
                    watched     BOOLEAN DEFAULT FALSE,
                    created_at  TIMESTAMP DEFAULT NOW(),
                    UNIQUE (topic, signal)
                )
            """))
            await session.commit()
    except Exception as e:
        logger.debug(f"[active_learner] table init failed: {e}")


class ActiveLearner:
    """
    Monitors Q&A quality and queues low-coverage topics for active ingestion.
    """

    _table_ready = False

    async def _init(self):
        if not self._table_ready:
            await _ensure_table()
            ActiveLearner._table_ready = True

    async def log_response(self, query: str, response: Dict) -> None:
        """
        Log a Q&A response for quality monitoring.
        Queues weak topics automatically.

        Call this fire-and-forget after every /ask response.
        """
        await self._init()

        confidence    = response.get("confidence", 1.0)
        papers        = response.get("papers", [])
        sources       = response.get("sources", {})
        verdicts      = sources.get("verdicts", {})
        claims_checked = sources.get("claims_checked", 0)
        unverified    = verdicts.get("unverified", 0)

        signals: List[Dict] = []

        if confidence < _LOW_CONFIDENCE_THRESHOLD:
            signals.append({
                "signal": "low_confidence",
                "score": 1.0 - confidence,
            })

        if not papers:
            signals.append({
                "signal": "no_papers",
                "score": 0.9,
            })

        if claims_checked > 0 and (unverified / claims_checked) > _HIGH_UNVERIFIED_THRESHOLD:
            signals.append({
                "signal": "unverified",
                "score": unverified / claims_checked,
            })

        if not signals:
            return  # response was high quality — nothing to queue

        # Extract topic from query (first 100 chars, normalised)
        topic = self._extract_topic(query)
        if not topic:
            return

        for sig in signals:
            await self._queue_topic(topic=topic, query=query, **sig)

    def _extract_topic(self, query: str) -> str:
        """Extract a short topic descriptor from a query."""
        import re
        # Remove question words
        cleaned = re.sub(
            r"\b(what|why|how|when|where|who|is|are|does|do|explain|"
            r"calculate|define|describe|list|derive|find|solve)\b",
            "", query, flags=re.IGNORECASE,
        ).strip()
        # Normalise whitespace and truncate
        cleaned = re.sub(r"\s+", " ", cleaned).strip("? .,;:!")
        return cleaned[:120] if len(cleaned) >= 5 else ""

    async def _queue_topic(
        self, topic: str, signal: str, score: float, query: str
    ) -> None:
        try:
            async with AsyncSessionLocal() as session:
                await session.execute(
                    sa_text("""
                        INSERT INTO active_learning_queue
                            (topic, signal, score, query)
                        VALUES (:topic, :signal, :score, :query)
                        ON CONFLICT (topic, signal) DO UPDATE SET
                            score      = GREATEST(active_learning_queue.score, EXCLUDED.score),
                            query      = EXCLUDED.query,
                            watched    = FALSE,
                            created_at = NOW()
                    """),
                    {"topic": topic, "signal": signal, "score": score, "query": query[:500]},
                )
                await session.commit()
            logger.debug(f"[active_learner] queued topic='{topic[:60]}' signal={signal}")
        except Exception as e:
            logger.debug(f"[active_learner] queue_topic failed: {e}")

    async def run_prioritization(
        self, curator=None, max_topics: int = 10
    ) -> Dict:
        """
        Process the active learning queue:
        - Watch top-priority topics via BackgroundCurator
        - Return a prioritization report

        Call this from the knowledge ingester (Phase 8) every 12h.
        """
        await self._init()

        try:
            async with AsyncSessionLocal() as session:
                rows = (await session.execute(
                    sa_text("""
                        SELECT topic, signal, score, query
                        FROM active_learning_queue
                        WHERE watched = FALSE
                        ORDER BY score DESC
                        LIMIT :lim
                    """),
                    {"lim": max_topics},
                )).fetchall()
        except Exception as e:
            logger.debug(f"[active_learner] queue fetch failed: {e}")
            return {"watched": 0, "topics": []}

        if not rows:
            return {"watched": 0, "topics": []}

        watched_count = 0
        topics_processed: List[str] = []

        for topic, signal, score, query in rows:
            # Watch via curator if available
            if curator:
                try:
                    await curator.watch_topic(
                        topic=topic,
                        project_id="global",
                        interval_hours=_MIN_WATCH_INTERVAL_HOURS,
                    )
                    watched_count += 1
                    topics_processed.append(topic)
                except Exception as e:
                    logger.debug(f"[active_learner] curator watch failed for '{topic}': {e}")

            # Mark as watched
            try:
                async with AsyncSessionLocal() as session:
                    await session.execute(
                        sa_text("""
                            UPDATE active_learning_queue
                            SET watched = TRUE
                            WHERE topic = :topic AND signal = :signal
                        """),
                        {"topic": topic, "signal": signal},
                    )
                    await session.commit()
            except Exception:
                pass

        logger.info(
            f"[active_learner] Prioritized {watched_count}/{len(rows)} topics "
            f"for active ingestion"
        )
        return {
            "watched": watched_count,
            "topics": topics_processed,
            "queue_size": len(rows),
        }

    async def get_queue(self, limit: int = 50) -> List[Dict]:
        """Return current active learning queue for monitoring."""
        await self._init()
        try:
            async with AsyncSessionLocal() as session:
                rows = (await session.execute(
                    sa_text("""
                        SELECT topic, signal, score, watched, created_at, query
                        FROM active_learning_queue
                        ORDER BY score DESC, created_at DESC
                        LIMIT :lim
                    """),
                    {"lim": limit},
                )).fetchall()
            return [
                {
                    "topic": r[0], "signal": r[1], "score": r[2],
                    "watched": r[3],
                    "created_at": r[4].isoformat() if r[4] else None,
                    "query": r[5],
                }
                for r in rows
            ]
        except Exception as e:
            logger.debug(f"[active_learner] get_queue failed: {e}")
            return []


# ── Module-level singleton ─────────────────────────────────────────────────────

_learner: Optional[ActiveLearner] = None


def get_active_learner() -> ActiveLearner:
    global _learner
    if _learner is None:
        _learner = ActiveLearner()
    return _learner
