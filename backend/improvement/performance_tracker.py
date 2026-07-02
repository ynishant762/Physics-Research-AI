"""Performance tracker — logs operation outcomes to PostgreSQL for trend analysis."""

import time
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from loguru import logger
from sqlalchemy import text as sa_text

from db.database import AsyncSessionLocal

_DDL = """
CREATE TABLE IF NOT EXISTS performance_logs (
    id          BIGSERIAL PRIMARY KEY,
    project_id  TEXT      NOT NULL DEFAULT 'global',
    session_id  TEXT,
    operation   TEXT      NOT NULL,
    success     BOOLEAN   NOT NULL,
    score       FLOAT,
    latency_ms  INTEGER,
    topic       TEXT,
    metadata    JSONB     DEFAULT '{}',
    created_at  TIMESTAMP NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS perf_logs_op_idx
    ON performance_logs (operation, created_at DESC);
CREATE INDEX IF NOT EXISTS perf_logs_topic_idx
    ON performance_logs (topic, created_at DESC)
    WHERE topic IS NOT NULL;
"""

_INITIALIZED = False


async def _ensure_table() -> None:
    global _INITIALIZED
    if _INITIALIZED:
        return
    try:
        async with AsyncSessionLocal() as session:
            await session.execute(sa_text(_DDL))
            await session.commit()
        _INITIALIZED = True
    except Exception as exc:
        logger.warning(f"[improvement] performance_logs init failed: {exc}")


class PerformanceTracker:

    async def log(
        self,
        operation: str,
        success: bool,
        score: Optional[float] = None,
        latency_ms: Optional[int] = None,
        topic: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        project_id: str = "global",
        session_id: Optional[str] = None,
    ) -> None:
        await _ensure_table()
        import json as _json
        try:
            async with AsyncSessionLocal() as session:
                await session.execute(
                    sa_text("""
                        INSERT INTO performance_logs
                            (project_id, session_id, operation, success, score,
                             latency_ms, topic, metadata)
                        VALUES
                            (:pid, :sid, :op, :ok, :sc, :lat, :topic, :meta::jsonb)
                    """),
                    {
                        "pid": project_id,
                        "sid": session_id,
                        "op":  operation,
                        "ok":  success,
                        "sc":  score,
                        "lat": latency_ms,
                        "topic": topic,
                        "meta": _json.dumps(metadata or {}),
                    },
                )
                await session.commit()
        except Exception as exc:
            logger.warning(f"[improvement] log failed: {exc}")

    async def get_stats(
        self,
        operation: Optional[str] = None,
        since_hours: int = 168,
        project_id: str = "global",
    ) -> Dict[str, Any]:
        await _ensure_table()
        op_filter = "AND operation = :op" if operation else ""
        try:
            async with AsyncSessionLocal() as session:
                rows = (await session.execute(
                    sa_text(f"""
                        SELECT
                            operation,
                            COUNT(*)                            AS total,
                            SUM(success::int)                  AS successes,
                            ROUND(AVG(score)::numeric, 3)      AS avg_score,
                            ROUND(AVG(latency_ms)::numeric, 0) AS avg_latency_ms,
                            MAX(created_at)                    AS last_seen
                        FROM performance_logs
                        WHERE project_id = :pid
                          AND created_at > NOW() - INTERVAL '1 hour' * :hours
                          {op_filter}
                        GROUP BY operation
                        ORDER BY total DESC
                    """),
                    {"pid": project_id, "hours": since_hours, "op": operation},
                )).fetchall()
        except Exception as exc:
            logger.warning(f"[improvement] get_stats failed: {exc}")
            return {"operations": []}

        results = []
        for r in rows:
            total = r[1] or 1
            results.append({
                "operation":      r[0],
                "total":          r[1],
                "successes":      r[2],
                "success_rate":   round((r[2] or 0) / total, 3),
                "avg_score":      float(r[3]) if r[3] is not None else None,
                "avg_latency_ms": int(r[4]) if r[4] is not None else None,
                "last_seen":      r[5].isoformat() if r[5] else None,
            })
        return {"since_hours": since_hours, "operations": results}

    async def get_topic_stats(
        self,
        project_id: str = "global",
        since_hours: int = 168,
        min_samples: int = 2,
    ) -> List[Dict[str, Any]]:
        await _ensure_table()
        try:
            async with AsyncSessionLocal() as session:
                rows = (await session.execute(
                    sa_text("""
                        SELECT
                            topic,
                            COUNT(*)                            AS total,
                            ROUND(AVG(score)::numeric, 3)      AS avg_score,
                            SUM(success::int)                  AS successes
                        FROM performance_logs
                        WHERE project_id = :pid
                          AND topic IS NOT NULL
                          AND created_at > NOW() - INTERVAL '1 hour' * :hours
                        GROUP BY topic
                        HAVING COUNT(*) >= :min_s
                        ORDER BY avg_score ASC NULLS LAST
                    """),
                    {"pid": project_id, "hours": since_hours, "min_s": min_samples},
                )).fetchall()
        except Exception as exc:
            logger.warning(f"[improvement] get_topic_stats failed: {exc}")
            return []

        return [
            {
                "topic":        r[0],
                "total":        r[1],
                "avg_score":    float(r[2]) if r[2] is not None else None,
                "success_rate": round((r[3] or 0) / (r[1] or 1), 3),
            }
            for r in rows
        ]

    async def get_recent_failures(
        self,
        n: int = 20,
        project_id: str = "global",
    ) -> List[Dict[str, Any]]:
        await _ensure_table()
        try:
            async with AsyncSessionLocal() as session:
                rows = (await session.execute(
                    sa_text("""
                        SELECT operation, topic, metadata, created_at
                        FROM performance_logs
                        WHERE project_id = :pid AND success = false
                        ORDER BY created_at DESC
                        LIMIT :n
                    """),
                    {"pid": project_id, "n": n},
                )).fetchall()
        except Exception as exc:
            logger.warning(f"[improvement] get_recent_failures failed: {exc}")
            return []

        return [
            {
                "operation":  r[0],
                "topic":      r[1],
                "metadata":   r[2] or {},
                "created_at": r[3].isoformat() if r[3] else None,
            }
            for r in rows
        ]


# ── Timer context manager for automatic latency logging ───────────────────────

class timed_op:
    """
    Async context manager that records operation latency and success::

        tracker = get_tracker()
        async with timed_op(tracker, "explain", topic="quantum tunneling") as ctx:
            result = await do_work()
            ctx.success = True
            ctx.score   = 0.9
    """
    def __init__(self, tracker: PerformanceTracker, operation: str, **kwargs):
        self._tracker = tracker
        self._op      = operation
        self._kwargs  = kwargs
        self._start   = 0.0
        self.success  = False
        self.score: Optional[float] = None

    async def __aenter__(self):
        self._start = time.monotonic()
        return self

    async def __aexit__(self, exc_type, exc, tb):
        latency = int((time.monotonic() - self._start) * 1000)
        if exc_type is not None:
            self.success = False
        await self._tracker.log(
            operation=self._op,
            success=self.success,
            score=self.score,
            latency_ms=latency,
            **self._kwargs,
        )
        return False  # do not suppress exceptions


_tracker: Optional[PerformanceTracker] = None


def get_tracker() -> PerformanceTracker:
    global _tracker
    if _tracker is None:
        _tracker = PerformanceTracker()
    return _tracker
