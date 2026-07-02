"""Background Curator — continuous learning via periodic paper discovery.

Architecture
------------
A single asyncio task polls watched topics every CURATOR_POLL_SECONDS
(default 1800 s / 30 min).  For each topic that is overdue (now −
last_checked_at > check_interval_hours), it runs _check_topic():

  1. Fetch recent arxiv papers for the topic (sorted by submission date).
  2. Diff against seen_ids stored in watched_topics — only genuinely new
     papers proceed.
  3. Index new papers into ChromaDB + Neo4j via SearchAgent.
  4. Record each new paper in EpisodicMemory ("paper_indexed").
  5. If ≥ 3 new papers found, store a trending signal in SemanticMemory.
  6. Broadcast a curator_update event to all connected WebSocket clients.
  7. Update seen_ids (capped at _SEEN_IDS_CAP) and last_checked_at in DB.

Continuous learning:
  - EpisodicMemory gives future sessions a searchable history of what was
    discovered and when.
  - SemanticMemory trending signals let the MemoryManager surface hot topics
    in recall_for_topic().
  - ProceduralMemory is updated after each successful cycle (strategy:
    "breadth_first_survey") so the system learns which search approach
    consistently finds new material.

Backed by PostgreSQL table `watched_topics` (auto-created on first use).
"""

import asyncio
import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from loguru import logger
from sqlalchemy import text

_SEEN_IDS_CAP = 300          # max arxiv IDs stored per watched topic
_DEFAULT_POLL_SECONDS = 1800  # 30 min between full sweep cycles

_db_session_factory = None


def _get_sf():
    global _db_session_factory
    if _db_session_factory is None:
        from db.database import AsyncSessionLocal
        _db_session_factory = AsyncSessionLocal
    return _db_session_factory


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _to_utc(dt: Optional[datetime]) -> Optional[datetime]:
    """Ensure datetime is timezone-aware UTC; return None if dt is None."""
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


class BackgroundCurator:
    """
    Continuously monitors watched topics and indexes newly published papers.

    Lifecycle:
        curator = BackgroundCurator(vector_store, graph_store, ws_manager)
        await curator.start()          # called once at server startup
        ...
        await curator.stop()           # called at server shutdown
    """

    def __init__(
        self,
        vector_store=None,
        graph_store=None,
        ws_manager=None,
    ):
        self.vector_store = vector_store
        self.graph_store = graph_store
        self.ws_manager = ws_manager
        self._poll_interval: int = int(
            os.getenv("CURATOR_POLL_SECONDS", str(_DEFAULT_POLL_SECONDS))
        )
        self._task: Optional[asyncio.Task] = None
        self._running = False
        self._table_ready = False
        self._last_cycle_stats: Dict[str, Any] = {}

    # ── Table management ──────────────────────────────────────────────────────

    async def _ensure_table(self) -> None:
        if self._table_ready:
            return
        sf = _get_sf()
        async with sf() as session:
            await session.execute(text("""
                CREATE TABLE IF NOT EXISTS watched_topics (
                    id                   SERIAL PRIMARY KEY,
                    project_id           TEXT        NOT NULL DEFAULT 'global',
                    topic                TEXT        NOT NULL,
                    last_checked_at      TIMESTAMPTZ,
                    check_interval_hours INT         NOT NULL DEFAULT 24,
                    seen_ids             JSONB       NOT NULL DEFAULT '[]',
                    total_discovered     INT         NOT NULL DEFAULT 0,
                    created_at           TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    UNIQUE (project_id, topic)
                )
            """))
            await session.execute(text(
                "CREATE INDEX IF NOT EXISTS idx_watched_topics_project "
                "ON watched_topics (project_id, last_checked_at)"
            ))
            await session.commit()
        self._table_ready = True

    # ── Topic management ──────────────────────────────────────────────────────

    async def watch_topic(
        self,
        topic: str,
        project_id: str = "global",
        interval_hours: int = 24,
    ) -> int:
        """
        Add a topic to the watch list (upsert). Returns the watch row ID.

        If the topic is already watched under the same project, the interval
        is updated but seen_ids and discovery history are preserved.
        """
        await self._ensure_table()
        sf = _get_sf()
        async with sf() as session:
            result = await session.execute(text("""
                INSERT INTO watched_topics (project_id, topic, check_interval_hours)
                VALUES (:pid, :topic, :interval)
                ON CONFLICT (project_id, topic)
                DO UPDATE SET check_interval_hours = :interval
                RETURNING id
            """), {
                "pid":      project_id,
                "topic":    topic[:500],
                "interval": max(1, interval_hours),
            })
            row = result.fetchone()
            await session.commit()
        watch_id: int = row[0]
        logger.info(f"[curator] Watching '{topic}' (project={project_id}, id={watch_id})")
        return watch_id

    async def unwatch_topic(self, watch_id: int, project_id: str = "global") -> bool:
        """Remove a watched topic by its numeric ID. Returns True if deleted."""
        await self._ensure_table()
        sf = _get_sf()
        async with sf() as session:
            result = await session.execute(text("""
                DELETE FROM watched_topics
                WHERE id = :wid AND project_id = :pid
            """), {"wid": watch_id, "pid": project_id})
            await session.commit()
        return (result.rowcount or 0) > 0

    async def get_watched_topics(
        self, project_id: Optional[str] = None
    ) -> List[Dict]:
        """Return all watched topics, optionally scoped to a project."""
        await self._ensure_table()
        sf = _get_sf()
        async with sf() as session:
            if project_id:
                result = await session.execute(text("""
                    SELECT id, project_id, topic, last_checked_at,
                           check_interval_hours, total_discovered, created_at,
                           jsonb_array_length(seen_ids) AS seen_count
                    FROM   watched_topics
                    WHERE  project_id = :pid
                    ORDER  BY created_at DESC
                """), {"pid": project_id})
            else:
                result = await session.execute(text("""
                    SELECT id, project_id, topic, last_checked_at,
                           check_interval_hours, total_discovered, created_at,
                           jsonb_array_length(seen_ids) AS seen_count
                    FROM   watched_topics
                    ORDER  BY created_at DESC
                """))
            rows = result.fetchall()

        return [
            {
                "id":                   r[0],
                "project_id":           r[1],
                "topic":                r[2],
                "last_checked_at":      str(r[3]) if r[3] else None,
                "check_interval_hours": r[4],
                "total_discovered":     r[5],
                "created_at":           str(r[6]),
                "seen_count":           r[7],
            }
            for r in rows
        ]

    # ── Discovery internals ───────────────────────────────────────────────────

    async def _fetch_watched_row(self, watch_id: int) -> Optional[Dict]:
        """Fetch a single watched_topics row including seen_ids for diffing."""
        sf = _get_sf()
        async with sf() as session:
            result = await session.execute(text("""
                SELECT id, project_id, topic, last_checked_at,
                       check_interval_hours, seen_ids, total_discovered
                FROM   watched_topics
                WHERE  id = :wid
            """), {"wid": watch_id})
            row = result.fetchone()
        if not row:
            return None
        return {
            "id":                   row[0],
            "project_id":           row[1],
            "topic":                row[2],
            "last_checked_at":      _to_utc(row[3]),
            "check_interval_hours": row[4],
            "seen_ids":             set(row[5]) if isinstance(row[5], list) else set(),
            "total_discovered":     row[6],
        }

    async def _search_recent_arxiv(
        self,
        topic: str,
        since: Optional[datetime],
        max_results: int = 40,
    ) -> List[Dict]:
        """
        Fetch papers from arxiv sorted by submission date (newest first).

        Stops early once the published date drops below `since` so the loop
        doesn't scan the entire arxiv corpus for long-running topics.
        """
        try:
            import arxiv  # type: ignore

            client = arxiv.Client(num_retries=2, delay_seconds=3.0)
            search = arxiv.Search(
                query=topic,
                max_results=max_results,
                sort_by=arxiv.SortCriterion.SubmittedDate,
            )

            papers: List[Dict] = []
            since_naive = since.replace(tzinfo=None) if (since and since.tzinfo) else since

            for result in client.results(search):
                pub = result.published
                pub_naive = pub.replace(tzinfo=None) if pub.tzinfo else pub

                # Early exit: results are submission-date sorted (desc)
                if since_naive and pub_naive < since_naive:
                    break

                arxiv_id = result.entry_id.split("/abs/")[-1]
                # Strip version suffix (e.g. "2401.12345v2" → "2401.12345")
                arxiv_id = arxiv_id.split("v")[0] if "v" in arxiv_id else arxiv_id

                papers.append({
                    "arxiv_id":  arxiv_id,
                    "title":     result.title,
                    "abstract":  result.summary,
                    "authors":   [a.name for a in result.authors[:5]],
                    "year":      result.published.year,
                    "published": result.published.isoformat(),
                    "url":       result.pdf_url or result.entry_id,
                    "source":    "arxiv",
                })

            return papers

        except Exception as e:
            logger.warning(f"[curator] arxiv search failed for '{topic}': {e}")
            return []

    async def _index_papers(self, papers: List[Dict]) -> None:
        """Index new papers into ChromaDB + Neo4j via SearchAgent."""
        if not papers or not self.vector_store:
            return
        try:
            from agents.search import SearchAgent
            agent = SearchAgent(self.vector_store, self.graph_store)
            await agent._index_papers_parallel(papers)
        except Exception as e:
            logger.warning(f"[curator] indexing failed: {e}")

    async def _update_watch_row(
        self, watch_id: int, new_seen_ids: List[str], new_count: int
    ) -> None:
        """Persist seen_ids, last_checked_at, and total_discovered back to DB."""
        # Cap at _SEEN_IDS_CAP (keep newest entries — list tail is most recent)
        if len(new_seen_ids) > _SEEN_IDS_CAP:
            new_seen_ids = new_seen_ids[-_SEEN_IDS_CAP:]

        sf = _get_sf()
        async with sf() as session:
            await session.execute(text("""
                UPDATE watched_topics
                SET    seen_ids         = CAST(:ids AS jsonb),
                       last_checked_at  = NOW(),
                       total_discovered = total_discovered + :nc
                WHERE  id = :wid
            """), {
                "ids": json.dumps(new_seen_ids),
                "nc":  new_count,
                "wid": watch_id,
            })
            await session.commit()

    async def _notify(self, project_id: str, topic: str, new_papers: List[Dict]) -> None:
        """Broadcast a curator_update to all active WebSocket clients."""
        if not self.ws_manager:
            return
        try:
            await self.ws_manager.broadcast({
                "type":       "curator_update",
                "project_id": project_id,
                "topic":      topic,
                "new_count":  len(new_papers),
                "papers": [
                    {"title": p["title"], "arxiv_id": p["arxiv_id"]}
                    for p in new_papers[:5]
                ],
            })
        except Exception as e:
            logger.debug(f"[curator] ws broadcast failed: {e}")

    async def _check_topic(self, watch: Dict) -> int:
        """
        Run one discovery cycle for a single watched topic.

        Returns the number of newly discovered papers (0 if nothing new).
        """
        topic      = watch["topic"]
        project_id = watch["project_id"]
        seen_ids   = watch["seen_ids"]          # set[str]
        since      = watch["last_checked_at"]   # datetime | None

        # 1. Fetch recent papers from arxiv
        papers = await self._search_recent_arxiv(topic, since)

        if not papers:
            await self._update_watch_row(watch["id"], list(seen_ids), 0)
            return 0

        # 2. Diff against seen_ids
        new_papers = [p for p in papers if p["arxiv_id"] not in seen_ids]

        if new_papers:
            logger.info(
                f"[curator] '{topic}': {len(new_papers)} new paper(s) discovered"
            )

            # 3. Index new papers
            await self._index_papers(new_papers)

            # 4. Record in EpisodicMemory
            try:
                from memory.episodic import EpisodicMemory
                mem = EpisodicMemory(project_id=project_id)
                for paper in new_papers[:20]:
                    await mem.record("paper_indexed", {
                        "topic":     topic,
                        "arxiv_id":  paper["arxiv_id"],
                        "title":     paper["title"],
                        "published": paper.get("published", ""),
                        "source":    "curator",
                    })
            except Exception as e:
                logger.debug(f"[curator] episodic record failed: {e}")

            # 5. Trending signal in SemanticMemory when ≥ 3 new papers found
            if len(new_papers) >= 3 and self.vector_store:
                try:
                    from memory.semantic import SemanticMemory
                    sem = SemanticMemory(
                        vector_store=self.vector_store,
                        project_id=project_id,
                    )
                    await sem.store_fact(
                        f"trending:{topic[:80]}",
                        {
                            "topic":        topic,
                            "new_count":    len(new_papers),
                            "detected_at":  _utcnow().isoformat(),
                        },
                    )
                except Exception as e:
                    logger.debug(f"[curator] trending signal failed: {e}")

            # 6. Update ProceduralMemory: successful discovery = positive signal
            try:
                from memory.procedural import ProceduralMemory
                proc = ProceduralMemory(project_id=project_id)
                await proc.mark_outcome("breadth_first_survey", success=True)
            except Exception as e:
                logger.debug(f"[curator] procedural update failed: {e}")

            # 7. Notify WebSocket clients
            await self._notify(project_id, topic, new_papers)

        # 8. Persist updated seen_ids
        all_ids = list(seen_ids | {p["arxiv_id"] for p in papers})
        await self._update_watch_row(watch["id"], all_ids, len(new_papers))

        return len(new_papers)

    # ── Cycle orchestration ───────────────────────────────────────────────────

    async def run_cycle(self, project_id: Optional[str] = None) -> Dict[str, Any]:
        """
        Check all overdue watched topics and return a summary dict.

        Topics are overdue when (now − last_checked_at) ≥ check_interval_hours,
        or when last_checked_at is NULL (never checked).
        """
        await self._ensure_table()
        all_topics = await self.get_watched_topics(project_id=project_id)

        now = _utcnow()
        due_ids: List[int] = []
        for t in all_topics:
            if t["last_checked_at"] is None:
                due_ids.append(t["id"])
            else:
                last = _to_utc(
                    datetime.fromisoformat(t["last_checked_at"].replace("Z", "+00:00"))
                )
                elapsed_h = (now - last).total_seconds() / 3600
                if elapsed_h >= t["check_interval_hours"]:
                    due_ids.append(t["id"])

        if not due_ids:
            logger.debug(f"[curator] No topics due for checking (total={len(all_topics)})")
            return {"checked": 0, "new_papers": 0, "errors": 0}

        # Fetch full rows (with seen_ids) only for due topics
        sem = asyncio.Semaphore(3)  # max 3 concurrent topic checks

        async def _bounded(watch_id: int) -> int:
            async with sem:
                row = await self._fetch_watched_row(watch_id)
                if not row:
                    return 0
                return await self._check_topic(row)

        results = await asyncio.gather(
            *[_bounded(wid) for wid in due_ids],
            return_exceptions=True,
        )

        new_total  = sum(r for r in results if isinstance(r, int))
        error_count = sum(1 for r in results if isinstance(r, Exception))

        for r in results:
            if isinstance(r, Exception):
                logger.warning(f"[curator] topic check error: {r}")

        stats = {
            "checked":    len(due_ids),
            "new_papers": new_total,
            "errors":     error_count,
            "cycle_at":   now.isoformat(),
        }
        self._last_cycle_stats = stats
        logger.info(
            f"[curator] Cycle done — checked={len(due_ids)} "
            f"new={new_total} errors={error_count}"
        )
        return stats

    # ── Background loop ───────────────────────────────────────────────────────

    async def _loop(self) -> None:
        logger.info(f"[curator] Loop started (poll every {self._poll_interval}s)")
        while self._running:
            try:
                await self.run_cycle()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"[curator] Unhandled cycle error: {e}")

            try:
                await asyncio.sleep(self._poll_interval)
            except asyncio.CancelledError:
                break

    async def start(self) -> None:
        """Start the background discovery loop (idempotent)."""
        if self._task and not self._task.done():
            return
        self._running = True
        self._task = asyncio.create_task(self._loop())
        logger.info("[curator] Background curator started")

    async def stop(self) -> None:
        """Gracefully stop the background loop."""
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        logger.info("[curator] Background curator stopped")

    # ── Status ────────────────────────────────────────────────────────────────

    def status(self) -> Dict[str, Any]:
        """Return status dict suitable for /api/health."""
        running = self._running and bool(self._task) and not self._task.done()
        return {
            "running":              running,
            "poll_interval_seconds": self._poll_interval,
            "last_cycle":           self._last_cycle_stats,
        }
