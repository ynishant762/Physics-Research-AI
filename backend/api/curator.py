"""Curator API — manage watched topics and trigger discovery cycles."""

from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from memory.episodic import EpisodicMemory

router = APIRouter()


# ── Request / Response models ─────────────────────────────────────────────────

class WatchRequest(BaseModel):
    topic: str = Field(..., min_length=2, max_length=500)
    project_id: str = Field("global", max_length=100)
    interval_hours: int = Field(24, ge=1, le=720)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _curator(request: Request):
    """Extract BackgroundCurator from app state, raise 503 if not ready."""
    c = getattr(request.app.state, "curator", None)
    if c is None:
        raise HTTPException(status_code=503, detail="Curator not initialised")
    return c


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.post("/watch", summary="Watch a research topic")
async def watch_topic(req: WatchRequest, request: Request) -> Dict[str, Any]:
    """
    Add a topic to the continuous-discovery watch list.

    The curator will search for newly published papers on this topic every
    `interval_hours` hours and notify connected clients via WebSocket when
    new papers are found.
    """
    curator = _curator(request)
    watch_id = await curator.watch_topic(
        req.topic, req.project_id, req.interval_hours
    )
    return {
        "watch_id":       watch_id,
        "topic":          req.topic,
        "project_id":     req.project_id,
        "interval_hours": req.interval_hours,
    }


@router.delete("/watch/{watch_id}", summary="Stop watching a topic")
async def unwatch_topic(
    watch_id: int,
    project_id: str = "global",
    request: Request = ...,
) -> Dict[str, Any]:
    """
    Remove a topic from the watch list by its numeric ID.

    Raises 404 if the watch ID does not exist for the given project.
    """
    curator = _curator(request)
    deleted = await curator.unwatch_topic(watch_id, project_id)
    if not deleted:
        raise HTTPException(
            status_code=404,
            detail=f"Watch {watch_id} not found for project '{project_id}'",
        )
    return {"deleted": watch_id}


@router.get("/watched", summary="List watched topics")
async def list_watched(
    project_id: Optional[str] = None,
    request: Request = ...,
) -> Dict[str, Any]:
    """
    Return all watched topics.  Pass `project_id` to filter by project;
    omit it to return topics across all projects.

    Each item includes:
      id, topic, project_id, last_checked_at, check_interval_hours,
      total_discovered, seen_count (number of unique arxiv IDs tracked)
    """
    curator = _curator(request)
    topics = await curator.get_watched_topics(project_id=project_id)
    return {"watched_topics": topics, "count": len(topics)}


@router.get("/discoveries", summary="Recent paper discoveries")
async def get_discoveries(
    project_id: str = "global",
    limit: int = 20,
) -> Dict[str, Any]:
    """
    Return papers recently discovered by the curator, sourced from
    EpisodicMemory (event_type='paper_indexed', source='curator').

    Results are ordered newest first.  Default window: 30 days.
    """
    mem = EpisodicMemory(project_id=project_id)
    events = await mem.recall_recent(event_type="paper_indexed", limit=limit * 3, hours=720)
    # Filter to curator-originated discoveries only
    curator_events = [
        e for e in events
        if (e.get("event_data") or {}).get("source") == "curator"
    ]
    return {"discoveries": curator_events[:limit], "count": len(curator_events[:limit])}


@router.post("/trigger", summary="Trigger a manual discovery cycle")
async def trigger_cycle(
    project_id: Optional[str] = None,
    request: Request = ...,
) -> Dict[str, Any]:
    """
    Immediately run a full discovery cycle without waiting for the next
    scheduled poll.

    Useful for: testing watched topics, forcing a first-run after adding
    a new topic, or running one-off scans from a CI job.

    Returns the cycle stats: {checked, new_papers, errors, cycle_at}.
    """
    curator = _curator(request)
    stats = await curator.run_cycle(project_id=project_id)
    return {"cycle_stats": stats}


@router.get("/status", summary="Curator service status")
async def curator_status(request: Request) -> Dict[str, Any]:
    """
    Return the running state, poll interval, and last-cycle statistics
    of the background curator.
    """
    curator = _curator(request)
    return curator.status()
