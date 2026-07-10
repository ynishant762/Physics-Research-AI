"""REST API for the KnowledgeIngester background service.

Endpoints:
  GET  /api/ingester/status         — service health + phase ETAs + cumulative stats
  GET  /api/ingester/phases         — per-phase interval, last-run, next-run ETA
  GET  /api/ingester/arxiv-categories — full list of monitored arXiv categories
  GET  /api/ingester/stats          — DB-persisted total items per phase
  POST /api/ingester/trigger        — immediately trigger one or all phases
"""

from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

router = APIRouter()


class TriggerRequest(BaseModel):
    phase: Optional[str] = None   # "paper_crawl"|"web_scrape"|"graph_build"|"wm_sync"|None


def _get_ingester(request: Request):
    ingester = getattr(request.app.state, "ingester", None)
    if not ingester:
        raise HTTPException(status_code=503, detail="Knowledge ingester not initialized")
    return ingester


@router.get("/status")
async def ingester_status(request: Request) -> Dict[str, Any]:
    """Service health, per-phase ETAs, and cumulative statistics."""
    return _get_ingester(request).status()


@router.get("/phases")
async def ingester_phases(request: Request) -> Dict[str, Any]:
    """Detailed per-phase timing information."""
    status = _get_ingester(request).status()
    return {"phases": status["phases"]}


@router.post("/trigger")
async def trigger_ingestion(req: TriggerRequest, request: Request) -> Dict[str, Any]:
    """Manually trigger one or all ingestion phases immediately."""
    import asyncio

    ingester = _get_ingester(request)
    valid_phases = {
        "paper_crawl", "web_scrape", "graph_build", "wm_sync",
        "datasets", "contradiction_detect", "math_scrape", "active_learning",
    }

    if req.phase:
        if req.phase not in valid_phases:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown phase '{req.phase}'. Valid: {sorted(valid_phases)}",
            )
        ingester._phase_last_run[req.phase] = None  # force overdue

    asyncio.create_task(ingester.run_cycle())
    return {"status": "triggered", "phase": req.phase or "all"}


@router.post("/trigger/{phase}")
async def trigger_phase_by_path(phase: str, request: Request) -> Dict[str, Any]:
    """Trigger a specific ingestion phase by name in the URL path."""
    import asyncio
    ingester = _get_ingester(request)
    valid_phases = {
        "paper_crawl", "web_scrape", "graph_build", "wm_sync",
        "datasets", "contradiction_detect", "math_scrape", "active_learning",
    }
    if phase not in valid_phases:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown phase '{phase}'. Valid: {sorted(valid_phases)}",
        )
    ingester._phase_last_run[phase] = None
    asyncio.create_task(ingester.run_cycle())
    return {"status": "triggered", "phase": phase}


@router.get("/arxiv-categories")
async def arxiv_categories() -> Dict[str, Any]:
    """List all arXiv physics categories the ingester rotates through."""
    from services.knowledge_ingester import _ARXIV_CATEGORIES
    return {
        "categories": [
            {"id": cat_id, "name": cat_name}
            for cat_id, cat_name in _ARXIV_CATEGORIES
        ]
    }


@router.get("/stats")
async def ingester_stats(request: Request) -> Dict[str, Any]:
    """DB-persisted cumulative item counts per phase."""
    from db.database import AsyncSessionLocal
    from sqlalchemy import text

    try:
        async with AsyncSessionLocal() as session:
            result = await session.execute(text(
                "SELECT phase, total_items, last_run_at "
                "FROM ingester_state ORDER BY phase"
            ))
            rows = result.fetchall()
        return {
            "phases": [
                {
                    "phase":       r[0],
                    "total_items": r[1],
                    "last_run_at": str(r[2]) if r[2] else None,
                }
                for r in rows
            ]
        }
    except Exception as e:
        return {"phases": [], "error": str(e)}


@router.get("/knowledge-graph/summary")
async def knowledge_graph_summary(request: Request) -> Dict[str, Any]:
    """Quick summary of the physics knowledge graph (WorldModel + Neo4j)."""
    ingester = _get_ingester(request)
    out: Dict[str, Any] = {}

    # WorldModel summary
    try:
        from world_model.model_store import get_store as _get_wm
        wm_summary = await _get_wm().get_summary()
        out["world_model"] = wm_summary
    except Exception as e:
        out["world_model"] = {"error": str(e)}

    # Neo4j graph stats
    try:
        if ingester.graph_store:
            graph_stats = await ingester.graph_store.get_graph_stats()
            out["graph_store"] = graph_stats
    except Exception as e:
        out["graph_store"] = {"error": str(e)}

    return out
