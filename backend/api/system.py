"""System endpoints — health check and evaluation scoring."""

import asyncio
from typing import Any, Dict, List, Optional

from fastapi import APIRouter
from loguru import logger
from pydantic import BaseModel
from sqlalchemy import text

router = APIRouter()


# ── /api/health ───────────────────────────────────────────────────────────────

async def _ltm_row_count() -> int:
    """Return total rows in agent_memories, or -1 if the table doesn't exist yet."""
    try:
        from db.database import AsyncSessionLocal
        async with AsyncSessionLocal() as session:
            result = await session.execute(text("SELECT COUNT(*) FROM agent_memories"))
            return result.scalar() or 0
    except Exception:
        return -1


def _cb_status(state: str) -> str:
    return "healthy" if state == "closed" else ("degraded" if state == "half_open" else "unavailable")


@router.get("/health")
async def detailed_health():
    """
    Detailed system health: circuit-breaker states, cache sizes, LTM row count.
    Safe to poll frequently — no I/O except one PostgreSQL COUNT query.
    """
    from utils.llm import _cb as _ollama_cb
    from memory.vector_store import _chroma_cb
    from memory.graph_store import _neo4j_cb
    from cache.manager import get_cache
    from utils.model_router import get_router

    cache = get_cache()
    cache_sizes = cache.stats()

    # Run LTM count concurrently with everything else (it's the only real I/O)
    ltm_count = await asyncio.wait_for(_ltm_row_count(), timeout=3.0)

    backends = {
        "ollama": {
            "state": _ollama_cb._state.value,
            "status": _cb_status(_ollama_cb._state.value),
        },
        "chroma": {
            "state": _chroma_cb.state,
            "status": _cb_status(_chroma_cb.state),
        },
        "neo4j": {
            "state": _neo4j_cb.state,
            "status": _cb_status(_neo4j_cb.state),
        },
    }

    # Overall status: worst of all backends
    all_statuses = [b["status"] for b in backends.values()]
    if "unavailable" in all_statuses:
        overall = "degraded"
    elif "degraded" in all_statuses:
        overall = "degraded"
    else:
        overall = "healthy"

    return {
        "status": overall,
        "backends": backends,
        "cache": cache_sizes,
        "long_term_memory": {
            "row_count": ltm_count,
            "status": "healthy" if ltm_count >= 0 else "unavailable",
        },
        "model_router": get_router().status(),
    }


# ── /api/evaluate ─────────────────────────────────────────────────────────────

class EvaluateRequest(BaseModel):
    topic: str = ""
    papers: List[Dict[str, Any]] = []
    knowledge: Dict[str, Any] = {}
    contradictions: List[Dict[str, Any]] = []
    gaps: List[Dict[str, Any]] = []
    report: Dict[str, Any] = {}
    reflection: Dict[str, Any] = {}


@router.post("/evaluate")
async def evaluate_results(req: EvaluateRequest):
    """
    Score a literature review result with all five evaluation metrics.

    Accepts the same result dict produced by ResearchDirector (can be taken
    directly from the 'done' WebSocket payload). Returns per-metric scores,
    a weighted overall score, and a pass/fail flag (threshold 6.0 / 10).

    All metrics are computed deterministically — no LLM calls, no I/O.
    Typical response time: < 5ms.
    """
    from evaluation import EvaluationRunner
    runner = EvaluationRunner()
    return await runner.run(req.model_dump())
