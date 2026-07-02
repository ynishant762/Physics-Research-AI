"""Self-improvement API — feedback collection, performance stats, assessment endpoints."""

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from improvement.performance_tracker import get_tracker
from improvement.weakness_detector import get_detector
from improvement.strategy_optimizer import get_optimizer
from improvement.self_assessor import get_assessor

router = APIRouter()


# ── Request models ─────────────────────────────────────────────────────────────

class FeedbackRequest(BaseModel):
    operation: str = Field(..., min_length=1, max_length=100,
                           description="Operation type: search, explain, exercise, verify, etc.")
    success: bool
    score: Optional[float] = Field(None, ge=0.0, le=1.0,
                                   description="Quality score 0–1 (optional; omit if unknown)")
    topic: Optional[str] = Field(None, max_length=200)
    latency_ms: Optional[int] = Field(None, ge=0)
    project_id: str = "global"
    session_id: Optional[str] = None
    metadata: Dict[str, Any] = {}


class OptimizeRequest(BaseModel):
    project_id: str = "global"
    since_hours: int = Field(168, ge=1, le=8760)


# ── Endpoints ──────────────────────────────────────────────────────────────────

@router.post("/feedback")
async def record_feedback(body: FeedbackRequest):
    """
    Record explicit user feedback for an operation.
    Call this whenever a user rates a response, marks it helpful/unhelpful,
    or when internal code detects a definitive success or failure.
    """
    await get_tracker().log(
        operation=body.operation,
        success=body.success,
        score=body.score,
        latency_ms=body.latency_ms,
        topic=body.topic,
        metadata=body.metadata,
        project_id=body.project_id,
        session_id=body.session_id,
    )
    return {"status": "logged"}


@router.get("/performance")
async def get_performance(
    operation: Optional[str] = Query(None, description="Filter to a single operation type"),
    since_hours: int = Query(168, ge=1, le=8760, description="Look-back window in hours"),
    project_id: str = Query("global"),
):
    """
    Return aggregated performance statistics per operation type.
    Includes success rate, average quality score, and average latency.
    """
    return await get_tracker().get_stats(
        operation=operation,
        since_hours=since_hours,
        project_id=project_id,
    )


@router.get("/performance/topics")
async def get_topic_performance(
    since_hours: int = Query(168, ge=1, le=8760),
    project_id: str = Query("global"),
    min_samples: int = Query(2, ge=1),
):
    """Return performance statistics grouped by topic, sorted by avg_score ascending."""
    return {
        "topics": await get_tracker().get_topic_stats(
            project_id=project_id,
            since_hours=since_hours,
            min_samples=min_samples,
        )
    }


@router.get("/performance/failures")
async def get_recent_failures(
    n: int = Query(20, ge=1, le=100),
    project_id: str = Query("global"),
):
    """Return the N most recent failed operations with metadata."""
    return {"failures": await get_tracker().get_recent_failures(n=n, project_id=project_id)}


@router.get("/weaknesses")
async def get_weaknesses(
    project_id: str = Query("global"),
    since_hours: int = Query(168, ge=1, le=8760),
):
    """
    Identify and return knowledge gaps and operational weaknesses.
    Combines weak topics, failing operations, and episodic gap events
    through LLM synthesis.
    """
    try:
        return await get_detector().analyze_gaps(
            project_id=project_id,
            since_hours=since_hours,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Weakness analysis failed: {exc}")


@router.get("/strategies")
async def get_strategy_performance(project_id: str = Query("global")):
    """Return current success rates for all ProceduralMemory strategies."""
    return {"strategies": await get_optimizer().get_strategy_performance(project_id=project_id)}


@router.post("/optimize")
async def optimize_strategies(body: OptimizeRequest):
    """
    Sync operation performance data back into ProceduralMemory strategy outcomes
    and return LLM-generated adjustment suggestions.
    """
    try:
        sync_result  = await get_optimizer().sync_strategy_outcomes(
            project_id=body.project_id, since_hours=body.since_hours
        )
        suggestions  = await get_optimizer().suggest_adjustments(
            project_id=body.project_id, since_hours=body.since_hours
        )
        return {
            "sync": sync_result,
            "suggestions": suggestions,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Optimization failed: {exc}")


@router.post("/assess")
async def self_assess(
    project_id: str = Query("global"),
    since_hours: int = Query(168, ge=1, le=8760),
):
    """
    Generate a comprehensive self-assessment report.
    Combines performance stats, weaknesses, and strategy effectiveness into
    an LLM-synthesized report with grade, capability profile, and recommendations.
    This endpoint is slow (~10–30s); call it on demand, not in hot paths.
    """
    try:
        return await get_assessor().generate_report(
            project_id=project_id,
            since_hours=since_hours,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Self-assessment failed: {exc}")


@router.get("/snapshot")
async def capability_snapshot(
    project_id: str = Query("global"),
    since_hours: int = Query(72, ge=1, le=8760),
):
    """
    Lightweight snapshot of current capability — no LLM call.
    Returns operation success rates suitable for dashboard polling.
    """
    return await get_assessor().get_capability_snapshot(
        project_id=project_id,
        since_hours=since_hours,
    )
