"""Continuous Human Feedback API (Phase 25)."""

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from feedback.analyzer import FeedbackAnalyzer
from feedback.collector import FeedbackSubmission, get_feedback_collector

router = APIRouter()
_analyzer = FeedbackAnalyzer()


class SubmitFeedbackRequest(BaseModel):
    request_id: str = Field(..., min_length=1)
    response_id: str = Field("", )
    agent_name: str = ""
    task_type: str = ""
    correctness: Optional[int] = Field(None, ge=1, le=5)
    completeness: Optional[int] = Field(None, ge=1, le=5)
    clarity: Optional[int] = Field(None, ge=1, le=5)
    citation_quality: Optional[int] = Field(None, ge=1, le=5)
    teaching_quality: Optional[int] = Field(None, ge=1, le=5)
    hallucination_flag: bool = False
    comment: str = ""
    metadata: Dict[str, Any] = Field(default_factory=dict)


@router.post("/")
async def submit_feedback(body: SubmitFeedbackRequest) -> Dict[str, Any]:
    fb = FeedbackSubmission(
        request_id=body.request_id,
        response_id=body.response_id,
        agent_name=body.agent_name,
        task_type=body.task_type,
        correctness=body.correctness,
        completeness=body.completeness,
        clarity=body.clarity,
        citation_quality=body.citation_quality,
        teaching_quality=body.teaching_quality,
        hallucination_flag=body.hallucination_flag,
        comment=body.comment,
        metadata=body.metadata,
    )
    fid = await get_feedback_collector().submit(fb)
    return {"feedback_id": fid, "submitted": True}


@router.get("/{feedback_id}")
async def get_feedback(feedback_id: str) -> Dict[str, Any]:
    record = await get_feedback_collector().get(feedback_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Feedback {feedback_id!r} not found")
    return record


@router.get("/request/{request_id}")
async def get_request_feedback(request_id: str) -> Dict[str, Any]:
    records = await get_feedback_collector().get_by_request(request_id)
    return {"feedback": records, "count": len(records)}


@router.get("/agent/{agent_name}")
async def get_agent_feedback(
    agent_name: str,
    limit: int = Query(50, ge=1, le=200),
) -> Dict[str, Any]:
    records = await get_feedback_collector().get_by_agent(agent_name, limit=limit)
    return {"feedback": records, "agent": agent_name, "count": len(records)}


@router.get("/aggregate")
async def aggregate_feedback(
    agent: Optional[str] = Query(None),
    task_type: Optional[str] = Query(None),
    date_from: Optional[str] = Query(None),
    date_to: Optional[str] = Query(None),
) -> Dict[str, Any]:
    return await get_feedback_collector().aggregate(
        agent_name=agent, task_type=task_type, date_from=date_from, date_to=date_to
    )


@router.get("/recommendations")
async def get_recommendations(
    agent: Optional[str] = Query(None),
) -> Dict[str, Any]:
    aggregated = await get_feedback_collector().aggregate(agent_name=agent)
    recs = _analyzer.analyze(aggregated)
    return {
        "recommendations": [r.to_dict() for r in recs],
        "count": len(recs),
        "based_on_feedback": aggregated.get("total_feedback", 0),
    }


@router.get("/report")
async def get_improvement_report(
    agent: Optional[str] = Query(None),
) -> Dict[str, Any]:
    aggregated = await get_feedback_collector().aggregate(agent_name=agent)
    recs = _analyzer.analyze(aggregated)
    return _analyzer.generate_report(aggregated, recs)
