"""Experiment Tracking API (Phase 17)."""

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from experiment.tracker import ExperimentConfig, get_tracker

router = APIRouter()


class StartRunRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=500)
    description: str = ""
    prompt_version: str = "v1.0"
    retrieval_strategy: str = "hybrid"
    embedding_model: str = ""
    reranker: str = ""
    selected_model: str = ""
    chunk_size: int = Field(512, ge=64, le=8192)
    graph_weighting: float = Field(0.5, ge=0.0, le=1.0)
    tags: List[str] = Field(default_factory=list)
    notes: str = ""


class LogScoreRequest(BaseModel):
    benchmark: str = Field(..., min_length=1)
    score: float = Field(..., ge=0.0, le=1.0)


class CompareRequest(BaseModel):
    run_ids: List[str] = Field(..., min_items=2)


@router.post("/runs")
async def start_run(body: StartRunRequest) -> Dict[str, Any]:
    config = ExperimentConfig(
        name=body.name,
        description=body.description,
        prompt_version=body.prompt_version,
        retrieval_strategy=body.retrieval_strategy,
        embedding_model=body.embedding_model,
        reranker=body.reranker,
        selected_model=body.selected_model,
        chunk_size=body.chunk_size,
        graph_weighting=body.graph_weighting,
        tags=body.tags,
        notes=body.notes,
    )
    run_id = await get_tracker().start_run(config)
    return {"run_id": run_id, "status": "running"}


@router.get("/runs")
async def list_runs(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    model: Optional[str] = Query(None),
    tags: Optional[str] = Query(None, description="Comma-separated tags"),
) -> Dict[str, Any]:
    tag_list = [t.strip() for t in tags.split(",")] if tags else None
    runs = await get_tracker().list_runs(limit=limit, offset=offset, tags=tag_list, model=model)
    return {"runs": runs, "total": len(runs)}


@router.get("/runs/{run_id}")
async def get_run(run_id: str) -> Dict[str, Any]:
    run = await get_tracker().get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Run {run_id!r} not found")
    return run


@router.post("/runs/{run_id}/scores")
async def log_score(run_id: str, body: LogScoreRequest) -> Dict[str, Any]:
    await get_tracker().log_score(run_id, body.benchmark, body.score)
    return {"recorded": True, "run_id": run_id, "benchmark": body.benchmark}


@router.post("/runs/{run_id}/complete")
async def complete_run(
    run_id: str,
    status: str = Query("completed"),
) -> Dict[str, Any]:
    await get_tracker().complete_run(run_id, status)
    return {"completed": True, "run_id": run_id, "status": status}


@router.post("/compare")
async def compare_runs(body: CompareRequest) -> Dict[str, Any]:
    return await get_tracker().compare_runs(body.run_ids)


@router.get("/summary")
async def experiment_summary() -> Dict[str, Any]:
    runs = await get_tracker().list_runs(limit=500)
    total = len(runs)
    by_status: Dict[str, int] = {}
    by_model: Dict[str, int] = {}
    for r in runs:
        s = r["status"]
        by_status[s] = by_status.get(s, 0) + 1
        m = r["selected_model"] or "unknown"
        by_model[m] = by_model.get(m, 0) + 1
    return {
        "total_runs": total,
        "by_status": by_status,
        "by_model": by_model,
    }
