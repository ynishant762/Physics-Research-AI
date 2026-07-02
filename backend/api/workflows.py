"""Workflow Engine API (Phase 21)."""

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from execution.workflow import WorkflowStatus, get_workflow_engine

router = APIRouter()


class WorkflowStatusFilter(str):
    pass


@router.get("/")
async def list_workflows(
    status: Optional[str] = Query(None),
) -> Dict[str, Any]:
    """List all workflows, optionally filtered by status."""
    ws = None
    if status:
        try:
            ws = WorkflowStatus(status)
        except ValueError:
            raise HTTPException(status_code=400, detail=f"Unknown status {status!r}")
    workflows = get_workflow_engine().list_workflows(ws)
    return {"workflows": workflows, "total": len(workflows)}


@router.get("/{workflow_id}")
async def get_workflow(workflow_id: str) -> Dict[str, Any]:
    """Get detailed status and results for a workflow."""
    info = get_workflow_engine().get_status(workflow_id)
    if info is None:
        raise HTTPException(status_code=404, detail=f"Workflow {workflow_id!r} not found")
    return info


@router.post("/{workflow_id}/cancel")
async def cancel_workflow(workflow_id: str) -> Dict[str, Any]:
    """Cancel a running workflow."""
    cancelled = await get_workflow_engine().cancel(workflow_id)
    if not cancelled:
        raise HTTPException(status_code=404, detail=f"Workflow {workflow_id!r} not found")
    return {"cancelled": True, "workflow_id": workflow_id}


@router.get("/{workflow_id}/checkpoints")
async def get_checkpoints(workflow_id: str) -> Dict[str, Any]:
    """Return all saved checkpoints for a workflow."""
    engine = get_workflow_engine()
    info = engine.get_status(workflow_id)
    if info is None:
        raise HTTPException(status_code=404, detail=f"Workflow {workflow_id!r} not found")
    return {
        "workflow_id": workflow_id,
        "checkpoints": info.get("checkpoints", []),
    }
