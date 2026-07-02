"""Research task and agent status API routes."""
from fastapi import APIRouter, Depends
from pydantic import BaseModel
from typing import Optional
import uuid
from db.database import get_db, ResearchTask
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from utils.llm import check_ollama_models

router = APIRouter()


class ResearchRequest(BaseModel):
    action: str
    topic: Optional[str] = ""
    project_id: Optional[str] = None
    query: Optional[str] = ""


@router.get("/tasks")
async def list_tasks(
    project_id: Optional[str] = None,
    db: AsyncSession = Depends(get_db),
):
    q = select(ResearchTask).order_by(ResearchTask.created_at.desc()).limit(20)
    if project_id:
        q = q.where(ResearchTask.project_id == uuid.UUID(project_id))
    result = await db.execute(q)
    tasks = result.scalars().all()
    return [
        {
            "id": str(t.id),
            "task_type": t.task_type,
            "status": t.status,
            "created_at": str(t.created_at),
        }
        for t in tasks
    ]


router_agents = APIRouter()


@router_agents.get("/status")
async def agent_status():
    """Get status of all AI models."""
    model_status = await check_ollama_models()
    return {
        "ollama": model_status,
        "agents": [
            "research_director", "search", "reader", "knowledge_extractor",
            "retrieval_reasoning", "contradiction", "gap_discovery",
            "hypothesis", "report_writer", "reflection", "statistical_analysis",
        ],
    }
