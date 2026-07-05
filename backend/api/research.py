"""Research API — trigger research tasks."""
from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel
from typing import Optional
from db.database import get_db
from sqlalchemy.ext.asyncio import AsyncSession

router = APIRouter()


class SearchRequest(BaseModel):
    query: str
    project_id: Optional[str] = None
    max_results: int = 20
    deep: bool = False  # True → LLM cross-encoder reranker (slower, higher precision)


@router.post("/search")
async def search_papers(req: SearchRequest, request: Request, db: AsyncSession = Depends(get_db)):
    """Direct paper search (non-WS).

    Set deep=True to activate the LLM cross-encoder reranker for high-precision
    results. Only recommended when max_results <= 10; adds ~2-5 s latency.
    """
    from agents.search import SearchAgent

    vs = request.app.state.vector_store
    gs = request.app.state.graph_store

    reranker = None
    if req.deep and req.max_results <= 10:
        from retrieval.reranker import LLMCrossReranker
        reranker = LLMCrossReranker(max_candidates=req.max_results * 2)

    agent = SearchAgent(vs, gs, reranker=reranker)
    papers = await agent.search(req.query, project_id=req.project_id, max_results=req.max_results)
    return {"papers": papers, "count": len(papers)}


@router.get("/graph/stats")
async def graph_stats(request: Request):
    stats = await request.app.state.graph_store.get_graph_stats()
    return stats


@router.get("/tasks")
async def list_tasks(
    project_id: Optional[str] = None,
    limit: int = 20,
    db: AsyncSession = Depends(get_db),
):
    from db.database import ResearchTask
    from sqlalchemy import select
    import uuid
    q = select(ResearchTask).order_by(ResearchTask.created_at.desc()).limit(limit)
    if project_id:
        q = q.where(ResearchTask.project_id == uuid.UUID(project_id))
    result = await db.execute(q)
    tasks = result.scalars().all()
    return [
        {
            "id": str(t.id),
            "query": t.query,
            "status": t.status,
            "project_id": str(t.project_id) if t.project_id else None,
            "created_at": t.created_at.isoformat() if t.created_at else None,
        }
        for t in tasks
    ]


@router.get("/status")
async def agent_status(request: Request):
    """Return active agent statuses."""
    try:
        ingester = getattr(request.app.state, "ingester", None)
        curator = getattr(request.app.state, "curator", None)
        return {
            "ingester": await ingester.get_status() if ingester else {"running": False},
            "curator": await curator.get_status() if curator else {"running": False},
        }
    except Exception as e:
        return {"error": str(e)}
