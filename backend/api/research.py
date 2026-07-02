"""Research API — trigger research tasks."""
from fastapi import APIRouter, Depends
from pydantic import BaseModel
from typing import Optional
from db.database import get_db
from sqlalchemy.ext.asyncio import AsyncSession

router = APIRouter()


class SearchRequest(BaseModel):
    query: str
    project_id: Optional[str] = None
    max_results: int = 20


@router.post("/search")
async def search_papers(req: SearchRequest, db: AsyncSession = Depends(get_db)):
    """Direct paper search (non-WS)."""
    from main import app
    agent = __import__("agents.search", fromlist=["SearchAgent"]).SearchAgent(
        app.state.vector_store, app.state.graph_store
    )
    papers = await agent.search(req.query, project_id=req.project_id, max_results=req.max_results)
    return {"papers": papers, "count": len(papers)}


@router.get("/graph/stats")
async def graph_stats():
    from main import app
    stats = await app.state.graph_store.get_graph_stats()
    return stats
